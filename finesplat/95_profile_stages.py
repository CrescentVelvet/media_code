#!/usr/bin/env python3
"""95_profile_stages.py — E3 权重在多档分辨率下分段计时，并模拟双分支成本（本机 3090 / WSL mvp env）。

测什么（每档分辨率，bf16 autocast，与训练一致）：
  A. 前向分段（no_grad）：光线图、tokenizer+stage1、stage2、stage3、DPT+解码、渲染
  B. 训练步分段（带梯度）：主干前向、渲染、损失（L2 / VGG 感知 / LPIPS）、反向、峰值显存
  C. 双分支模拟：448 几何分支 + 768 轻量 CNN 外观分支（逐高斯 grid_sample + 残差头）+ 768 渲染
  D. stage1 注意力微基准：全图 vs 32×32 窗口（ViTDet 式）

合成数据（随机纹理 + 小弧线相机），只用于计时，不用于精度结论。

用法（WSL）：
  ~/miniconda3/envs/mvp/bin/python finesplat/95_profile_stages.py \
    --repo /mnt/c/code/2Xplat \
    --cfg  /mnt/c/code/media_code/finesplat/configs/stage1/exp448_p8_gpp64_2xplat.yaml \
    --ckpt "/mnt/d/dataset/测试数据/前馈重建训练结果/B003-ABLATION_448_P8_GPP64_e3/ckpt_0000000000080000.pt" \
    --res 448,768 --out finesplat/_profile/e3_3090.json
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg: str) -> None:
    print(f"[95] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 模型构建（与 70 号同源：薄壳注册 + 直接构造 + 灌 ema）
# ---------------------------------------------------------------------------


def build_model(repo: str, cfg_path: str, in_res: int, gpp: int | None, dev) -> torch.nn.Module:
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)
    reg_path = os.path.join(SCRIPT_DIR, "12_register_known_camera_model.py")
    spec = importlib.util.spec_from_file_location("_exp448_reg", reg_path)
    reg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reg)
    dotted = reg.register(repo, verbose=False)

    from omegaconf import OmegaConf
    from easydict import EasyDict
    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    # 不注入 inference 段 → 训练模式（含 loss_computer），便于给损失计时
    cfg["model"]["class_name"] = dotted
    cfg["model"]["mvp_weights_path"] = ""
    cfg["model"]["da_model_weights_path"] = ""
    if gpp is not None:
        cfg["model"]["gaussians_per_patch"] = gpp
    cfg["data"]["resize_h"] = in_res
    cfg["data"]["resize_w"] = in_res
    cfg = EasyDict(cfg)
    mod_path, cls_name = cfg.model.class_name.rsplit(".", 1)
    ModelClass = importlib.import_module(mod_path).__dict__[cls_name]
    model = ModelClass(cfg).to(dev)
    return model


def load_ema(model, ckpt_path: str) -> None:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_u = [k for k in unexpected if not (
        k.startswith("loss_computer.") or "pose_regressor" in k
        or k.startswith("attention2.coeffs") or k.startswith("attention3.coeffs"))]
    log(f"  load: missing={len(missing)} unexpected={len(unexpected)} bad_unexpected={len(bad_u)}")
    if missing or bad_u:
        raise RuntimeError(f"权重与结构不匹配：missing={missing[:5]} bad={bad_u[:5]}")


# ---------------------------------------------------------------------------
# 合成数据
# ---------------------------------------------------------------------------


def rot_y(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([
        torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1),
    ], -2)


def make_cameras(n: int, span: float, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """相机在半径 3 的小弧上，光轴指向原点；内参 fx=fy=1.2·H。"""
    ang = torch.linspace(-span, span, n, device=dev)
    c2w = torch.eye(4, device=dev).repeat(n, 1, 1)
    c2w[:, :3, :3] = rot_y(ang)
    c2w[:, :3, 3] = torch.stack([3 * torch.sin(ang), torch.zeros_like(ang), 3 * torch.cos(ang)], -1)
    return c2w[None], ang


def make_batch(v: int, t: int, h: int, w: int, dev) -> dict:
    """input/target 两个 dict，键与 11 号薄壳 forward 一致。"""
    f = 1.2 * h
    inp_c2w, _ = make_cameras(v, 0.25, dev)
    tgt_c2w, _ = make_cameras(t, 0.25, dev)
    fx = torch.tensor([f, f, w / 2, h / 2], device=dev).repeat(1, v, 1)
    ft = torch.tensor([f, f, w / 2, h / 2], device=dev).repeat(1, t, 1)
    # 随机纹理 + 轻微模糊（避免纯噪声让高斯尺度退化到极端）
    def smooth(n):
        x = torch.rand(n, 3, h, w, device=dev)
        return F.avg_pool2d(x, 3, 1, 1)[None]
    img_in = smooth(v)
    img_t = smooth(t)
    return {
        "input": {"image": img_in, "c2w": inp_c2w, "fxfycxcy": fx},
        "target": {"image": img_t, "c2w": tgt_c2w, "fxfycxcy": ft},
    }


# ---------------------------------------------------------------------------
# 计时工具
# ---------------------------------------------------------------------------


def timeit(fn, iters: int, warmup: int = 2) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    peak = torch.cuda.max_memory_allocated()
    return {"ms": round(ms, 2), "peak_gb": round(peak / 1e9, 2), "act_gb": round((peak - base) / 1e9, 2)}


def oom(fn):
    try:
        return fn()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"ms": None, "peak_gb": None, "act_gb": None, "oom": True}


def run_res(model, res: int, views: int, targets: int, iters: int, dev) -> dict:
    ae = model.appearance_expert
    out: dict = {"res": res, "views": views, "targets": targets}
    data = make_batch(views, targets, res, res, dev)
    inp, tgt = data["input"], data["target"]
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)

    # ---- A. 前向分段（no_grad, eval） ----
    model.eval()
    with torch.no_grad(), amp():
        raymap, Ks, i_w2c = model._build_raymap_input(inp, inp["fxfycxcy"], inp["c2w"])
        st = {}
        st["raymap"] = timeit(lambda: model._build_raymap_input(inp, inp["fxfycxcy"], inp["c2w"]), iters)
        x1, s1 = ae._stage1_tokenize_and_encode(raymap)
        st["stage1_tokenize_encode"] = timeit(lambda: ae._stage1_tokenize_and_encode(raymap), iters)
        x2, s2 = ae._stage2_cross_view_and_downsample(x1, i_w2c, Ks, res, res)
        st["stage2_group_cross_view"] = timeit(lambda: ae._stage2_cross_view_and_downsample(x1, i_w2c, Ks, res, res), iters)
        s3 = ae._stage3_global_cross_view(x2, i_w2c, Ks)
        st["stage3_global_cross_view"] = timeit(lambda: ae._stage3_global_cross_view(x2, i_w2c, Ks), iters)
        g = ae._decode_gaussians(s1, s2, s3, inp["fxfycxcy"], inp["c2w"], tgt["c2w"], res, res)
        st["dpt_decode"] = timeit(lambda: ae._decode_gaussians(s1, s2, s3, inp["fxfycxcy"], inp["c2w"], tgt["c2w"], res, res), iters)
        st["render_inference_seq"] = timeit(
            lambda: model._render_target_views(g, tgt["c2w"], tgt["fxfycxcy"], res, res), iters)
    n_gauss = g.xyz.shape[1]
    out["n_gaussians"] = n_gauss
    out["forward_no_grad"] = st
    del x1, x2, s1, s2, s3, g
    torch.cuda.empty_cache()

    # ---- B. 训练步分段（带梯度） ----
    model.train()
    b: dict = {}
    with amp():
        raymap, Ks, i_w2c = model._build_raymap_input(inp, inp["fxfycxcy"], inp["c2w"])

        def backbone_fwd():
            if torch.is_grad_enabled():
                return ae.predict_gaussians(raymap, i_w2c, Ks, inp["fxfycxcy"], inp["c2w"], tgt["c2w"])
            with torch.no_grad():
                return ae.predict_gaussians(raymap, i_w2c, Ks, inp["fxfycxcy"], inp["c2w"], tgt["c2w"])
        r = oom(lambda: timeit(lambda: backbone_fwd(), iters))
        b["backbone_fwd_grad"] = r
    if r.get("oom"):
        out["train_step"] = b
        log(f"  res={res}: 训练模式主干前向 OOM")
        return out
    gauss = backbone_fwd()

    # 渲染（训练路径：GaussianRenderer.apply 带梯度，10 个目标一起）
    from src.model.gaussians import GaussianRenderer, GaussianField
    # 渲染/损失计时只需梯度流到高斯参数：把高斯张量切成叶子，避免反复 backward 释放主干图
    gauss = GaussianField(**{
        f: getattr(gauss, f).detach().requires_grad_(True)
        for f in ("xyz", "feature", "scale", "rotation", "opacity", "opacity_precompute")})

    def render_apply():
        return GaussianRenderer.apply(
            gauss.xyz, gauss.feature, gauss.scale, gauss.rotation, gauss.opacity_precompute,
            tgt["c2w"], tgt["fxfycxcy"], res, res,
            ae.sh_degree, model.near_plane, model.far_plane)
    with amp():
        r = oom(lambda: timeit(lambda: render_apply(), max(1, iters // 2)))
    b["render_fwd_grad"] = r
    if r.get("oom"):
        out["train_step"] = b
        log(f"  res={res}: 渲染 OOM")
        return out
    # 与 LossComputer.forward 一致：先 reshape 成 (B·V, 3, H, W) 再进各损失
    rend = render_apply().permute(0, 1, 4, 2, 3).contiguous().float().reshape(-1, 3, res, res)
    rend = rend.detach().requires_grad_(True)      # 损失计时：梯度只需流到渲染图
    target = tgt["image"].float().reshape(-1, 3, res, res)
    cam_info = {
        "pred_fxfycxcy": torch.cat([inp["fxfycxcy"], tgt["fxfycxcy"]], 1),
        "pred_c2w": torch.cat([inp["c2w"], tgt["c2w"]], 1),
        "gt_fxfycxcy": torch.cat([inp["fxfycxcy"], tgt["fxfycxcy"]], 1),
        "gt_c2w": torch.cat([inp["c2w"], tgt["c2w"]], 1),
    }
    lc = model.loss_computer

    def loss_part(name: str):
        def f():
            rr = rend if rend.requires_grad else rend.detach().requires_grad_(True)
            if name == "l2":
                return F.mse_loss(rr, target)
            if name == "perceptual":
                return lc.perceptual_loss_module(rr, target)
            if name == "lpips":
                return lc.lpips_loss_module(rr * 2 - 1, target * 2 - 1).mean() if lc.lpips_loss_module is not None else torch.zeros((), device=rr.device)
            if name == "perceptual_target_only":   # 缓存方案下仍需算的部分（pred 侧）的一半参考
                return lc.perceptual_loss_module(rr.detach(), target)
            raise ValueError(name)
        return f
    for name in ("l2", "perceptual", "lpips"):
        if name == "lpips" and not hasattr(lc, "lpips_loss_module"):
            b["loss_lpips"] = {"ms": None, "note": "weight=0, not built"}
            continue
        with amp():
            b[f"loss_{name}_fwd_bwd"] = oom(lambda: timeit(lambda: _fb(loss_part(name)), max(1, iters // 2)))

    # 完整一步：渲染 + 感知损失 + L2，反向到高斯参数
    def full_render_loss_bwd():
        rr = render_apply().permute(0, 1, 4, 2, 3).contiguous().float().reshape(-1, 3, res, res)
        loss = F.mse_loss(rr, target) + 0.2 * lc.perceptual_loss_module(rr, target)
        loss.backward()
    with amp():
        b["render_plus_loss_bwd"] = oom(lambda: timeit(lambda: _fb(full_render_loss_bwd, zero_grad=model), max(1, iters // 2)))
    del gauss
    torch.cuda.empty_cache()

    # 感知损失拆分：pred 侧（带梯度，缓存方案下仍要算）vs target 侧（可缓存掉，no_grad）
    pl = lc.perceptual_loss_module
    with amp():
        b["perceptual_pred_only_fwd_bwd"] = oom(lambda: timeit(
            lambda: _fb(lambda: pl._extract_features(pl._preprocess_images(rend))[0].float().sum().backward()),
            max(1, iters // 2)))
    with torch.no_grad(), amp():
        b["perceptual_target_only_no_grad"] = timeit(
            lambda: pl._extract_features(pl._preprocess_images(target)), max(1, iters // 2))

    # 主干反向：对高斯参数求和后反传（与真实梯度量级无关，只看时间）
    def backbone_bwd():
        gg = backbone_fwd()
        (gg.xyz.float().sum() + gg.feature.float().sum() + gg.scale.float().sum()
         + gg.rotation.float().sum() + gg.opacity.float().sum()).backward()
    with amp():
        b["backbone_fwd_bwd"] = oom(lambda: timeit(lambda: _fb(backbone_bwd, zero_grad=model), max(1, iters // 2)))
    b["backbone_bwd_only_est"] = {
        "ms": None if b["backbone_fwd_bwd"].get("ms") is None or b["backbone_fwd_grad"].get("ms") is None
        else round(b["backbone_fwd_bwd"]["ms"] - b["backbone_fwd_grad"]["ms"], 2)}
    out["train_step"] = b
    del rend
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return out


def _fb(fn, zero_grad=None):
    if zero_grad is not None:
        zero_grad.zero_grad(set_to_none=True)
    fn()


# ---------------------------------------------------------------------------
# C. 双分支模拟：448 几何 + 768 外观
# ---------------------------------------------------------------------------


class AppearanceBranch(torch.nn.Module):
    """pixel_unshuffle(4) 下采样 + 两层 3×3 卷积 @192²（E9-1 定稿形态）+ 逐高斯双线性采样 + 零初始化残差头。

    token 按 patch 投影一次（N/gpp 个）再广播到该 patch 的高斯，避免逐高斯拼 1024 维。
    """

    def __init__(self, in_dim: int, color_dim: int):
        super().__init__()
        self.stem = torch.nn.Sequential(
            torch.nn.Conv2d(3 * 16, 64, 3, stride=1, padding=1), torch.nn.GELU(),
            torch.nn.Conv2d(64, 64, 3, stride=1, padding=1), torch.nn.GELU(),
        )
        self.tok_proj = torch.nn.Linear(in_dim, 64)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(64 + 64, 128), torch.nn.GELU(),
            torch.nn.Linear(128, color_dim + 3 + 1),
        )
        torch.nn.init.zeros_(self.head[-1].weight)
        torch.nn.init.zeros_(self.head[-1].bias)

    def forward(self, img_hr: torch.Tensor, tok: torch.Tensor, uv: torch.Tensor, gpp: int):
        # img_hr (1,V,3,H,W)；uv (N,2) 源图像素坐标；tok (N/gpp,C)；每个高斯属于一个视角（按 N/V 分块）
        # 768²×3 → 192²×48：像素块原样搬进通道，无损、零计算（与 2Xplat tokenizer 同一做法）
        feat = self.stem(F.pixel_unshuffle(img_hr[0].contiguous(), 4))   # (V,64,H/4,W/4)
        v = feat.shape[0]
        n = uv.shape[0]
        per = n // v
        tp = self.tok_proj(tok).repeat_interleave(gpp, dim=0)    # (N,64)
        # 双线性采样用 gather 手写（3090/cuDNN 下 grid_sample→Linear 的反传报 NOT_SUPPORTED，见 §C 注释）
        Hf, Wf = feat.shape[-2:]
        u = (uv[:, 0] / (img_hr.shape[-1] - 1) * (Wf - 1)).view(v, per).clamp(0, Wf - 1 - 1e-4)
        vv_ = (uv[:, 1] / (img_hr.shape[-2] - 1) * (Hf - 1)).view(v, per).clamp(0, Hf - 1 - 1e-4)
        x0, y0 = u.floor(), vv_.floor()
        wx, wy = (u - x0).unsqueeze(1), (vv_ - y0).unsqueeze(1)     # (V,1,per)
        flat = feat.view(v, 64, Hf * Wf)

        def gather(y, x):
            idx = (y * Wf + x).long().unsqueeze(1).expand(v, 64, per)
            return torch.gather(flat, 2, idx)                    # (V,64,per)
        samp = ((1 - wx) * (1 - wy) * gather(y0, x0) + wx * (1 - wy) * gather(y0, x0 + 1)
                + (1 - wx) * wy * gather(y0 + 1, x0) + wx * wy * gather(y0 + 1, x0 + 1))
        samp = samp.permute(0, 2, 1).reshape(n, 64)
        return self.head(torch.cat([tp, samp], -1))


def run_dual_branch(model, dev, iters: int) -> dict:
    """448 几何分支 + 768 外观分支，对比 768 全分支（E8 形态）的渲染成本。"""
    from src.model.gaussians import GaussianRenderer
    ae = model.appearance_expert
    out = {}
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    inp = make_batch(10, 10, 448, 448, dev)["input"]
    tgt = make_batch(10, 10, 768, 768, dev)["target"]
    with amp():
        raymap, Ks, i_w2c = model._build_raymap_input(inp, inp["fxfycxcy"], inp["c2w"])

        def geo():
            return ae.predict_gaussians(raymap, i_w2c, Ks, inp["fxfycxcy"], inp["c2w"], tgt["c2w"])
        out["geometry_448_fwd_grad"] = timeit(geo, iters)
    g = geo()
    from src.model.gaussians import GaussianField
    g = GaussianField(**{
        f: getattr(g, f).detach().requires_grad_(True)
        for f in ("xyz", "feature", "scale", "rotation", "opacity", "opacity_precompute")})
    # 高斯源像素：用 xyz 投回各自视角（按视角分块），仅用于采样位置
    n = g.xyz.shape[1]
    per = n // 10
    xyz = g.xyz[0].float().view(10, per, 3)
    w2c = torch.linalg.inv(inp["c2w"][0])
    cam = torch.einsum("vij,vnj->vni", w2c[:, :3, :3], xyz - w2c[:, None, :3, 3])
    z = cam[..., 2].clamp(min=1e-3)
    u = 1.2 * 448 * cam[..., 0] / z + 224
    vv = 1.2 * 448 * cam[..., 1] / z + 224
    uv = torch.stack([u, vv], -1).view(n, 2).detach()
    # 768 图像上的位置（448 坐标 × 768/448）
    uv768 = uv * (768 / 448)
    tok_dim = 1024
    branch = AppearanceBranch(tok_dim, ae.color_dim).to(dev)
    tok = torch.randn(n // 64, tok_dim, device=dev, requires_grad=True)
    img_hr = tgt["image"]
    # 外观分支用 fp32 计时（保守估计）；分支本身只有几十 GMACs
    with torch.autocast("cuda", enabled=False):
        out["appearance_branch_fwd_bwd"] = timeit(
            lambda: _fb(lambda: branch(img_hr, tok, uv768, 64).float().sum().backward(), zero_grad=branch), iters)
    # 768 渲染：200K 高斯（448 几何，gpp64）vs 147K 高斯（768 gpp16）
    def render_bwd(gauss):
        def f():
            rr = GaussianRenderer.apply(gauss.xyz, gauss.feature, gauss.scale, gauss.rotation,
                                        gauss.opacity_precompute, tgt["c2w"], tgt["fxfycxcy"], 768, 768,
                                        ae.sh_degree, model.near_plane, model.far_plane)
            rr.float().sum().backward()
        return f
    with amp():
        out["render768_200k_fwd_bwd"] = oom(lambda: timeit(lambda: _fb(render_bwd(g), zero_grad=model), max(1, iters // 2)))
    return out


# ---------------------------------------------------------------------------
# D. stage1 注意力微基准：全图 vs 窗口
# ---------------------------------------------------------------------------


def bench_attention(res: int, iters: int, dev) -> dict:
    t = res // 8
    L = t * t + 4
    d, heads = 256, 4
    out = {"L": L, "d": d}

    def full(q, k, v):
        return F.scaled_dot_product_attention(q, k, v)

    def windowed(q, k, v, win=1024):
        # 把 L 补齐到 win 的整数倍后 reshape 成窗口
        pad = (-L) % win
        qq = F.pad(q, (0, 0, 0, pad)); kk = F.pad(k, (0, 0, 0, pad)); vv = F.pad(v, (0, 0, 0, pad))
        n = qq.shape[2] // win
        qq, kk, vv = (x.view(1, heads, n, win, d // heads).transpose(1, 2).reshape(n, heads, win, d // heads) for x in (qq, kk, vv))
        o = F.scaled_dot_product_attention(qq, kk, vv)
        return o.view(1, n, heads, win, d // heads).transpose(1, 2).reshape(1, heads, n * win, d // heads)[:, :, :L]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for name, fn in (("full", full), ("window_32x32", windowed)):
            q = torch.randn(1, heads, L, d // heads, device=dev, requires_grad=True)
            k = torch.randn_like(q, requires_grad=True)
            v = torch.randn_like(q, requires_grad=True)
            out[name] = timeit(lambda: _fb(lambda: fn(q, k, v).float().sum().backward()), iters)
    return out


def bench_dpt(res: int, iters: int, dev) -> dict:
    """DPT 头宽度 1024（现状）vs 256（ViTDet/DPT 标准宽度）的前向+反向。"""
    from src.model.dpt_head import DPTHead
    t = res // 8
    shapes = [(10, t * t, 256), (10, (t // 2) ** 2, 512), (10, (t // 4) ** 2, 1024)]
    out = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for feats in (1024, 256):
            head = DPTHead(dim_in=[256, 512, 1024], features=feats, out_channels=[256, 512, 1024]).to(dev)
            toks = [torch.randn(*s, device=dev, requires_grad=True) for s in shapes]
            out[f"features_{feats}"] = timeit(
                lambda: _fb(lambda: head(toks, [res, res], 8).float().sum().backward(), zero_grad=head), iters)
            out[f"features_{feats}"]["params_m"] = round(sum(p.numel() for p in head.parameters()) / 1e6, 1)
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--res", default="448,768")
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--targets", type=int, default=10)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "_profile", "e3_3090.json"))
    ap.add_argument("--skip-dual", action="store_true")
    ap.add_argument("--gpp768", type=int, default=None,
                    help="可选：768 档改用此 gpp（如 16）建第二只模型，只测渲染成本")
    args = ap.parse_args()
    # build_model 会 os.chdir(repo)，先把输出路径定成绝对路径
    args.out = os.path.abspath(args.out)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log(f"device={torch.cuda.get_device_name(0)} mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB "
        f"torch={torch.__version__}")

    results = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "ckpt": args.ckpt, "cfg": args.cfg, "views": args.views, "targets": args.targets,
               "iters": args.iters, "resolutions": []}
    res_list = [int(r) for r in args.res.split(",") if r]
    for res in res_list:
        log(f"🚀 res={res}: 构建模型")
        model = build_model(args.repo, args.cfg, res, None, dev)
        load_ema(model, args.ckpt)
        r = run_res(model, res, args.views, args.targets, args.iters, dev)
        log(f"✅ res={res}: {json.dumps(r, ensure_ascii=False)}")
        results["resolutions"].append(r)
        if res == 448 and not args.skip_dual:
            log("🚀 双分支模拟（448 几何 + 768 外观）")
            results["dual_branch"] = run_dual_branch(model, dev, args.iters)
            log(f"✅ dual: {json.dumps(results['dual_branch'], ensure_ascii=False)}")
        results.setdefault("attention_bench", {})[str(res)] = bench_attention(res, args.iters * 4, dev)
        results.setdefault("dpt_bench", {})[str(res)] = bench_dpt(res, args.iters, dev)
        del model
        torch.cuda.empty_cache()
    if args.gpp768:
        log(f"🚀 res=768 gpp={args.gpp768}（E8 形态）渲染对照")
        model = build_model(args.repo, args.cfg, 768, args.gpp768, dev)
        # 只测渲染成本，不灌权重（裸 load_state_dict 不做 64→16 头转换；随机权重的
        # depth/opacity 分布足以代表光栅化负载）
        from src.model.gaussians import GaussianRenderer
        ae = model.appearance_expert
        data = make_batch(10, 10, 768, 768, dev)
        inp, tgt = data["input"], data["target"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raymap, Ks, i_w2c = model._build_raymap_input(inp, inp["fxfycxcy"], inp["c2w"])
            g = ae.predict_gaussians(raymap, i_w2c, Ks, inp["fxfycxcy"], inp["c2w"], tgt["c2w"])
            from src.model.gaussians import GaussianField
            g = GaussianField(**{
                f: getattr(g, f).detach().requires_grad_(True)
                for f in ("xyz", "feature", "scale", "rotation", "opacity", "opacity_precompute")})

            def f():
                rr = GaussianRenderer.apply(g.xyz, g.feature, g.scale, g.rotation, g.opacity_precompute,
                                            tgt["c2w"], tgt["fxfycxcy"], 768, 768, ae.sh_degree, model.near_plane, model.far_plane)
                rr.float().sum().backward()
            results["render768_gpp%d_fwd_bwd" % args.gpp768] = oom(lambda: timeit(lambda: _fb(f, zero_grad=model), max(1, args.iters // 2)))
            results["n_gaussians_gpp%d" % args.gpp768] = int(g.xyz.shape[1])
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    log(f"🎉 写出 {args.out}")


if __name__ == "__main__":
    main()

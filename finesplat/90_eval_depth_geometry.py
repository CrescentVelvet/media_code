#!/usr/bin/env python3
"""90_eval_depth_geometry.py —— E6 几何评测①：有 GT 深度的数据（Hypersim test），B/C 并排。

回答的问题（方案 §7 / 峰哥 2026-12-17 第一性原理提问）：
  · 输入视角 dist 误差     —— 被监督视角上深度学没学会（循环论证嫌疑，只作机制验证）
  · target 视角渲染深度误差 —— **没被监督的视角**几何对了没有 = 真 3D 一致性（命题 A 的核心证据）
  · floater / 坍缩统计     —— 偏离 GT 表面的高斯占比、dist 直方图、变异系数（cv 小 = 坍缩）
  · PSNR                   —— 顺手给出，对照命题 B（几何好≠渲染好）

深度渲染（版本无关，不依赖 gsplat 的 render_mode="ED"）：把每个高斯到相机的距离当「颜色」
传给 rasterization（sh_degree=None，任意通道数在 gsplat 1.x 各版本均支持），再除以 alpha
得到 expected value。调用参数与官方 gaussians.py 完全相同（packed=False / classic）。
黄区 B200 的 gsplat 版本可能与本机不同——本脚本只用上述稳定接口，并把版本写进报告。

用法（黄区由 23 号薄壳调用）：
  python 90_eval_depth_geometry.py --repo <2Xplat> --scenes-file <hypersim test.txt> \
    --ckpt B=<E3 C80K> --ckpt D120K=<ckpt> --out <json> [--limit 5]
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_file(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod70 = _load_file("_e70", os.path.join(SCRIPT_DIR, "70_eval_abc_dl3dv.py"))
mod12d = _load_file("_e12d", os.path.join(SCRIPT_DIR, "12d_register_depth_supervision_model.py"))


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------
# 场景构造（与 70 号 render_scene 同款：输入相机平均系 + max|t_input| 缩放）
# ---------------------------------------------------------------------------


def resolve_scene_paths(scenes_file: str) -> list:
    """清单每行一个 json；相对路径按清单所在目录解析（81 号的 lists 就是这种写法）。"""
    base = os.path.dirname(os.path.abspath(scenes_file))
    out = []
    with open(scenes_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            out.append(line if os.path.isabs(line) else os.path.normpath(os.path.join(base, line)))
    return out


def pick_views(n_total, num_input, num_target, rng, min_len=41, max_len=75):
    """训练同款窗口（40–75 帧连续段）内：input 10 帧均匀、target 从窗口内非 input 帧随机取。
    与训练分布一致，但 target 与 input 不重叠——评测「没见过的视角」。"""
    if n_total < num_input + 2:
        return None
    L = n_total if n_total <= max_len else int(rng.integers(min(min_len, n_total), max_len + 1))
    start = 0 if n_total <= L else int(rng.integers(0, n_total - L + 1))
    win = np.arange(start, start + L)
    inp = np.unique(win[np.linspace(0, L - 1, num_input, dtype=int)])
    rest = np.array([i for i in win if i not in set(inp.tolist())], dtype=int)
    if len(rest) == 0:
        return None
    tgt = np.sort(rng.choice(rest, size=min(num_target, len(rest)), replace=False))
    return inp.tolist(), tgt.tolist()


def build_scene(frames, scene_dir, in_idx, out_idx, res, cfg, dev):
    """返回 inp/tgt dict（已归一化）、scale、以及 target GT 图。镜像 70 号 render_scene。"""
    from src.utils.dataset_utils import (
        _build_avg_camera_frame, _load_frame_image_and_intrinsics, _w2c_stack_to_c2w,
    )
    crop = bool(cfg.data.get("square_crop", True))

    def load(idx):
        imgs, intr = [], []
        for i in idx:
            try:
                t, k = _load_frame_image_and_intrinsics(frames[i], scene_dir, res, res, crop)
            except TypeError:
                t, k = _load_frame_image_and_intrinsics(frames[i], scene_dir, res, res, crop, "lanczos")
            imgs.append(t)
            intr.append(k)
        return (torch.stack(imgs), torch.from_numpy(np.array(intr, dtype=np.float32)),
                _w2c_stack_to_c2w([frames[i] for i in idx]))

    im_in, kk_in, c2w_in = load(in_idx)
    im_out, kk_out, c2w_out = load(out_idx)
    w2a = torch.inverse(_build_avg_camera_frame(c2w_in))
    in_n = torch.matmul(w2a.unsqueeze(0), c2w_in)
    out_n = torch.matmul(w2a.unsqueeze(0), c2w_out).clone()
    scale = 1.0 / (float(cfg.data.get("scene_scale", 1.0)) * in_n[:, :3, 3].abs().max())
    in_n[:, :3, 3] *= scale
    out_n[:, :3, 3] *= scale
    inp = {"image": im_in[None].to(dev), "fxfycxcy": kk_in[None].to(dev), "c2w": in_n[None].to(dev)}
    tgt = {"image": im_out[None].to(dev), "fxfycxcy": kk_out[None].to(dev), "c2w": out_n[None].to(dev)}
    return inp, tgt, float(scale), im_out.to(dev)


def load_gt_depth(frames, scene_dir, idx, res, crop):
    """复用补丁里的 `_load_depth_stack`（与训练完全同一套几何/掩码/腐蚀）→ (米制 depth, valid)。"""
    from omegaconf import OmegaConf
    from src.datasets.dynamic_dataset import DynamicInputDataset
    if not hasattr(DynamicInputDataset, "_load_depth_stack"):
        raise SystemExit("❌ 2Xplat 未打 [exp448-depth] 补丁（缺 _load_depth_stack）——先跑 11 号")
    shim = SimpleNamespace(config=OmegaConf.create({"data": {"square_crop": bool(crop)}}))
    return DynamicInputDataset._load_depth_stack(shim, [frames[i] for i in idx], scene_dir, res, res)


# ---------------------------------------------------------------------------
# 深度渲染（版本无关）
# ---------------------------------------------------------------------------


def render_depth_views(g_xyz, g_rot, g_scale, g_opacity, c2w, fxfycxcy, h, w, degree, near, far,
                       mode="ray"):
    """每个视角渲染 expected depth，返回 (ed (T,H,W), alpha (T,H,W))。

    mode="ray": 到光心的射线距离（与 Hypersim depth_meters 同语义，用于对比 GT）；
    mode="z"  : 相机系 z 深度（跨视角投影用）。
    实现：距离/深度当颜色（D=1，sh_degree=None）合成 render=Σwᵢ·dᵢ（背景 0），
    ED = render / alpha。不依赖 gsplat 的 render_mode="ED"。
    """
    from gsplat import rasterization
    from src.model.sh_eval import _spherical_harmonics
    from src.utils.camera_utils import fxfycxcy_to_K

    c2w = c2w.float()
    T = c2w.shape[0]
    w2c = c2w.inverse()
    Ks = fxfycxcy_to_K(fxfycxcy.float())
    dirs = g_xyz[None] - c2w[:, :3, 3][:, None, :]                       # (T,N,3)
    coeffs = g_opacity[None].expand(T, -1, -1, -1)                       # (T,N,D,1)
    opac = _spherical_harmonics(degree, dirs, coeffs).sigmoid().squeeze(-1)  # (T,N)
    if mode == "ray":
        val = dirs.norm(dim=-1)
    elif mode == "z":
        val = (dirs * c2w[:, :3, 2][:, None, :]).sum(-1)
    else:
        raise ValueError(f"mode 只能是 ray / z，实得 {mode!r}")
    scales = g_scale.exp()
    ed = torch.zeros(T, h, w, device=g_xyz.device)
    al = torch.zeros_like(ed)
    bg = torch.zeros(1, 1, device=g_xyz.device)
    # 主路径（colors）：距离/深度当 D=1 颜色合成，render=Σwᵢ·dᵢ，再 ÷alpha 得 expected value。
    # 兜底（ed）：个别 gsplat 版本对 D=1 颜色/背景有限制时，退到内置 render_mode="ED"
    #（输出已按 alpha 归一化的 z 深度；ray 模式按像素 cosθ 精确换算，同一像素的所有高斯共 cosθ）。
    # 本机 gsplat 1.5.3 / RTX 3090 实测主路径通过；黄区版本以报告里的 strategy 字段为准。
    strategy = "colors"
    for t in range(T):
        if strategy == "colors":
            try:
                render, alpha, _ = rasterization(
                    g_xyz, g_rot, scales, opac[t], val[t][:, None],
                    w2c[t:t + 1], Ks[t:t + 1], w, h,
                    near_plane=near, far_plane=far,
                    sh_degree=None, packed=False, absgrad=False, sparse_grad=False,
                    render_mode="RGB", backgrounds=bg, rasterize_mode="classic",
                )
                a = alpha[0, ..., 0]
                ed[t] = render[0, ..., 0] / a.clamp(min=1e-6)
                al[t] = a
                continue
            except Exception as e:  # noqa: BLE001
                log(f"  ⚠️ gsplat 不接受 D=1 颜色（{type(e).__name__}: {str(e)[:80]}），改用 render_mode=ED")
                strategy = "ed"
        if strategy == "ed":
            dummy = torch.zeros_like(g_xyz)
            z, alpha, _ = rasterization(
                g_xyz, g_rot, scales, opac[t], dummy,
                w2c[t:t + 1], Ks[t:t + 1], w, h,
                near_plane=near, far_plane=far,
                sh_degree=None, packed=False, absgrad=False, sparse_grad=False,
                render_mode="ED", backgrounds=torch.zeros(1, 1, device=g_xyz.device),
                rasterize_mode="classic",
            )
            z = z[0, ..., 0]
            if mode == "ray":
                u = torch.arange(w, device=g_xyz.device)[None, :, None]
                vv = torch.arange(h, device=g_xyz.device)[:, None, None]
                fx_, fy_, cx_, cy_ = [float(x) for x in fxfycxcy[t]]
                x = (u + 0.5 - cx_) / fx_; y = (vv + 0.5 - cy_) / fy_
                cospix = 1.0 / torch.sqrt(x * x + y * y + 1.0)
                z = z / cospix.clamp(min=1e-6)
            a = alpha[0, ..., 0]
            ed[t] = z
            al[t] = a
    render_depth_views.last_strategy = strategy
    return ed, al


def gaussians_of(model, inp, tgt):
    model._want_gaussians = True
    with torch.no_grad():
        out = model(inp, tgt)
    return out["gaussians"], out["render"][0].detach().float()


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------


def depth_metrics(pred, gt, valid, floater_min_scene):
    """pred/gt/valid 同形状（...,H,W）；gt 为归一化场景单位。返回 dict 或 None。"""
    valid = valid.bool() & torch.isfinite(gt) & (gt > 0) & torch.isfinite(pred)
    n = int(valid.sum())
    if n == 0:
        return None
    p, g = pred[valid], gt[valid]
    err = (p - g).abs()
    ratio = torch.maximum(p / g, g / p.clamp(min=1e-9))
    return {
        "n": n,
        "mae": float(err.mean()),
        "absrel": float((err / g).mean()),
        "delta1": float((ratio < 1.25).float().mean()),
        "floater_frac": float((err > torch.clamp(0.1 * g, min=floater_min_scene)).float().mean()),
    }


def depth_buckets(pred, gt, valid, scale_m):
    """按 GT 米制深度分三档（近 <2m / 中 2–5m / 远 >5m）各报 MAE（米）与 δ<1.25。

    用途：回答「距离 L1 的 σ′ 不平衡是否让近处落后于远处」——若近档明显差，才需要视差加权
    （§11）；三档同步下降则说明 weight 已足够。scale_m = 1/scale_f（场景单位 → 米）。
    """
    valid = valid.bool() & torch.isfinite(gt) & (gt > 0)
    out = {}
    gm = gt * scale_m
    for name, lo, hi in (("near", 0.0, 2.0), ("mid", 2.0, 5.0), ("far", 5.0, float("inf"))):
        m = valid & (gm >= lo) & (gm < hi)
        n = int(m.sum())
        if n == 0:
            continue
        err = (pred[m] - gt[m]).abs() * scale_m
        r = torch.maximum(pred[m] / gt[m], gt[m] / pred[m].clamp(min=1e-9))
        out[f"{name}_n"] = n
        out[f"{name}_mae_m"] = float(err.mean())
        out[f"{name}_delta1"] = float((r < 1.25).float().mean())
    return out


def dist_stats(dist, valid):
    v = dist[valid.bool() & torch.isfinite(dist)]
    if v.numel() == 0:
        return None
    q = torch.quantile(v.float(), torch.tensor([0.05, 0.5, 0.95], device=v.device))
    return {"p5": float(q[0]), "p50": float(q[1]), "p95": float(q[2]),
            "cv": float(v.std() / v.mean().clamp(min=1e-9))}


def psnr_of(render, gt):
    mse = ((render.clamp(0, 1) - gt) ** 2).mean()
    return float(-10.0 * torch.log10(mse.clamp(min=1e-12)))


def summarize(rows):
    keys = ["in_mae_m", "in_absrel", "in_delta1", "in_floater",
            "tgt_mae_m", "tgt_absrel", "tgt_delta1", "tgt_floater", "tgt_cov", "psnr", "dist_cv",
            "tgt_near_mae_m", "tgt_mid_mae_m", "tgt_far_mae_m"]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
        out[k + "_n"] = len(vals)
    return out


def evaluate_ckpt(model, cfg, frames, scene_dir, in_idx, out_idx, res, dev, near, far, degree):
    inp, tgt, scale, gt_img = build_scene(frames, scene_dir, in_idx, out_idx, res, cfg, dev)
    g, render = gaussians_of(model, inp, tgt)
    h = w = res
    rec = {}

    # ---- 输入视角：dist（xyz 反推）vs GT ----
    gt_in_m, v_in = load_gt_depth(frames, scene_dir, in_idx, res, cfg.data.get("square_crop", True))
    # stride 感知（2026-12-25）：gpp16/stride 2 下高斯网格是 (H/2, W/2)，dist 与 GT/valid 都要落到同一网格
    # （与 12d._add_depth_loss 同口径：GT 取 2×2 cell 中心像素）；gpp64 时 s=1，与原版逐位相同。
    s = int(getattr(model.appearance_expert, "gaussian_stride", 1) or 1)
    dist_in = mod12d.recover_dist_map(g.xyz, inp["c2w"], h // s, w // s)[0]   # (V,H/s,W/s)
    gt4, v4 = mod12d.downsample_gt_to_cells(gt_in_m * scale, v_in, s)
    gt_in = gt4.squeeze(1).to(dev)
    v_in_d = v4.squeeze(1).to(dev)
    m = depth_metrics(dist_in, gt_in, v_in_d, floater_min_scene=0.5 * scale)
    if m:
        rec.update(in_mae_m=m["mae"] / scale, in_absrel=m["absrel"], in_delta1=m["delta1"],
                   in_floater=m["floater_frac"])
    rec.update({f"in_{k}": v for k, v in depth_buckets(dist_in, gt_in, v_in_d, 1.0 / scale).items()})
    ds = dist_stats(dist_in, v_in_d)
    if ds:
        rec.update(dist_p5_m=ds["p5"] / scale, dist_p50_m=ds["p50"] / scale,
                   dist_p95_m=ds["p95"] / scale, dist_cv=ds["cv"])
    rec["opacity_mean"] = float(g.opacity[..., 0].sigmoid().mean())

    # ---- target 视角：渲染 expected ray-distance vs GT（没被监督的视角）----
    gt_t_m, v_t = load_gt_depth(frames, scene_dir, out_idx, res, cfg.data.get("square_crop", True))
    gt_t = (gt_t_m * scale).squeeze(1).to(dev)
    ed, al = render_depth_views(g.xyz[0], g.rotation[0], g.scale[0], g.opacity[0],
                                tgt["c2w"][0], tgt["fxfycxcy"][0], h, w, degree, near, far, mode="ray")
    conf = al > 0.5
    # 数据集返回的 valid 是 float；与 bool 做 & 前必须转 bool（CUDA 上 float 按位与未实现）
    valid_t = v_t.squeeze(1).to(dev).to(torch.bool) & conf
    m = depth_metrics(ed, gt_t, valid_t, floater_min_scene=0.5 * scale)
    if m:
        rec.update(tgt_mae_m=m["mae"] / scale, tgt_absrel=m["absrel"], tgt_delta1=m["delta1"],
                   tgt_floater=m["floater_frac"])
    rec.update({f"tgt_{k}": v for k, v in
                depth_buckets(ed, gt_t, valid_t, 1.0 / scale).items()})
    rec["tgt_cov"] = float(valid_t.float().mean())
    rec["psnr"] = psnr_of(render, gt_img)
    return rec


def main():
    ap = argparse.ArgumentParser(description="E6 几何评测①：有 GT 深度（Hypersim test）")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scenes-file", required=True, help="Hypersim test 清单（81 号 lists/test.txt）")
    ap.add_argument("--ckpt", action="append", default=[], required=True,
                    help="标签=路径，可多次；第一个视为参照（B）")
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs/stage1/exp448_p8_gpp64_2xplat.yaml"))
    ap.add_argument("--num-input", type=int, default=10)
    ap.add_argument("--num-target", type=int, default=10)
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--windows-per-scene", type=int, default=2)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda")
    import gsplat
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.cfg)
    degree = int(cfg.model.gaussians.opacity_degree)
    near, far = float(cfg.model.gaussians.near_plane), float(cfg.model.gaussians.far_plane)

    ckpts = []
    for item in args.ckpt:
        label, path = item.split("=", 1)
        if not os.path.isfile(path):
            raise SystemExit(f"❌ ckpt 不存在：{path}")
        ckpts.append((label, path))
    scenes = resolve_scene_paths(args.scenes_file)
    if args.limit:
        scenes = scenes[:args.limit]
    log(f"🚀 [90] E6 几何评测：{len(scenes)} 场景 × {len(ckpts)} ckpt；gsplat={getattr(gsplat, '__version__', '?')} "
        f"torch={torch.__version__}")

    result = {"scenes_file": args.scenes_file, "gsplat": getattr(gsplat, "__version__", "?"),
              "seed": args.seed, "windows_per_scene": args.windows_per_scene, "ckpts": {}}
    t0 = time.time()
    for label, path in ckpts:
        log(f"\n🏋️ 载入 {label}: {path}")
        # build_model 返回 (model, cfg, loadinfo)；cfg 已注入 inference 段，后续 scene 构造沿用它
        model, cfg, loadinfo = mod70.build_model(args.repo, args.cfg, path, args.res, False, dev)
        model.eval()   # ⚠️ 官方 train() 重写未 return self，.eval() 不能链式取值（model.py:918）
        log(f"    load_state_dict: missing={loadinfo.get('missing')} unexpected={loadinfo.get('unexpected')}"
            + ("  ⚠️ unexpected≠0：ckpt 与 yaml 结构不匹配，结果不可信" if loadinfo.get("unexpected") else ""))
        rows = []
        for si, sj in enumerate(scenes):
            frames = mod70.load_frames(sj)
            scene_dir = os.path.dirname(sj)
            rng = np.random.default_rng(args.seed + si)
            for wi in range(args.windows_per_scene):
                pv = pick_views(len(frames), args.num_input, args.num_target, rng)
                if pv is None:
                    log(f"  ⚭ {os.path.basename(sj)} 帧 {len(frames)} 不够，跳过")
                    break
                in_idx, out_idx = pv
                try:
                    rec = evaluate_ckpt(model, cfg, frames, scene_dir, in_idx, out_idx, args.res, dev, near, far, degree)
                except Exception as e:  # noqa: BLE001
                    log(f"  ⚠️ {os.path.basename(sj)} w{wi} 失败：{type(e).__name__}: {e}")
                    continue
                rec.update(scene=os.path.basename(sj), window=wi)
                rows.append(rec)
                log(f"  {label} {os.path.basename(sj)} w{wi}: in_mae={rec.get('in_mae_m', float('nan')):.3f}m "
                    f"tgt_mae={rec.get('tgt_mae_m', float('nan')):.3f}m "
                    f"tgt_δ1={rec.get('tgt_delta1', float('nan')):.3f} cv={rec.get('dist_cv', float('nan')):.3f} "
                    f"psnr={rec.get('psnr', float('nan')):.2f}")
        result["ckpts"][label] = {"path": path, "rows": rows, "summary": summarize(rows)}
        del model
        torch.cuda.empty_cache()

    # ---- 汇总表（第一个 ckpt 为参照）----
    log("\n===== 汇总（场景平均；括号内 = 相对参照的差） =====")
    ref_label = ckpts[0][0]
    ref = result["ckpts"][ref_label]["summary"]
    cols = [("in_mae_m", "输入MAE(m)"), ("tgt_mae_m", "target MAE(m)"), ("tgt_absrel", "target AbsRel"),
            ("tgt_delta1", "target δ<1.25"), ("tgt_floater", "target floater"), ("dist_cv", "dist cv"),
            ("tgt_near_mae_m", "target近<2m"), ("tgt_mid_mae_m", "target中2-5m"), ("tgt_far_mae_m", "target远>5m"),
            ("psnr", "PSNR")]
    head = "指标".ljust(16) + "".join(l.rjust(18) for l, _ in ckpts)
    log(head)
    for k, name in cols:
        line = name.ljust(16)
        for l, _ in ckpts:
            v = result["ckpts"][l]["summary"].get(k)
            if v is None:
                line += "—".rjust(18)
            elif l == ref_label or ref.get(k) is None:
                line += f"{v:.4f}".rjust(18)
            else:
                line += f"{v:.4f}({v - ref[k]:+.4f})".rjust(18)
        log(line)
    log(f"\n⏱️ {time.time() - t0:.0f}s")
    result["depth_render_strategy"] = getattr(render_depth_views, "last_strategy", "?")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    log(f"✅ 已写 {args.out}")
    log("E6_GEOMETRY_EVAL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

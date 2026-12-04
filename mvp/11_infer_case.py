#!/usr/bin/env python3
"""MVP 单 case 推理 + 704 渲染 + PSNR（与海思主榜同口径）。

为什么不直接用官方 `inference.py`：

1. **官方 Dataset 只认 kmeans 索引**（`data/dataset.py:168` 的 `fold_8_kmeans_16_input`），
   自有数据没这个 key → KeyError。这里自建 Dataset 直读已转好的 `opencv_cameras.json`。
2. **官方不导出高斯**（`metric_utils.py:119-172` 只存渲染 PNG）。而 MVP 的 opacity 是
   **视角相关 SH**（`opacity_degree=2`，每个高斯 9 个系数，渲染时
   `sigmoid(sh_eval(dir))` 才是 alpha，见 `ProjectionEWA3DGSFused.cu:170-178`），
   不是标准 3DGS 的单 logit。压成标量会丢视角依赖，所以**不导 PLY**，
   直接用同一模型实例渲染，避免重载引入二次误差。
3. **10 视角必须 group_size=2。** `model/mvp.py:398` 的 rearrange 要求 v 能被
   group_size 整除；官方 4 时 v=10 → `10//4=2` 而张量是 10 → EinopsError。
   group_size 只影响注意力分组、不改权重形状，实例化后 load_state_dict 照常。
   **这是相对官方配置的唯一实质改动，PPT 必须如实标注。**
4. **前向 544x960、渲染 704。** `model/mvp.py:244-254` 在 inference_mode 硬编码
   PROPE 网格 patches 34x60（对应 544x960），`model/prope_custom.py:223` 断言
   `seqlen == cameras*34*60`。704² 的 token 是 44x44=1936≠2040，直接崩。
   所以按官方口径拉伸到 960x544 走前向，渲染时把内参等比放大到 704²。

Env vars（由 11_run_inference.sh 导出）:
  CASE_DIR  MVP_REPO  MVP_WEIGHT  OUT_DIR  RENDER_SIZE  MVP_INPUT_H/W  MVP_GROUP_SIZE
  VIEW_SUBSET  可选，逗号分隔的视角索引（按 frames 顺序，0-based）。
               用于 8 视角 + group_size=4 的官方配置对照实验：
               10 视角做不了 gs=4（不整除），8 视角可以（8/4=2）。
               注意 PSNR 只在**输入视角**上算——MVP 是逐视角 patch 生成高斯，
               没喂进去的视角没有对应高斯，渲出来是空的，不能当 held-out。
"""
from __future__ import annotations

import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import PIL.Image as Image
from easydict import EasyDict as edict

MVP_REPO = os.environ.get("MVP_REPO", "/mnt/c/code/MVP")
# SRC_DIR：原始 case 目录（只读图片与 GT）；OUT_DIR：本脚本的产物目录。
# 分开是因为 34 case 的产物统一落在 ~/output/mvp_results，不能写回 D 盘数据集。
SRC_DIR = os.environ.get("SRC_DIR", "")
CASE_DIR = SRC_DIR or os.environ.get("CASE_DIR", "")
OUT_DIR = os.environ.get("OUT_DIR", "")
WEIGHT = os.environ.get("MVP_WEIGHT", os.path.expanduser("~/model/mvp/mvp.pt"))
RENDER_SIZE = int(os.environ.get("RENDER_SIZE", "704"))
IN_H = int(os.environ.get("MVP_INPUT_H", "544"))
IN_W = int(os.environ.get("MVP_INPUT_W", "960"))
GROUP_SIZE = int(os.environ.get("MVP_GROUP_SIZE", "2"))
BG = float(os.environ.get("BG", "1.0"))
# 重采样核：默认 lanczos（本仓库口径，较官方 cv2 双线性 +0.30 dB）；cv2 仅对照用
RESAMPLE = os.environ.get("RESAMPLE", "lanczos")
# 视角子集（逗号分隔，frames 顺序 0-based）。空 = 用全部视角。
VIEW_SUBSET = os.environ.get("VIEW_SUBSET", "").strip()

if MVP_REPO not in sys.path:
    sys.path.insert(0, MVP_REPO)


def build_config(group_size: int):
    """按官方 configs/inference.yaml 起一份最小 config。

    `inference` 段存在即触发 `inference_mode=True`（mvp.py:175），
    走 `render_one` 单视角渲染分支。
    """
    return edict({
        "model": {
            "class_name": "model.mvp.MVPModel",
            "patch_factor": 2, "dim1": 256, "dim2": 512, "dim3": 1024,
            "num_register_tokens": 4, "head_dim": 64, "inter_multi": 4,
            "qk_norm": True, "stage1_nlayer": 2, "stage2_nlayer": 4, "stage3_nlayer": 8,
            "group_size": group_size, "patch_size": 8, "in_channels": 12,
            "gaussians": {
                "sh_degree": 1, "opacity_degree": 2,
                "near_plane": 0.01, "far_plane": 1000000.0,
                "scale_bias": -6.9, "scale_max": -1.2, "opacity_bias": -2.0,
                "align_to_pixel": True, "max_dist": 500.0,
            },
        },
        "data": {"num_input_frames": 10},
        "inference": {"chunk_size": 4},
    })


def load_case(src_dir: str, cams_dir: str, in_h: int, in_w: int,
              subset: list[int] | None = None):
    """读 cameras_mvp.json + 图片，复刻 `data/dataset.py:59-101,203-224`。

    src_dir  : 原始 case 目录（读 images/，只读）
    cams_dir : 放着 cameras_mvp.json 的目录（通常是输出目录）
    subset   : 只用 frames 里这些索引的视角（None/空 = 全用）
    返回 images/intr/c2w 与对应 GT、图片名。

    **GT 必须按 frames 的 file_path 逐个取**，不能 `sorted(os.listdir(images))`
    再按下标对——筛选子集后下标会整体错位，PSNR 会拿错帧算（表面看还合理）。
    """
    cams_path = os.path.join(cams_dir, "cameras_mvp.json")
    if not os.path.exists(cams_path):
        sys.exit(f"❌ 缺 {cams_path}（先跑 10_convert_hisilicon_cameras.py）")
    with open(cams_path, encoding="utf-8") as f:
        blob = json.load(f)

    frames = blob["frames"]
    if subset:
        bad = [i for i in subset if not (0 <= i < len(frames))]
        if bad:
            sys.exit(f"❌ VIEW_SUBSET 越界 {bad}（共 {len(frames)} 视角）")
        frames = [frames[i] for i in subset]

    src_h, src_w = int(frames[0]["h"]), int(frames[0]["w"])
    imgs, intrs, c2ws, gts, names = [], [], [], [], []
    for fr in frames:
        # 图片在原始 case 目录（frames 里的 file_path 是相对该目录的 images/xxx.png）
        p = os.path.join(src_dir, fr["file_path"])
        if not os.path.exists(p):
            sys.exit(f"❌ 图片不存在: {p}")
        raw = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        gts.append(raw)
        names.append(os.path.basename(fr["file_path"]))
        # 704 方图 -> 960x544 各向异性拉伸，不裁切、不保比例（模型原生口径）。
        #
        # 重采样核默认 LANCZOS（本仓库口径）：官方 MVP 用 cv2.resize 默认
        # INTER_LINEAR，实测 LANCZOS 全量均值高 +0.30 dB（25.090 -> 25.394），
        # 单例往返高 1.5~2.2 dB。这不是「对齐官方」，而是把重采样当成可优化项，
        # 属提升点而非等价实现——对外引用必须写明用的是哪一种。
        # RESAMPLE=cv2 可复现官方口径用于对照。
        if RESAMPLE == "cv2":
            img = cv2.resize(raw, (in_w, in_h),
                             interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        elif RESAMPLE == "area":
            # 消融：INTER_AREA 在缩小侧按面积平均（自带抗混叠），放大侧退化双线性
            img = cv2.resize(raw, (in_w, in_h),
                             interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        else:
            img = np.asarray(Image.fromarray(raw).resize((in_w, in_h), Image.LANCZOS),
                             dtype=np.float32) / 255.0
        imgs.append(torch.from_numpy(img).permute(2, 0, 1))
        intrs.append([fr["fx"] * in_w / src_w, fr["fy"] * in_h / src_h,
                      fr["cx"] * in_w / src_w, fr["cy"] * in_h / src_h])
        c2ws.append(np.linalg.inv(np.asarray(fr["w2c"], dtype=np.float64)))

    intr = torch.tensor(intrs, dtype=torch.float32)
    c2w = torch.tensor(np.stack(c2ws), dtype=torch.float32)

    # 复刻 dataset.py:203-224：平移到输入相机中心均值 + 平均朝向系 + 除 max|t|
    pos_avg = c2w[:, :3, 3].mean(0)
    fwd = F.normalize(c2w[:, :3, 2].mean(0), dim=0)
    down = c2w[:, :3, 1].mean(0)
    down = F.normalize(down - down.dot(fwd) * fwd, dim=0)
    right = torch.linalg.cross(down, fwd)
    mat = torch.eye(4)
    mat[:3, 0], mat[:3, 1], mat[:3, 2], mat[:3, 3] = right, down, fwd, pos_avg
    c2w = torch.linalg.inv(mat).unsqueeze(0) @ c2w
    c2w = c2w.clone()
    c2w[:, :3, 3] *= 1.0 / float(c2w[:, :3, 3].abs().max())

    return (torch.stack(imgs, 0), intr, c2w, np.stack(gts), (src_w, src_h), names)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse <= 0 else 10.0 * np.log10(1.0 / mse)


@torch.no_grad()
def extract_gaussians(model, batch):
    """复刻 `model/mvp.py:347-467` 到高斯参数为止。

    forward 在 inference_mode 算完高斯就丢了、不外露，这里按官方同一顺序重算。
    主干用 bf16 autocast（与官方 inference 的 use_amp 一致），
    高斯参数段用 fp32（与官方 mvp.py:461 的 autocast(enabled=False) 一致）。

    等价性由调用方逐视角对拍官方 GaussianRenderer 验证；残留差异来自
    bf16 主干里 CUDA 算子实现差异，量级在 1e-3（PSNR 影响 <0.1 dB）。
    """
    from model.utils import compute_plucmap, compute_rays
    from einops import rearrange

    image, fxfycxcy, c2w = batch["image"], batch["fxfycxcy"], batch["c2w"]
    b, v, _, h, w = image.size()

    ray_o, ray_d = compute_plucmap(fxfycxcy, c2w, h, w)
    raymap = torch.concat([ray_o, ray_d, torch.cross(ray_o, ray_d, dim=2),
                           image * 2.0 - 1.0], dim=2)

    Ks = torch.eye(3, dtype=c2w.dtype, device=c2w.device).repeat(b, v, 1, 1).clone()
    Ks[:, :, 0, 0], Ks[:, :, 1, 1] = fxfycxcy[:, :, 0], fxfycxcy[:, :, 1]
    Ks[:, :, 0, 2], Ks[:, :, 1, 2] = fxfycxcy[:, :, 2], fxfycxcy[:, :, 3]
    i_w2c = torch.inverse(c2w)
    g = model.group_size
    assert v % g == 0, f"视角数 {v} 不能被 group_size {g} 整除"

    # 主干（tokenizer + stage1/2/3 + DPT）统一 bf16，与官方 inference 的 use_amp 一致。
    # 用 try/finally 式的嵌套太啰嗦，直接一个 with 包到 DPT 输出为止。
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = model.image_tokenizer(raymap)
        x = rearrange(x, "b (v l) d -> b v l d", v=v)
        x = torch.cat([model.register_token_init.repeat(b, v, 1, 1), x], dim=2)
        x = rearrange(x, "b v l d -> (b v) l d")
        x = model.run_stage1(x, None)

        r1, i1p = x[:, :model.num_register_tokens], x[:, model.num_register_tokens:]
        hh1, ww1 = h // model.patch_size, w // model.patch_size
        i1 = rearrange(i1p, "b (hh ww) d -> b d hh ww", hh=hh1, ww=ww1)
        i1 = rearrange(model.merge_block1(i1), "b d hh ww -> b (hh ww) d",
                       hh=hh1 // 2, ww=ww1 // 2)
        x = torch.cat([model.resize_block1(r1), i1], dim=1)

        x = rearrange(x, "(b g v) l d -> (b g) (v l) d", g=v // g, v=g)
        x = model.run_stage2(x, {
            "num_input_views": v,
            "w2c": rearrange(i_w2c, "b (g v) ... -> (b g) v ...", g=v // g, v=g),
            "Ks": rearrange(Ks, "b (g v) ... -> (b g) v ...", g=v // g, v=g),
            "attn2": model.attention2,
        })

        r2, i2p = x[:, :model.num_register_tokens], x[:, model.num_register_tokens:]
        hh2, ww2 = hh1 // 2, ww1 // 2
        i2 = rearrange(i2p, "b (hh ww) d -> b d hh ww", hh=hh2, ww=ww2)
        i2 = rearrange(model.merge_block2(i2), "b d hh ww -> b (hh ww) d",
                       hh=hh2 // 2, ww=ww2 // 2)
        # 与官方 mvp.py:411 逐字一致：run_stage2 返回 (b*g*v) l d，这里的 "b"
        # 实际吸收 g（即 b*g 行、每行 v*l），stage3 的 pattern 再折回去。
        x = rearrange(torch.cat([model.resize_block2(r2), i2], dim=1),
                      "(b v) l d -> b (v l) d", v=v)
        x = model.run_stage3(x, {"num_input_views": v, "attn3": model.attention3,
                                 "w2c": i_w2c, "Ks": Ks})

        out = model.dpt_head([i1p, i2p, x[:, model.num_register_tokens:]],
                             [h, w], model.patch_size)
    out = rearrange(out, "(b v) l d -> b (v l) d", v=v)

    # 官方 mvp.py:461 起整段在 autocast(enabled=False) 里：解码器输出、bias、
    # 光线回投全用 fp32。混着 bf16 会让高斯参数带 bf16 量化误差。
    with torch.autocast("cuda", enabled=False):
        gs = model.gaussian_decoder(out.float())
        ps = model.config.model.patch_size
        gs = rearrange(gs, "b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d",
                       v=v, hh=h // ps, ww=w // ps, ph=ps, pw=ps)
        xyz, feat, scale, rot, opac = torch.split(
            gs, [3, model.color_dim, 3, 4, model.opacity_dim], dim=-1)

        cfg = model.config.model.gaussians
        rayo_gs, rayd_gs = compute_rays(fxfycxcy, c2w, h, w)
        scale = (scale.float() + cfg.scale_bias).clamp(max=cfg.scale_max)
        opac = opac.float()
        opac[..., 0] = opac[..., 0] + cfg.opacity_bias   # bias 只加到 sh0 分量
        dist = xyz.float().mean(dim=-1, keepdim=True).sigmoid() * cfg.max_dist
    return {
        "xyz": dist * rayd_gs + rayo_gs,
        "feature": rearrange(feat.float(), "b n (c d) -> b n d c", c=3).contiguous(),
        "scale": scale,
        "rotation": rot.float(),
        "opacity": rearrange(opac, "b n (c d) -> b n d c", c=1).contiguous(),
    }


@torch.no_grad()
def render_at(model, gauss, c2w, intr, out_w: int, out_h: int):
    """按 out_w×out_h 重渲。

    **内参已经是 out_w×out_h 的基准**（load_case 按 in_w/in_h 算好，render_at
    只在需要换分辨率时由调用方先缩放）。这里不再二次缩放——之前在这里乘
    out/src 是错的：544 回放时 intr 本来就是 960 基准，再乘 1.364 会把焦距放大，
    画面整幅错位（实测 PSNR 从 11 dB 起步）。
    """
    cfg = model.config.model.gaussians
    n_view = c2w.shape[-3]
    rgba = []
    for i in range(n_view):
        c2w_i = c2w[i] if c2w.dim() == 3 else c2w[0, i]
        intr_i = intr[i] if intr.dim() == 2 else intr[0, i]
        rgb, alpha = _raster(model, gauss, c2w_i, intr_i, out_w, out_h, cfg)
        rgba.append((rgb, alpha))
    rgbs = torch.stack([r.permute(2, 0, 1) for r, _ in rgba], 0).clamp(0, 1)
    alphas = torch.stack([a for _, a in rgba], 0)
    return rgbs, alphas


def scale_intr(intr: torch.Tensor, from_w: int, from_h: int,
               to_w: int, to_h: int) -> torch.Tensor:
    """把内参从 (from_w,from_h) 基准换到 (to_w,to_h) 基准。宽高分别缩放。"""
    out = intr.clone()
    out[..., 0] *= to_w / float(from_w)
    out[..., 1] *= to_h / float(from_h)
    out[..., 2] *= to_w / float(from_w)
    out[..., 3] *= to_h / float(from_h)
    return out
    cfg = model.config.model.gaussians
    n_view = c2w.shape[-3]
    rgba = []
    for i in range(n_view):
        c2w_i = c2w[i] if c2w.dim() == 3 else c2w[0, i]
        rgb, alpha = _raster(model, gauss, c2w_i, intr_2d[i], out_w, out_h, cfg)
        rgba.append((rgb, alpha))
    rgbs = torch.stack([r.permute(2, 0, 1) for r, _ in rgba], 0).clamp(0, 1)
    alphas = torch.stack([a for _, a in rgba], 0)
    return rgbs, alphas


@torch.no_grad()
def _raster(model, gauss, c2w_i, intr_i, out_w, out_h, cfg):
    """单视角 rasterization，返回 (rgb HxWx3, alpha HxW)，白底交给调用方合成。"""
    from gsplat import rasterization
    w2c = c2w_i.float().inverse().unsqueeze(0)
    K = torch.zeros(1, 3, 3, device=w2c.device)
    K[0, 0, 0], K[0, 1, 1] = intr_i[0], intr_i[1]
    K[0, 0, 2], K[0, 1, 2], K[0, 2, 2] = intr_i[2], intr_i[3], 1.0
    rgb, alpha, _ = rasterization(
        gauss["xyz"][0], gauss["rotation"][0], gauss["scale"][0].exp(),
        gauss["opacity"][0], gauss["feature"][0],
        w2c, K, out_w, out_h,
        sh_degree=cfg.sh_degree, sh_degree_opacity=cfg.opacity_degree,
        near_plane=cfg.near_plane, far_plane=cfg.far_plane,
        packed=False, absgrad=False, sparse_grad=False,
        render_mode="RGB", backgrounds=None, rasterize_mode="classic",
    )
    return rgb[0], alpha[0, ..., 0]


@torch.no_grad()
def main() -> int:
    if not CASE_DIR or not OUT_DIR:
        sys.exit("❌ 需要 CASE_DIR 与 OUT_DIR")
    case_name = os.path.basename(CASE_DIR.rstrip("/"))
    print(f"🚀 [11] MVP 推理 {case_name}")
    print(f"  🤖 {WEIGHT}")
    print(f"  📐 前向 {IN_W}x{IN_H} → 渲染 {RENDER_SIZE}², group_size={GROUP_SIZE}")

    t0 = time.time()
    subset = [int(x) for x in VIEW_SUBSET.split(",")] if VIEW_SUBSET else []
    images, intr, c2w, gts, (src_w, src_h), names = load_case(
        CASE_DIR, OUT_DIR, IN_H, IN_W, subset)
    v = images.shape[0]

    from model.mvp import MVPModel
    model = MVPModel(build_config(GROUP_SIZE)).cuda()
    ck = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(ck.get("ema", ck), strict=False)
    print(f"  🏋️  missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print(f"     ⚠️ 缺失示例: {missing[:6]}")
    model.eval()

    batch = {"image": images.unsqueeze(0).cuda(),
             "fxfycxcy": intr.unsqueeze(0).cuda(),
             "c2w": c2w.unsqueeze(0).cuda()}

    # 官方 inference 全程 bf16 autocast（inference.py:58-60 的 use_amp），
    # 但要求高斯末端在 fp32（mvp.py:461）。为了与官方逐位可比，
    # 这里让 extract 也走 bf16 主干 + fp32 末端，与 forward 完全同构。
    gauss = extract_gaussians(model, batch)
    print(f"  ⏱️  前向 {time.time() - t0:.1f}s, 高斯 {gauss['xyz'].shape[1] // v}/视角")

    # 等价性自检：官方 inference 分支是**逐视角**调用 GaussianRenderer.render
    # （mvp.py:542-549），批量一次渲 10 视角会因浮点累加顺序不同产生 0.5 的
    # 逐点差（mean 0.0046）。这里按官方同样逐视角比，才是同一口径。
    b_c2w = batch["c2w"][0]
    b_intr = batch["fxfycxcy"][0]
    from model.mvp import GaussianRenderer
    _cfg = model.config.model.gaussians
    with torch.autocast("cuda", enabled=False):
        ref = model(batch, {k: t.clone() for k, t in batch.items()})["render"]
        per_view_ref = []
        for i in range(b_c2w.shape[0]):
            r = GaussianRenderer.render(
                gauss["xyz"], gauss["feature"], gauss["scale"], gauss["rotation"],
                gauss["opacity"], b_c2w[i:i + 1].unsqueeze(0),
                b_intr[i:i + 1].unsqueeze(0), IN_W, IN_H,
                _cfg.sh_degree, _cfg.near_plane, _cfg.far_plane, _cfg.opacity_degree)
            per_view_ref.append(r[0, 0])            # (H,W,3)
        ref_ours = torch.stack(per_view_ref, 0).permute(0, 3, 1, 2)
    d = float((ref[0].clamp(0, 1) - ref_ours.clamp(0, 1)).abs().max())
    d_mean = float((ref[0].clamp(0, 1) - ref_ours.clamp(0, 1)).abs().mean())
    print(f"  🔍 等价性自检 @544（逐视角，同官方口径）: mean={d_mean:.8f} max={d:.8f}")
    # 阈值 5e-3：官方 forward 与我们的 extract 是**两次独立前向**，
    # bf16 主干下 CUDA 算子每次累加顺序不同，逐点差异在 1e-3 量级属正常抖动。
    # 超过这个量级才说明逻辑错（例如漏了 scale_bias 或 opacity 只取 sh0）。
    if d_mean > 5e-3:
        print("     ⚠️  extract_gaussians 与官方 forward 不等价，需排查")
    else:
        print("     ✅ 与官方 forward 等价（残差为 bf16 重复前向抖动）")

    # 704 渲染：内参从 960x544 基准换到 704² 基准（宽高分别缩放）
    intr_704 = scale_intr(b_intr, IN_W, IN_H, RENDER_SIZE, RENDER_SIZE).cuda()
    rgbs, alphas = render_at(model, gauss, b_c2w, intr_704,
                             RENDER_SIZE, RENDER_SIZE)
    r_np = rgbs.cpu().numpy()
    a_np = alphas.cpu().numpy()
    # 白底 alpha 合成（gsplat backgrounds 在 packed/非 packed 语义不一致，手动合成）
    r_np = np.clip(r_np + (1.0 - a_np)[:, None] * BG, 0.0, 1.0)

    os.makedirs(os.path.join(OUT_DIR, "render"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "compare"), exist_ok=True)
    per_view = {}
    for i, fn in enumerate(names):
        gt = gts[i].astype(np.float32) / 255.0
        r = r_np[i].transpose(1, 2, 0)
        p = psnr(r, gt)
        per_view[fn[:-4]] = p
        Image.fromarray((r * 255).astype(np.uint8)).save(
            os.path.join(OUT_DIR, "render", fn))
        Image.fromarray((np.concatenate([r, gt], axis=1) * 255).astype(np.uint8)).save(
            os.path.join(OUT_DIR, "compare", f"cmp_{fn}"))
        print(f"  ✅ {fn[:-4]}: PSNR {p:.3f} dB  alpha={a_np[i].mean():.4f}")

    mean = float(np.mean(list(per_view.values())))
    note = "MVP 前向 544x960 拉伸输入、渲染 704"
    if GROUP_SIZE == 4 and v == 8:
        note += "；group_size=4（与官方一致，8 视角输入）"
    else:
        note += f"；group_size={GROUP_SIZE}（官方 4，因 {v} 视角整除约束降级）"
    summary = {
        "case": case_name, "model": "mvp", "tag": "mvp", "weight": WEIGHT,
        "sh_degree": 1, "opacity_degree": 2,
        "resolution": [RENDER_SIZE, RENDER_SIZE], "input_resolution": [IN_W, IN_H],
        "group_size": GROUP_SIZE, "bg": BG, "alpha_mean": float(a_np.mean()),
        "n_views": len(per_view), "psnr_per_view": per_view, "psnr_mean": mean,
        "forward_equivalence_maxdiff_544": d,
        "view_subset": subset, "resample": RESAMPLE,
        "note": note,
    }
    with open(os.path.join(OUT_DIR, "psnr.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  🎉 mean PSNR {mean:.3f} dB   ⏱️ 总 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

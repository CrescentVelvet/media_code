#!/usr/bin/env python3
"""UMVP 单 case 推理（固定输入帧、可留出目标视角、保持宽高比预处理）。

为什么要这个脚本（不直接用官方 inference.py）：
  1. 官方 `inference.py` 走 `dataset.Dataset.__getitem__`，帧范围用 `np.random.randint`
     （`dataset.py:186-192`），同一 case 每次跑输入帧都不同，结果不可复现、也无法做留出评测。
  2. 官方预处理是 `cv2.resize` 各向异性拉伸（`dataset.py:21`）。DL3DV 原图是宽幅，
     拉伸幅度小；海思 case 是 704x704 方图拉到 960x544，横纵比差 1.76 倍，
     实测掉 3.1 dB（见 EXPERIMENTS.md 的严格对拍）。本脚本默认走 letterbox。

模型硬约束（不是本脚本的假设，是官方实现的形状要求）：
  - 输入视角数 v 必须能被 group_size*4 整除（默认 4*4=16）。
    证据：`model/umvp.py:407-419` 的 `g=v//group_size` 与 `g=v//(group_size*4)`，
    以及 `build_perm(V, group_size)` 的 `assert V % group_size == 0`。
  - 分辨率必须是 patch_size*patch_factor=16 的倍数。
    证据：`model/umvp.py:364` 的 `hh1 = h // patch_size` 配合 image_tokenizer 的 rearrange。
    官方 inference.yaml 的 540 由 `dataset.py:110-112` 修正成 544。

Env vars:
  CASE_DIR   单个 case 目录
  N_IN       输入视角数（默认 16）
  OUT_DIR    输出根目录
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# 目标分辨率（官方 540 基准 → patch 16 对齐）
RW, RH = 960, 544
PATCH = 16


def build_model(repo: Path, cfg_path: Path, ckpt: Path, compile_net: bool = False):
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from omegaconf import OmegaConf
    from easydict import EasyDict as edict
    import importlib

    cfg = edict(OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True))
    cfg.compile = compile_net
    mod, cls = cfg.model.class_name.rsplit(".", 1)
    Model = importlib.import_module(mod).__dict__[cls]
    model = Model(cfg).cuda()
    msg = model.load_ckpt(str(ckpt))
    print(msg)
    model.eval()
    return model, cfg


def prep_image(img: np.ndarray, fx, fy, cx, cy, mode: str):
    """把一张原图变成 (3,RH,RW) 张量 + 换算后的内参 + 有效区横向范围。

    mode:
      letterbox  — 等比缩放到高 544，左右 pad 灰色。保持几何不变形（默认）。
      stretch    — 官方口径：直接 resize 到 960x544，各向异性拉伸。
    """
    h0, w0 = img.shape[:2]
    x = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0

    if mode == "stretch":
        y = F.interpolate(x, size=(RH, RW), mode="bilinear", align_corners=False, antialias=True)
        return y[0], [fx * RW / w0, fy * RH / h0, cx * RW / w0, cy * RH / h0], (0, RW)

    # letterbox
    s = RH / h0
    nw = int(round(w0 * s))
    nw = max(PATCH, int(round(nw / PATCH)) * PATCH)  # 对齐 patch，避免 rearrange 除不尽
    y = F.interpolate(x, size=(RH, nw), mode="bilinear", align_corners=False, antialias=True)
    pad_l = (RW - nw) // 2
    y = F.pad(y, (pad_l, RW - nw - pad_l, 0, 0), mode="constant", value=0.5)
    s_eff = nw / w0  # 实际缩放比（对齐 patch 后可能与 RH/h0 略有不同）
    return y[0], [fx * s_eff, fy * s_eff, cx * s_eff + pad_l, cy * s_eff], (pad_l, pad_l + nw)


def pick_input_frames(n_avail: int, n_in: int, group_size: int = 4):
    """选输入帧号 + 返回是否补帧。

    v 必须是 group_size*4 的倍数（默认 16）。海思每 case 10 帧，不满足，
    只能补帧：照官方 root dataset.py 的 `all_dup` 语义，循环复制末尾帧。
    补帧不是新视角，评测必须报 n_pad。
    """
    require = group_size * 4
    if n_in % require != 0:
        n_in = max(require, math.ceil(n_in / require) * require)
    if n_avail >= n_in:
        return [int(round(x)) for x in np.linspace(0, n_avail - 1, n_in)], 0, n_in
    pad = n_in - n_avail
    return list(range(n_avail)) + [n_avail - 1] * pad, pad, n_in


def normalize_c2w(i_c2w: torch.Tensor, t_c2w: torch.Tensor):
    """复刻 data/dataset.py:245-269 的归一化（平移居中 + Gram-Schmidt + 尺度）。"""
    pa = i_c2w[:, :3, 3].mean(0)
    fa = F.normalize(i_c2w[:, :3, 2].mean(0), dim=0)
    dm = i_c2w[:, :3, 1].mean(0)
    da = F.normalize(dm - dm.dot(fa) * fa, dim=0)
    ra = torch.cross(da, fa)
    m = torch.stack([ra, da, fa, pa], dim=1)
    m = torch.cat([m, torch.tensor([[0, 0, 0, 1]], device=m.device).float()], 0)
    inv = torch.inverse(m)
    i = inv.unsqueeze(0) @ i_c2w
    t = inv.unsqueeze(0) @ t_c2w
    s = 1.0 / i[:, :3, 3].abs().max()
    i[:, :3, 3] *= s
    t[:, :3, 3] *= s
    return i, t


def psnr1(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((a - b) ** 2).mean().item()
    return 10 * math.log10(1.0 / max(mse, 1e-12))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=os.environ.get("UMVP_REPO", str(Path.home() / "repos/UMVP")))
    p.add_argument("--config", default="configs/inference.yaml")
    p.add_argument("--ckpt", default=os.environ.get("UMVP_WEIGHT",
                                                    "/mnt/d/wheel/umvp/umvp_960x540.pt"))
    p.add_argument("--case-dir", required=True)
    p.add_argument("--frames-json", required=True)
    p.add_argument("--n-in", type=int, default=int(os.environ.get("N_IN", "16")))
    p.add_argument("--holdout", type=int, default=0,
                   help="留出最后 N 个真实帧作目标（默认 0 = 全部输入，自重建）")
    p.add_argument("--prep", choices=["letterbox", "stretch"], default="letterbox")
    p.add_argument("--out-dir", default=os.environ.get("OUT_DIR", ""))
    p.add_argument("--out-json", default="")
    p.add_argument("--compile", action="store_true")
    a = p.parse_args()

    repo = Path(a.repo).expanduser().resolve()
    cfg_path = (repo / a.config) if not os.path.isabs(a.config) else Path(a.config)
    ckpt = Path(a.ckpt)
    case_dir = Path(a.case_dir)

    print("🚀 UMVP 单 case 推理")
    print(f"  📁 {repo}")
    print(f"  🏋️ {ckpt.name} ({ckpt.stat().st_size/2**20:.0f} MiB)")
    print(f"  🗂️  {case_dir.name}")
    print(f"  🎯 n_in={a.n_in}, holdout={a.holdout}, prep={a.prep}")

    model, cfg = build_model(repo, cfg_path, ckpt, a.compile)
    group = cfg.model.get("group_size", 4)

    blob = json.loads(Path(a.frames_json).read_text(encoding="utf-8"))
    frames = blob["frames"]
    n_avail = len(frames)

    # ---- 输入 / 目标帧划分 ----
    holdout = min(a.holdout, max(0, n_avail - 1))
    if holdout > 0:
        in_pool = n_avail - holdout
        in_idx, pad, n_used = pick_input_frames(in_pool, a.n_in, group)
        tgt_idx = list(range(in_pool, n_avail))
        print(f"  📌 留出评测：输入取前 {in_pool} 真实帧，目标留出后 {holdout} 帧")
    else:
        in_idx, pad, n_used = pick_input_frames(n_avail, a.n_in, group)
        tgt_idx = sorted(set(in_idx))
        print("  📌 自重建：输入覆盖全部真实帧（指标不代表新视角）")
    if pad:
        print(f"  ⚠️  真实帧 {n_avail - holdout} < 要求 {n_used}，按官方 all_dup 补 {pad} 帧")

    # ---- 图像 + 内参 ----
    from PIL import Image
    imgs, intrs, c2ws, bounds = [], [], [], []
    for i in sorted(set(in_idx)):
        f = frames[i]
        arr = np.array(Image.open(case_dir / f["file_path"]).convert("RGB"))
        t, k, bd = prep_image(arr, f["fx"], f["fy"], f["cx"], f["cy"], a.prep)
        imgs.append(t)
        intrs.append(k)
        bounds.append(bd)
        c2ws.append(np.asarray(f["w2c"], dtype=np.float64).copy())  # 字段名 w2c，值是 c2w

    # 补帧：复制最后一张（与 all_dup 语义一致）
    uniq = len(imgs)
    if pad:
        imgs += [imgs[-1].clone() for _ in range(pad)]
        intrs += [intrs[-1]] * pad
        c2ws += [c2ws[-1].copy() for _ in range(pad)]
        bounds += [bounds[-1]] * pad

    # ---- 目标帧 ----
    t_imgs, t_intrs, t_c2ws, t_bounds = [], [], [], []
    for i in tgt_idx:
        f = frames[i]
        arr = np.array(Image.open(case_dir / f["file_path"]).convert("RGB"))
        t, k, bd = prep_image(arr, f["fx"], f["fy"], f["cx"], f["cy"], a.prep)
        t_imgs.append(t)
        t_intrs.append(k)
        t_bounds.append(bd)
        t_c2ws.append(np.asarray(f["w2c"], dtype=np.float64).copy())

    I = torch.stack(imgs)
    KI = torch.tensor(intrs, dtype=torch.float32)
    CI = torch.from_numpy(np.stack(c2ws)).float()
    T = torch.stack(t_imgs)
    KT = torch.tensor(t_intrs, dtype=torch.float32)
    CT = torch.from_numpy(np.stack(t_c2ws)).float()

    i_c2w, t_c2w = normalize_c2w(CI, CT)

    print(f"  📐 {RW}x{RH}（{a.prep}），有效区宽 {bounds[0][1]-bounds[0][0]}px")
    print(f"  🔢 输入视角 {I.shape[0]}（唯一 {uniq} + 补 {pad}），目标视角 {T.shape[0]}")

    inp = {"image": I.unsqueeze(0).cuda(), "fxfycxcy": KI.unsqueeze(0).cuda(),
           "c2w": i_c2w.unsqueeze(0).cuda()}
    tgt = {"image": T.unsqueeze(0).cuda(), "fxfycxcy": KT.unsqueeze(0).cuda(),
           "c2w": t_c2w.unsqueeze(0).cuda(),
           "index": torch.tensor(tgt_idx).view(1, -1, 1).cuda()}

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(inp, tgt, eval_mode=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30

    r = out.render.float()[0]
    tt = T.cuda()
    print(f"⏱️  {dt:.2f}s, 峰值显存 {peak:.2f} GiB, render {tuple(out.render.shape)}")

    # ---- 指标：全图 / 有效区 ----
    full, valid = [], []
    for j in range(r.shape[0]):
        full.append(psnr1(r[j], tt[j]))
        l, rr = t_bounds[j]
        valid.append(psnr1(r[j][:, l:rr], tt[j][:, l:rr]))

    res = {
        "case": case_dir.name, "prep": a.prep, "n_in": int(I.shape[0]),
        "n_unique_in": uniq, "n_pad": pad, "n_target": len(tgt_idx),
        "holdout": holdout, "forward_s": round(dt, 4), "peak_gib": round(peak, 3),
        "psnr_full": float(np.mean(full)), "psnr_valid": float(np.mean(valid)),
        "psnr_per_view_full": [round(x, 3) for x in full],
        "psnr_per_view_valid": [round(x, 3) for x in valid],
    }
    print(f"📊 PSNR 全图 {res['psnr_full']:.3f}  有效区 {res['psnr_valid']:.3f}")

    # 官方 metric_utils 的 SSIM / LPIPS（同函数，5 维需展平）
    try:
        from metric_utils import compute_ssim, compute_lpips
        tf = T.unsqueeze(0).reshape(1 * T.shape[0], *T.shape[1:]).cuda()
        rf = out.render.reshape(1 * T.shape[0], *T.shape[1:]).float()
        res["ssim"] = float(compute_ssim(tf, rf).mean())
        res["lpips"] = float(compute_lpips(tf, rf).mean())
        print(f"📊 SSIM {res['ssim']:.4f}  LPIPS {res['lpips']:.4f}")
    except Exception as e:  # noqa: BLE001
        print(f"⚠️  SSIM/LPIPS 失败: {e}")

    # ---- 存图 ----
    out_dir = Path(a.out_dir or (Path.home() / "output/umvp_results/single")) / case_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    import torchvision.utils as vutils
    for j in range(r.shape[0]):
        vutils.save_image(r[j], out_dir / f"render_{j:03d}.png")
        vutils.save_image(tt[j], out_dir / f"target_{j:03d}.png")
    print(f"🖼️  → {out_dir}")
    res["out_dir"] = str(out_dir)

    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"✅ {a.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

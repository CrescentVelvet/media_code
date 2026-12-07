#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""68_scan_selfpsnr.py — 用自训 Stage-1 权重扫全部海思例的自一致 PSNR。

## 为什么要单独扫一遍

旧 `_batch_quad_summary.csv` 里的 `s1_p` 是**官方权重**（`Stage1Model`，e2e 微调过）
在同一批数据上的成绩（case1 28.09 dB）。自训 1-a 是 `MVPModel`（1 高斯/像素、SH0、
无 `pose_regressor`），两者档位差 8~9 dB，**用旧排名挑场景会挑错**。
本脚本按自训权重自己的口径重排一遍，选场景才有依据。

## 口径（与 67 号渲染完全一致）

- 位姿：端侧 `*_stage1_cameras.json`，OpenGL → OpenCV 翻手性后走 `_shared_scene_normalization`
- 内参：直接取 JSON（704² 基准），乘 resize/704
- 图像：官方 `_prepare_image_and_intrinsics`（Lanczos + 方形中心裁剪）
- target = context 自身（海思 10 视角无留出帧），因此这是**自一致**，不是新视角泛化

## 输出

`--out <json>`：每例 self_psnr、逐视角、平坦基线、内容相关度、机位几何摘要。

用法：
    python 68_scan_selfpsnr.py --ckpt .../ckpt_0000000000120000_ema.pt --out scan.json
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_mod67():
    """文件名以数字开头不能直接 import，从路径载入 67 号复用其相机/归一化实现。"""
    spec = importlib.util.spec_from_file_location(
        "mod67", os.path.join(SCRIPT_DIR, "67_render_stage1_video.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mod67"] = mod
    spec.loader.exec_module(mod)
    return mod


def geometry_summary(c2w: np.ndarray) -> dict:
    """机位几何摘要：方位角覆盖、最大空洞、视线方向最近邻夹角（退化判据）。"""
    C = c2w[:, :3, 3]
    cen = C.mean(0)
    v = C - cen
    az = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360
    s = np.sort(az)
    gaps = np.diff(np.r_[s, s[0] + 360.0])
    dirs = c2w[:, :3, 2].copy()          # OpenCV 下 +z 指向物体
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    G = dirs @ dirs.T
    np.fill_diagonal(G, -1.0)
    nn = np.degrees(np.arccos(np.clip(G.max(1), -1.0, 1.0)))
    return {
        "az_span_deg": round(float(s[-1] - s[0]), 1),
        "az_max_gap_deg": round(float(gaps.max()), 1),
        "view_dir_nn_median_deg": round(float(np.median(nn)), 2),
        "radius_std": round(float(np.linalg.norm(v, axis=1).std()), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default="/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(
        SCRIPT_DIR, "configs/stage1/app_backbone_pretrain.server.yaml"))
    ap.add_argument("--mvp-repo", default="/mnt/c/code/MVP")
    ap.add_argument("--expect-sha256", default="")
    args = ap.parse_args()

    import torch

    for k in ("ckpt", "out", "config", "mvp_repo"):
        setattr(args, k, os.path.abspath(os.path.expanduser(getattr(args, k))))

    mod67 = _load_mod67()
    real = mod67.sha256_full(args.ckpt)
    print(f"🔐 ckpt sha256 = {real}")
    if args.expect_sha256 and not real.startswith(args.expect_sha256):
        sys.exit(f"❌ sha256 不匹配（期望前缀 {args.expect_sha256}）")

    sys.path.insert(0, SCRIPT_DIR)
    from evaluate_stage1_native import build_model, load_ema_weights

    sys.path.insert(0, args.mvp_repo)
    captured, restore = mod67._install_capture()
    try:
        model, mcfg, meta = build_model(args.config, args.mvp_repo)
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        step = load_ema_weights(model, ck)
        dev = torch.device("cuda")
        model = model.to(dev)
        model.eval()
        print(f"🏋️  step={step} sh_degree={meta['sh_degree']} tensor={meta['state_dict_n']}")

        fs_repo = os.environ.get("FINESPLAT_REPO", os.path.expanduser("~/repos/FineSplat"))
        if fs_repo not in sys.path:
            sys.path.insert(0, fs_repo)
        from src.utils.dataset_utils import _prepare_image_and_intrinsics
        import PIL.Image as Image

        h = int(mcfg.data.resize_h)
        w = int(mcfg.data.get("resize_w", h))

        rows = []
        dirs = sorted(d for d in os.listdir(args.data_root)
                      if d.endswith("_nopose_recentered")
                      and os.path.isdir(os.path.join(args.data_root, d)))
        for dirname in dirs:
            case_dir = os.path.join(args.data_root, dirname)
            case = dirname.replace("_nopose_recentered", "")
            cands = glob.glob(os.path.join(case_dir, "*_stage1_cameras.json"))
            if len(cands) != 1:
                print(f"⚠️ {case}: 相机 JSON {len(cands)} 份，跳过")
                continue
            try:
                c2w, intr, _ = mod67.load_hisilicon_cameras(cands[0])
                c2w_n, _sf, _ = mod67.normalize_poses(c2w, 1.0)
                names = mod67.list_images(os.path.join(case_dir, "images"))
                if len(names) != len(c2w):
                    print(f"⚠️ {case}: 图 {len(names)} ≠ 相机 {len(c2w)}，跳过")
                    continue
                imgs, ks = [], []
                for i, nm in enumerate(names):
                    with Image.open(os.path.join(case_dir, "images", nm)) as im:
                        im = im.convert("RGB")
                        t, k = _prepare_image_and_intrinsics(
                            im, intr[i].astype(np.float32), h, w,
                            bool(mcfg.data.get("square_crop", True)),
                            str(mcfg.data.get("resize_mode", "lanczos")))
                    imgs.append(t.numpy())
                    ks.append(k)
                t0 = time.time()
                render, _ = mod67.run_forward(model, mcfg, imgs,
                                             np.asarray(ks, np.float32), c2w_n, dev)
                sec = time.time() - t0
            except Exception as e:                      # noqa: BLE001
                print(f"❌ {case}: {type(e).__name__}: {e}")
                continue

            gt = torch.from_numpy(np.stack(imgs)).float().to(dev)
            r = render[0].clamp(0, 1)
            pv, fbs, cor = [], [], []
            for i in range(r.shape[0]):
                a = r[i].cpu().numpy().transpose(1, 2, 0)
                b = gt[i].cpu().numpy().transpose(1, 2, 0)
                pv.append(10 * math.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12)))
                flat = np.broadcast_to(b.mean(axis=(0, 1)), b.shape)
                fbs.append(10 * math.log10(1.0 / max(float(((flat - b) ** 2).mean()), 1e-12)))
                x = a.ravel() - a.mean()
                y = b.ravel() - b.mean()
                cor.append(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))))

            g = captured
            n_gauss = int(g["xyz"].shape[2] if g["xyz"].dim() == 4 else g["xyz"].shape[1])
            row = {
                "case": case,
                "self_psnr": round(float(np.mean(pv)), 3),
                "per_view": [round(p, 2) for p in pv],
                "flat_base": round(float(np.mean(fbs)), 3),
                "gain_over_flat": round(float(np.mean(pv) - np.mean(fbs)), 3),
                "corr": round(float(np.mean(cor)), 4),
                "n_gaussians": n_gauss,
                "forward_sec": round(sec, 2),
                **geometry_summary(c2w_n),
            }
            rows.append(row)
            print(f"  {case:8s} self={row['self_psnr']:6.2f}  flat={row['flat_base']:5.2f}  "
                  f"gain={row['gain_over_flat']:+5.2f}  corr={row['corr']:.3f}  "
                  f"gap={row['az_max_gap_deg']:5.1f}°  nn={row['view_dir_nn_median_deg']:5.2f}°")
    finally:
        restore()

    rows.sort(key=lambda r: -r["self_psnr"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ckpt": args.ckpt,
        "ckpt_sha256": real,
        "step": int(step) if str(step).isdigit() else step,
        "protocol": {
            "pose": "hisilicon *_stage1_cameras.json, OpenGL->OpenCV, _shared_scene_normalization",
            "intr": "from camera JSON, scaled by resize/704",
            "target": "context itself (self-consistency; no held-out views)",
            "resize": h,
        },
        "n_cases": len(rows),
        "mean_self_psnr": round(float(np.mean([r["self_psnr"] for r in rows])), 3),
        "rows": rows,
    }
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n📊 {len(rows)} 例，均值 {payload['mean_self_psnr']:.3f} dB → {out}")
    print("排名（自训权重自一致口径）：")
    for i, r in enumerate(rows, 1):
        print(f"  {i:2d}. {r['case']:8s} {r['self_psnr']:6.2f} dB  "
              f"gap={r['az_max_gap_deg']:5.1f}°  nn={r['view_dir_nn_median_deg']:5.2f}°")
    return 0


if __name__ == "__main__":
    sys.exit(main())

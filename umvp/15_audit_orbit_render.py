#!/usr/bin/env python3
"""自检：在**输入相机原位置**渲染，与 GT 算 PSNR，和 hisilicon_bench 的既得分数对拍。

为什么必须做这一步：视频渲染器复用了自己的 PLY 读取 / 相机解析 / 光栅化调用，
任何一处（SH 系数约定、D_FLIP 手性、内参缩放）错了，视频看起来可能「有画面」，
但实际与已验收的 PSNR 口径不一致。用同一批输入视角的 PSNR 做锚点，
差异必须在 0.05 dB 内才算通过。

用法：
  python umvp/15_audit_orbit_render.py --case-dir <case> --model hisi
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("orbit", HERE / "14_render_orbit_ply.py")
orbit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orbit)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--model", default="hisi", choices=["hisi", "fs_s1_p"])
    ap.add_argument("--ref", default="/mnt/d/output/results/hisilicon_bench",
                    help="hisi psnr.json 所在的 bench 根目录")
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--size", type=int, default=704)
    ap.add_argument("--bg", type=float, default=1.0)
    a = ap.parse_args()

    case_dir = Path(a.case_dir)
    case = case_dir.name

    if a.model == "hisi":
        cands = [case_dir / f"{case.removesuffix('_recentered')}_stage1_recentered.ply",
                 case_dir / f"{case}_stage1_recentered.ply"]
        ply = next(p for p in cands if p.is_file())
        c2ws, Ks, names, W, H = orbit.hisi_cameras(str(case_dir))
        ref_json = Path(a.ref) / "hisi" / case / "psnr.json"
    else:
        ply = case_dir / "finesplat" / "ply" / f"{case}_s1_p.ply"
        c2ws, Ks, names, W, H = orbit.fs_cameras(str(case_dir), "s1_p")
        ref_json = Path(a.ref) / "fs_s1_p" / case / "psnr.json"

    means, scales, quats, opac, colors, deg = orbit.load_ply(str(ply))
    print(f"🔍 {case} | {a.model} | {len(means):,} 高斯 SH{deg} | {W}x{H}")

    import torch
    from gsplat import rasterization

    dev = "cuda"
    s = a.size / float(W)
    k0 = Ks[0]
    K = np.array([[k0[0] * s, 0, k0[2] * s],
                  [0, k0[1] * s, k0[3] * s], [0, 0, 1]], dtype=np.float64)
    Kt = torch.from_numpy(K).float().to(dev)[None]
    bg = torch.full((3,), a.bg, device=dev)
    G = dict(means=torch.from_numpy(means).to(dev),
             quats=torch.from_numpy(quats).to(dev),
             scales=torch.from_numpy(scales).to(dev),
             opac=torch.from_numpy(opac).to(dev),
             sh=torch.from_numpy(colors).to(dev))

    from PIL import Image
    per_view = {}
    with torch.no_grad():
        for i, fn in enumerate(names):
            gt_path = case_dir / "images" / fn
            if not gt_path.is_file():
                print(f"  ⚠️ GT 缺失 {fn}")
                continue
            gt_im = Image.open(gt_path).convert("RGB")
            if gt_im.size != (a.size, a.size):
                gt_im = gt_im.resize((a.size, a.size), Image.LANCZOS)
            gt = np.asarray(gt_im, dtype=np.float32) / 255.0
            w2c = torch.from_numpy(np.linalg.inv(c2ws[i])).float().to(dev)[None]
            img, alpha, _ = rasterization(
                G["means"], G["quats"], G["scales"], G["opac"], G["sh"],
                w2c, Kt, a.size, a.size, sh_degree=deg, packed=False,
                backgrounds=bg[None], render_mode="RGB")
            r = img[0].clamp(0, 1).cpu().numpy()
            per_view[fn[:-4]] = psnr(r, gt)
    del G
    torch.cuda.empty_cache()

    mine = float(np.mean(list(per_view.values())))
    print(f"  📊 本脚本 {len(per_view)} 视角 mean PSNR = {mine:.3f} dB")

    if not ref_json.is_file():
        print(f"  ⚠️ 参考 {ref_json} 不存在，跳过对拍")
        return 0
    with open(ref_json, encoding="utf-8") as f:
        ref = json.load(f)
    refv = ref["psnr_per_view"]
    refm = float(ref.get("psnr_mean", np.mean(list(refv.values()))))
    print(f"  📊 bench  {len(refv)} 视角 mean PSNR = {refm:.3f} dB")

    keys = sorted(set(per_view) & set(refv))
    if not keys:
        print("  ❌ 视角名对不上，无法逐视角比对")
        return 1
    diffs = np.array([per_view[k] - refv[k] for k in keys])
    worst = int(np.argmax(np.abs(diffs)))
    print(f"  Δ 逐视角: max|Δ|={np.abs(diffs).max():.5f} mean Δ={diffs.mean():+.5f}")
    print(f"  Δ 整体: {mine - refm:+.5f} dB（{len(keys)} 视角）")
    ok = np.abs(diffs).max() <= a.tol
    print(f"  {'✅ 与已验收 bench 口径一致' if ok else '❌ 超出容差，渲染口径有问题'}"
          f"（容差 {a.tol} dB，最差视角 {keys[worst]}）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

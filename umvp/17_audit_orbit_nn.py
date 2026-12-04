#!/usr/bin/env python3
"""自检：MVP / UMVP 内插渲染器在**输入相机原位置**渲染，与 GT 算 PSNR 并对拍已验收分数。

必要性：这两个方法不导 PLY，渲染发生在模型实例内部。任何一处（内参基准、
坐标归一化、alpha 合成、sh_degree_opacity 传参）错了，视频看起来「有画面」
但与已验收的 PSNR 口径不一致。用输入视角 PSNR 做锚点，差异须在容差内。

用法：
  python umvp/17_audit_orbit_nn.py --model mvp --case-dir <case>
  python umvp/17_audit_orbit_nn.py --model umvp --case-dir <case>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def audit_mvp(case_dir: Path, size: int, bg: float, tol: float) -> int:
    spec = importlib.util.spec_from_file_location("orb_mvp", HERE / "16_render_orbit_mvp.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    case = case_dir.name
    cams_dir = Path(f"/mnt/d/output/results/mvp_results/mvp/{case}")
    images, intr, c2w, names, _ = m.load_case(case_dir, cams_dir, m.IN_H, m.IN_W)

    from model.mvp import MVPModel
    from gsplat import rasterization
    model = MVPModel(m.build_config(m.GROUP_SIZE)).cuda()
    ck = torch.load(m.WEIGHT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck.get("ema", ck), strict=False)
    model.eval()
    batch = {"image": images.unsqueeze(0).cuda(),
             "fxfycxcy": intr.unsqueeze(0).cuda(),
             "c2w": c2w.unsqueeze(0).cuda()}
    g = m.extract_gaussians(model, batch)
    cfg = model.config.model.gaussians
    print(f"🔍 {case} | MVP | {g['xyz'].shape[1]:,} 高斯")

    k0 = intr[0].cpu().numpy().astype(np.float64)
    K = np.array([[k0[0] * size / m.IN_W, 0, k0[2] * size / m.IN_W],
                  [0, k0[1] * size / m.IN_H, k0[3] * size / m.IN_H],
                  [0, 0, 1]], dtype=np.float64)
    Kt = torch.from_numpy(K).float().to("cuda")[None]
    c2w_np = c2w.cpu().numpy().astype(np.float64)
    dev = "cuda"
    from PIL import Image

    per_view = {}
    with torch.no_grad():
        for i, fn in enumerate(names):
            gt_path = case_dir / "images" / fn
            if not gt_path.is_file():
                continue
            gt_im = Image.open(gt_path).convert("RGB")
            if gt_im.size != (size, size):
                gt_im = gt_im.resize((size, size), Image.LANCZOS)
            gt = np.asarray(gt_im, dtype=np.float32) / 255.0
            w2c = torch.from_numpy(np.linalg.inv(c2w_np[i])).float().to(dev)[None]
            img, alpha, _ = rasterization(
                g["xyz"][0], g["rotation"][0], g["scale"][0].exp(),
                g["opacity"][0], g["feature"][0], w2c, Kt, size, size,
                sh_degree=cfg.sh_degree, sh_degree_opacity=cfg.opacity_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                packed=False, absgrad=False, sparse_grad=False,
                render_mode="RGB", backgrounds=None, rasterize_mode="classic")
            # gsplat backgrounds=None 返回未预乘 RGB：img + (1-alpha)*bg
            rgb = img[0] + (1.0 - alpha[0, ..., :1]) * bg
            per_view[fn[:-4]] = psnr(rgb.clamp(0, 1).cpu().numpy(), gt)

    mine = float(np.mean(list(per_view.values())))
    print(f"  📊 本脚本 {len(per_view)} 视角 mean PSNR = {mine:.3f} dB")
    ref_json = Path(f"/mnt/d/output/results/mvp_results/mvp/{case}/psnr.json")
    if not ref_json.is_file():
        print(f"  ⚠️ {ref_json} 不存在，跳过对拍")
        return 0
    with open(ref_json, encoding="utf-8") as f:
        ref = json.load(f)
    refv = ref["psnr_per_view"]
    refm = float(np.mean(list(refv.values())))
    print(f"  📊 mvp_results {len(refv)} 视角 mean PSNR = {refm:.3f} dB")
    # 参考是在 704² 上算的；这里可换 size=704 做严格对拍
    keys = sorted(set(per_view) & set(refv))
    diffs = np.array([per_view[k] - refv[k] for k in keys])
    print(f"  Δ 逐视角 max|Δ|={np.abs(diffs).max():.4f}  mean Δ={diffs.mean():+.4f}")
    print(f"  Δ 整体 {mine - refm:+.4f} dB（渲染 {size}²，参考 {ref.get('resolution')}）")
    if size == 704:
        ok = np.abs(diffs).max() <= tol
        print(f"  {'✅ 口径一致' if ok else '❌ 超差'}（容差 {tol} dB）")
        return 0 if ok else 1
    print("  ℹ️  非 704² 分辨率，PSNR 不可直接比（像素数不同），仅作合理性检查")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mvp", "umvp"])
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--size", type=int, default=704)
    ap.add_argument("--bg", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=0.05)
    a = ap.parse_args()
    case_dir = Path(a.case_dir)
    if a.model == "mvp":
        return audit_mvp(case_dir, a.size, a.bg, a.tol)
    sys.exit("❌ UMVP 分支待实现（先跑 mvp）")


if __name__ == "__main__":
    sys.exit(main())

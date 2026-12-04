#!/usr/bin/env python3
"""量化 gs4 vs gs2 的锐度差：验证「gs 越大越平滑」这一机制假设。

三个互补指标（都相对 GT 归一化，避免绝对阈值争议）：
  grad  : 梯度能量 mean(|∇I|)，越低越平
  hf    : 高频能量比（Laplacian 方差 / 图像方差）
  psnr  : 顺带打出来对齐用

结论判据：
  若 gs4 的 grad/hf 系统性低于 gs2、且低于 GT，则「跨视角融合过度平滑」成立。
"""
from __future__ import annotations

import json
import os

import numpy as np
import PIL.Image as Image

MVC_ROOT = os.environ.get("MVC_ROOT", os.path.expanduser("~/output/mvp_results"))
GT_ROOT = os.environ.get("GT_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")


def load_gray(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0


def grad_energy(g):
    gx = np.abs(np.diff(g, axis=1)).mean()
    gy = np.abs(np.diff(g, axis=0)).mean()
    return float((gx + gy) / 2)


def hf_ratio(g):
    lap = (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
           - g[1:-1, :-2] - g[1:-1, 2:])
    return float(lap.var() / (g.var() + 1e-12))


def find(sub, case, view):
    d = os.path.join(MVC_ROOT, sub, case, "render")
    if not os.path.isdir(d):
        return None
    for n in sorted(os.listdir(d)):
        if n.startswith(f"view_{view:02d}_"):
            return os.path.join(d, n)
    return None


def find_gt(case, view):
    d = os.path.join(GT_ROOT, case, "images")
    for n in sorted(os.listdir(d)):
        if n.startswith(f"view_{view:02d}_"):
            return os.path.join(d, n)
    return None


def main():
    views = [int(x) for x in os.environ.get("VIEWS", "0,3,6").split(",")]
    cases = sorted(os.path.basename(p) for p in
                   __import__("pathlib").Path(MVC_ROOT, "mvp8v_gs4").glob("case*"))
    acc = {k: [] for k in ("gt_grad", "g2_grad", "g4_grad",
                           "gt_hf", "g2_hf", "g4_hf")}
    for c in cases:
        for v in views:
            pg = find_gt(c, v)
            p2 = find("mvp8v_gs2", c, v)
            p4 = find("mvp8v_gs4", c, v)
            if not all([pg, p2, p4]):
                continue
            g, a, b = load_gray(pg), load_gray(p2), load_gray(p4)
            acc["gt_grad"].append(grad_energy(g))
            acc["g2_grad"].append(grad_energy(a))
            acc["g4_grad"].append(grad_energy(b))
            acc["gt_hf"].append(hf_ratio(g))
            acc["g2_hf"].append(hf_ratio(a))
            acc["g4_hf"].append(hf_ratio(b))

    n = len(acc["gt_grad"])
    if not n:
        raise SystemExit("❌ 没有可比的渲染图")
    m = {k: float(np.mean(v)) for k, v in acc.items()}
    print(f"样本 {n} 张（{len(cases)} 例 × {len(views)} 视角）")
    print(f"\n{'指标':<22} {'GT':>9} {'gs2':>9} {'gs4':>9} {'gs4/g2':>9}")
    print("-" * 62)
    print(f"{'梯度能量 mean|∇I|':<18} {m['gt_grad']:>9.4f} {m['g2_grad']:>9.4f} "
          f"{m['g4_grad']:>9.4f} {m['g4_grad']/m['g2_grad']:>8.3f}x")
    print(f"{'高频占比 lap.var/img.var':<14} {m['gt_hf']:>9.4f} {m['g2_hf']:>9.4f} "
          f"{m['g4_hf']:>9.4f} {m['g4_hf']/m['g2_hf']:>8.3f}x")
    print("-" * 62)
    print(f"gs2 相对 GT 梯度保留 {m['g2_grad']/m['gt_grad']*100:.1f}%")
    print(f"gs4 相对 GT 梯度保留 {m['g4_grad']/m['gt_grad']*100:.1f}%")

    out = os.path.join(MVC_ROOT, "gs_sharpness.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"n_samples": n, "mean": m,
                   "g4_over_g2_grad": m["g4_grad"] / m["g2_grad"],
                   "g4_over_g2_hf": m["g4_hf"] / m["g2_hf"]}, f, indent=2)
    print(f"\n📄 {out}")


if __name__ == "__main__":
    main()

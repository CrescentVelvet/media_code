#!/usr/bin/env python3
"""定位 gs4 vs gs2 差异的空间来源：按 GT 局部梯度分桶 + 边缘/平坦区拆解。

上一版按 GT 亮度分桶得出「均匀」结论，但亮度不等于细节丰富度，
无法区分「细节被抹平」和「整体形变」。本脚本按 GT 局部梯度分位分桶：
  · 若 Δ 集中在高梯度桶 → 细节/边缘被抹平（平滑说）
  · 若 Δ 在各桶均匀     → 整体形变/色彩偏移（几何说）
并计算 Δ 与 GT 梯度的相关系数。
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

MVC_ROOT = os.environ.get("MVC_ROOT", os.path.expanduser("~/output/mvp_results"))
GT_ROOT = os.environ.get("GT_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")


def local_grad(g):
    """3x3 邻域梯度幅值（取中心行的 x 差分、中心列的 y 差分）。"""
    w = sliding_window_view(g, (3, 3))          # (H-2, W-2, 3, 3)
    gx = w[:, :, 1, 2] - w[:, :, 1, 0]          # 中心行的左右差
    gy = w[:, :, 2, 1] - w[:, :, 0, 1]          # 中心列的上下差
    return np.sqrt(gx ** 2 + gy ** 2)


def main():
    cases = sorted(d for d in os.listdir(os.path.join(MVC_ROOT, "mvp8v_gs2"))
                   if os.path.isdir(os.path.join(MVC_ROOT, "mvp8v_gs2", d)))
    buckets = {f"Q{i+1}": [] for i in range(4)}
    corrs, edge_d, flat_d = [], [], []

    for case in cases:
        j2 = json.load(open(os.path.join(MVC_ROOT, "mvp8v_gs2", case, "psnr.json")))
        for n in sorted(j2["psnr_per_view"]):
            p2 = os.path.join(MVC_ROOT, "mvp8v_gs2", case, "render", n + ".png")
            p4 = os.path.join(MVC_ROOT, "mvp8v_gs4", case, "render", n + ".png")
            gt_p = os.path.join(GT_ROOT, case, "images", n + ".png")
            if not all(os.path.exists(x) for x in (p2, p4, gt_p)):
                continue
            a = np.asarray(Image.open(p2).convert("RGB")).astype(np.float32)
            b = np.asarray(Image.open(p4).convert("RGB")).astype(np.float32)
            g = np.asarray(Image.open(gt_p).convert("RGB")).astype(np.float32).mean(axis=2)

            d = np.abs(a - b).mean(axis=2)
            grad = local_grad(g)
            d_c, g_c = d[1:-1, 1:-1].ravel(), grad.ravel()

            # 分位分桶（按 GT 梯度）
            qs = np.quantile(g_c, [0.25, 0.5, 0.75])
            idx = np.digitize(g_c, qs)
            for i in range(4):
                m = idx == i
                if m.any():
                    buckets[f"Q{i+1}"].append(float(d_c[m].mean()))

            # 相关（抽样避免过大）
            sub = slice(None, None, 7)
            corrs.append(float(np.corrcoef(g_c[sub], d_c[sub])[0, 1]))

            # 边缘（GT 梯度前 10%）vs 平坦（后 50%）
            thr_hi = np.quantile(g_c, 0.9)
            thr_lo = np.quantile(g_c, 0.5)
            edge_d.append(float(d_c[g_c >= thr_hi].mean()))
            flat_d.append(float(d_c[g_c < thr_lo].mean()))

    print(f"=== 按 GT 局部梯度分位分桶的平均 |Δ|（0–255，{len(corrs)} 张）")
    names = {"Q1": "最平坦 25%", "Q2": "25-50%", "Q3": "50-75%", "Q4": "最锐利 25%"}
    for k in ("Q1", "Q2", "Q3", "Q4"):
        print(f"  {k} {names[k]:10s} {np.mean(buckets[k]):6.2f}")
    print(f"\n=== 边缘 vs 平坦")
    print(f"  GT 梯度前 10%（边缘）  {np.mean(edge_d):6.2f}")
    print(f"  GT 梯度后 50%（平坦）  {np.mean(flat_d):6.2f}")
    print(f"  边缘/平坦 比           {np.mean(edge_d)/np.mean(flat_d):6.2f}")
    print(f"\n=== corr(GT 局部梯度, |Δ|)  mean {np.mean(corrs):+.3f}  median {np.median(corrs):+.3f}")


if __name__ == "__main__":
    main()

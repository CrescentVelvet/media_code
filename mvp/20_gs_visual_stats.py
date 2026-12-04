#!/usr/bin/env python3
"""gs4 vs gs2 全量视觉差异量化（覆盖 34 例 × 8 视角）。

回答三个问题（都要用数字，不能只凭单例）：
  1. gs4 是否普遍更平滑？梯度能量比 / 高频能量比 的分布
  2. 差异集中在哪？按亮度分桶看 |Δ|，判断是平坦区还是细节区
  3. gs4 是「整体变暗/变亮」还是「局部改结构」？逐像素 Δ 的符号分布 + 直方图

输出：控制台表 + `gs_stats.npz`（供绘图复用）
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

MVC_ROOT = os.environ.get("MVC_ROOT", os.path.expanduser("~/output/mvp_results"))
GT_ROOT = os.environ.get("GT_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
OUT = os.environ.get("OUT", "/mnt/d/output/results/mvp_results/figures")


def grad_energy(x):
    """Sobel 梯度能量（灰度）。"""
    g = x.astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(g, axis=1)).mean()
    gy = np.abs(np.diff(g, axis=0)).mean()
    return float(gx + gy)


def hf_ratio(x):
    """高频能量占比：|x - 3x3 均值| 的均值 / 全局 std。"""
    g = x.astype(np.float32).mean(axis=2)
    k = np.ones((3, 3), np.float32) / 9.0
    from numpy.lib.stride_tricks import sliding_window_view
    w = sliding_window_view(g, (3, 3))
    local = (w * k).sum(axis=(-1, -2))
    hp = np.abs(g[1:-1, 1:-1] - local)
    return float(hp.mean())


def main():
    cases = sorted(d for d in os.listdir(os.path.join(MVC_ROOT, "mvp8v_gs2"))
                   if os.path.isdir(os.path.join(MVC_ROOT, "mvp8v_gs2", d)))
    rows = []
    all_dark, all_mid, all_bright = [], [], []
    signed = []

    for case in cases:
        d2 = os.path.join(MVC_ROOT, "mvp8v_gs2", case, "render")
        d4 = os.path.join(MVC_ROOT, "mvp8v_gs4", case, "render")
        j2 = json.load(open(os.path.join(MVC_ROOT, "mvp8v_gs2", case, "psnr.json")))
        names = sorted(j2["psnr_per_view"])
        ge2s, ge4s, hf2s, hf4s, mads = [], [], [], [], []
        for n in names:
            f2 = os.path.join(d2, n + ".png")
            f4 = os.path.join(d4, n + ".png")
            if not (os.path.exists(f2) and os.path.exists(f4)):
                continue
            a = np.asarray(Image.open(f2).convert("RGB"))
            b = np.asarray(Image.open(f4).convert("RGB"))
            ge2s.append(grad_energy(a)); ge4s.append(grad_energy(b))
            hf2s.append(hf_ratio(a)); hf4s.append(hf_ratio(b))
            mads.append(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())

            gt = np.asarray(Image.open(os.path.join(
                GT_ROOT, case, "images", n + ".png")).convert("RGB"))
            lum = gt.astype(np.float32).mean(axis=2)
            diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
            # GT 亮度分桶：暗(<60)/中/亮(>180)
            for mask, bucket in ((lum < 60, all_dark), ((lum >= 60) & (lum <= 180), all_mid),
                                 (lum > 180, all_bright)):
                if mask.sum() > 0:
                    bucket.append(float(diff[mask].mean()))
            signed.append(float((b.astype(np.float32) - a.astype(np.float32)).mean()))

        rows.append((case.replace("_nopose_recentered", ""),
                     np.mean(ge4s) / np.mean(ge2s),
                     np.mean(hf4s) / np.mean(hf2s),
                     float(np.mean(mads)), float(np.mean(signed))))

    print(f"\n{'case':8s} {'grad4/2':>8s} {'hf4/2':>8s} {'mean|Δ|':>8s} {'signedΔ':>8s}")
    for r in sorted(rows, key=lambda x: x[1]):
        print(f"{r[0]:8s} {r[1]:8.3f} {r[2]:8.3f} {r[3]:8.2f} {r[4]:+8.3f}")

    g = np.array([r[1] for r in rows]); hf = np.array([r[2] for r in rows])
    sd = np.array([r[4] for r in rows])
    print(f"\n=== 汇总（{len(rows)} 例）")
    print(f"grad 比  mean {g.mean():.3f}  median {np.median(g):.3f}  <1 的例数 {(g<1).sum()}/{len(g)}")
    print(f"hf   比  mean {hf.mean():.3f}  median {np.median(hf):.3f}  <1 的例数 {(hf<1).sum()}/{len(hf)}")
    print(f"signed Δ mean {sd.mean():+.3f}（正=gs4 更亮）  >0 的例数 {(sd>0).sum()}/{len(sd)}")
    print(f"\n=== 按 GT 亮度分桶的平均 |Δ|（0–255）")
    print(f"  暗 区(<60)   {np.mean(all_dark):.2f}")
    print(f"  中 区(60-180) {np.mean(all_mid):.2f}")
    print(f"  亮 区(>180)  {np.mean(all_bright):.2f}")

    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "gs_stats.npz"),
             cases=[r[0] for r in rows], grad=g, hf=hf, mad=np.array([r[3] for r in rows]), sd=sd,
             dark=np.float32(np.mean(all_dark)), mid=np.float32(np.mean(all_mid)),
             bright=np.float32(np.mean(all_bright)))
    print(f"\n✅ 存 {os.path.join(OUT, 'gs_stats.npz')}")


if __name__ == "__main__":
    main()

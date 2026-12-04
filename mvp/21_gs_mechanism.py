#!/usr/bin/env python3
"""验证 gs4 与 gs2 的差异机制：平滑 vs 亚像素错位。

判别实验：把 gs4 渲染图做 ±k 像素平移后与 GT 算 PSNR。
  · 若差异是「细节被抹平」→ 平移不会改善，PSNR 单调下降
  · 若差异是「结构轻微错位」→ 某个非零位移处 PSNR 回升
同时对 gs2 做同样的平移作为对照（gs2 应在其最优位移 = 0 附近）。

另一个判据：把 gs4 与「gs2 的轻微高斯模糊版」比 —— 若平滑是主因，gs4 应更接近模糊版。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

MVC_ROOT = os.environ.get("MVC_ROOT", os.path.expanduser("~/output/mvp_results"))
GT_ROOT = os.environ.get("GT_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def shifts():
    out = [(0, 0)]
    for k in (1, 2):
        for dy, dx in ((0, k), (0, -k), (k, 0), (-k, 0), (k, k), (k, -k), (-k, k), (-k, -k)):
            out.append((dy, dx))
    return out


def shift_img(im, dy, dx):
    """整数平移，边缘复制填充。"""
    a = np.asarray(im)
    if dy == 0 and dx == 0:
        return a
    return np.roll(a, (dy, dx), axis=(0, 1))


def main(case):
    gtd = os.path.join(GT_ROOT, case, "images")
    j2 = json.load(open(os.path.join(MVC_ROOT, "mvp8v_gs2", case, "psnr.json")))
    names = sorted(j2["psnr_per_view"])

    print(f"=== {case}  平移搜索（+k = 把渲染图下/右移 k 像素后与 GT 比）")
    print(f"{'view':18s} {'gs2@0':>8s} {'gs2 best':>9s} {'gs4@0':>8s} {'gs4 best':>9s} {'gain':>7s}")
    res = {"gs2": [], "gs4": []}
    for n in names:
        gt = np.asarray(Image.open(os.path.join(gtd, n + ".png")).convert("RGB"))
        row = {}
        for tag, sub in (("gs2", "mvp8v_gs2"), ("gs4", "mvp8v_gs4")):
            p = os.path.join(MVC_ROOT, sub, case, "render", n + ".png")
            if not os.path.exists(p):
                continue
            im = Image.open(p).convert("RGB")
            scores = {sh: psnr(gt, shift_img(im, *sh)) for sh in shifts()}
            base = scores[(0, 0)]
            bsh = max(scores, key=scores.get)
            row[tag] = (base, scores[bsh], bsh)
            res[tag].append((base, scores[bsh]))
        if "gs2" in row and "gs4" in row:
            g = row["gs4"][1] - row["gs4"][0]
            print(f"{n[-14:]:18s} {row['gs2'][0]:8.3f} {row['gs2'][1]:9.3f}"
                  f" {row['gs4'][0]:8.3f} {row['gs4'][1]:9.3f} {g:+7.3f}  best{row['gs4'][2]}")

    for tag in ("gs2", "gs4"):
        arr = np.array(res[tag])
        print(f"\n{tag}: base {arr[:,0].mean():.3f} → best-shift {arr[:,1].mean():.3f}"
              f"  (mean gain {np.mean(arr[:,1]-arr[:,0]):+.3f} dB)")

    # 平滑判据：gs4 与「模糊后的 gs2」的相似度
    print("\n=== 平滑判据：gs4 vs blur(gs2) 的 PSNR（越高说明 gs4 越像简单模糊）")
    for sig in (0.0, 0.5, 0.8, 1.2):
        vals = []
        for n in names:
            p2 = os.path.join(MVC_ROOT, "mvp8v_gs2", case, "render", n + ".png")
            p4 = os.path.join(MVC_ROOT, "mvp8v_gs4", case, "render", n + ".png")
            if not (os.path.exists(p2) and os.path.exists(p4)):
                continue
            a = Image.open(p2).convert("RGB")
            if sig > 0:
                a = a.filter(ImageFilter.GaussianBlur(sig))
            vals.append(psnr(np.asarray(a), np.asarray(Image.open(p4).convert("RGB"))))
        print(f"  sigma={sig:.1f}: {np.mean(vals):.3f} dB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "case27_nopose_recentered")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""52_diag_render_quality.py — 不看图也能说清「糊成什么样」。

对每张 render/ 与对应 gt/ 计算：
  - laplacian var（锐度）：渲染的清晰度相对 GT 掉了多少
  - 高频能量占比（FFT 高频/总能量）
  - 结构相关（sobel 梯度图的相关）
  - 色彩：通道均值/标准差、饱和度
  - 覆盖率：非近白/近黑像素占比（判断是不是只渲染了个色块）

只读诊断，不改任何产物、不参与指标评分。
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def load(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def lap_var(g):
    """灰度 Laplacian 方差（越大越锐）。"""
    x = g.mean(2)
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    h, w = x.shape
    if h < 3 or w < 3:
        return 0.0
    out = np.zeros((h - 2, w - 2), np.float32)
    for dy in range(3):
        for dx in range(3):
            if k[dy, dx]:
                out += k[dy, dx] * x[dy:dy + h - 2, dx:dx + w - 2]
    return float(out.var())


def hf_ratio(g):
    """FFT 高频能量占比：把 >1/4 Nyquist 的部分算高频。"""
    x = g.mean(2)
    F = np.fft.rfft2(x)
    P = np.abs(F) ** 2
    h, w = x.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    hi = P[r > 0.25].sum()
    tot = P.sum() + 1e-12
    return float(hi / tot)


def sobel_corr(a, b):
    """梯度图相关：衡量结构（而非亮度）是否对得上。"""
    def g(x):
        y = x.mean(2)
        gx = np.zeros_like(y)
        gy = np.zeros_like(y)
        gx[:, 1:-1] = y[:, 2:] - y[:, :-2]
        gy[1:-1, :] = y[2:, :] - y[:-2, :]
        return np.sqrt(gx ** 2 + gy ** 2).ravel()
    ga, gb = g(a), g(b)
    if ga.std() < 1e-9 or gb.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(ga, gb)[0, 1])


def stats(rd, gd):
    r = load(rd)
    g = load(gd)
    h = min(r.shape[0], g.shape[0])
    w = min(r.shape[1], g.shape[1])
    r, g = r[:h, :w], g[:h, :w]

    sat_r = (r.max(2) - r.min(2)).mean()
    sat_g = (g.max(2) - g.min(2)).mean()
    return {
        "lap_var_render": lap_var(r),
        "lap_var_gt": lap_var(g),
        "sharp_ratio": (lap_var(r) / (lap_var(g) + 1e-12)),
        "hf_render": hf_ratio(r),
        "hf_gt": hf_ratio(g),
        "sobel_corr": sobel_corr(r, g),
        "std_render": float(r.std()),
        "std_gt": float(g.std()),
        "mean_rgb_render": [round(float(v), 4) for v in r.reshape(-1, 3).mean(0)],
        "mean_rgb_gt": [round(float(v), 4) for v in g.reshape(-1, 3).mean(0)],
        "sat_render": float(sat_r),
        "sat_gt": float(sat_g),
        "pixcorr": float(np.corrcoef(r.ravel(), g.ravel())[0, 1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="ctx_fit 产物目录（含 <sid>/ctx/render）")
    ap.add_argument("--split", default="ctx", choices=["ctx", "tgt"])
    ap.add_argument("--limit-scenes", type=int, default=0)
    args = ap.parse_args()

    dirs = sorted(glob.glob(os.path.join(args.root, "*", args.split, "render")))
    if args.limit_scenes:
        dirs = dirs[: args.limit_scenes]
    if not dirs:
        print("no render dir under %s" % args.root)
        return 1

    agg = []
    for d in dirs:
        sid = os.path.basename(os.path.dirname(os.path.dirname(d)))
        gd = os.path.join(os.path.dirname(d), "gt")
        for rp in sorted(glob.glob(os.path.join(d, "*.png"))):
            gp = os.path.join(gd, os.path.basename(rp))
            if not os.path.isfile(gp):
                continue
            s = stats(rp, gp)
            s["scene"] = sid
            s["view"] = os.path.basename(rp)
            agg.append(s)

    if not agg:
        print("no paired render/gt found")
        return 1

    def m(k):
        return float(np.mean([a[k] for a in agg]))

    print("=" * 78)
    print("%s: %d scenes, %d views" % (args.split, len(dirs), len(agg)))
    print("=" * 78)
    print("  %-26s %10s %10s" % ("metric", "render", "gt"))
    print("  %-26s %10.2f %10.2f" % ("laplacian var (sharpness)",
                                     m("lap_var_render"), m("lap_var_gt")))
    print("  %-26s %10.4f %10.4f" % ("HF energy ratio",
                                     m("hf_render"), m("hf_gt")))
    print("  %-26s %10.4f %10.4f" % ("pixel std", m("std_render"), m("std_gt")))
    print("  %-26s %10.4f %10.4f" % ("saturation", m("sat_render"), m("sat_gt")))
    print()
    print("  sharpness ratio (render/gt) : %.4f" % (m("lap_var_render") / (m("lap_var_gt") + 1e-12)))
    print("  HF ratio   (render/gt)      : %.4f" % (m("hf_render") / (m("hf_gt") + 1e-12)))
    print("  std ratio  (render/gt)      : %.4f" % (m("std_render") / (m("std_gt") + 1e-12)))
    print("  sobel corr (structure)      : %.4f" % m("sobel_corr"))
    print("  pixel corr                  : %.4f" % m("pixcorr"))
    print()
    print("  mean RGB render: %s" % [round(v, 3) for v in np.mean([a["mean_rgb_render"] for a in agg], 0)])
    print("  mean RGB gt    : %s" % [round(v, 3) for v in np.mean([a["mean_rgb_gt"] for a in agg], 0)])

    out = os.path.join(args.root, "diag_%s.json" % args.split)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": {k: m(k) for k in agg[0] if k not in ("scene", "view")},
                   "n_views": len(agg), "per_view": agg}, f,
                  ensure_ascii=False, indent=2)
    print("\n  写入 %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

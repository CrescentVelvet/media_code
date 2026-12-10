#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""32 号：海思 / 官方 s1_p / 自训 1-b 三方逐 case PSNR 折线图（PPT 用）。

复用 04_psnr_curve.py 的绘制函数（draw_polyline / draw_marker / font / case_no），
不复制一份——两套出图代码一定会漂移。

配色沿用 README 约定：海思红 #D9534F、官方 s1_p 深蓝 #1E4FA8。
自训 1-b 用橙 #C2570A（与红/蓝的 CIELAB 色差都够大），
并配「线型 + 标记形状」第二重区分。
"""
from __future__ import annotations

import csv
import math
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

_c = import_module("04_psnr_curve")
draw_polyline, draw_marker, font, case_no = (
    _c.draw_polyline, _c.draw_marker, _c.font, _c.case_no)

ROOT = "/mnt/d/output/results/hisilicon_bench"
OUT = os.environ.get("OUT", os.path.join(ROOT, "figures", "threeway_1b_curve.png"))

MODELS = [("hisi", "Hisilicon", (217, 83, 79), (None, "circle")),
          ("s1_p", "FineSplat s1 (pose)", (30, 79, 168), (None, "square")),
          ("my1b", "Self-trained 1-b", (194, 87, 10), ((7, 4), "triangle"))]
SHORT = {"hisi": "Hisilicon", "s1_p": "s1 pose", "my1b": "my 1-b"}


def load():
    out = {"hisi": {}, "s1_p": {}, "my1b": {}}
    for tag, key in (("hisi", "hisi"), ("fs_s1_p", "s1_p")):
        p = os.path.join(ROOT, "summary_%s.csv" % tag)
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("status", "ok") != "ok":
                    continue
                out[key][r["case"].replace("_nopose_recentered", "")] = float(r["psnr_mean"])
    p = os.path.join(ROOT, "fs_1b_224", "_summary.csv")
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("rc", "0") != "0":
                continue
            out["my1b"][r["case"].replace("_nopose_recentered", "")] = float(r["psnr_mean"])
    return out


def main() -> int:
    data = load()
    cs = set(data["hisi"]) & set(data["s1_p"]) & set(data["my1b"])
    cs = sorted(cs, key=case_no)
    if not cs:
        print("❌ 无交集 case")
        return 1
    print("对齐 %d 例" % len(cs))

    W, H = 1400, 620
    L, R, T, B = 86, 34, 54, 118
    cv = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(cv)
    f18, f15, f13 = font(18), font(15), font(13)

    d.text((L, 14), "Per-case PSNR @704x704 — input views, white bg, x = case index",
           fill=(26, 34, 48), font=f18)

    vals = [data[t][c] for t, _, _, _ in MODELS for c in cs]
    lo = math.floor((min(vals) - 1.0) / 2) * 2
    hi = math.ceil((max(vals) + 1.0) / 2) * 2

    def xy(i, v):
        x = L + i * (W - L - R) / max(len(cs) - 1, 1)
        y = T + (hi - v) / (hi - lo) * (H - T - B)
        return x, y

    for k in range(int(round((hi - lo) / 2)) + 1):
        v = lo + k * 2
        _, y = xy(0, v)
        d.line([(L, y), (W - R, y)], fill=(232, 236, 242))
        d.text((40, y - 8), "%.0f" % v, fill=(139, 151, 168), font=f13)

    for i, c in enumerate(cs):
        x, _ = xy(i, lo)
        d.line([(x, T), (x, H - B)], fill=(246, 248, 251))
        d.text((x - 8, H - B + 10), str(case_no(c)), fill=(139, 151, 168), font=f13)

    for t, _, col, (dash, shape) in MODELS:
        pts = [xy(i, data[t][c]) for i, c in enumerate(cs)]
        draw_polyline(d, pts, col, width=3, dash=dash)
        for p in pts:
            draw_marker(d, p[0], p[1], col, shape)

    for t, _, col, _ in MODELS:
        m = sum(data[t][c] for c in cs) / len(cs)
        _, y = xy(0, m)
        for x0 in range(L, W - R, 14):
            d.line([(x0, y), (min(x0 + 7, W - R), y)], fill=col, width=1)

    for j, (t, _, col, (dash, shape)) in enumerate(MODELS):
        m = sum(data[t][c] for c in cs) / len(cs)
        x0 = L + 6 + j * 330
        y0 = H - 41
        draw_polyline(d, [(x0, y0), (x0 + 34, y0)], col, width=3, dash=dash)
        draw_marker(d, x0 + 34, y0, col, shape, r=4.0)
        d.text((x0 + 44, H - 48), "%s mean %.2f" % (SHORT[t], m), fill=col, font=f15)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cv.save(OUT)
    print(OUT, cv.size)
    for t, lab, _, _ in MODELS:
        v = [data[t][c] for c in cs]
        print("  %-24s mean=%.4f  n=%d" % (lab, sum(v) / len(v), len(v)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

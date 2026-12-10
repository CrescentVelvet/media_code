#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""33 号：海思 / 官方 s1_p / 自训 1-b 的平均 PSNR 卡 + 逐样例折线（1920×1080 白底满版）。

复用 28 号的 font / header / footer / draw_marker / plot_curve，
不复制绘制实现（两套出图代码一定会漂移）。

配色：海思红 #D9534F、官方 s1_p 深蓝 #1E4FA8、自训 1-b 橙 #C2570A。
三条线同时用「颜色 + 线型 + 标记形状」区分。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

_f = import_module("28_make_threeway_figures")
font, header, footer = _f.font, _f.header, _f.footer
draw_marker, plot_curve = _f.draw_marker, _f.plot_curve
W, H, M = _f.W, _f.H, _f.M
INK, SUB, MUTED = _f.INK, _f.SUB, _f.MUTED
GRIDC, AXIS, BG = _f.GRIDC, _f.AXIS, _f.BG

C_HISI = (217, 83, 79)
C_S1P = (30, 79, 168)
C_MY = (194, 87, 10)


def load_csv(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return ([r["case"] for r in rows],
            [float(r["hisi"]) for r in rows],
            [float(r["s1_p"]) for r in rows],
            [float(r["my1b"]) for r in rows])


def fig_curve(cases, h, s, m, out, stats):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    header(d, "逐样例 PSNR：34 个真实拍摄场景",
           "统一 704×704 渲染 · 10 输入视角自一致 · 白底 alpha 合成 · 整图无 mask")

    px0, px1 = M + 90, W - M - 40
    py0, py1 = 200, H - 190
    vals = h + s + m
    ymin = float(int(min(vals) - 1.0))
    ymax = float(int(max(vals) + 1.5))

    def X(i):
        return px0 + (px1 - px0) * i / (len(cases) - 1)

    def Y(v):
        return py1 - (py1 - py0) * (v - ymin) / (ymax - ymin)

    step = 3 if (ymax - ymin) > 12 else 2
    v = ymin
    while v <= ymax:
        y = Y(v)
        d.line([px0, y, px1, y], fill=GRIDC, width=1)
        t = "%d" % v
        tw = d.textlength(t, font=font(20))
        d.text((px0 - tw - 16, y - 12), t, font=font(20), fill=MUTED)
        v += step
    d.text((px0 - 76, py0 - 44), "PSNR (dB)", font=font(20), fill=SUB)

    ah, as_, am = sum(h) / len(h), sum(s) / len(s), sum(m) / len(m)
    for avg, col in ((ah, C_HISI), (as_, C_S1P), (am, C_MY)):
        y = Y(avg)
        for sx in range(px0, px1, 14):
            d.line([sx, y, min(sx + 7, px1), y], fill=col, width=2)

    xs = [X(i) for i in range(len(cases))]
    plot_curve(canvas, d, xs, [Y(v) for v in h], C_HISI, "circle")
    plot_curve(canvas, d, xs, [Y(v) for v in s], C_S1P, "square")
    plot_curve(canvas, d, xs, [Y(v) for v in m], C_MY, "triangle", dash=True)

    for i, c in enumerate(cases):
        if i % 4 == 0 or i == len(cases) - 1:
            t = c.replace("case", "")
            tw = d.textlength(t, font=font(19))
            d.text((xs[i] - tw / 2, py1 + 14), t, font=font(19), fill=MUTED)
    d.text(((px0 + px1) / 2 - 40, py1 + 46), "case 编号（自然序）", font=font(20), fill=SUB)
    d.line([px0, py1, px1, py1], fill=AXIS, width=2)
    d.line([px0, py0, px0, py1], fill=AXIS, width=2)

    items = [(C_HISI, "circle", False, "海思竞品（704）  均值 %.2f" % ah),
             (C_S1P, "square", False, "官方 Stage-1 s1_p（224）  均值 %.2f" % as_),
             (C_MY, "triangle", True, "自训 1-b（224）  均值 %.2f" % am)]
    f_lg = font(19)
    lw = int(max(d.textlength(t, font=f_lg) for *_, t in items)) + 58 + 8
    lx = int(px1 - lw)
    ly = 152
    for i, (col, shp, dash, lbl) in enumerate(items):
        yy = ly + i * 32
        if dash:
            for sx in range(lx, lx + 46, 12):
                d.line([sx, yy, min(sx + 6, lx + 46), yy], fill=col, width=3)
        else:
            d.line([lx, yy, lx + 46, yy], fill=col, width=3)
        draw_marker(d, lx + 23, yy, shp, col, 5)
        d.text((lx + 58, yy - 11), lbl, font=f_lg, fill=INK)

    footer(d, "口径：输入分辨率各自原生（704 / 224 / 224），渲染统一 704×704；"
              "10 个输入视角自身整图 PSNR，alpha 合成白底，无 mask。")
    canvas.save(out, optimize=True)
    print("✅ %s" % out)
    return ah, as_, am


def fig_avg(ah, as_, am, out, stats):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    header(d, "平均 PSNR：自训 1-b 距官方 Stage-1 还差 4.16 dB",
           "34 个真实拍摄场景 · 统一 704×704 渲染 · 输入的 10 视角自一致 PSNR 取均值")

    cards = [
        ("海思竞品", "704 × 704", ah, C_HISI, (253, 242, 242), (245, 198, 198), "基线"),
        ("官方 Stage-1 s1_p", "224 × 224", as_, C_S1P, (240, 245, 252), (214, 220, 229),
         "比海思 %+.2f dB" % (as_ - ah)),
        ("自训 1-b（70K）", "224 × 224", am, C_MY, (254, 245, 236), (245, 214, 188),
         "比官方 %+.2f dB" % (am - as_)),
    ]
    cw, gap = 540, 46
    x0 = (W - (cw * 3 + gap * 2)) // 2
    top, ch = 226, 372
    for i, (name, res, val, col, bg, bd, note) in enumerate(cards):
        x = x0 + i * (cw + gap)
        d.rounded_rectangle([x, top, x + cw, top + ch], radius=14,
                            fill=bg, outline=bd, width=2)
        d.text((x + 40, top + 38), name, font=font(30, True), fill=col)
        d.text((x + 40, top + 86), "输入 %s" % res, font=font(22), fill=SUB)
        vs = "%.2f" % val
        d.text((x + 40, top + 140), vs, font=font(120, True), fill=col)
        tw = d.textlength(vs, font=font(120, True))
        d.text((x + 44 + tw, top + 208), "dB", font=font(34), fill=col)
        d.text((x + 40, top + 306), note, font=font(26, True), fill=col)

    y = 656
    d.line([M, y, W - M, y], fill=AXIS, width=2)
    p = stats["pairs"]
    rows = [("自训 1-b vs 官方 s1_p", "%+.2f dB" % p["my1b_vs_s1p"]["mean_diff"],
             "%d / %d 例胜" % (p["my1b_vs_s1p"]["wins"], p["my1b_vs_s1p"]["n"]), C_MY),
            ("自训 1-b vs 海思", "%+.2f dB" % p["my1b_vs_hisi"]["mean_diff"],
             "%d / %d 例胜" % (p["my1b_vs_hisi"]["wins"], p["my1b_vs_hisi"]["n"]), C_HISI),
            ("官方 s1_p vs 海思", "%+.2f dB" % p["s1p_vs_hisi"]["mean_diff"],
             "%d / %d 例胜" % (p["s1p_vs_hisi"]["wins"], p["s1p_vs_hisi"]["n"]), C_S1P)]
    sw = (W - M * 2) // 3
    for i, (lbl, val, sub, col) in enumerate(rows):
        x = M + i * sw
        d.text((x, y + 34), lbl, font=font(24), fill=SUB)
        d.text((x, y + 74), val, font=font(56, True), fill=col)
        d.text((x, y + 146), sub, font=font(22), fill=MUTED)

    footer(d, "注：自训 1-b 与官方 s1_p 输入分辨率同为 224²、渲染同为 704²，"
              "差值可直接归因于权重；自训取 70K（1-b 的 PSNR 峰值档）。")
    canvas.save(out, optimize=True)
    print("✅ %s" % out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.stats, encoding="utf-8") as f:
        stats = json.load(f)
    cases, h, s, m = load_csv(a.csv)
    ah, as_, am = fig_curve(cases, h, s, m,
                           os.path.join(a.out_dir, "threeway_1b_curve.png"), stats)
    fig_avg(ah, as_, am, os.path.join(a.out_dir, "threeway_1b_avg.png"), stats)
    print("\n均值：海思 %.4f | s1_p %.4f | my1b %.4f" % (ah, as_, am))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

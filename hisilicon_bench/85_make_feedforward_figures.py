#!/usr/bin/env python3
"""85_make_feedforward_figures.py — 前馈式测试用例（B000 / B003 / B006 三方）的配图。

出两张 1920×1080 整页图（与前面几份对比 PPT 同风格）：
  ff_avg.png    平均 PSNR 卡片（3 臂 + 物体/人像分 split 差值）
  ff_curve.png  52 例逐例 PSNR 折线（物体 14 例 | 人像 38 例）
数据：PSNR_PER_CASE.csv（`D:\dataset\实验结果\前馈式测试用例-B000-B003-B006-三方评测`）
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import statistics as st
from PIL import Image, ImageDraw, ImageFont

W, H, M = 1920, 1080, 64
C_HISI = (217, 83, 79)
C_B3 = (142, 68, 173)
C_B6 = (20, 160, 170)
INK, SUB, MUTED = (26, 34, 48), (74, 85, 104), (139, 151, 168)
GRIDC, AXIS, BG = (232, 236, 242), (200, 208, 220), (255, 255, 255)
ARMS = [("B000", C_HISI, "circle", "solid", "B000 海思竞品（704）"),
        ("B003", C_B3, "triangle", "dash", "B003 448² p8/gpp64（80K）"),
        ("B006", C_B6, "square", "dashdot", "B006 768² p8/gpp16（28K）")]


def font(size, bold=False):
    cands = []
    if bold:
        cands += [("/mnt/c/Windows/Fonts/msyhbd.ttc", 0), ("C:/Windows/Fonts/msyhbd.ttc", 0)]
    cands += [("/mnt/c/Windows/Fonts/msyh.ttc", 0), ("C:/Windows/Fonts/msyh.ttc", 0),
              ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0)]
    for p, idx in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size, index=idx)
            except OSError:
                pass
    return ImageFont.load_default()


def header(d, title, subtitle):
    d.rectangle([M, 40, M + 8, 92], fill=C_HISI)
    d.text((M + 28, 34), title, font=font(42, True), fill=INK)
    d.text((M + 28, 88), subtitle, font=font(22), fill=SUB)


def footer(d, text):
    lines = text.split("\n")
    d.line([M, H - 76 - 26 * (len(lines) - 1), W - M, H - 76 - 26 * (len(lines) - 1)], fill=AXIS, width=1)
    for i, ln in enumerate(lines):
        d.text((M, H - 58 - 26 * (len(lines) - 1) + 26 * i), ln, font=font(18), fill=MUTED)


def draw_marker(d, x, y, shape, col, r):
    if shape == "circle":
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    elif shape == "square":
        d.rectangle([x - r, y - r, x + r, y + r], fill=col)
    elif shape == "triangle":
        d.polygon([(x, y - r - 1), (x - r - 1, y + r), (x + r + 1, y + r)], fill=col)


def _dash(style):
    return {"solid": (99, 0), "dash": (10.0, 6.0), "dashdot": (10.0, 5.0)}[style]


def plot_curve(canvas, d, xs, ys, col, shape, style):
    if style == "solid":
        d.line(list(zip(xs, ys)), fill=col, width=3)
    else:
        on, off = _dash(style)
        period = (on + off + 2.0 + off) if style == "dashdot" else (on + off)
        for i in range(len(xs) - 1):
            x0, y0, x1, y1 = xs[i], ys[i], xs[i + 1], ys[i + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg <= 0:
                continue
            s, phase = 0.0, 0.0
            while s < seg:
                p0 = phase % period
                ink = p0 < on or (style == "dashdot" and on + off <= p0 < on + off + 2.0)
                step = min(2.0, seg - s)
                if ink:
                    t0, t1 = s / seg, (s + step) / seg
                    d.line([(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0),
                            (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)], fill=col, width=3)
                s += step
                phase += step
    for x, y in zip(xs, ys):
        draw_marker(d, x, y, shape, col, 5)
        draw_marker(d, x, y, shape, BG, 2)


def load(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    cases = sorted({(r["split"], r["case_id"]) for r in rows},
                   key=lambda x: (0 if x[0] == "object" else 1, int(x[1][4:])))
    d = {(r["split"], r["case_id"], r["model"]): float(r["psnr_704"]) for r in rows}
    flags = {(r["split"], r["case_id"]): r.get("source_flags", "") for r in rows}
    return cases, d, flags


def fig_curve(cases, d, out):
    canvas = Image.new("RGB", (W, H), BG); dr = ImageDraw.Draw(canvas)
    header(dr, "逐样例 PSNR：前馈式测试 52 例（物体 14 · 人像 38）",
           "统一 704×704 渲染 · 输入 10 视角自一致 PSNR · 折线越靠上越好")
    px0, px1, py0, py1 = M + 90, W - M - 40, 220, H - 200
    allv = [d[c + (a[0],)] for c in cases for a in ARMS]
    ymin = math.floor(min(allv) / 3.0) * 3.0
    ymax = math.ceil(max(allv) / 3.0) * 3.0
    ymax = max(ymax, ymin + 12.0)
    X = lambda i: px0 + (px1 - px0) * i / (len(cases) - 1)
    Y = lambda v: py1 - (py1 - py0) * (v - ymin) / (ymax - ymin)
    v = int(math.ceil(ymin / 3.0)) * 3
    while v <= ymax:
        y = Y(v)
        dr.line([px0, y, px1, y], fill=GRIDC, width=1)
        tw = dr.textlength(str(v), font=font(20))
        dr.text((px0 - tw - 16, y - 12), str(v), font=font(20), fill=MUTED)
        v += 3
    dr.text((px0 - 76, py0 - 44), "PSNR (dB)", font=font(20), fill=SUB)
    # split 分隔线
    n_obj = sum(1 for c in cases if c[0] == "object")
    xdiv = (X(n_obj - 1) + X(n_obj)) / 2
    for yy in range(py0, py1, 12):
        dr.line([xdiv, yy, xdiv, min(yy + 6, py1)], fill=AXIS, width=2)
    mid_o = (X(0) + X(n_obj - 1)) / 2
    mid_p = (X(n_obj) + X(len(cases) - 1)) / 2
    dr.text((mid_o - 60, py0 - 44), "物体 14 例", font=font(22, True), fill=SUB)
    dr.text((mid_p - 60, py0 - 44), "人像 38 例", font=font(22, True), fill=SUB)
    # 均值虚线
    avgs = {a[0]: st.mean(d[c + (a[0],)] for c in cases) for a in ARMS}
    for a in ARMS:
        y = Y(avgs[a[0]])
        for sx in range(px0, px1, 14):
            dr.line([sx, y, min(sx + 7, px1), y], fill=a[1], width=2)
    xs = [X(i) for i in range(len(cases))]
    for a in ARMS:
        plot_curve(canvas, dr, xs, [Y(d[c + (a[0],)]) for c in cases], a[1], a[2], a[3])
    for i, c in enumerate(cases):
        k = int(c[1][4:])
        if (c[0] == "object" and (k <= 3 or k % 2 == 0 or k == 14)) or (c[0] == "portrait" and k % 4 == 0):
            t = f"O{k}" if c[0] == "object" else f"P{k}"
            tw = dr.textlength(t, font=font(17))
            dr.text((xs[i] - tw / 2, py1 + 12), t, font=font(17), fill=MUTED)
    dr.text(((px0 + px1) / 2 - 110, py1 + 44), "O = 物体 case · P = 人像 case（自然序）", font=font(18), fill=SUB)
    dr.line([px0, py1, px1, py1], fill=AXIS, width=2)
    dr.line([px0, py0, px0, py1], fill=AXIS, width=2)
    # 图例
    items = [(a, f"{a[4]}  均值 {avgs[a[0]]:.2f}") for a in ARMS]
    f_lg = font(20)
    lw = int(max(dr.textlength(t, font=f_lg) for _, t in items)) + 70
    lx, ly = int(px1 - lw), 140
    for i, (a, lbl) in enumerate(items):
        yy = ly + i * 32
        dr.line([lx, yy, lx + 46, yy], fill=a[1], width=3)
        draw_marker(dr, lx + 23, yy, a[2], a[1], 5)
        dr.text((lx + 58, yy - 12), lbl, font=f_lg, fill=INK)
    footer(dr, "口径：前馈式测试用例（物体 14 + 人像 38）· 每例 10 个输入视角 · 704×704 整图 PSNR（无 mask，白底 alpha 合成）。\n"
               "B000 用输出 PLY + cameras.json 走 common gsplat；B003 / B006 用 72 号原生推理渲染口径。O6 / O11 源数据带「不可用 / 非正式」标记。")
    canvas.save(out, optimize=True); print(f"✅ {out}")


def fig_avg(cases, d, out):
    canvas = Image.new("RGB", (W, H), BG); dr = ImageDraw.Draw(canvas)
    m = {a[0]: st.mean(d[c + (a[0],)] for c in cases) for a in ARMS}
    mo = {a[0]: st.mean(d[c + (a[0],)] for c in cases if c[0] == "object") for a in ARMS}
    mp = {a[0]: st.mean(d[c + (a[0],)] for c in cases if c[0] == "portrait") for a in ARMS}
    header(dr, f"平均 PSNR：B006 比 B003 {m['B006'] - m['B003']:+.2f} dB（52/52 胜），距 B000 {m['B006'] - m['B000']:+.2f} dB",
           "前馈式测试 52 例（物体 14 + 人像 38）· 统一 704×704 渲染 · 输入 10 视角自一致 PSNR")
    cw, gap = 420, 40
    x0 = (W - (cw * 3 + gap * 2)) // 2
    top, ch = 220, 380
    meta = {"B000": ("B000 海思竞品", "704² · 竞品 stage1", "1,240,064 高斯", C_HISI, (253, 242, 242), (245, 198, 198)),
            "B003": ("B003 448 消融", "448² · p8/gpp64 · 2/4/8 层", "2,007,040 高斯 · 80K", C_B3, (246, 241, 251), (221, 206, 236)),
            "B006": ("B006 768 消融", "768² · p8/gpp16 · 2/4/8 层", "1,474,560 高斯 · 28K", C_B6, (232, 248, 249), (190, 228, 230))}
    for i, k in enumerate(("B000", "B003", "B006")):
        name, res, ng, col, bg, bd = meta[k]
        x = x0 + i * (cw + gap)
        dr.rounded_rectangle([x, top, x + cw, top + ch], radius=16, fill=bg, outline=bd, width=2)
        dr.text((x + 22, top + 28), name, font=font(26, True), fill=col)
        dr.text((x + 22, top + 70), res, font=font(19), fill=SUB)
        dr.text((x + 22, top + 100), ng, font=font(18), fill=MUTED)
        vs = f"{m[k]:.2f}"
        dr.text((x + 22, top + 150), vs, font=font(92, True), fill=col)
        tw = dr.textlength(vs, font=font(92, True))
        dr.text((x + 30 + tw, top + 206), "dB", font=font(26), fill=col)
        note = ("基线" if k == "B000" else (f"比 B000 {m[k] - m['B000']:+.2f} dB" if k == "B003" else f"比 B003 {m[k] - m['B003']:+.2f} dB · 比 B000 {m[k] - m['B000']:+.2f} dB"))
        dr.text((x + 22, top + 320), note, font=font(19, True), fill=col)
    # 分 split 三条
    y = 660
    dr.line([M, y, W - M, y], fill=AXIS, width=2)
    blocks = [("物体 14 例", mo, C_B3), ("人像 38 例", mp, C_B6), ("全体 52 例", m, C_HISI)]
    sw = (W - M * 2) // 3
    for i, (lbl, mm, col) in enumerate(blocks):
        x = M + i * sw
        dr.text((x, y + 28), lbl, font=font(26), fill=SUB)
        dr.text((x, y + 70), "B000", font=font(30), fill=C_HISI)
        dr.text((x + 110, y + 66), f"{mm['B000']:.2f}", font=font(44, True), fill=C_HISI)
        dr.text((x + 280, y + 70), "B006", font=font(30), fill=C_B6)
        dr.text((x + 390, y + 66), f"{mm['B006']:.2f}", font=font(44, True), fill=C_B6)
        dr.text((x, y + 142), f"B003 {mm['B003']:.2f}   ·   B006−B003 {mm['B006'] - mm['B003']:+.2f}   ·   B006−B000 {mm['B006'] - mm['B000']:+.2f}", font=font(21), fill=SUB)
    footer(dr, "口径：输入分辨率各自原生（704 / 448 / 768），渲染统一 704×704；10 输入视角自一致整图 PSNR，白底 alpha 合成。\n"
               "B000 = 海思竞品（输出 PLY + cameras.json，common gsplat）；B003 = 448²/p8/gpp64 80K；B006 = 768²/p8/gpp16 28K。")
    canvas.save(out, optimize=True); print(f"✅ {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=r"D:/dataset/实验结果/前馈式测试用例-B000-B003-B006-三方评测/PSNR_PER_CASE.csv")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cases, d, _ = load(a.csv)
    fig_curve(cases, d, os.path.join(a.out_dir, "ff_curve.png"))
    fig_avg(cases, d, os.path.join(a.out_dir, "ff_avg.png"))


if __name__ == "__main__":
    main()
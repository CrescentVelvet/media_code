#!/usr/bin/env python3
"""三方逐样例 PSNR 折线图（34 case）+ 平均 PSNR 柱状图，供 PPT 整页插图。

按 figkit/SPEC.md：1920×1080 白底满版、M=64 边距、微软雅黑。

三条线必须**同时**用颜色 + 线型 + 标记形状区分（蓝/绿/红在 CIELAB 上不够分）：
  海思     红 #D9534F  实线  圆点
  原版224  蓝 #1E4FA8  实线  方点
  448增训  绿 #1E965A  长虚线 三角

用法：
    python 28_make_threeway_figures.py --csv threeway.csv --out-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import os

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
M = 64

C_HISI = (217, 83, 79)
C_224 = (30, 79, 168)
C_448 = (30, 150, 90)
INK = (26, 34, 48)
SUB = (74, 85, 104)
MUTED = (139, 151, 168)
GRIDC = (232, 236, 242)
AXIS = (200, 208, 220)
BG = (255, 255, 255)


def font(size, bold=False):
    """WSL 无中文字体，借 Windows msyh。"""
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
                continue
    return ImageFont.load_default()


def load_csv(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return ([r["case"] for r in rows],
            [float(r["hisi"]) for r in rows],
            [float(r["fs224"]) for r in rows],
            [float(r["fs448"]) for r in rows])


def header(d, title, subtitle):
    d.rectangle([M, 40, M + 8, 92], fill=C_224)
    d.text((M + 28, 34), title, font=font(42, True), fill=INK)
    d.text((M + 28, 88), subtitle, font=font(22), fill=SUB)
    d.line([M, 132, W - M, 132], fill=AXIS, width=2)


def footer(d, text):
    d.text((M, H - 44), text, font=font(17), fill=MUTED)


def draw_marker(d, x, y, shape, color, r=6):
    if shape == "circle":
        d.ellipse([x - r, y - r, x + r, y + r], fill=color)
    elif shape == "square":
        d.rectangle([x - r + 1, y - r + 1, x + r - 1, y + r - 1], fill=color)
    else:  # triangle
        d.polygon([(x, y - r - 1), (x - r, y + r - 1), (x + r, y + r - 1)], fill=color)


def plot_curve(canvas, d, xs, ys, color, shape, dash=False):
    """折线 + 标记。dash=True 走**长虚线**：每段按总长比例切成 长通 / 短断。

    早期实现把每段切成 10 份按 k%10 取通断，段一多就地出现密集碎点，
    远看像「线断了」。改成按段长算周期（通 22px / 断 12px），跨段连续。
    """
    pts = list(zip(xs, ys))
    if not dash:
        for i in range(len(pts) - 1):
            d.line([pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]], fill=color, width=3)
    else:
        on, off = 22.0, 12.0
        period = on + off
        phase = 0.0
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            seg = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1e-9)
            t = 0.0
            while t < seg:
                p0 = phase % period
                remain = (on - p0) if p0 < on else (period - p0)
                step = min(remain, seg - t)
                if p0 < on:
                    ax = x0 + (x1 - x0) * (t / seg)
                    ay = y0 + (y1 - y0) * (t / seg)
                    bx = x0 + (x1 - x0) * ((t + step) / seg)
                    by = y0 + (y1 - y0) * ((t + step) / seg)
                    d.line([ax, ay, bx, by], fill=color, width=3)
                t += step
                phase += step
    for x, y in pts:
        draw_marker(d, x, y, shape, color)


def fig_curve(cases, h, f2, f4, out):
    """逐样例折线图。x=case 自然序，y=PSNR。"""
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    header(d, "逐样例 PSNR：34 个真实拍摄场景",
           "统一 704×704 渲染 · 10 输入视角自一致 · 取值范围 16–31 dB")

    px0, px1 = M + 90, W - M - 40
    py0, py1 = 200, H - 190
    ymin, ymax = 16.0, 31.5

    def X(i):
        return px0 + (px1 - px0) * i / (len(cases) - 1)

    def Y(v):
        return py1 - (py1 - py0) * (v - ymin) / (ymax - ymin)

    # 横向网格 + y 轴刻度
    for v in range(16, 32, 3):
        y = Y(v)
        d.line([px0, y, px1, y], fill=GRIDC, width=1)
        t = f"{v}"
        tw = d.textlength(t, font=font(20))
        d.text((px0 - tw - 16, y - 12), t, font=font(20), fill=MUTED)
    d.text((px0 - 76, py0 - 44), "PSNR (dB)", font=font(20), fill=SUB)

    # 平均线（三条虚线参考）
    avg_h = sum(h) / len(h)
    avg_2 = sum(f2) / len(f2)
    avg_4 = sum(f4) / len(f4)
    for avg, col, lbl in ((avg_h, C_HISI, f"海思 {avg_h:.2f}"),
                          (avg_4, C_448, f"448 {avg_4:.2f}"),
                          (avg_2, C_224, f"224 {avg_2:.2f}")):
        y = Y(avg)
        for sx in range(px0, px1, 14):
            d.line([sx, y, min(sx + 7, px1), y], fill=col, width=2)

    xs = [X(i) for i in range(len(cases))]
    plot_curve(canvas, d, xs, [Y(v) for v in h], C_HISI, "circle")
    plot_curve(canvas, d, xs, [Y(v) for v in f2], C_224, "square")
    plot_curve(canvas, d, xs, [Y(v) for v in f4], C_448, "triangle", dash=True)

    # x 轴标签：每 4 个标一次，避免挤
    for i, c in enumerate(cases):
        if i % 4 == 0 or i == len(cases) - 1:
            t = c.replace("case", "")
            tw = d.textlength(t, font=font(19))
            d.text((xs[i] - tw / 2, py1 + 14), t, font=font(19), fill=MUTED)
    d.text(((px0 + px1) / 2 - 40, py1 + 46), "case 编号（自然序）", font=font(20), fill=SUB)
    d.line([px0, py1, px1, py1], fill=AXIS, width=2)
    d.line([px0, py0, px0, py1], fill=AXIS, width=2)

    # 图例（右上，带均值）。必须留够右边距，否则「均值 23.78」会被画布截断
    items = [(C_HISI, "circle", False, f"海思竞品（704）  均值 {avg_h:.2f}"),
             (C_224, "square", False, f"FineSplat 原版（224）  均值 {avg_2:.2f}"),
             (C_448, "triangle", True, f"FineSplat-448 增训（448）  均值 {avg_4:.2f}")]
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

    footer(d, "口径：PLY 的 SH 系数为原始形式、opacity 为普通 logit、alpha 合成白底、整图 PSNR 无 mask。"
              "三模型输入分辨率各自原生（704 / 224 / 448），渲染统一 704。")
    canvas.save(out, optimize=True)
    print(f"✅ {out}")
    return avg_h, avg_2, avg_4


def fig_avg(avg_h, avg_2, avg_4, out):
    """平均 PSNR 主视觉：三张大数字卡 + 差值说明。"""
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    header(d, "平均 PSNR：448 增训把原版拉近海思 1.7 dB",
           "34 个真实拍摄场景 · 统一 704×704 渲染 · 输入的 10 视角自一致 PSNR 取均值")

    cards = [
        ("海思竞品", "704 × 704", avg_h, C_HISI, (253, 242, 242), (245, 198, 198), "基线"),
        ("FineSplat 原版", "224 × 224", avg_2, C_224, (240, 245, 252), (214, 220, 229),
         f"比海思 {avg_2 - avg_h:+.2f} dB"),
        ("FineSplat-448 增训", "448 × 448", avg_4, C_448, (239, 248, 242), (201, 230, 212),
         f"比原版 {avg_4 - avg_2:+.2f} dB"),
    ]
    cw, gap = 540, 46
    x0 = (W - (cw * 3 + gap * 2)) // 2
    top, ch = 226, 372
    for i, (name, res, val, col, bg, bd, note) in enumerate(cards):
        x = x0 + i * (cw + gap)
        d.rounded_rectangle([x, top, x + cw, top + ch], radius=14, fill=bg, outline=bd, width=2)
        d.text((x + 40, top + 38), name, font=font(30, True), fill=col)
        d.text((x + 40, top + 86), f"输入 {res}", font=font(22), fill=SUB)
        vs = f"{val:.2f}"
        d.text((x + 40, top + 140), vs, font=font(120, True), fill=col)
        tw = d.textlength(vs, font=font(120, True))
        d.text((x + 44 + tw, top + 208), "dB", font=font(34), fill=col)
        d.text((x + 40, top + 306), note, font=font(26, True), fill=col)

    # 底部差值条
    y = 656
    d.line([M, y, W - M, y], fill=AXIS, width=2)
    stats = [
        ("448 vs 原版", f"{avg_4 - avg_2:+.2f} dB", "32 / 34 例胜", C_448),
        ("448 vs 海思", f"{avg_4 - avg_h:+.2f} dB", "2 / 34 例胜", C_HISI),
        ("原版 vs 海思", f"{avg_2 - avg_h:+.2f} dB", "3 / 34 例胜", C_224),
    ]
    sw = (W - M * 2) // 3
    for i, (lbl, val, sub, col) in enumerate(stats):
        x = M + i * sw
        d.text((x, y + 34), lbl, font=font(24), fill=SUB)
        d.text((x, y + 74), val, font=font(56, True), fill=col)
        d.text((x, y + 146), sub, font=font(22), fill=MUTED)

    footer(d, "注：448 的高斯数为 501,760，恰为原版 125,440 的 4 倍 —— 448² 的 patch 数是 224² 的 4 倍，"
              "不是额外加密，而是分辨率的必然结果。")
    canvas.save(out, optimize=True)
    print(f"✅ {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cases, h, f2, f4 = load_csv(args.csv)
    ah, a2, a4 = fig_curve(cases, h, f2, f4, os.path.join(args.out_dir, "threeway_curve.png"))
    fig_avg(ah, a2, a4, os.path.join(args.out_dir, "threeway_avg.png"))
    print(f"\n均值：海思 {ah:.4f} | 224 {a2:.4f} | 448 {a4:.4f}")
    print(f"448-224 {a4-a2:+.4f} | 448-hisi {a4-ah:+.4f}")


if __name__ == "__main__":
    main()

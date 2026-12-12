#!/usr/bin/env python3
"""四方逐样例 PSNR 折线图 + 平均 PSNR 卡片图（供 PPT 整页插图）。

按 figkit/SPEC.md：1920×1080 白底满版、M=64 边距、微软雅黑。

四条线必须**同时**用颜色 + 线型 + 标记形状区分（4 条线只靠颜色不够分）：
  海思       红 #D9534F  实线      圆点
  原版224    蓝 #1E4FA8  实线      方点
  448增训    绿 #1E965A  长虚线    三角
  896增训    橙 #C77C1E  点划线    菱形   ← 新增，与绿/红在色相上都拉开

⚠️ 600dpi 打印下绿与橙可分辨，但投影仪暖色偏黄；故 896 用点划线 + 菱形双保险。

用法：
    python 39_make_fourway_figures.py --csv fourway.csv --out-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import math
import os

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
M = 64

C_HISI = (217, 83, 79)
C_224 = (30, 79, 168)
C_448 = (30, 150, 90)
C_896 = (199, 124, 30)
INK = (26, 34, 48)
SUB = (74, 85, 104)
MUTED = (139, 151, 168)
GRIDC = (232, 236, 242)
AXIS = (200, 208, 220)
BG = (255, 255, 255)

ARMS = [
    ("hisi", C_HISI, "circle", "solid", "海思竞品（704）"),
    ("fs224", C_224, "square", "solid", "FineSplat 原版（224）"),
    ("fs448", C_448, "triangle", "dash", "FineSplat-448 增训（448）"),
    ("b002", C_896, "diamond", "dashdot", "FineSplat-896 增训（896）"),
]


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
    cases = [r["case"] for r in rows]
    series = {k: [float(r[k]) for r in rows] for k, *_ in ARMS}
    return cases, series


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
    elif shape == "triangle":
        d.polygon([(x, y - r - 1), (x - r, y + r - 1), (x + r, y + r - 1)], fill=color)
    else:  # diamond
        d.polygon([(x, y - r - 1), (x + r, y), (x, y + r + 1), (x - r, y)], fill=color)


def _dash_runs(style):
    """返回 (通, 断) 像素周期。点划线用 通长 + 短断 + 点 + 短断 的三段式。"""
    return {"dash": (22.0, 12.0), "dashdot": (22.0, 9.0)}[style]


def plot_curve(canvas, d, xs, ys, color, shape, style="solid"):
    """折线 + 标记。

    早期实现把每段切成 10 份按 k%10 取通断，段一多就出现密集碎点（远看像线断了）。
    现在按**段长**算周期，跨段连续。dashdot 额外在长划之后插一个 2px 的点。
    """
    pts = list(zip(xs, ys))
    if style == "solid":
        for i in range(len(pts) - 1):
            d.line([pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]], fill=color, width=3)
    else:
        on, off = _dash_runs(style)
        # dashdot 的周期 = 长划 + 断 + 点 + 断
        period = (on + off + 2.0 + off) if style == "dashdot" else (on + off)
        phase = 0.0
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            seg = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1e-9)
            t = 0.0
            while t < seg:
                p0 = phase % period
                if style == "dashdot":
                    if p0 < on:
                        ink, remain = True, on - p0
                    elif p0 < on + off:
                        ink, remain = False, on + off - p0
                    elif p0 < on + off + 2.0:
                        ink, remain = True, on + off + 2.0 - p0
                    else:
                        ink, remain = False, period - p0
                else:
                    ink = p0 < on
                    remain = (on - p0) if ink else (period - p0)
                step = min(remain, seg - t)
                if ink:
                    ax = x0 + (x1 - x0) * (t / seg)
                    ay = y0 + (y1 - y0) * (t / seg)
                    bx = x0 + (x1 - x0) * ((t + step) / seg)
                    by = y0 + (y1 - y0) * ((t + step) / seg)
                    d.line([ax, ay, bx, by], fill=color, width=3)
                t += step
                phase += step
    for x, y in pts:
        draw_marker(d, x, y, shape, color)


def fig_curve(cases, series, out):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    header(d, "逐样例 PSNR：34 个真实拍摄场景（四方对比）",
           "统一 704×704 渲染 · 10 输入视角自一致 · 输入分辨率各自原生 704/224/448/896")

    px0, px1 = M + 90, W - M - 40
    py0, py1 = 210, H - 190
    # y 轴上下界按数据现算，不要写死：896 增训在 case31 掉到 15.54，
    # 沿用旧的三方版 ymin=16 会把该点压到轴线以下（画到画布外，视觉上"数据消失"）。
    allv = [v for k, *_ in ARMS for v in series[k]]
    # 轴界取 3 dB 整数格：容不下最低点（case31 的 896 = 15.54）就会把点画到轴线外
    ymin = math.floor(min(allv) / 3.0) * 3.0
    ymax = math.ceil(max(allv) / 3.0) * 3.0
    ymax = max(ymax, ymin + 12.0)          # 至少 4 格，别让曲线顶满

    def X(i):
        return px0 + (px1 - px0) * i / (len(cases) - 1)

    def Y(v):
        return py1 - (py1 - py0) * (v - ymin) / (ymax - ymin)

    # 横向网格 + y 轴刻度：从 ymin 起每 3 dB 一格，边界值取整到 3 的倍数
    v = int(math.ceil(ymin / 3.0)) * 3
    while v <= ymax:
        y = Y(v)
        d.line([px0, y, px1, y], fill=GRIDC, width=1)
        t = f"{v}"
        tw = d.textlength(t, font=font(20))
        d.text((px0 - tw - 16, y - 12), t, font=font(20), fill=MUTED)
        v += 3
    d.text((px0 - 76, py0 - 44), "PSNR (dB)", font=font(20), fill=SUB)

    # 四条均值参考线
    avgs = {k: sum(v) / len(v) for k, v in series.items()}
    for k, col, _s, _st, _lbl in ARMS:
        y = Y(avgs[k])
        for sx in range(px0, px1, 14):
            d.line([sx, y, min(sx + 7, px1), y], fill=col, width=2)

    xs = [X(i) for i in range(len(cases))]
    for k, col, shp, st, _lbl in ARMS:
        plot_curve(canvas, d, xs, [Y(v) for v in series[k]], col, shp, st)

    for i, c in enumerate(cases):
        if i % 4 == 0 or i == len(cases) - 1:
            t = c.replace("case", "")
            tw = d.textlength(t, font=font(19))
            d.text((xs[i] - tw / 2, py1 + 14), t, font=font(19), fill=MUTED)
    d.text(((px0 + px1) / 2 - 40, py1 + 46), "case 编号（自然序）", font=font(20), fill=SUB)
    d.line([px0, py1, px1, py1], fill=AXIS, width=2)
    d.line([px0, py0, px0, py1], fill=AXIS, width=2)

    # 图例（右上带均值）。宽度按文字实测反解，避免「均值 23.78」被画布截断
    items = [(k, col, shp, st, f"{lbl}  均值 {avgs[k]:.2f}") for k, col, shp, st, lbl in ARMS]
    f_lg = font(19)
    lw = int(max(d.textlength(t, font=f_lg) for *_, t in items)) + 58 + 10
    lx = int(px1 - lw)
    ly = 148
    for i, (k, col, shp, st, lbl) in enumerate(items):
        yy = ly + i * 30
        if st == "solid":
            d.line([lx, yy, lx + 46, yy], fill=col, width=3)
        else:
            on, off = _dash_runs(st)
            period = (on + off + 2.0 + off) if st == "dashdot" else (on + off)
            sx, phase = lx, 0.0
            while sx < lx + 46:
                p0 = phase % period
                ink = p0 < on or (st == "dashdot" and on + off <= p0 < on + off + 2.0)
                step = min(3.0, lx + 46 - sx)
                if ink:
                    d.line([sx, yy, sx + step, yy], fill=col, width=3)
                sx += step
                phase += step
        draw_marker(d, lx + 23, yy, shp, col, 5)
        d.text((lx + 58, yy - 11), lbl, font=f_lg, fill=INK)

    footer(d, "口径：PLY 的 SH 系数为原始形式、opacity 为普通 logit、alpha 合成白底、整图 PSNR 无 mask。"
              "输入分辨率各自原生（704/224/448/896），渲染统一 704。高斯数 125,440×(res/224)²，是 patch 数的必然结果。")
    canvas.save(out, optimize=True)
    print(f"✅ {out}")
    return avgs


def fig_avg(avgs, out):
    """平均 PSNR 主视觉：四张大数字卡 + 差值条。"""
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    header(d, "平均 PSNR：896 增训再上一层，仍未追平海思",
           "34 个真实拍摄场景 · 统一 704×704 渲染 · 输入 10 视角自一致 PSNR 取均值")

    cards = [
        ("海思竞品", "704 × 704", "1,240,064 高斯", avgs["hisi"], C_HISI,
         (253, 242, 242), (245, 198, 198), "基线"),
        ("FineSplat 原版", "224 × 224", "125,440 高斯", avgs["fs224"], C_224,
         (240, 245, 252), (214, 220, 229), f"比海思 {avgs['fs224'] - avgs['hisi']:+.2f} dB"),
        ("FineSplat-448 增训", "448 × 448", "501,760 高斯", avgs["fs448"], C_448,
         (239, 248, 242), (201, 230, 212), f"比原版 {avgs['fs448'] - avgs['fs224']:+.2f} dB"),
        ("FineSplat-896 增训", "896 × 896", "2,007,040 高斯", avgs["b002"], C_896,
         (253, 246, 235), (238, 213, 178), f"比 448 {avgs['b002'] - avgs['fs448']:+.2f} dB"),
    ]
    cw, gap = 424, 32
    x0 = (W - (cw * 4 + gap * 3)) // 2
    top, ch = 210, 396
    for i, (name, res, ng, val, col, bg, bd, note) in enumerate(cards):
        x = x0 + i * (cw + gap)
        d.rounded_rectangle([x, top, x + cw, top + ch], radius=14, fill=bg, outline=bd, width=2)
        d.text((x + 28, top + 34), name, font=font(26, True), fill=col)
        d.text((x + 28, top + 78), f"输入 {res}", font=font(21), fill=SUB)
        d.text((x + 28, top + 108), ng, font=font(18), fill=MUTED)
        vs = f"{val:.2f}"
        d.text((x + 28, top + 152), vs, font=font(104, True), fill=col)
        tw = d.textlength(vs, font=font(104, True))
        d.text((x + 32 + tw, top + 212), "dB", font=font(30), fill=col)
        d.text((x + 28, top + 322), note, font=font(24, True), fill=col)

    y = 690
    d.line([M, y, W - M, y], fill=AXIS, width=2)
    n = avgs.get("_n", 34)
    stats = [
        ("896 vs 448", f"{avgs['b002'] - avgs['fs448']:+.2f} dB", "同族增训的净增益", C_896),
        ("896 vs 原版", f"{avgs['b002'] - avgs['fs224']:+.2f} dB", "相对 224 的累计提升", C_224),
        ("896 vs 海思", f"{avgs['b002'] - avgs['hisi']:+.2f} dB", "与竞品的剩余差距", C_HISI),
    ]
    sw = (W - M * 2) // 3
    for i, (lbl, val, sub, col) in enumerate(stats):
        x = M + i * sw
        d.text((x, y + 36), lbl, font=font(25), fill=SUB)
        d.text((x, y + 78), val, font=font(58, True), fill=col)
        d.text((x, y + 152), sub, font=font(22), fill=MUTED)

    footer(d, "注：高斯数严格等于 125,440×(res/224)² —— 224→125,440、448→501,760、896→2,007,040。"
              "这是 patch 网格随分辨率平方增长的必然结果，不是额外加密。")
    canvas.save(out, optimize=True)
    print(f"✅ {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cases, series = load_csv(args.csv)
    avgs = fig_curve(cases, series, os.path.join(args.out_dir, "fourway_curve.png"))
    fig_avg(avgs, os.path.join(args.out_dir, "fourway_avg.png"))
    print(f"\n均值：海思 {avgs['hisi']:.4f} | 224 {avgs['fs224']:.4f} | "
          f"448 {avgs['fs448']:.4f} | 896 {avgs['b002']:.4f}")
    print(f"896-448 {avgs['b002'] - avgs['fs448']:+.4f} | "
          f"896-224 {avgs['b002'] - avgs['fs224']:+.4f} | "
          f"896-hisi {avgs['b002'] - avgs['hisi']:+.4f}")


if __name__ == "__main__":
    main()

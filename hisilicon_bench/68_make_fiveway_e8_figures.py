#!/usr/bin/env python3
"""68_make_fiveway_e8_figures.py — 五方逐样例 PSNR 折线图 + 平均 PSNR 卡片图（E8 26K 的旧位姿 / 新位姿）。

由 63 号（E7 六方版）改写：去掉 224 原版、896 B002、E7，加入 E8 两个 ckpt；胜负数/显著性从 stats 现算。

## 五条线必须**同时**用颜色 + 线型 + 标记形状区分
四条线时只靠颜色已经不够分（39 号注释），五条线更不够 —— 所以第五臂用
**紫色 + 点线 + 十字**，与既有四臂在色相、线型、标记三个维度都拉开：

  海思       红 #D9534F  实线      圆点
  原版224    蓝 #1E4FA8  实线      方点
  448增训    绿 #1E965A  长虚线    三角
  896增训    橙 #C77C1E  点划线    菱形
  B003       紫 #8E44AD  点线      十字   ← 新增

⚠️ 投影仪暖色偏黄时绿/橙仍可能靠近，但**线型 + 标记形状**是第二、三道保险。

## 平均页必须写清的三件事
1. B003 与 fs448 **输入分辨率相同（448）但配方不同**（p8/gpp64 vs p4/gpp4）
2. E8 两臂 **互为同步数对照**（6K / 26K），但与 B003 非同步数（归因 caveat 见 ABLATION_768 §7.3）
3. B003 vs fs448 的 95% CI **跨零**（−0.477, +0.009）→ 统计上不能判有差异

用法：
    python 68_make_fiveway_e8_figures.py --csv fiveway_e8.csv --out-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
M = 64

C_HISI = (217, 83, 79)
C_224 = (30, 79, 168)
C_448 = (30, 150, 90)
C_896 = (199, 124, 30)
C_003 = (142, 68, 173)
C_004 = (20, 160, 170)   # 青：E8 6K
C_005 = (196, 60, 110)   # 洋红：E8 26K（与青/紫拉开）
INK = (26, 34, 48)
SUB = (74, 85, 104)
MUTED = (139, 151, 168)
GRIDC = (232, 236, 242)
AXIS = (200, 208, 220)
BG = (255, 255, 255)

ARMS = [
    ("hisi", C_HISI, "circle", "solid", "海思竞品（704）"),
    ("fs448", C_448, "triangle", "dash", "FineSplat-448 增训（448）"),
    ("b003", C_003, "cross", "dot", "B003 消融（448² p8/gpp64）"),
    ("e8_768_26k", C_004, "star", "dashdot2", "E8 26K 旧位姿（768² p8/gpp16）"),
    ("e8_768_26k_accpose", C_005, "diamond", "dashdot", "E8 26K 新位姿（768² p8/gpp16）"),
]


def font(size, bold=False):
    """WSL 无中文字体，借 Windows msyh（PLAYBOOK §5.5）。"""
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


def footer(d, text):
    """脚注支持 `\n` 分行（E7 版加：归因 caveat 一行放不下，59 号的单行会溢出右缘）。"""
    lines = text.split("\n")
    d.line([M, H - 76 - 26 * (len(lines) - 1), W - M, H - 76 - 26 * (len(lines) - 1)],
           fill=AXIS, width=1)
    for i, ln in enumerate(lines):
        d.text((M, H - 58 - 26 * (len(lines) - 1) + 26 * i), ln, font=font(18), fill=MUTED)


def draw_marker(d, x, y, shape, col, r):
    if shape == "circle":
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    elif shape == "square":
        d.rectangle([x - r, y - r, x + r, y + r], fill=col)
    elif shape == "triangle":
        d.polygon([(x, y - r - 1), (x - r - 1, y + r), (x + r + 1, y + r)], fill=col)
    elif shape == "diamond":
        d.polygon([(x, y - r - 2), (x - r - 1, y), (x, y + r + 2), (x + r + 1, y)], fill=col)
    elif shape == "cross":
        d.line([x - r - 2, y, x + r + 2, y], fill=col, width=3)
        d.line([x, y - r - 2, x, y + r + 2], fill=col, width=3)
    elif shape == "star":
        # E8 6K：五角星。与菱形/三角在 6px 尺度上仍可分辨。
        import math
        pts = []
        for k in range(10):
            ang = -math.pi / 2 + k * math.pi / 5
            rad = (r + 3) if k % 2 == 0 else (r + 1) * 0.45
            pts.append((x + rad * math.cos(ang), y + rad * math.sin(ang)))
        d.polygon(pts, fill=col)


def _dash_runs(style):
    if style == "dash":
        return 10.0, 6.0
    if style == "dashdot":
        return 11.0, 5.0
    if style == "dot":
        return 3.0, 5.0
    if style == "dashdot2":
        # 六方新增：双点划线（长-点-点），与 dashdot（长-点）区分
        return 12.0, 4.0
    return 0.0, 0.0


def plot_curve(canvas, d, xs, ys, col, shape, style):
    if style == "solid":
        d.line(list(zip(xs, ys)), fill=col, width=3)
    else:
        on, off = _dash_runs(style)
        period = ((on + off + 2.0 + off) if style == "dashdot"
                  else (on + off + 2.0 + 2.0 + off) if style == "dashdot2"
                  else (on + off))
        for i in range(len(xs) - 1):
            x0, y0, x1, y1 = xs[i], ys[i], xs[i + 1], ys[i + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg <= 0:
                continue
            s, phase = 0.0, 0.0
            while s < seg:
                p0 = phase % period
                ink = (p0 < on
                       or (style == "dashdot" and on + off <= p0 < on + off + 2.0)
                       or (style == "dashdot2" and (on + off <= p0 < on + off + 2.0
                                                    or on + off + 4.0 <= p0 < on + off + 6.0)))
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


def fig_curve(cases, series, out):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    header(d, "逐样例 PSNR：34 个真实拍摄场景（五方）",
           "统一 704×704 渲染 · 输入 10 视角自一致 PSNR · 折线越靠上越好")

    px0, px1 = M + 90, W - M - 40
    py0, py1 = 210, H - 190

    allv = [v for k, *_ in ARMS for v in series[k]]
    # 轴界取 3 dB 整数格：容不下最低点就会把点画到轴线外（39 号踩过）
    ymin = math.floor(min(allv) / 3.0) * 3.0
    ymax = math.ceil(max(allv) / 3.0) * 3.0
    ymax = max(ymax, ymin + 12.0)

    def X(i):
        return px0 + (px1 - px0) * i / (len(cases) - 1)

    def Y(v):
        return py1 - (py1 - py0) * (v - ymin) / (ymax - ymin)

    v = int(math.ceil(ymin / 3.0)) * 3
    while v <= ymax:
        y = Y(v)
        d.line([px0, y, px1, y], fill=GRIDC, width=1)
        t = f"{v}"
        tw = d.textlength(t, font=font(20))
        d.text((px0 - tw - 16, y - 12), t, font=font(20), fill=MUTED)
        v += 3
    d.text((px0 - 76, py0 - 44), "PSNR (dB)", font=font(20), fill=SUB)

    avgs = {k: sum(v_) / len(v_) for k, v_ in series.items()}
    for k, col, _s, _st, _lbl in ARMS:
        y = Y(avgs[k])
        for sx in range(px0, px1, 14):
            d.line([sx, y, min(sx + 7, px1), y], fill=col, width=2)

    xs = [X(i) for i in range(len(cases))]
    for k, col, shp, st, _lbl in ARMS:
        plot_curve(canvas, d, xs, [Y(v_) for v_ in series[k]], col, shp, st)

    for i, c in enumerate(cases):
        if i % 4 == 0 or i == len(cases) - 1:
            t = c.replace("case", "")
            tw = d.textlength(t, font=font(19))
            d.text((xs[i] - tw / 2, py1 + 14), t, font=font(19), fill=MUTED)
    d.text(((px0 + px1) / 2 - 40, py1 + 46), "case 编号（自然序）", font=font(20), fill=SUB)
    d.line([px0, py1, px1, py1], fill=AXIS, width=2)
    d.line([px0, py0, px0, py1], fill=AXIS, width=2)

    # 图例（右上带均值）。宽度按文字实测反解，避免被画布截断
    items = [(k, col, shp, st, f"{lbl}  均值 {avgs[k]:.2f}")
             for k, col, shp, st, lbl in ARMS]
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
            period = ((on + off + 2.0 + off) if st == "dashdot"
                      else (on + off + 2.0 + 2.0 + off) if st == "dashdot2"
                      else (on + off))
            sx, phase = lx, 0.0
            while sx < lx + 46:
                p0 = phase % period
                ink = (p0 < on
                       or (st == "dashdot" and on + off <= p0 < on + off + 2.0)
                       or (st == "dashdot2" and (on + off <= p0 < on + off + 2.0
                                                 or on + off + 4.0 <= p0 < on + off + 6.0)))
                step = min(3.0, lx + 46 - sx)
                if ink:
                    d.line([sx, yy, sx + step, yy], fill=col, width=3)
                sx += step
                phase += step
        draw_marker(d, lx + 23, yy, shp, col, 5)
        d.text((lx + 58, yy - 11), lbl, font=f_lg, fill=INK)

    footer(d, "口径：PLY 的 SH 系数为原始形式、opacity 为普通 logit、alpha 合成白底、整图 PSNR 无 mask。"
              "输入分辨率各自原生（704/448/448/768/768），渲染统一 704。")
    canvas.save(out, optimize=True)
    print(f"✅ {out}")
    return avgs


def fig_avg(avgs, n, out, st=None):
    """平均 PSNR 主视觉：五张大数字卡 + 差值条（E8 版）。胜负/显著性从 stats 现算。"""
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    p = st["pairs"] if st else None
    t10, b3 = avgs["e8_768_26k_accpose"], avgs["b003"]
    if p is not None:
        q = p["e8_26k_vs_b003"]
        sig = "显著" if not (q["ci95_t"][0] < 0 < q["ci95_t"][1]) else "CI 跨零"
        title = f"平均 PSNR：E8 26K 新位姿 比 B003 {t10 - b3:+.2f} dB（{q['wins']}/{n} 胜，{sig}）"
    else:
        title = "平均 PSNR：五方对比（E8 768²/p8/gpp16 加入）"
    header(d, title, f"{n} 个真实拍摄场景 · 统一 704×704 渲染 · 输入 10 视角自一致 PSNR 取均值")

    def note(k, ref, name):
        return f"比{name} {avgs[k] - avgs[ref]:+.2f} dB"
    cards = [
        ("海思竞品", "704² · 竞品", "1,240,064 高斯", avgs["hisi"], C_HISI,
         (253, 242, 242), (245, 198, 198), "基线"),
        ("448 增训 B001", "448² · p4/gpp4", "501,760 高斯", avgs["fs448"], C_448,
         (239, 248, 242), (201, 230, 212), note("fs448", "hisi", "海思")),
        ("B003 消融", "448² · p8/gpp64 · 2/4/8 层", "2,007,040 高斯 · 80K",
         avgs["b003"], C_003, (246, 241, 251), (221, 206, 236), note("b003", "fs448", "448")),
        ("E8 26K 旧位姿", "768² · p8/gpp16 · 2/4/8 层", "1,474,560 高斯 · 位姿 v2",
         avgs["e8_768_26k"], C_004, (232, 248, 249), (190, 228, 230), note("e8_768_26k", "b003", "B003")),
        ("E8 26K 新位姿", "768² · p8/gpp16 · 2/4/8 层", "1,474,560 高斯 · 位姿 v3",
         avgs["e8_768_26k_accpose"], C_005, (251, 238, 244), (232, 196, 210), note("e8_768_26k_accpose", "b003", "B003")),
    ]
    cw, gap = 320, 24
    x0 = (W - (cw * 5 + gap * 4)) // 2
    top, ch = 210, 396
    for i, (name, res, ng, val, col, bg, bd, nt) in enumerate(cards):
        x = x0 + i * (cw + gap)
        d.rounded_rectangle([x, top, x + cw, top + ch], radius=14, fill=bg, outline=bd, width=2)
        d.text((x + 18, top + 30), name, font=font(22, True), fill=col)
        d.text((x + 18, top + 70), res, font=font(16), fill=SUB)
        d.text((x + 18, top + 98), ng, font=font(15), fill=MUTED)
        vs = f"{val:.2f}"
        d.text((x + 18, top + 148), vs, font=font(72, True), fill=col)
        tw = d.textlength(vs, font=font(72, True))
        d.text((x + 22 + tw, top + 192), "dB", font=font(22), fill=col)
        d.text((x + 18, top + 320), nt, font=font(19, True), fill=col)

    y = 690
    d.line([M, y, W - M, y], fill=AXIS, width=2)

    def sub(tag, base):
        if p is None:
            return ""
        q = p[tag]
        sig = "CI 跨零 · 不显著" if q["ci95_t"][0] < 0 < q["ci95_t"][1] else "CI 不含零 · 显著"
        return f"{q['wins']}/{n} 胜 · {sig}{base}"
    stats = [
        ("新位姿 vs 旧位姿", f"{t10 - avgs['e8_768_26k']:+.2f} dB", sub("e8_accpose_vs_e8_26k", " · 同权重"), C_005),
        ("E8 26K 新位姿 vs B003", f"{t10 - b3:+.2f} dB", sub("e8_accpose_vs_b003", " · 非同步数"), C_004),
        ("E8 26K 新位姿 vs 海思", f"{t10 - avgs['hisi']:+.2f} dB", sub("e8_accpose_vs_hisi", ""), C_HISI),
    ]
    sw = (W - M * 2) // 3
    for i, (lbl, val, sb, col) in enumerate(stats):
        x = M + i * sw
        d.text((x, y + 36), lbl, font=font(25), fill=SUB)
        d.text((x, y + 78), val, font=font(58, True), fill=col)
        d.text((x, y + 152), sb, font=font(22), fill=MUTED)

    footer(d, "注：E8 = B003（E3 C80K）权重在 DL3DV-2K 上按 768²/p8/gpp16 续训；输入 768²、渲染仍统一 704²。\n"
              "E8 与 B003 不是同步数（含 768 数据 + 再训），差异不能单独归因于分辨率；E8 26K 两臂权重相同，差异只来自位姿文件（v2 vs v3_accpose）。")
    canvas.save(out, optimize=True)
    print(f"✅ {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stats", default="", help="fiveway_e8_stats.json（可选，给了则胜负/显著性现算）")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    st = None
    if args.stats and os.path.isfile(args.stats):
        with open(args.stats, encoding="utf-8") as f:
            st = json.load(f)
    cases, series = load_csv(args.csv)
    avgs = fig_curve(cases, series, os.path.join(args.out_dir, "fiveway_e8_curve.png"))
    avgs["_n"] = len(cases)
    fig_avg(avgs, len(cases), os.path.join(args.out_dir, "fiveway_e8_avg.png"), st)

    if st is not None:
        for tag, lbl in (("b003_vs_fs448", "b003 vs fs448"),
                         ("e8_accpose_vs_e8_26k", "新位姿 vs 旧位姿"),
                         ("e8_accpose_vs_b003", "E8 26K 新位姿 vs b003")):
            p = st["pairs"][tag]
            cross = p["ci95_t"][0] < 0 < p["ci95_t"][1]
            print(f"  {lbl}: {p['mean_diff']:+.4f}  "
                  f"t-CI[{p['ci95_t'][0]:+.3f},{p['ci95_t'][1]:+.3f}]  "
                  f"{'CI 跨零 → 统计上不能判有差异' if cross else 'CI 不含零 → 差异显著'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""生成多模型逐 case PSNR 曲线图（PPT 用，白底学术风）。

口径：
  - x 轴 = case 编号自然序（1..34），不再按海思 PSNR 降序排，
    目的是让读者看见「真实样例顺序上的 PSNR 分布」，而不是被排序抹平成一条斜线。
  - 纵轴 = 704x704 白底输入视角整图 PSNR（dB），固定刻度便于跨图比较。
  - s1_sfm 缺位（case6 无可用 SfM、case14 仅 9/10 帧）时按「断线」处理：
    该 case 不画点，均值仍按「有值的 case」单独算并标注 n，避免把缺位当 0 拉低。
"""
import csv
import math
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = "/mnt/d/output/results/hisilicon_bench"
OUT = os.environ.get("OUT", os.path.join(ROOT, "figures", "psnr_curves.png"))
# 配色与 03_make_figures.py / 07_make_case_pages.py / 逐样例页保持一致：
# s1_np 用绿 (30,150,90)，不用中蓝——中蓝与 s1_p 深蓝色差仅 17.8，曲线靠拢时无法分辨。
# 另外给每条线配「线型 + 标记形状」双通道，蓝/紫再近也不会看混。
MODELS = [("hisi", "Hisilicon", (217, 83, 79)),
          ("fs_s1_p", "FineSplat s1 (pose)", (30, 79, 168)),
          ("fs_s1_np", "FineSplat s1 (no pose)", (30, 150, 90)),
          ("fs_s1_sfm", "FineSplat s1 (SfM)", (122, 74, 168))]
# 线型：None=实线；(dash, gap) 表示虚线节奏（像素）
STYLES = {"hisi": (None, "circle"),
          "fs_s1_p": (None, "square"),
          "fs_s1_np": ((7, 4), "triangle"),
          "fs_s1_sfm": ((2, 3), "diamond")}
# 图例用短名：要在线型样例后面放下，长标签会互相压字
SHORT = {"hisi": "Hisilicon", "fs_s1_p": "s1 pose",
         "fs_s1_np": "s1 no-pose", "fs_s1_sfm": "s1 SfM"}
# 定义 x 轴交集的「基准模型」：这三个覆盖全部 34 例
BASE_MODELS = ("hisi", "fs_s1_p", "fs_s1_np")


def load(tag):
    p = os.path.join(ROOT, f"summary_{tag}.csv")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["case"]: float(r["psnr_mean"]) for r in csv.DictReader(f) if r["status"] == "ok"}


def case_no(name):
    """'case12_nopose_recentered' → 12，用于自然序。"""
    m = re.match(r"case(\d+)", name)
    return int(m.group(1)) if m else 10 ** 6


def font(sz):
    for q in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(q):
            return ImageFont.truetype(q, sz)
    return ImageFont.load_default()


def draw_polyline(d, pts, col, width=3, dash=None):
    """画折线；dash=(实,虚) 时按节奏切成短段，模拟虚线。"""
    if len(pts) < 2:
        return
    if not dash:
        d.line(pts, fill=col, width=width)
        return
    on, off = dash
    period = on + off
    acc = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        seglen = math.hypot(x1 - x0, y1 - y0)
        if seglen == 0:
            continue
        pos = 0.0
        while pos < seglen:
            phase = acc % period
            remain = (on - phase) if phase < on else (period - phase)
            step = min(remain, seglen - pos)
            if phase < on:  # 只在「实」段落笔
                t0, t1 = pos / seglen, (pos + step) / seglen
                d.line([(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0),
                        (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)],
                       fill=col, width=width)
            pos += step
            acc += step


def draw_marker(d, x, y, col, shape, r=4.2):
    """四种标记形状，作为颜色之外的第二重区分通道。"""
    if shape == "circle":
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    elif shape == "square":
        d.rectangle([x - r, y - r, x + r, y + r], fill=col)
    elif shape == "triangle":
        d.polygon([(x, y - r - 0.6), (x - r - 0.3, y + r * 0.8),
                   (x + r + 0.3, y + r * 0.8)], fill=col)
    else:  # diamond
        d.polygon([(x, y - r - 0.6), (x + r + 0.6, y), (x, y + r + 0.6), (x - r - 0.6, y)], fill=col)


def main():
    data = {t: load(t) for t, _, _ in MODELS}
    avail = [(t, lab, c) for t, lab, c in MODELS if data[t]]
    if len(avail) < 2:
        sys.exit("❌ 可用模型不足 2 个")
    # x 轴只用基准三模型的交集；s1_sfm 等后补模型允许缺口
    base = [t for t in BASE_MODELS if data.get(t)]
    cs = set(data[base[0]])
    for t in base[1:]:
        cs &= set(data[t])
    # ★ 关键改动：按 case 编号自然序，不按海思 PSNR 降序
    cs = sorted(cs, key=case_no)
    if not cs:
        sys.exit("❌ 无交集 case")
    print(f"x 轴基准 {base} → {len(cs)} 例，按 case 编号自然序（s1_sfm 缺位处断线）")

    W, H = 1400, 620
    L, R, T, B = 86, 34, 54, 118
    cv = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(cv)
    f18, f15, f13 = font(18), font(15), font(13)

    d.text((L, 14), "Per-case PSNR @704x704 — input views, white bg, x = case index",
           fill=(26, 34, 48), font=f18)

    vals = [data[t][c] for t, _, _ in avail for c in cs if c in data[t]]
    lo, hi = min(vals) - 1.0, max(vals) + 1.0
    # 刻度取整到 2 dB，读图更稳
    lo = math.floor(lo / 2) * 2
    hi = math.ceil(hi / 2) * 2

    def xy(i, v):
        x = L + i * (W - L - R) / max(len(cs) - 1, 1)
        y = T + (hi - v) / (hi - lo) * (H - T - B)
        return x, y

    n_tick = int(round((hi - lo) / 2))
    for k in range(n_tick + 1):
        v = lo + k * 2
        _, y = xy(0, v)
        d.line([(L, y), (W - R, y)], fill=(232, 236, 242))
        d.text((40, y - 8), f"{v:.0f}", fill=(139, 151, 168), font=f13)

    # 竖网格 + 全量 case 序号（34 个都能放下）
    for i, c in enumerate(cs):
        x, _ = xy(i, lo)
        d.line([(x, T), (x, H - B)], fill=(246, 248, 251))
        d.text((x - 8, H - B + 10), str(case_no(c)), fill=(139, 151, 168), font=f13)

    for t, lab, col in avail:
        dash, shape = STYLES[t]
        # 缺位 case 断线：按连续有值的段落分别画
        seg, segs = [], []
        for i, c in enumerate(cs):
            if c in data[t]:
                seg.append(xy(i, data[t][c]))
            elif seg:
                segs.append(seg); seg = []
        if seg:
            segs.append(seg)
        for s_ in segs:
            draw_polyline(d, s_, col, width=3, dash=dash)
            for p in s_:
                draw_marker(d, p[0], p[1], col, shape)

    # 均值参考线（虚线感：短划线），只画海思与最佳 FS，避免刷屏
    for t in ("hisi", "fs_s1_p"):
        if t not in data:
            continue
        v = [data[t][c] for c in cs if c in data[t]]
        m = sum(v) / len(v)
        _, y = xy(0, m)
        col = dict((k, c) for k, _, c in MODELS)[t]
        for x0 in range(L, W - R, 14):
            d.line([(x0, y), (min(x0 + 7, W - R), y)], fill=col, width=1)

    for j, (t, lab, col) in enumerate(avail):
        v = [data[t][c] for c in cs if c in data[t]]
        m = sum(v) / len(v)
        note = "" if len(v) == len(cs) else f" (n={len(v)})"
        x0 = L + 6 + j * 320
        y0 = H - 41
        dash, shape = STYLES[t]
        # 图例里画出线型与标记，和曲线本身一一对应
        draw_polyline(d, [(x0, y0), (x0 + 34, y0)], col, width=3, dash=dash)
        draw_marker(d, x0 + 34, y0, col, shape, r=4.0)
        d.text((x0 + 44, H - 48), f"{SHORT[t]} mean {m:.2f}{note}", fill=col, font=f15)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cv.save(OUT)
    print(OUT, cv.size, "cases=%d models=%d" % (len(cs), len(avail)))
    for t, lab, _ in avail:
        v = [data[t][c] for c in cs if c in data[t]]
        print("  %-26s mean=%.3f  n=%d/%d" % (lab, sum(v) / len(v), len(v), len(cs)))


if __name__ == "__main__":
    main()

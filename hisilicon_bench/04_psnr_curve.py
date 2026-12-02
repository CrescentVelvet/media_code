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
MODELS = [("hisi", "Hisilicon", (217, 83, 79)),
          ("fs_s1_p", "FineSplat s1 (pose)", (30, 79, 168)),
          ("fs_s1_np", "FineSplat s1 (no pose)", (61, 123, 217)),
          ("fs_s1_sfm", "FineSplat s1 (SfM)", (122, 74, 168))]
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
            if len(s_) > 1:
                d.line(s_, fill=col, width=3)
            for p in s_:
                d.ellipse([p[0] - 3.5, p[1] - 3.5, p[0] + 3.5, p[1] + 3.5], fill=col)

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
        d.text((L + 6 + j * 320, H - 48), f"{lab}: mean {m:.2f} dB{note}", fill=col, font=f15)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cv.save(OUT)
    print(OUT, cv.size, "cases=%d models=%d" % (len(cs), len(avail)))
    for t, lab, _ in avail:
        v = [data[t][c] for c in cs if c in data[t]]
        print("  %-26s mean=%.3f  n=%d/%d" % (lab, sum(v) / len(v), len(v), len(cs)))


if __name__ == "__main__":
    main()

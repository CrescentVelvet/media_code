#!/usr/bin/env python3
"""生成三模型逐 case PSNR 曲线图（PPT 用，白底学术风）。"""
import csv
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = "/mnt/d/output/results/hisilicon_bench"
OUT = os.environ.get("OUT", os.path.join(ROOT, "figures", "psnr_curves.png"))
MODELS = [("hisi", "Hisilicon", (217, 83, 79)),
          ("fs_s1_p", "FineSplat s1 (pose)", (30, 79, 168)),
          ("fs_s1_np", "FineSplat s1 (no pose)", (61, 123, 217))]


def load(tag):
    p = os.path.join(ROOT, f"summary_{tag}.csv")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["case"]: float(r["psnr_mean"]) for r in csv.DictReader(f) if r["status"] == "ok"}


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
    cs = set(data[avail[0][0]])
    for t, _, _ in avail[1:]:
        cs &= set(data[t])
    cs = sorted(cs, key=lambda c: -data["hisi"][c])
    if not cs:
        sys.exit("❌ 无交集 case")

    W, H = 1400, 620
    L, R, T, B = 86, 34, 54, 116
    cv = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(cv)
    f18, f15, f13 = font(18), font(15), font(13)

    d.text((L, 14), "Per-case PSNR @704x704 — input views, white bg, sorted by Hisilicon",
           fill=(26, 34, 48), font=f18)

    vals = [data[t][c] for t, _, _ in avail for c in cs]
    lo, hi = min(vals) - 1.0, max(vals) + 1.0

    def xy(i, v):
        x = L + i * (W - L - R) / max(len(cs) - 1, 1)
        y = T + (hi - v) / (hi - lo) * (H - T - B)
        return x, y

    for k in range(6):
        v = lo + (hi - lo) * k / 5
        _, y = xy(0, v)
        d.line([(L, y), (W - R, y)], fill=(232, 236, 242))
        d.text((20, y - 8), f"{v:.0f}", fill=(139, 151, 168), font=f13)

    for t, lab, col in avail:
        pts = [xy(i, data[t][c]) for i, c in enumerate(cs)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=3)
        for p in pts:
            d.ellipse([p[0] - 3.5, p[1] - 3.5, p[0] + 3.5, p[1] + 3.5], fill=col)

    step = max(1, len(cs) // 17)
    for i, c in enumerate(cs):
        if i % step:
            continue
        x, _ = xy(i, lo)
        d.text((x - 9, H - B + 10), c.split("_")[0].replace("case", ""), fill=(139, 151, 168), font=f13)

    for j, (t, lab, col) in enumerate(avail):
        v = [data[t][c] for c in cs]
        m = sum(v) / len(v)
        d.text((L + 6 + j * 420, H - 46), f"{lab}: mean {m:.2f} dB", fill=col, font=f15)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cv.save(OUT)
    print(OUT, cv.size, "cases=%d models=%d" % (len(cs), len(avail)))
    for t, lab, _ in avail:
        v = [data[t][c] for c in cs]
        print("  %-26s mean=%.3f" % (lab, sum(v) / len(v)))


if __name__ == "__main__":
    main()

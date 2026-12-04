#!/usr/bin/env python3
"""gs4 vs gs2 主观对比图（PPT 版式，竖长比受控）。

版式：3 列（GT / gs2 / gs4）× 2 行（全图 / 中心放大），画布 1022×700（比 0.685）。
上一版 1680×1500（比 0.893）放进 1160 宽会到 1036 高，直接溢出页面，故重排。

Env vars:
  OUT       输出目录
  MVC_ROOT  MVP 结果根
  GT_ROOT   数据集根
  CASE      单个 case 名（必须显式给，避免默认取错）
  VIEW      视角索引
"""
from __future__ import annotations

import json
import os

from PIL import Image, ImageDraw, ImageFont

OUT = os.environ.get("OUT", "/mnt/d/output/results/mvp_results/figures")
MVC_ROOT = os.environ.get("MVC_ROOT", os.path.expanduser("~/output/mvp_results"))
GT_ROOT = os.environ.get("GT_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")

W, H = 1022, 700
PAD, S, G = 26, 316, 16
ROW1_Y, ROW2_Y = 84, 424
CROP_RATIO = 0.24
BG, INK, MUTED = (255, 255, 255), (26, 34, 48), (139, 151, 168)
COLORS = [(26, 34, 48), (30, 90, 200), (200, 60, 30)]


def font(sz, bold=True):
    cands = (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else []) + \
            ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for p in cands:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def find(sub, case, view):
    d = os.path.join(MVC_ROOT, sub, case, "render") if sub else os.path.join(GT_ROOT, case, "images")
    if not os.path.isdir(d):
        return None
    for n in sorted(os.listdir(d)):
        if n.startswith(f"view_{view:02d}_"):
            return os.path.join(d, n)
    return None


def psnr_of(sub, case, view):
    p = os.path.join(MVC_ROOT, sub, case, "psnr.json")
    if not os.path.exists(p):
        return None
    j = json.loads(open(p, encoding="utf-8").read())
    for k, v in j.get("psnr_per_view", {}).items():
        if k.startswith(f"view_{view:02d}_"):
            return v
    return None


def crop_center(im, ratio=CROP_RATIO):
    w, h = im.size
    cw = int(w * ratio)
    x0 = (w - cw) // 2
    y0 = max(0, int(h * 0.42) - cw // 2)
    return im.crop((x0, y0, x0 + cw, y0 + cw))


def main():
    case = os.environ.get("CASE", "case1_nopose_recentered")
    view = int(os.environ.get("VIEW", "0"))
    paths = [find(None, case, view),
             find("mvp8v_gs2", case, view),
             find("mvp8v_gs4", case, view)]
    if not all(paths):
        raise SystemExit(f"❌ 缺图：{paths}")

    cv = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cv)
    d.text((PAD, 20), case.replace("_nopose_recentered", ""), fill=INK, font=font(24))
    d.text((PAD, 52), f"8 input views · 704x704 · white bg · view {view:02d}",
           fill=MUTED, font=font(14, False))

    xs = [PAD + j * (S + G) for j in range(3)]
    labels = ["Ground Truth", "group_size=2", "group_size=4 (official)"]
    for j in range(3):
        d.text((xs[j] + 2, ROW1_Y - 22), labels[j], fill=COLORS[j], font=font(15))
        im = Image.open(paths[j]).convert("RGB")
        cv.paste(im.resize((S, S), Image.LANCZOS), (xs[j], ROW1_Y))
        if j > 0:
            v = psnr_of("mvp8v_gs2" if j == 1 else "mvp8v_gs4", case, view)
            if v is not None:
                d.text((xs[j] + 2, ROW1_Y + S - 24), f"{v:.2f} dB", fill=COLORS[j], font=font(15))

    d.text((PAD, ROW2_Y - 22), f"center crop ×{1/CROP_RATIO:.1f} — same region, no post-processing",
           fill=MUTED, font=font(15))
    for j in range(3):
        cv.paste(crop_center(Image.open(paths[j]).convert("RGB")).resize((S, S), Image.LANCZOS),
                 (xs[j], ROW2_Y))

    p = os.path.join(OUT, f"gs_visual_{case}.png")
    os.makedirs(OUT, exist_ok=True)
    cv.save(p)
    print("✅", p, cv.size, "ratio", round(H / W, 3))


if __name__ == "__main__":
    main()

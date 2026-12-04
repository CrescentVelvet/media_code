#!/usr/bin/env python3
"""把多例对比图合成 PPT 可用的拼版（宽高比 ≤ 0.50）。

两个产物：
  gs_contact4.png       2×2 四例 zoom 拼版（最差/次差/反胜/中位）
  gs_allviews_pair.png  2 例全视角网格上下拼（8 视角一致性）

Env: OUT
"""
from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFont

OUT = os.environ.get("OUT", "/mnt/d/output/results/mvp_results/figures")
BG, INK, MUTED = (255, 255, 255), (26, 34, 48), (139, 151, 168)
LINE = (214, 220, 229)


def font(sz, bold=True):
    for p in (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else []) + \
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def contact(cases, out_name, cols=2, tile_w=650):
    ims = []
    for c in cases:
        p = os.path.join(OUT, f"gs_zoom_{c}.png")
        if not os.path.exists(p):
            raise SystemExit(f"❌ 缺 {p}")
        im = Image.open(p).convert("RGB")
        h = int(im.height * tile_w / im.width)
        ims.append(im.resize((tile_w, h), Image.LANCZOS))
    tw, th = ims[0].size
    gap = 12
    rows = (len(ims) + cols - 1) // cols
    W = cols * tw + (cols - 1) * gap
    H = rows * th + (rows - 1) * gap
    cv = Image.new("RGB", (W, H), BG)
    for i, im in enumerate(ims):
        r, c = divmod(i, cols)
        cv.paste(im, (c * (tw + gap), r * (th + gap)))
        cv.paste(Image.new("RGB", (tw, 1), LINE), (c * (tw + gap), r * (th + gap)))
    p = os.path.join(OUT, out_name)
    cv.save(p)
    print(f"✅ {p} {cv.size} ratio {H / W:.3f}")


def pair(names, out_name):
    ims = [Image.open(os.path.join(OUT, f"gs_allviews_{n}.png")).convert("RGB") for n in names]
    gap, lab = 10, 26
    W = max(i.width for i in ims)
    H = sum(i.height for i in ims) + gap * (len(ims) - 1) + lab * len(ims)
    cv = Image.new("RGB", (W, H), BG)
    y = 0
    for n, im in zip(names, ims):
        cv.paste(im, (0, y))
        y += im.height + gap
    p = os.path.join(OUT, out_name)
    cv.save(p)
    print(f"✅ {p} {cv.size} ratio {H / W:.3f}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    # 四例：最差(−3.18) / 次差(−2.66) / gs4 反胜(+0.81) / 倒数第二档(+0.03)
    contact(["case27", "case8", "case33", "case11"], "gs_contact4.png")
    pair(["case27", "case33"], "gs_allviews_pair.png")

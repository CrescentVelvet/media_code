#!/usr/bin/env python3
"""同一 case 全部 8 个视角的 gs2 vs gs4 对比网格（证明差异不是单视角偶然）。

版式：8 行 × 3 列（GT / gs2 / gs4）+ 右侧 Δ 标注
或 2 行 × 4 组（每组 GT|gs2|gs4）—— 选后者，横向更省空间。
每格 190px，2 块 × 4 视角 = 8 视角。

Env: OUT / MVC_ROOT / GT_ROOT / CASE
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = os.environ.get("OUT", "/mnt/d/output/results/mvp_results/figures")
MVC_ROOT = os.environ.get("MVC_ROOT", os.path.expanduser("~/output/mvp_results"))
GT_ROOT = os.environ.get("GT_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")

S = 132
PADX, PADTOP, GAP = 24, 74, 7
GROUP_GAP = 20
BG, INK, MUTED = (255, 255, 255), (26, 34, 48), (139, 151, 168)


def font(sz, bold=True):
    for p in (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else []) + \
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main():
    case = os.environ.get("CASE", "case27_nopose_recentered")
    p2 = json.load(open(os.path.join(MVC_ROOT, "mvp8v_gs2", case, "psnr.json")))["psnr_per_view"]
    p4 = json.load(open(os.path.join(MVC_ROOT, "mvp8v_gs4", case, "psnr.json")))["psnr_per_view"]
    keys = sorted(k for k in p2 if k in p4)
    nv = len(keys)
    half = (nv + 1) // 2

    gw = 3 * S + 2 * GAP
    W = PADX * 2 + half * gw + (half - 1) * GROUP_GAP
    row_h = S + 26
    H = PADTOP + 2 * row_h + 40
    cv = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cv)

    d.text((PADX, 14), case.replace("_nopose_recentered", "") + " — all views", fill=INK, font=font(22))
    d.text((PADX, 44), "each group: Ground Truth | group_size=2 | group_size=4 · "
                       "number below = gs4 − gs2 (dB)", fill=MUTED, font=font(12.5, False))

    for gi, row in enumerate((keys[:half], keys[half:])):
        y = PADTOP + gi * row_h
        for ci, key in enumerate(row):
            gx = PADX + ci * (gw + GROUP_GAP)
            gt_p = os.path.join(GT_ROOT, case, "images", key + ".png")
            q2 = os.path.join(MVC_ROOT, "mvp8v_gs2", case, "render", key + ".png")
            q4 = os.path.join(MVC_ROOT, "mvp8v_gs4", case, "render", key + ".png")
            ims = [np.asarray(Image.open(p).convert("RGB")) for p in (gt_p, q2, q4)]
            for j in range(3):
                cv.paste(Image.fromarray(ims[j]).resize((S, S), Image.LANCZOS),
                         (gx + j * (S + GAP), y))
            dl = p4[key] - p2[key]
            col = (200, 60, 30) if dl < -0.3 else ((30, 90, 200) if dl > 0.3 else (139, 151, 168))
            lab = f"{key.split('_')[1]}  {dl:+.2f}"
            d.text((gx, y + S + 4), lab, fill=col, font=font(12.5))

    p = os.path.join(OUT, f"gs_allviews_{case.replace('_nopose_recentered', '')}.png")
    os.makedirs(OUT, exist_ok=True)
    cv.save(p)
    print(f"✅ {p} {cv.size} ratio {H/W:.3f}")


if __name__ == "__main__":
    main()

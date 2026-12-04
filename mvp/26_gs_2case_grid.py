#!/usr/bin/env python3
"""两 case × 5 列 单图（专供 PPT 一页放两个例子的场合）。

为什么不叠两张 19 号脚本的图：每张 5 列 × 2 行比例 0.49，
两张叠起来要 0.98 的高度，1280×720 的页面根本放不下（会贴边或溢出）。

本图 5 列 × 2 行、每格近方形，总比例约 0.40，横向铺满后仍有余量，
且每格 ≈224px（原始 240px 的 93%），比缩到 560 宽（每格 112px）清楚得多。

列：GT / gs2 / gs4 / |gs2−gs4| 热图 / 谁更接近 GT（红=gs2 更准）
行：两个 case

Env: OUT / MVC_ROOT / GT_ROOT / CASES(逗号分隔) / OUTNAME
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = os.environ.get("OUT", "/mnt/d/output/results/mvp_results/figures")
MVC_ROOT = os.environ.get("MVC_ROOT", os.path.expanduser("~/output/mvp_results"))
GT_ROOT = os.environ.get("GT_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")

S = 257   # 257 使总比例 = (2S+150)/(5S+64) = 0.4923，与 19 号脚本产出对齐
PADX, PADTOP, GAP = 16, 52, 8
ROW_GAP = 26
HEAT_MAX = 24.0
ADV_MAX = 30.0
BG, INK, MUTED = (255, 255, 255), (26, 34, 48), (139, 151, 168)
NC = 5
W = PADX * 2 + NC * S + (NC - 1) * GAP

# 目标宽高比：与 19_gs_zoom_cmp.py 的产出（1300×640 = 0.4923）完全一致，
# 这样两页同宽显示时高度相同，翻页不会跳动。内容放不下就调 S。
TARGET_RATIO = 0.4923


def font(sz, bold=True):
    for p in (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else []) + \
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def hot(v):
    v = np.clip(v, 0, 1)
    r = np.where(v <= 0.5, 255.0, 255.0 * (2 - 2 * v))
    g = np.where(v <= 0.5, 255.0 * (1 - 2 * v), 0.0)
    b = np.where(v <= 0.5, 255.0 * (1 - 2 * v), 0.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def advantage(gt, a, b):
    e2 = ((a.astype(np.float32) - gt.astype(np.float32)) ** 2).mean(axis=2) + 1e-6
    e4 = ((b.astype(np.float32) - gt.astype(np.float32)) ** 2).mean(axis=2) + 1e-6
    t = np.clip(10.0 * np.log10(e4 / e2) / ADV_MAX, -1, 1)
    r = np.where(t > 0, 255.0, 255.0 * (1 + t))
    g = 255.0 * (1 - np.abs(t))
    bl = np.where(t < 0, 255.0, 255.0 * (1 - t))
    return np.stack([r, g, bl], axis=-1).astype(np.uint8), (t > 0).mean() * 100


def main():
    cases = [c.strip() for c in os.environ.get(
        "CASES", "case27_nopose_recentered,case33_nopose_recentered").split(",") if c.strip()]
    outname = os.environ.get("OUTNAME", "gs_2case_grid.png")

    rows = []
    for case in cases:
        p2 = json.load(open(os.path.join(MVC_ROOT, "mvp8v_gs2", case, "psnr.json")))["psnr_per_view"]
        p4 = json.load(open(os.path.join(MVC_ROOT, "mvp8v_gs4", case, "psnr.json")))["psnr_per_view"]
        key = max((k for k in p2 if k in p4), key=lambda k: abs(p4[k] - p2[k]))
        gt = np.asarray(Image.open(os.path.join(GT_ROOT, case, "images", key + ".png")).convert("RGB"))
        a = np.asarray(Image.open(os.path.join(MVC_ROOT, "mvp8v_gs2", case, "render", key + ".png")).convert("RGB"))
        b = np.asarray(Image.open(os.path.join(MVC_ROOT, "mvp8v_gs4", case, "render", key + ".png")).convert("RGB"))
        dif = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
        adv, worse = advantage(gt, a, b)
        rows.append(dict(case=case.replace("_nopose_recentered", ""), key=key, d=p4[key] - p2[key],
                         panels=[gt, a, b, hot(dif / HEAT_MAX), adv], worse=worse,
                         dif=dif, mean=dif.mean()))

    row_h = S + 30
    H_nat = PADTOP + len(rows) * row_h + (len(rows) - 1) * ROW_GAP + 12
    # 竖向留白由画布补足到目标比例，内容仍从 PADTOP 起排，
    # 多出来的高度平均分到上下，保持视觉居中（hover 边距一致）。
    H = max(H_nat, int(round(W * TARGET_RATIO)))
    extra = H - H_nat
    PADTOP_EFF = PADTOP + extra // 2
    cv = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cv)

    heads = ["Ground Truth", "group_size=2", "group_size=4 (official)", "|gs2 − gs4|", "closer to GT"]
    hcol = [(26, 34, 48), (30, 90, 200), (200, 60, 30), (150, 120, 30), (120, 60, 140)]
    xs = [PADX + j * (S + GAP) for j in range(NC)]
    for j in range(NC):
        d.text((xs[j] + 1, PADTOP_EFF - 20), heads[j], fill=hcol[j], font=font(13))

    for ri, r in enumerate(rows):
        y = PADTOP_EFF + ri * (row_h + ROW_GAP)
        for j in range(NC):
            cv.paste(Image.fromarray(r["panels"][j]).resize((S, S), Image.LANCZOS), (xs[j], y))
        lab = f"{r['case']}   {r['d']:+.2f} dB   ·   gs4 worse on {r['worse']:.0f}% pixels   ·   mean|Δ| {r['mean']:.1f}/255"
        col = (200, 60, 30) if r["d"] < 0 else (30, 90, 200)
        d.text((PADX, y + S + 6), lab, fill=col, font=font(13.5))

    p = os.path.join(OUT, outname)
    os.makedirs(OUT, exist_ok=True)
    cv.save(p)
    print(f"✅ {p} {cv.size} ratio {H / W:.3f}  (S={S})")


if __name__ == "__main__":
    main()

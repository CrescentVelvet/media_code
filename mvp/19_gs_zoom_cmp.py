#!/usr/bin/env python3
"""gs2 vs gs4 主观对比图（5 列 × 2 行，适配 PPT 宽高比）。

列：Ground Truth | gs2 | gs4 | |gs2−gs4| 热图 | 谁更接近 GT（红=gs2 更准，蓝=gs4 更准）
行：全图 / 自动放大到「两图差异最大」的窗口

第 5 列是关键：逐像素比较 |gs4−GT| 与 |gs2−GT|，红色区域即 gs4 变差的位置。
能直接看出差异是「细节被抹平」（红色贴边缘/纹理）还是「整体偏移」（红色连成片）。

Env: OUT / MVC_ROOT / GT_ROOT / CASE / VIEW(可选)
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from numpy.lib.stride_tricks import sliding_window_view

OUT = os.environ.get("OUT", "/mnt/d/output/results/mvp_results/figures")
MVC_ROOT = os.environ.get("MVC_ROOT", os.path.expanduser("~/output/mvp_results"))
GT_ROOT = os.environ.get("GT_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")

S = 240
PADX, PADTOP, GAP = 26, 66, 12
ROW_H = S + 30
CROP_W = 110
HEAT_MAX = 24.0        # 热图满量程（0–255 的 |Δ|）
ADV_MAX = 30.0         # 优势图满量程（dB 差）
BG, INK, MUTED = (255, 255, 255), (26, 34, 48), (139, 151, 168)

NCOL = 5
W = PADX * 2 + NCOL * S + (NCOL - 1) * GAP
H = PADTOP + 2 * ROW_H + 34


def font(sz, bold=True):
    for p in (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else []) + \
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def win_sum(d, w):
    ii = np.pad(d.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    Hh, Ww = d.shape
    best, pos = -1.0, (0, 0)
    for y in range(0, Hh - w + 1, 4):
        for x in range(0, Ww - w + 1, 4):
            s = ii[y + w, x + w] - ii[y, x + w] - ii[y + w, x] + ii[y, x]
            if s > best:
                best, pos = s, (x, y)
    return pos


def hot(v):
    """0→白, 0.5→橙红, 1→近黑。"""
    v = np.clip(v, 0, 1)
    r = np.where(v <= 0.5, 255.0, 255.0 * (2 - 2 * v))
    g = np.where(v <= 0.5, 255.0 * (1 - 2 * v), 0.0)
    b = np.where(v <= 0.5, 255.0 * (1 - 2 * v), 0.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def advantage_map(gt, a, b):
    """逐像素 PSNR 差：红 = gs2 更准（gs4 变差），蓝 = gs4 更准，白 = 持平。

    psnr_diff = 10*log10(mse_gs4 / mse_gs2)  >0 表示 gs4 误差更大
    """
    e2 = ((a.astype(np.float32) - gt.astype(np.float32)) ** 2).mean(axis=2) + 1e-6
    e4 = ((b.astype(np.float32) - gt.astype(np.float32)) ** 2).mean(axis=2) + 1e-6
    d = 10.0 * np.log10(e4 / e2)          # >0: gs2 better
    t = np.clip(d / ADV_MAX, -1, 1)
    r = np.where(t > 0, 255.0, 255.0 * (1 + t))
    gch = 255.0 * (1 - np.abs(t))
    bch = np.where(t < 0, 255.0, 255.0 * (1 - t))
    return np.stack([r, gch, bch], axis=-1).astype(np.uint8), d


def main():
    case = os.environ.get("CASE", "case27_nopose_recentered")
    p2 = json.load(open(os.path.join(MVC_ROOT, "mvp8v_gs2", case, "psnr.json")))["psnr_per_view"]
    p4 = json.load(open(os.path.join(MVC_ROOT, "mvp8v_gs4", case, "psnr.json")))["psnr_per_view"]

    view = os.environ.get("VIEW")
    if view is None:
        key = max((k for k in p2 if k in p4), key=lambda k: abs(p4[k] - p2[k]))
    else:
        key = next(k for k in sorted(p2) if k.startswith(f"view_{int(view):02d}_"))

    gt_p = os.path.join(GT_ROOT, case, "images", key + ".png")
    q2 = os.path.join(MVC_ROOT, "mvp8v_gs2", case, "render", key + ".png")
    q4 = os.path.join(MVC_ROOT, "mvp8v_gs4", case, "render", key + ".png")
    if not all(os.path.exists(x) for x in (gt_p, q2, q4)):
        raise SystemExit(f"❌ 缺图 {case} {key}")

    gt = np.asarray(Image.open(gt_p).convert("RGB"))
    a = np.asarray(Image.open(q2).convert("RGB"))
    b = np.asarray(Image.open(q4).convert("RGB"))

    dif = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
    adv, dsign = advantage_map(gt, a, b)
    heat = hot(dif / HEAT_MAX)

    g = gt.astype(np.float32).mean(axis=2)
    w3 = sliding_window_view(g, (3, 3))
    gp = np.pad(np.abs(w3[:, :, 1, 2] - w3[:, :, 1, 0]) + np.abs(w3[:, :, 2, 1] - w3[:, :, 0, 1]),
                1, mode="edge")

    xy = win_sum(dif, CROP_W)

    cv = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cv)
    s2, s4 = p2[key], p4[key]
    d.text((PADX, 12), case.replace("_nopose_recentered", ""), fill=INK, font=font(22))
    d.text((PADX, 42), f"8 views · 704×704 · {key.split('_')[1]} · gs2 {s2:.2f} / gs4 {s4:.2f} dB"
                       f" (Δ {s4-s2:+.2f}) · bottom row: auto-zoom ×{S/CROP_W:.1f} at max-diff window",
           fill=MUTED, font=font(12.5, False))

    xs = [PADX + j * (S + GAP) for j in range(NCOL)]
    heads = ["Ground Truth", "group_size=2", "group_size=4 (official)",
             f"|gs2 − gs4|", f"closer to GT  (red=gs2, blue=gs4)"]
    cols = [(26, 34, 48), (30, 90, 200), (200, 60, 30), (150, 120, 30), (120, 60, 140)]
    panels = [gt, a, b, heat, adv]

    for j in range(NCOL):
        d.text((xs[j] + 1, PADTOP - 18), heads[j], fill=cols[j], font=font(13))

    for ri in range(2):
        y = PADTOP + ri * ROW_H
        if ri == 1:
            d.text((PADX, y - 15), f"zoom @({xy[0]},{xy[1]})", fill=MUTED, font=font(12.5, False))
        for j in range(NCOL):
            im = Image.fromarray(panels[j])
            if ri == 1:
                x0, y0 = xy
                im = im.crop((x0, y0, x0 + CROP_W, y0 + CROP_W))
            cv.paste(im.resize((S, S), Image.LANCZOS), (xs[j], y))

    by = PADTOP + 2 * ROW_H + 4
    d.rectangle([PADX, by, W - PADX, by + 26], fill=(247, 249, 252), outline=(226, 232, 240))
    e_hi = np.quantile(gp, 0.9)
    edge, flat = dif[gp >= e_hi].mean(), dif[gp < np.quantile(gp, 0.5)].mean()
    worse = float((dsign > 1).mean() * 100)
    d.text((PADX + 10, by + 6),
           f"mean|Δ| {dif.mean():.1f}/255  ·  GT-edge {edge:.1f} vs GT-flat {flat:.1f} (×{edge/flat:.2f})"
           f"  ·  gs4 worse on {worse:.0f}% pixels",
           fill=(74, 85, 104), font=font(13, False))

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"gs_zoom_{case.replace('_nopose_recentered', '')}.png")
    cv.save(p)
    print(f"✅ {p} {cv.size} ratio {H/W:.3f} {key}  gs4worse={worse:.0f}%")


if __name__ == "__main__":
    main()

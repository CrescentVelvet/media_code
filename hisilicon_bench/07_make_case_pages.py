#!/usr/bin/env python3
"""为每个 case 生成一页 PPT 用的定性对比图（3 视角 × 5 列 + 右侧 PSNR 面板）。

产物（OUT_ROOT/figures/）：
  pcase_<case>.png   2400x1200，比例 2:1，PPT 里 width=1150 / height=575

列序：GT | Hisilicon | FineSplat s1 (pose) | FineSplat s1 (SfM) | FineSplat s1 (no pose)
行：view 00 / 04 / 08（输入视角，704x704，白底）

Env vars:
  OUT_ROOT   结果根（默认 /mnt/d/output/results/hisilicon_bench）
  CASES      逗号分隔 case 名，默认全部共同 case
  VIEWS      逗号分隔视角索引，默认 0,4,8
"""
import csv
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_ROOT = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
DATASET_ROOT = os.environ.get("DATASET_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")

MODELS = ["hisi", "fs_s1_p", "fs_s1_sfm", "fs_s1_np"]
COLS = ["gt"] + MODELS
LABELS = {
    "gt": "Ground Truth",
    "hisi": "Hisilicon",
    "fs_s1_p": "FineSplat (pose)",
    "fs_s1_sfm": "FineSplat (SfM)",
    "fs_s1_np": "FineSplat (no pose)",
}
COLORS = {
    "gt": (26, 34, 48),
    "hisi": (200, 40, 40),
    "fs_s1_p": (30, 90, 200),
    "fs_s1_sfm": (122, 74, 168),
    "fs_s1_np": (20, 150, 90),
}
# 右侧面板用短标签，避免与条形重叠
SHORT = {"hisi": "Hisilicon", "fs_s1_p": "s1_p", "fs_s1_sfm": "s1_sfm", "fs_s1_np": "s1_np"}

# 版式（按 2x 像素画，PPT 里等比缩到 1150x575）
W, H = 2400, 1200
PAD = 40
S = 330                     # 单图边长
G = 12                      # 图间距
PANEL_W = 552
GRID_X = PAD                # 5 列图像区左边界
GRID_Y = 136                # 首行图像顶边
PANEL_X = W - PAD - PANEL_W

BG = (255, 255, 255)
LINE = (214, 220, 229)
MUTED = (139, 151, 168)
INK = (26, 34, 48)
CHIP = (18, 24, 34)


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load_csv(tag):
    p = os.path.join(OUT_ROOT, f"summary_{tag}.csv")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["case"]: r for r in csv.DictReader(f) if r["status"] == "ok"}


def render_path(tag, case, view):
    d = os.path.join(OUT_ROOT, tag, case, "render")
    fs = sorted(glob.glob(os.path.join(d, f"view_{view:02d}_*.png")))
    return fs[0] if fs else None


def gt_path(case, view):
    d = os.path.join(DATASET_ROOT, case, "images")
    fs = sorted(glob.glob(os.path.join(d, f"view_{view:02d}_*.png")))
    return fs[0] if fs else None


def thumb(p):
    if not p or not os.path.exists(p):
        return None
    return Image.open(p).convert("RGB").resize((S, S), Image.LANCZOS)


def _text_w(d, s, font):
    b = d.textbbox((0, 0), s, font=font)
    return b[2] - b[0]


def draw_panel(canvas, d, case, stats):
    """右侧 PSNR 面板：每模型一行 = 短标签 + 贯穿条形 + 数值 + alpha。"""
    x = PANEL_X
    d.text((x, 132), "PSNR", fill=MUTED, font=_font(15))
    d.text((x, 154), "704 x 704 · 10 input views · white bg", fill=INK, font=_font(17))
    d.line([(x, 196), (x + PANEL_W, 196)], fill=LINE)

    vals = {m: (float(stats[m]["psnr_mean"]) if m in stats else None) for m in MODELS}
    live = [v for v in vals.values() if v]
    lo = min(live) - 1.2 if live else 18.0
    hi = max(live) + 0.6 if live else 26.0
    span = max(hi - lo, 1.0)

    bar_x = x + 96
    bar_w = PANEL_W - 96 - 96

    y = 220
    for m in MODELS:
        v = vals[m]
        d.text((x, y + 4), SHORT[m], fill=COLORS[m], font=_font(19))
        if v is None:
            d.text((bar_x, y + 3), "no PLY", fill=MUTED, font=_font(18))
            y += 142
            continue
        # 轨道
        d.rectangle([bar_x, y + 8, bar_x + bar_w, y + 34], fill=(240, 243, 248))
        w = int((v - lo) / span * bar_w)
        d.rectangle([bar_x, y + 8, bar_x + max(w, 4), y + 34], fill=COLORS[m])
        d.text((bar_x + bar_w + 10, y + 2), f"{v:.2f}", fill=COLORS[m], font=_font(21))
        a = stats[m].get("alpha_mean", "")
        if a:
            d.text((x, y + 46), f"alpha {float(a):.4f}", fill=MUTED, font=_font(14))
            ng = stats[m].get("n_gaussians", "")
            if ng:
                d.text((x, y + 68), f"{int(ng)/1e4:.1f}万 gaussians", fill=MUTED, font=_font(14))
        y += 142

    y -= 24
    d.line([(x, y), (x + PANEL_W, y)], fill=LINE)
    y += 20
    d.text((x, y), "Δ vs Hisilicon", fill=MUTED, font=_font(15))
    y += 30
    if vals["hisi"] is not None:
        for m in MODELS[1:]:
            v = vals[m]
            if v is None:
                d.text((x, y), f"{SHORT[m]}", fill=COLORS[m], font=_font(18))
                d.text((x + 300, y), "—", fill=MUTED, font=_font(18))
            else:
                d.text((x, y), f"{SHORT[m]}", fill=COLORS[m], font=_font(18))
                d.text((x + 300, y), f"{v - vals['hisi']:+.2f} dB", fill=COLORS[m], font=_font(18))
            y += 40

    d.text((x, H - PAD - 24), "views 00 / 04 / 08 shown at left",
           fill=MUTED, font=_font(14))


def fig_case(case, views, out_dir, csvs):
    stats = {}
    for m in MODELS:
        if case in csvs.get(m, {}):
            stats[m] = csvs[m][case]

    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    # 标题
    d.text((PAD, PAD - 6), case.replace("_nopose_recentered", "").replace("_", " "),
           fill=INK, font=_font(32))
    d.text((PAD, PAD + 46), "render vs ground truth · input views · 704x704 · white background",
           fill=MUTED, font=_font(17))

    # 列头
    for j, key in enumerate(COLS):
        cx = GRID_X + j * (S + G)
        d.text((cx + 2, GRID_Y - 24), LABELS[key], fill=COLORS[key], font=_font(18))

    # 图像（缺位画灰块）；view 标签压在每行图左下角
    for i, v in enumerate(views):
        ry = GRID_Y + i * (S + G + 2)
        for j, key in enumerate(COLS):
            cx = GRID_X + j * (S + G)
            p = gt_path(case, v) if key == "gt" else render_path(key, case, v)
            im = thumb(p)
            if im is None:
                d.rectangle([cx, ry, cx + S, ry + S], fill=(236, 238, 242))
                msg = "no PLY" if key != "gt" else "N/A"
                d.text((cx + S // 2 - _text_w(d, msg, _font(17)) // 2, ry + S // 2 - 9),
                       msg, fill=MUTED, font=_font(17))
            else:
                canvas.paste(im, (cx, ry))
                d.rectangle([cx, ry, cx + S, ry + S], outline=(234, 237, 242))
        # 行标签：深色胶囊压在首列左下角
        lb = f"view {v:02d}"
        tw = _text_w(d, lb, _font(15))
        d.rectangle([GRID_X + 8, ry + S - 34, GRID_X + 20 + tw, ry + S - 8], fill=CHIP)
        d.text((GRID_X + 14, ry + S - 30), lb, fill=(255, 255, 255), font=_font(15))

    draw_panel(canvas, d, case, stats)

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"pcase_{case}.jpg")
    canvas.save(out, quality=95, subsampling=0, optimize=True)
    print(f"  🖼  {out}  ({os.path.getsize(out)/1024:.0f} KB)")
    return out


def main():
    out_dir = os.path.join(OUT_ROOT, "figures")
    views = [int(s) for s in os.environ.get("VIEWS", "0,4,8").split(",") if s]

    csvs = {m: load_csv(m) for m in MODELS}
    base = set(csvs["hisi"]) & set(csvs["fs_s1_p"]) & set(csvs["fs_s1_np"])
    common = sorted(base)
    print(f"🚀 [07] 共同 case {len(common)} 个（s1_sfm 可用 {len(csvs['fs_s1_sfm'])} 个）")

    env_cases = [s for s in os.environ.get("CASES", "").split(",") if s]
    cases = env_cases or common

    for c in cases:
        fig_case(c, views, out_dir, csvs)

    print(f"\n✅ 共 {len(cases)} 张 pcase 图")


if __name__ == "__main__":
    main()

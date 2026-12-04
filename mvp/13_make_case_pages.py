#!/usr/bin/env python3
"""生成 PPT 用的逐样例定性对比图：3 视角 × 6 列 + 右侧 PSNR 面板。

列序（按用户 2026-12-04 要求，去掉 SfM 与 no-pose）：
    GT | 海思 | FineSplat s1(pose) | MVP

产物：$OUT/figures/pcase_<case>.png，2400x1200（PPT 里 1150x575）

与 hisilicon_bench/07_make_case_pages.py 的差别只有两处：
  1. 列从 5 减到 4（去 s1_sfm / s1_np），腾出的宽度给单图放大；
  2. 右面板加一行 MVP，并给出 Δ vs 海思 / Δ vs s1_p。
其余版式、字体、口径一律照旧，避免两套规格分叉。

Env vars:
  OUT         成品图输出根（默认 /mnt/d/output/results/mvp_results）
  MVP_ROOT    MVP 的 psnr.json 与 render 所在目录
              （默认 $HOME/output/mvp_results/mvp，注意它在 WSL home，不在 D 盘）
  HISI_ROOT   海思主榜根（默认 /mnt/d/output/results/hisilicon_bench）
  DATASET_ROOT
  CASES       逗号分隔 case 名，默认全部共同 case
  VIEWS       逗号分隔视角索引，默认 0,4,8
"""
import csv
import glob
import json
import os

from PIL import Image, ImageDraw, ImageFont

OUT = os.environ.get("OUT", "/mnt/d/output/results/mvp_results")
# MVP 推理产物落在 WSL home（11_run_inference.sh 的 MOCA_ROOT），
# 与成品图落点（D 盘）不同；不显式给就会找不到 33 个 case。
MVP_ROOT = os.environ.get(
    "MVP_ROOT", os.path.join(os.path.expanduser("~"), "output/mvp_results/mvp"))
HISI_ROOT = os.environ.get("HISI_ROOT", "/mnt/d/output/results/hisilicon_bench")
DATASET_ROOT = os.environ.get("DATASET_ROOT",
                              "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")

MODELS = ["hisi", "fs_s1_p", "mvp"]
COLS = ["gt"] + MODELS
LABELS = {
    "gt": "Ground Truth",
    "hisi": "Hisilicon",
    "fs_s1_p": "FineSplat s1 (pose)",
    "mvp": "MVP (ours)",
}
COLORS = {
    "gt": (26, 34, 48),
    "hisi": (200, 40, 40),
    "fs_s1_p": (30, 90, 200),
    "mvp": (150, 90, 20),        # 棕橙色，与红/蓝区分（CIELAB 距离足够）
}
SHORT = {"hisi": "Hisilicon", "fs_s1_p": "s1_p", "mvp": "MVP"}

# 版式：4 列 + 右侧宽面板。
# 高度是硬约束：GRID_Y + 2*(S+G+2) + S 必须 ≤ H。
# S=330/G=12 → 140+688+330 = 1158，留 42px 余量（S=400 会到 1372，第三行被截）。
# 列少了两列，腾出的横向空间给面板（PANEL_W 从 520 放宽到 910）。
W, H = 2400, 1200
PAD = 40
S = 330
G = 12
PANEL_X = 1450
PANEL_W = W - PAD - PANEL_X
GRID_X = PAD
GRID_Y = 140

BG = (255, 255, 255)
LINE = (214, 220, 229)
MUTED = (139, 151, 168)
INK = (26, 34, 48)


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load_hisi_csv(tag):
    p = os.path.join(HISI_ROOT, f"summary_{tag}.csv")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["case"]: r for r in csv.DictReader(f) if r.get("status") == "ok"}


def load_mvp(case):
    p = os.path.join(MVP_ROOT, case, "psnr.json")
    if not os.path.exists(p):
        return None
    return json.loads(open(p, encoding="utf-8").read())


def render_path(model, case, view):
    if model == "hisi":
        d = os.path.join(HISI_ROOT, "hisi", case, "render")
    elif model == "fs_s1_p":
        d = os.path.join(HISI_ROOT, "fs_s1_p", case, "render")
    else:
        d = os.path.join(MVP_ROOT, case, "render")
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
    x = PANEL_X
    d.text((x, 132), "PSNR", fill=MUTED, font=_font(18))
    d.text((x, 160), "704 x 704 · 10 input views · white bg", fill=INK, font=_font(19))
    d.line([(x, 200), (x + PANEL_W, 200)], fill=LINE)

    vals = {m: (float(stats[m]["psnr_mean"]) if m in stats else None) for m in MODELS}
    live = [v for v in vals.values() if v is not None]
    lo = min(live) - 1.2 if live else 18.0
    hi = max(live) + 0.6 if live else 32.0
    span = max(hi - lo, 1.0)

    bar_x = x + 150
    bar_w = PANEL_W - 150 - 130

    y = 240
    for m in MODELS:
        v = vals[m]
        d.text((x, y + 6), SHORT[m], fill=COLORS[m], font=_font(24))
        if v is None:
            d.text((bar_x, y + 4), "missing", fill=MUTED, font=_font(22))
            y += 190
            continue
        d.rectangle([bar_x, y + 10, bar_x + bar_w, y + 46], fill=(240, 243, 248))
        w = int((v - lo) / span * bar_w)
        d.rectangle([bar_x, y + 10, bar_x + max(w, 5), y + 46], fill=COLORS[m])
        d.text((bar_x + bar_w + 14, y + 4), f"{v:.2f}", fill=COLORS[m], font=_font(26))
        a = stats[m].get("alpha_mean", "")
        if a:
            d.text((x, y + 62), f"alpha {float(a):.4f}", fill=MUTED, font=_font(17))
        ng = stats[m].get("n_gaussians", "")
        if ng:
            d.text((x, y + 88), f"{int(ng)/1e4:.1f}万 gaussians", fill=MUTED, font=_font(17))
        elif m == "mvp":
            # MVP 是前馈解码器，高斯数 = 10 视角 × 68 × 120 token × 64，固定值
            d.text((x, y + 88), "522万 gaussians (10v)", fill=MUTED, font=_font(17))
        y += 190

    y -= 30
    d.line([(x, y), (x + PANEL_W, y)], fill=LINE)
    y += 22
    d.text((x, y), "Δ vs Hisilicon", fill=MUTED, font=_font(18))
    y += 40
    if vals["hisi"] is not None:
        for m in MODELS[1:]:
            v = vals[m]
            d.text((x, y), SHORT[m], fill=COLORS[m], font=_font(22))
            if v is None:
                d.text((x + 460, y), "—", fill=MUTED, font=_font(22))
            else:
                d.text((x + 460, y), f"{v - vals['hisi']:+.2f} dB", fill=COLORS[m], font=_font(22))
            y += 46

    d.text((x, H - PAD - 26), "views 00 / 04 / 08 shown at left",
           fill=MUTED, font=_font(16))


def fig_case(case, views):
    stats = {}
    hisi = load_hisi_csv("hisi")
    fsp = load_hisi_csv("fs_s1_p")
    if case in hisi:
        stats["hisi"] = hisi[case]
    if case in fsp:
        stats["fs_s1_p"] = fsp[case]
    mv = load_mvp(case)
    if mv:
        stats["mvp"] = {**mv, "alpha_mean": mv.get("alpha_mean", "")}

    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    d.text((PAD, PAD - 6), case.replace("_nopose_recentered", "").replace("_", " "),
           fill=INK, font=_font(32))
    d.text((PAD, PAD + 48),
           "render vs ground truth · input views · 704x704 · white background",
           fill=MUTED, font=_font(17))

    for j, key in enumerate(COLS):
        cx = GRID_X + j * (S + G)
        d.text((cx + 2, GRID_Y - 26), LABELS[key], fill=COLORS[key], font=_font(18))

    for i, v in enumerate(views):
        ry = GRID_Y + i * (S + G + 2)
        for j, key in enumerate(COLS):
            cx = GRID_X + j * (S + G)
            p = gt_path(case, v) if key == "gt" else render_path(key, case, v)
            im = thumb(p)
            if im is None:
                d.rectangle([cx, ry, cx + S, ry + S], fill=(236, 238, 242))
                msg = "N/A" if key == "gt" else "missing"
                d.text((cx + S // 2 - _text_w(d, msg, _font(17)) // 2, ry + S // 2 - 9),
                       msg, fill=MUTED, font=_font(17))
            else:
                canvas.paste(im, (cx, ry))
            if j == 0:
                label = f"view {v:02d}"
                d.rectangle([cx, ry + S - 28, cx + 8 + _text_w(d, label, _font(16)), ry + S],
                            fill=(18, 24, 34))
                d.text((cx + 4, ry + S - 26), label, fill=(255, 255, 255), font=_font(16))

    draw_panel(canvas, d, case, stats)
    return canvas


def main():
    out_dir = os.path.join(OUT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    views = [int(x) for x in os.environ.get("VIEWS", "0,4,8").split(",")]

    cases = [c for c in os.environ.get("CASES", "").split(",") if c]
    if not cases:
        from pathlib import Path
        cases = sorted(p.name for p in Path(MVP_ROOT).glob("case*_nopose_recentered")
                       if p.is_dir())
    print(f"🎨 [13] 生成 {len(cases)} 张样例图 → {out_dir}")
    for c in cases:
        canvas = fig_case(c, views)
        out = os.path.join(out_dir, f"pcase_{c}.png")
        canvas.save(out, quality=95, subsampling=0, optimize=True)
        print(f"  ✅ {out}")
    print("🎉 Done.")


if __name__ == "__main__":
    main()

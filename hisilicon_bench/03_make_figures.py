#!/usr/bin/env python3
"""生成跨模型对比图，供 PPT / 报告使用。

产物（OUT_ROOT/figures/）：
  cmp_<case>.png        单 case：5 列 [hisi | s1_p | s1_np | s1_sfm | GT]，多行 = 多视角
  grid_<tag>.png        全部 case 首视角缩略图总览
  psnr_curves.png       34 case 多模型 PSNR 折线（按 hisi 排序）

Env vars:
  OUT_ROOT  结果根（默认 /mnt/d/output/results/hisilicon_bench）
  CASES     逗号分隔 case 名，默认取交集前 3 个
  VIEWS     逗号分隔视角索引，默认 0,4,8
"""
import csv
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_ROOT = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
MODELS = ["hisi", "fs_s1_p", "fs_s1_np", "fs_s1_sfm"]
# 定义「共同 case」与交集的基准模型：s1_sfm 允许缺位（case6 无、case14 仅 9 视角）
BASE_MODELS = ["hisi", "fs_s1_p", "fs_s1_np"]
LABELS = {"hisi": "Hisilicon", "fs_s1_p": "FineSplat s1 (pose)",
          "fs_s1_np": "FineSplat s1 (no pose)", "fs_s1_sfm": "FineSplat s1 (SfM)"}
COLORS = {"hisi": (200, 40, 40), "fs_s1_p": (30, 90, 200),
          "fs_s1_np": (30, 150, 90), "fs_s1_sfm": (122, 74, 168)}
THUMB = 352
PAD = 6
BAR = 30
BG = (255, 255, 255)
FG = (20, 20, 20)


def _font(size=18):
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


def gt_path(case, view, dataset_root):
    d = os.path.join(dataset_root, case, "images")
    fs = sorted(glob.glob(os.path.join(d, f"view_{view:02d}_*.png")))
    return fs[0] if fs else None


def per_case_psnr(tag, case):
    p = os.path.join(OUT_ROOT, tag, case, "psnr.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f).get("psnr_mean")


def fig_case(case, views, dataset_root, out_dir, csvs):
    """5 列对比图：hisi | s1_p | s1_np | s1_sfm | GT，每行一个视角。"""
    cells = []
    for v in views:
        row = []
        for m in MODELS:
            rp = render_path(m, case, v)
            if rp is None:
                row.append(None)
            else:
                row.append(Image.open(rp).convert("RGB").resize((THUMB, THUMB), Image.LANCZOS))
        gp = gt_path(case, v, dataset_root)
        row.append(Image.open(gp).convert("RGB").resize((THUMB, THUMB), Image.LANCZOS) if gp else None)
        cells.append(row)

    ncol = len(MODELS) + 1
    nrow = len(cells)
    cw, ch = THUMB + PAD, THUMB + PAD
    title_h = 56
    W = cw * ncol + PAD
    H = title_h + BAR + ch * nrow + PAD
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    f_big, f_sm = _font(22), _font(15)

    head = f"{case}  —  render vs GT @704x704 (white bg, input views)"
    d.text((PAD * 2, 14), head, fill=FG, font=f_big)

    headers = [LABELS[m] for m in MODELS] + ["Ground Truth"]
    psnrs = [per_case_psnr(m, case) for m in MODELS] + [None]
    for j, (h, p) in enumerate(zip(headers, psnrs)):
        x = PAD + j * cw
        d.text((x + 6, title_h), h, fill=FG, font=f_sm)
        if p is not None:
            d.text((x + 6, title_h + 18), f"{p:.2f} dB", fill=(200, 40, 40), font=f_sm)

    for i, row in enumerate(cells):
        for j, im in enumerate(row):
            x, y = PAD + j * cw, title_h + BAR + i * ch
            if im is None:
                d.rectangle([x, y, x + THUMB, y + THUMB], fill=(230, 230, 230))
                d.text((x + THUMB // 2 - 20, y + THUMB // 2), "N/A", fill=(120, 120, 120), font=f_sm)
            else:
                canvas.paste(im, (x, y))
        d.text((PAD + 4, title_h + BAR + i * ch + THUMB - 22),
               f"view {views[i]:02d}", fill=(255, 255, 255), font=f_sm)

    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"cmp_{case}.png")
    canvas.save(p)
    print(f"  🖼  {p}  ({W}x{H})")
    return p


def fig_psnr_curve(cases, out_dir, csvs):
    """34 case PSNR 折线，按 hisi 降序排列。"""
    f = _font(16)
    W, H = 1500, 640
    L, R, T, B = 90, 30, 60, 110
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((L, 16), "Per-case PSNR @704x704 (input views, white bg) — sorted by Hisilicon", fill=FG, font=_font(20))

    rows = []
    for c in cases:
        vals = [per_case_psnr(m, c) for m in MODELS]
        if vals[0] is None:
            continue
        rows.append((c, vals))
    rows.sort(key=lambda r: -r[1][0])
    if not rows:
        return None

    all_v = [v for _, vs in rows for v in vs if v is not None]
    lo, hi = min(all_v) - 1, max(all_v) + 1
    colors = COLORS

    def xy(i, v):
        x = L + i * (W - L - R) / max(len(rows) - 1, 1)
        y = T + (hi - v) / (hi - lo) * (H - T - B)
        return x, y

    for k in range(5):
        v = lo + (hi - lo) * k / 4
        _, y = xy(0, v)
        d.line([(L, y), (W - R, y)], fill=(226, 226, 226))
        d.text((18, y - 8), f"{v:.0f}", fill=(90, 90, 90), font=f)

    for ci, m in enumerate(MODELS):
        # 缺位 case 断线（s1_sfm 在 case6/case14 上没有点）
        seg, segs = [], []
        for i, (_, vs) in enumerate(rows):
            if vs[ci] is not None:
                seg.append(xy(i, vs[ci]))
            elif seg:
                segs.append(seg); seg = []
        if seg:
            segs.append(seg)
        for s_ in segs:
            if len(s_) > 1:
                d.line(s_, fill=colors[m], width=3)
            for p in s_:
                d.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=colors[m])
        got = [vs[ci] for _, vs in rows if vs[ci] is not None]
        mean = float(np.mean(got))
        note = "" if len(got) == len(rows) else f" (n={len(got)})"
        d.text((L + 10 + ci * 240, H - 40), f"{LABELS[m]}: mean {mean:.2f} dB{note}",
               fill=colors[m], font=_font(15))

    step = max(1, len(rows) // 16)
    for i, (c, _) in enumerate(rows):
        if i % step:
            continue
        x, _ = xy(i, lo)
        num = c.split("_")[0].replace("case", "")
        d.text((x - 8, H - B + 8), num, fill=(90, 90, 90), font=f)

    p = os.path.join(out_dir, "psnr_curves.png")
    canvas.save(p)
    print(f"  🖼  {p}")
    return p


def fig_grid(tag, cases, out_dir):
    """全 case 首视角总览。"""
    n = len(cases)
    cols = 6
    rows = (n + cols - 1) // cols
    S = 232
    W, H = cols * (S + 4) + 4, rows * (S + 22) + 40
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((8, 10), f"{LABELS.get(tag, tag)} — all {n} cases, view 00", fill=FG, font=_font(18))
    for i, c in enumerate(cases):
        rp = render_path(tag, c, 0)
        x, y = 4 + (i % cols) * (S + 4), 36 + (i // cols) * (S + 22)
        if rp is None:
            continue
        canvas.paste(Image.open(rp).convert("RGB").resize((S, S), Image.LANCZOS), (x, y))
        pv = per_case_psnr(tag, c)
        d.text((x + 4, y + S + 2), f"{c.split('_')[0].replace('case','c')} {pv:.1f}" if pv else "",
               fill=FG, font=_font(13))
    p = os.path.join(out_dir, f"grid_{tag}.png")
    canvas.save(p)
    print(f"  🖼  {p}")
    return p


def main():
    out_dir = os.path.join(OUT_ROOT, "figures")
    dataset_root = os.environ.get("DATASET_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    views = [int(s) for s in os.environ.get("VIEWS", "0,4,8").split(",") if s]

    csvs = {m: load_csv(m) for m in MODELS}
    # 「共同 case」只按基准三模型取交集；s1_sfm 允许缺位，不参与收窄
    common = None
    for m in BASE_MODELS:
        s = set(csvs[m].keys())
        common = s if common is None else (common & s)
    common = sorted(common or [])
    print(f"🚀 [03] 基准三模型共同 case {len(common)} 个"
          f"（含 s1_sfm 的 {len(csvs['fs_s1_sfm'])} 个）")

    env_cases = [s for s in os.environ.get("CASES", "").split(",") if s]
    cases = env_cases or common[:3]

    print("  → 单 case 对比图")
    for c in cases:
        fig_case(c, views, dataset_root, out_dir, csvs)

    print("  → 全 case 总览")
    for m in MODELS:
        if csvs[m]:
            fig_grid(m, sorted(csvs[m].keys()), out_dir)

    print("  → PSNR 折线")
    fig_psnr_curve(common, out_dir, csvs)

    print(f"\n📊 均值:")
    for m in MODELS:
        vals = [float(r["psnr_mean"]) for r in csvs[m].values()]
        if vals:
            print(f"  {LABELS[m]:26s} n={len(vals):3d}  mean={np.mean(vals):7.3f}  "
                  f"median={np.median(vals):7.3f}  min={min(vals):7.3f}  max={max(vals):7.3f}")


if __name__ == "__main__":
    main()

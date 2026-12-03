#!/usr/bin/env python3
"""为「6 图 vs 10 图」消融的每个 case 生成一张 3 行 x 3 列拼图（一页 PPT 一张图）。

与 07_make_case_pages.py 的区别：那张图比的是**四个模型**（5 列 = GT + 四变体），
这张图比的是**同一模型的两种输入配置**（3 列 = GT / 10 图 / 6 图），列数不同不能复用。

输入（`20_render_ablation_704.py` 设 SAVE_RENDER=1 后才有）：
  <ABL_ROOT>/<case>/{v6_704,v10_704}/000001_<case>/render/view_XX_source_YYY.png
  <ABL_ROOT>/<case>/{v6_704,v10_704}/000001_<case>/psnr.json    # psnr_per_view + views

产物：<OUT_DIR>/vcase_<case>.jpg   2400x1200，与 pcase_*.jpg 同规格

Env vars:
  ABL_ROOT   消融产物根
  DATA_ROOT  数据集根（取 GT）
  CASES      逗号分隔
  VIEWS      用哪几个视角下标（默认 0,2,5 → view 00 / 04 / 09）
  OUT_DIR    输出目录
  SCALE      相对 2400 宽的缩放（默认 1.0）
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ABL_ROOT = os.environ.get("ABL_ROOT", "/mnt/d/output/results/hisilicon_bench/vcount_ablation")
DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
DEFAULT_CASES = "case1,case2,case3,case4,case6,case15,case16,case19,case31,case34"
CASES = [c for c in os.environ.get("CASES", DEFAULT_CASES).split(",") if c]
VIEWS = [int(v) for v in os.environ.get("VIEWS", "0,2,5").split(",") if v]
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ABL_ROOT, "case_pages"))
SCALE = float(os.environ.get("SCALE", "1.0"))

# 与 PPT 主色一致
C10 = (30, 79, 168)
C6 = (217, 83, 79)
CGT = (107, 122, 144)
INK = (26, 34, 48)
MUTED = (139, 151, 168)
LINE = (214, 220, 229)
BG = (255, 255, 255)

W_TOTAL = int(2400 * SCALE)
NVIEW = len(VIEWS)
# 画布高度由「列标题 + NVIEW 行方图」决定；3 行 3 列会因 tile 与 row_h 不等而互相压盖，
# 故行数与列数都从 VIEWS 推，宽高比随之为 (LBL+3T)/(HDR+NVIEW*T)，2 行时约 1.5。
LBL_W = int(96 * SCALE)          # 左侧行标签（view 号）
HDR_H = int(64 * SCALE)          # 顶部列标题
PAD = int(20 * SCALE)
GAP = int(8 * SCALE)
_TILE = (W_TOTAL - LBL_W - PAD * 2 - GAP * 2) // 3
H_TOTAL = int(HDR_H + NVIEW * _TILE + (NVIEW - 1) * GAP + PAD)


def _font(size, bold=True):
    """WSL 无中文字体，借 Windows msyh，否则「图」变豆腐块。"""
    cands = []
    if bold:
        cands += [("/mnt/c/Windows/Fonts/msyhbd.ttc", 0), ("C:/Windows/Fonts/msyhbd.ttc", 0)]
    cands += [("/mnt/c/Windows/Fonts/msyh.ttc", 0), ("C:/Windows/Fonts/msyh.ttc", 0),
              ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0)]
    for p, idx in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size, index=idx)
            except OSError:
                continue
    return ImageFont.load_default()


def veil(img_draw_pair, x, y, txt, font, alpha=170, pad=8):
    canvas, d = img_draw_pair
    tw = max(int(d.textlength(txt, font=font)), 1)
    bw, bh = tw + pad * 2, font.size + pad - 4
    box = canvas.crop((x, y, x + bw, y + bh)).convert("RGBA")
    canvas.paste(Image.alpha_composite(box, Image.new("RGBA", (bw, bh), (0, 0, 0, alpha))).convert("RGB"),
                 (x, y))
    d.text((x + pad, y + pad // 2 - 2), txt, font=font, fill=(255, 255, 255))


def load(case, arm):
    d = os.path.join(ABL_ROOT, case, f"{arm}_704", f"000001_{case}")
    pj = os.path.join(d, "psnr.json")
    if not os.path.exists(pj):
        return None
    with open(pj, encoding="utf-8") as f:
        meta = json.load(f)
    return dict(dir=d, meta=meta, views=meta["views"], psnr=meta["psnr_per_view"])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tile = _TILE
    row_h = tile + GAP

    f_hdr = _font(int(40 * SCALE))
    f_row = _font(int(30 * SCALE))
    f_ps = _font(int(30 * SCALE))

    done = 0
    for case in CASES:
        a, b = load(case, "v6"), load(case, "v10")
        if a is None or b is None:
            print(f"⚠️ 跳过 {case}：两臂未齐")
            continue
        # GT 图目录里的文件名与渲染图同名，直接用 arm 的 views 索引
        n = min(len(a["views"]), len(b["views"]))
        idxs = [i for i in VIEWS if i < n]
        if not idxs:
            print(f"⚠️ 跳过 {case}：视角数不足")
            continue

        canvas = Image.new("RGB", (W_TOTAL, H_TOTAL), BG)
        d = ImageDraw.Draw(canvas)

        # 顶部列标题
        heads = [("GT", CGT), ("10 图输入", C10), ("6 图输入", C6)]
        for j, (t, col) in enumerate(heads):
            x = LBL_W + PAD + j * (tile + GAP)
            tw = d.textlength(t, font=f_hdr)
            d.text((x + (tile - tw) / 2, PAD + int(6 * SCALE)), t, font=f_hdr, fill=col)

        for r, vi in enumerate(idxs):
            fn = a["views"][vi]
            y = HDR_H + r * row_h
            # 行标签：view 名（去掉 .png）
            lbl = fn.replace("view_", "view ").replace("_source_", " / src ").replace(".png", "")
            d.text((PAD, y + row_h // 2 - int(34 * SCALE)), "view " + fn[5:7], font=f_row, fill=INK)
            d.text((PAD, y + row_h // 2 + int(2 * SCALE)), "src " + fn.split("source_")[-1][:3],
                   font=f_row, fill=MUTED)

            gt_p = os.path.join(DATA_ROOT, f"{case}_nopose_recentered", "images", fn)
            gt = Image.open(gt_p).convert("RGB").resize((tile, tile), Image.LANCZOS)
            r10 = Image.open(os.path.join(b["dir"], "render", b["views"][vi])).convert("RGB") \
                .resize((tile, tile), Image.LANCZOS)
            r6 = Image.open(os.path.join(a["dir"], "render", fn)).convert("RGB") \
                .resize((tile, tile), Image.LANCZOS)

            cells = [(gt, None, None), (r10, b["psnr"][b["views"][vi][:-4]], C10),
                     (r6, a["psnr"][fn[:-4]], C6)]
            for j, (im, ps, col) in enumerate(cells):
                x = LBL_W + PAD + j * (tile + GAP)
                canvas.paste(im, (x, y))
                d.rectangle([x, y, x + tile - 1, y + tile - 1], outline=LINE, width=2)
                if ps is not None:
                    veil((canvas, d), x + 6, y + tile - f_ps.size - 18, f"{ps:.2f}", f_ps)

        out = os.path.join(OUT_DIR, f"vcase_{case}.jpg")
        canvas.save(out, quality=92)
        dv = a["meta"]["psnr_mean"] - b["meta"]["psnr_mean"]
        print(f"✅ {case}  Δ{ dv:+.3f}  -> {out}")
        done += 1
    print(f"🎉 {done} 张拼图 -> {OUT_DIR}")


if __name__ == "__main__":
    main()

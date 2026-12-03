#!/usr/bin/env python3
"""拼「6 图 vs 10 图」的定性对比图：每个 case 一小格（GT / 10 图 / 6 图 三张并排）。

为什么要单独一个脚本：`07_make_case_pages.py` 是五列（GT + 四模型 x 3 视角），本图的比较对象
是**同一模型的两种输入配置**，格内并列 GT / 10 / 6，与那张图不是一回事。

输入依赖 `20_render_ablation_704.py` 的产物（`SAVE_RENDER=1` 时会落 704 渲染图）：
  <ABL_ROOT>/<case>/{v6_704,v10_704}/000001_<case>/render/view_XX_source_YYY.png
  <ABL_ROOT>/<case>/{v6_704,v10_704}/000001_<case>/psnr.json

Env vars:
  ABL_ROOT   消融产物根（默认 /mnt/d/output/results/hisilicon_bench/vcount_ablation）
  DATA_ROOT  数据集根
  CASES      逗号分隔，默认 spot10 列表
  VIEW       取第几个视角（默认 0）
  COLS       网格列数（默认 2）
  TILE       单图边长（默认 232）
  COMPACT    1 = 紧凑版：无每格标签行，case 名压进图内，为「一页放 10 例」设计
  OUT        输出 png 路径
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ABL_ROOT = os.environ.get("ABL_ROOT", "/mnt/d/output/results/hisilicon_bench/vcount_ablation")
DATA_ROOT = os.environ.get("DATA_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
DEFAULT_CASES = "case1,case2,case3,case4,case6,case15,case16,case19,case31,case34"
CASES = [c for c in os.environ.get("CASES", DEFAULT_CASES).split(",") if c]
VIEW = int(os.environ.get("VIEW", "0"))
COMPACT = os.environ.get("COMPACT", "0") == "1"
COLS = int(os.environ.get("COLS", "2"))
TILE = int(os.environ.get("TILE", "232"))
OUT = os.environ.get("OUT", os.path.join(ABL_ROOT, "vcount_grid.png"))

C10 = (30, 79, 168)     # 与 PPT 一致：10 图蓝
C6 = (217, 83, 79)      # 6 图红
INK = (26, 34, 48)
MUTED = (139, 151, 168)
LINE = (226, 232, 240)
BG = (255, 255, 255)

PAD = 28
GAP_IN = 6          # 格内三张图的间距
GAP_X = 30          # 格与格的水平间距
GAP_Y = 26 if not COMPACT else 10
CELL_HDR = 52 if not COMPACT else 0
LBL_H = 30 if not COMPACT else 0
LEG_H = 0 if not COMPACT else 46


def _font(size, bold=True):
    """WSL 里没有中文字体，必须借用 Windows 的 msyh（否则「图」等字会变豆腐块）。"""
    cands = []
    if bold:
        cands += [("/mnt/c/Windows/Fonts/msyhbd.ttc", 0),
                  ("C:/Windows/Fonts/msyhbd.ttc", 0)]
    cands += [("/mnt/c/Windows/Fonts/msyh.ttc", 0),
              ("C:/Windows/Fonts/msyh.ttc", 0),
              ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0)]
    for p, idx in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size, index=idx)
            except OSError:
                continue
    return ImageFont.load_default()


def load(case, arm):
    d = os.path.join(ABL_ROOT, case, f"{arm}_704", f"000001_{case}")
    pj = os.path.join(d, "psnr.json")
    if not os.path.exists(pj):
        return None
    with open(pj, encoding="utf-8") as f:
        meta = json.load(f)
    views = meta.get("views")
    if not views:
        sys.exit(f"❌ {pj} 没有 views 字段，用新版 20_render_ablation_704.py 重跑")
    if VIEW >= len(views):
        return None
    fn = views[VIEW]
    rp = os.path.join(d, "render", fn)
    if not os.path.exists(rp):
        sys.exit(f"❌ 缺渲染图 {rp}，重跑 20 并设 SAVE_RENDER=1")
    return dict(file=fn, meta=meta,
                img=Image.open(rp).convert("RGB").resize((TILE, TILE), Image.LANCZOS),
                psnr=meta["psnr_per_view"][fn[:-4]])


def veil_text(canvas, draw, x, y, txt, font, pad=5, alpha=170):
    """在 (x,y) 处压半透明黑底 + 白字，保证任何画面上都可读。"""
    tw = int(draw.textlength(txt, font=font))
    tw = max(tw, 1)
    bw = tw + pad * 2
    bh = font.size + pad * 2 - 2
    bx, by = int(x), int(y)
    box = canvas.crop((bx, by, bx + bw, by + bh)).convert("RGBA")
    canvas.paste(Image.alpha_composite(box, Image.new("RGBA", (bw, bh), (0, 0, 0, alpha))).convert("RGB"),
                 (bx, by))
    draw.text((bx + pad, by + pad - 1), txt, font=font, fill=(255, 255, 255))


def main():
    rows = []
    for c in CASES:
        a, b = load(c, "v6"), load(c, "v10")
        if a is None or b is None:
            print(f"⚠️ 跳过 {c}：两臂未齐")
            continue
        rows.append((c, a, b))
    if not rows:
        sys.exit("❌ 没有可用行")

    nrow = (len(rows) + COLS - 1) // COLS
    cell_w = 3 * TILE + 2 * GAP_IN
    cell_h = CELL_HDR + LBL_H + TILE
    W = PAD * 2 + COLS * cell_w + (COLS - 1) * GAP_X
    H = PAD * 2 + LEG_H + nrow * cell_h + (nrow - 1) * GAP_Y

    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    f_case = _font(26 if not COMPACT else 19)
    f_lbl = _font(20)
    f_ps = _font(22 if not COMPACT else 17)
    f_dv = _font(24 if not COMPACT else 18)
    f_leg = _font(24)

    # 紧凑版：顶部一次图例（GT / 10 图 / 6 图 各三张，就是这三列）
    if COMPACT:
        lx = PAD
        ncell0 = min(COLS, len(rows))
        for j, (t, col) in enumerate((("GT", MUTED), ("10 图输入", C10), ("6 图输入", C6))):
            pass
        # 图例按 cell 内位置对齐第一个格
        for j, (t, col) in enumerate((("GT", MUTED), ("10 图输入", C10), ("6 图输入", C6))):
            d.text((PAD + j * (TILE + GAP_IN) + 2, PAD + 8), t, font=f_leg, fill=col)
        note = "同一视角 · 704×704 · 正 Δ = 6 图更好"
        d.text((W - PAD - d.textlength(note, font=f_ps) - 2, PAD + 12),
               note, font=f_ps, fill=MUTED)

    for idx, (c, a, b) in enumerate(rows):
        cx = PAD + (idx % COLS) * (cell_w + GAP_X)
        cy = PAD + LEG_H + (idx // COLS) * (cell_h + GAP_Y)
        dv = a["psnr"] - b["psnr"]
        dtxt = f"Δ {dv:+.2f}"

        if not COMPACT:
            d.text((cx, cy + 10), c, font=f_case, fill=INK)
            raw = f"Δ {dv:+.2f} dB"
            d.text((cx + cell_w - d.textlength(raw, font=f_dv) - 2, cy + 12),
                   raw, font=f_dv, fill=(C6 if dv > 0 else MUTED))

        gt = Image.open(os.path.join(DATA_ROOT, f"{c}_nopose_recentered", "images", a["file"])) \
            .convert("RGB").resize((TILE, TILE), Image.LANCZOS)
        cells = [("GT", gt, MUTED, None),
                 ("10 图", b["img"], C10, b["psnr"]),
                 ("6 图", a["img"], C6, a["psnr"])]
        for j, (lbl, im, col, ps) in enumerate(cells):
            x = cx + j * (TILE + GAP_IN)
            y = cy + CELL_HDR
            if not COMPACT:
                d.text((x + 2, y), lbl, font=f_lbl, fill=col)
                iy = y + LBL_H
            else:
                iy = y
            canvas.paste(im, (int(x), int(iy)))
            d.rectangle([x, iy, x + TILE - 1, iy + TILE - 1], outline=LINE, width=1)
            if COMPACT:
                # case 名 + Δ 压在 GT 图左上角，替掉整行格头，省出 80px 给图
                if j == 0:
                    veil_text(canvas, d, x + 3, iy + 3,
                              f"{c} {dtxt}", f_case,
                              alpha=180)
                    if abs(dv) >= 0.5:
                        col2 = (255, 210, 90) if dv > 0 else (120, 230, 160)
                        veil_text(canvas, d, x + 3, iy + 3 + f_case.size + 10,
                                  "明显差异", _font(15), alpha=180)
            if ps is not None:
                veil_text(canvas, d, x + 3, iy + TILE - f_ps.size - 11, f"{ps:.2f}", f_ps)

    canvas.save(OUT)
    print(f"🎉 {len(rows)} 例 / {COLS} 列 x {nrow} 行 -> {OUT}  "
          f"({canvas.size[0]}x{canvas.size[1]}, ratio {canvas.size[0] / canvas.size[1]:.2f})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""为三方轨迹对比生成关键帧拼图（一页 PPT 一张图）+ 轨迹示意图。

## 为什么是「关键帧」而不是视频
PPT 里无法保证视频可播放（跨机器、跨版本都可能失效）。所以主证据用**同一时刻的三方帧**：
沿同一条开链轨迹取 3 个进度点（起始 / 中段 / 末端），横向并排三模型，
一眼能看出「同一视角下谁更清楚、谁有空洞」。视频作为附件单独交付。

## 版式（与 23_ 号同风格）
  ┌──────┬────────┬────────┬────────┐
  │      │ 海思    │ 原版224 │ 448增训 │   <- 列标题（模型）
  ├──────┼────────┼────────┼────────┤
  │ 起点  │  img   │  img   │  img   │   <- 行：轨迹进度
  │ 中段  │  img   │  img   │  img   │
  │ 末端  │  img   │  img   │  img   │
  └──────┴────────┴────────┴────────┘

Env vars:
  VID_ROOT   三方视频产物根（26_ 号脚本输出目录的父目录）
  CASES      逗号分隔
  OUT_DIR    输出目录
  SCALE      相对 2400 宽的缩放（默认 1.0）
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

VID_ROOT = os.environ.get("VID_ROOT", "/mnt/d/output/results/hisilicon_bench/threeway_video")
DEFAULT_CASES = "case1,case6,case12,case21,case29,case31"
CASES = [c for c in os.environ.get("CASES", DEFAULT_CASES).split(",") if c]
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(VID_ROOT, "case_pages"))
SCALE = float(os.environ.get("SCALE", "1.0"))

# 与 PPT 主色一致：海思红 / 原版蓝 / 448 绿
C_HISI = (217, 83, 79)
C_224 = (30, 79, 168)
C_448 = (30, 150, 90)
CGT = (107, 122, 144)
INK = (26, 34, 48)
MUTED = (139, 151, 168)
LINE = (214, 220, 229)
BG = (255, 255, 255)

ARMS = ["hisi", "fs224", "fs448"]
HEADS = [("海思竞品（704 输入）", C_HISI),
         ("FineSplat 原版（224 输入）", C_224),
         ("FineSplat-448 增训（448 输入）", C_448)]

W_TOTAL = int(2400 * SCALE)
LBL_W = int(210 * SCALE)      # 行标签区：必须容得下「起点 (t=0)」全串，132 会被截断
HDR_H = int(84 * SCALE)
PAD = int(20 * SCALE)
GAP = int(10 * SCALE)
NROW = 3
TILE = (W_TOTAL - LBL_W - PAD * 2 - GAP * 2) // 3
H_TOTAL = int(HDR_H + NROW * TILE + (NROW - 1) * GAP + PAD)


def _font(size, bold=True):
    """WSL 无中文字体，借 Windows msyh，否则中文变豆腐块。"""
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


def veil(pair, x, y, txt, font, alpha=170, pad=8):
    canvas, d = pair
    tw = max(int(d.textlength(txt, font=font)), 1)
    bw, bh = tw + pad * 2, font.size + pad - 4
    box = canvas.crop((x, y, x + bw, y + bh)).convert("RGBA")
    canvas.paste(Image.alpha_composite(
        box, Image.new("RGBA", (bw, bh), (0, 0, 0, alpha))).convert("RGB"), (x, y))
    d.text((x + pad, y + pad // 2 - 2), txt, font=font, fill=(255, 255, 255))


def pick_frames(case):
    """取 3 个进度点。轨迹帧数 = (n_ctrl-1)*frames_per_seg+1，取首/中/末。"""
    meta_p = os.path.join(VID_ROOT, case, "trajectory.json")
    if not os.path.exists(meta_p):
        return None
    with open(meta_p, encoding="utf-8") as f:
        meta = json.load(f)
    n = meta["n_frames_unique"]
    idxs = [0, n // 2, n - 1]
    return meta, idxs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    f_hdr = _font(int(38 * SCALE))
    f_row = _font(int(32 * SCALE))
    f_ps = _font(int(30 * SCALE))

    done = 0
    for case in CASES:
        got = pick_frames(case)
        if got is None:
            print(f"⚠️ 跳过 {case}：无 trajectory.json")
            continue
        meta, idxs = got
        # 三方必须都齐全，否则不拼（缺一列会误导）
        miss = [a for a in ARMS if not os.path.isdir(os.path.join(VID_ROOT, case, a, "frames"))]
        if miss:
            print(f"⚠️ 跳过 {case}：缺 {miss}")
            continue

        canvas = Image.new("RGB", (W_TOTAL, H_TOTAL), BG)
        d = ImageDraw.Draw(canvas)
        pair = (canvas, d)

        for j, (t, col) in enumerate(HEADS):
            x = LBL_W + PAD + j * (TILE + GAP)
            tw = d.textlength(t, font=f_hdr)
            d.text((x + (TILE - tw) / 2, PAD + int(4 * SCALE)), t, font=f_hdr, fill=col)

        row_lbl = ["起点 (t=0)", f"中段 (t={idxs[1]})", f"末端 (t={idxs[2]})"]
        for r, (fi, lbl) in enumerate(zip(idxs, row_lbl)):
            y = HDR_H + r * (TILE + GAP)
            tw = d.textlength(lbl, font=f_row)
            d.text((PAD, y + TILE // 2 - f_row.size), lbl, font=f_row, fill=INK)
            _p = os.path.join(VID_ROOT, case, "fs224")
            for j, arm in enumerate(ARMS):
                p = os.path.join(VID_ROOT, case, arm, "frames", f"frame_{fi:04d}.png")
                x = LBL_W + PAD + j * (TILE + GAP)
                if not os.path.exists(p):
                    d.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=LINE, width=2)
                    continue
                im = Image.open(p).convert("RGB").resize((TILE, TILE), Image.LANCZOS)
                canvas.paste(im, (x, y))
                d.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=LINE, width=2)

        # 底部条：轨迹参数（可核实，全部来自 trajectory.json）
        out = os.path.join(OUT_DIR, f"tcase_{case}.jpg")
        canvas.save(out, quality=92)
        print(f"✅ {case}  帧={meta['n_frames_unique']} fps={meta['fps']} "
              f"size={meta['size']} -> {out}")
        done += 1
    print(f"🎉 {done} 张拼图 -> {OUT_DIR}")


if __name__ == "__main__":
    main()

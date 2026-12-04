#!/usr/bin/env python3
"""生成 case1 的放大对比图（PPT 主视觉页用）：3 视角 × 4 列，无侧面板。

与 13_make_case_pages.py 的区别：这页要占满 700x500 的版面展示细节，
所以去掉右侧 PSNR 面板、图块放大（S=560），只保留列头与视角标签。

产物：$OUT/figures/cmp_case1.png
"""
import glob
import os

from PIL import Image, ImageDraw, ImageFont

OUT = os.environ.get("OUT", "/mnt/d/output/results/mvp_results/figures/cmp_case1.png")
HISI_ROOT = os.environ.get("HISI_ROOT", "/mnt/d/output/results/hisilicon_bench")
MVP_ROOT = os.environ.get("MVP_ROOT", "/mnt/d/output/results/mvp_results/mvp")
DATASET_ROOT = os.environ.get("DATASET_ROOT",
                              "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
CASE = os.environ.get("CASE", "case1_nopose_recentered")
VIEWS = [int(v) for v in os.environ.get("VIEWS", "0,4,8").split(",")]

COLS = [
    ("gt", "Ground Truth", (26, 34, 48)),
    ("hisi", "Hisilicon", (200, 40, 40)),
    ("fs_s1_p", "FineSplat s1 (pose)", (30, 90, 200)),
    ("mvp", "MVP (ours)", (150, 90, 20)),
]

S = 560
G = 16
PAD = 30
LABEL_H = 52
W = PAD * 2 + 4 * S + 3 * G
H = PAD + LABEL_H + 3 * (S + G) - G + PAD
BG = (255, 255, 255)


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def find(key, view):
    if key == "gt":
        d = os.path.join(DATASET_ROOT, CASE, "images")
    elif key == "hisi":
        d = os.path.join(HISI_ROOT, "hisi", CASE, "render")
    elif key == "fs_s1_p":
        d = os.path.join(HISI_ROOT, "fs_s1_p", CASE, "render")
    else:
        d = os.path.join(MVP_ROOT, CASE, "render")
    fs = sorted(glob.glob(os.path.join(d, f"view_{view:02d}_*.png")))
    return fs[0] if fs else None


def main():
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    for j, (key, label, col) in enumerate(COLS):
        x = PAD + j * (S + G)
        d.text((x + 4, PAD + 10), label, fill=col, font=_font(30))

    for i, v in enumerate(VIEWS):
        y = PAD + LABEL_H + i * (S + G)
        for j, (key, _, _) in enumerate(COLS):
            x = PAD + j * (S + G)
            p = find(key, v)
            if not p:
                d.rectangle([x, y, x + S, y + S], fill=(236, 238, 242))
                d.text((x + S // 2 - 40, y + S // 2), "missing", fill=(139, 151, 168),
                       font=_font(24))
                continue
            canvas.paste(Image.open(p).convert("RGB").resize((S, S), Image.LANCZOS), (x, y))
        # 视角标签压在首列左下角
        tag = f"view {v:02d}"
        tw = d.textbbox((0, 0), tag, font=_font(22))[2]
        d.rectangle([PAD, y + S - 38, PAD + tw + 16, y + S], fill=(18, 24, 34))
        d.text((PAD + 8, y + S - 35), tag, fill=(255, 255, 255), font=_font(22))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    canvas.save(OUT, quality=95, subsampling=0, optimize=True)
    print(f"✅ {OUT}  {canvas.size}")


if __name__ == "__main__":
    main()

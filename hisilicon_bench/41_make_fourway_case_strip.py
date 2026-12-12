#!/usr/bin/env python3
"""四方对比 case 页的静态对比带：GT + 四臂 view_00 渲染并排。

## 为什么加这条带
视频底 298pt 以下空出约 230pt。视频是持续抖动的画面，糊边、重影、条带这类**空间伪影
在动态里反而判读不出来**（人眼被运动掩盖 + 编码失真）。静态帧才能逐像素看：
case31 的 896 条纹拖影、case6 的覆盖塌陷，静态帧上一眼可见。

## 几何：必须与 40 号脚本的视频列**逐列对齐**
带共 5 格（GT 参考图 + 四臂），**全部等宽方形**（源图都是 704²，非方形会压扁构图）：

    成品 960pt 画布，margin=16, gap=8
    5W + 4×8 + 2×16 = 960  →  W = 179.2（方形）
    格 x = [16, 203.2, 390.4, 577.6, 764.8]，右缘 944

**四臂落在第 2–5 格**，视频也只占第 2–5 列 → 严格同列。
⚠️ 不要把 GT 做成窄格来「省位」（会压扁 704² 源图），也不要把视频铺在 1–4 列
（那样四臂整体错开一格，读者会把第 2 格「海思」读成海思那一列）。

图按 2× 出（图内自绘标签，避免 DSL 文字与图块错位）。

Args:
  --out-dir   输出目录（每 case 一张 strip_<case>.png）
  --cases     限定 case（默认全 34）
"""
from __future__ import annotations

import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    """字体：WSL 里没有中文字体，借 Windows 的 msyh（经 /mnt/c）。

    ⚠️ **不要 import figkit.figlib.font** —— 它硬编码 `C:/Windows/Fonts/...`，
    在 WSL（Linux）下这个路径不存在，PIL 抛 `OSError: cannot open resource`。
    """
    cands = []
    if bold:
        cands += ["/mnt/c/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyhbd.ttc"]
    cands += ["/mnt/c/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyh.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for p in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


B = "/mnt/d/output/results/hisilicon_bench"
DATA = "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2"

# (arm, 显示名, 颜色)  —— 配色与 40 号脚本 ARMS 一致；5 格等宽方形
TILES = [
    ("gt",    "GT 原图",               (120, 128, 140)),
    ("hisi",  "海思竞品",              (217, 83, 79)),
    ("fs224", "FineSplat 原版 224",    (30, 79, 168)),
    ("fs448", "FineSplat-448 增训",    (30, 150, 90)),
    ("b002",  "FineSplat-896 增训",    (199, 124, 30)),
]

# 2× 画布：S = 179.2pt × 2 = 358.4 → 取 358（1px 误差不可见），gap 8×2=16，pad 2
SCALE = 2
TILE = int(179.2 * SCALE)          # 358
GAP = 8 * SCALE                    # 16
PAD = SCALE
LABEL_H = 42
XS = [PAD + i * (TILE + GAP) for i in range(5)]
W = XS[-1] + TILE + PAD
H = LABEL_H + TILE


def render_paths(case):
    """返回 {arm: png}。四臂各在自己的产物目录，路径不统一（历史原因）。"""
    return {
        "gt":    f"{DATA}/{case}_nopose_recentered/images/view_00_source_000.png",
        "hisi":  f"{B}/hisi/{case}_nopose_recentered/render/view_00_source_000.png",
        "fs224": f"{B}/fs_s1_p/{case}_nopose_recentered/render/view_00_source_000.png",
        "fs448": f"{B}/fs448/{case}/render704/render/view_00_source_000.png",
        "b002":  f"{B}/b002/{case}/render704/render/view_00_source_000.png",
    }


def make_strip(case, out_path):
    paths = render_paths(case)
    miss = [k for k, v in paths.items() if not os.path.isfile(v)]
    if miss:
        return f"缺图 {miss}"

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for (arm, name, rgb), x in zip(TILES, XS):
        im = Image.open(paths[arm]).convert("RGB").resize((TILE, TILE), Image.LANCZOS)
        canvas.paste(im, (x, LABEL_H))
        # 细边框：白底渲染在白底画布上会看不出边界
        d.rectangle([x, LABEL_H, x + TILE - 1, LABEL_H + TILE - 1],
                    outline=(214, 220, 229), width=2)
        # 标签：颜色小方块 + 文字，左对齐
        d.rectangle([x, LABEL_H - 26, x + 12, LABEL_H - 14], fill=rgb)
        d.text((x + 20, LABEL_H - 32), name, font=font(25, True), fill=rgb)
    canvas.save(out_path)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cases", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.cases:
        cases = args.cases.split()
    else:
        cases = sorted((d[:-len("_nopose_recentered")] for d in os.listdir(DATA)
                        if d.endswith("_nopose_recentered")),
                       key=lambda c: int(c.replace("case", "")))

    print(f"🚀 [41] 静态对比带 | {len(cases)} case")
    print(f"  📁 输出: {args.out_dir}")
    print(f"  📐 画布 {W}×{H}（5 格等宽 {TILE}）")
    bad = []
    for i, c in enumerate(cases, 1):
        p = os.path.join(args.out_dir, f"strip_{c}.png")
        err = make_strip(c, p)
        if err:
            bad.append(f"{c}: {err}")
            print(f"  ❌ {c} {err}")
        elif i % 8 == 0 or i == len(cases):
            print(f"  ... {i}/{len(cases)}")
    if bad:
        print(f"❌ {len(bad)} 个失败")
        return 1
    print(f"🎉 Done: {len(cases)} 张  {W}×{H}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""74_make_periodic_evidence.py — 周期性空白证据图（figkit 规格 1920×1080）。

> 2026-12-13。证据：沿内插轨迹逐帧统计像素 std，5K/10K 呈 **12 帧周期性塌陷**
> （原始机位正常、内插帧骤降），hisi/s1_p 恒定无周期 → 自重建作弊几何的直接证据。

出图（每张 1920×1080 满版，供 75 号 PPT 整页插入）：
  fig_periodic_curve.png   逐帧 std 曲线（四臂，原始机位标竖带）
  fig_mechanism.png        机制示意：10 层深度图叠加 vs 真实三维场景
  fig_evidence_grid.png    同帧四臂对比（机位帧 vs 内插帧）+ 数字

用法：
  python finesplat/74_make_periodic_evidence.py \\
      --interp-dir <interp_fourway_case1> --out <fig_dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MC_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(MC_DIR, "figkit"))

import numpy as np                                    # noqa: E402
from PIL import Image, ImageDraw                       # noqa: E402

import figlib as F                                     # noqa: E402
from chartlib import Axes                              # noqa: E402

ARMS = ["hisi", "s1_p", "5k", "10k"]
# 方法身份色（figkit SPEC §4：同一方法全图同色；本组为新增，登记在此）
ARM_COLOR = {
    "hisi": (181, 118, 58),     # 3DGS 精化系（参照）色位
    "s1_p": (47, 107, 181),     # SplatAnything v3 色位（官方 stage-1）
    "5k":   (192, 71, 60),      # RED：负结果
    "10k":  (214, 145, 45),     # AMBER：警示
}
ARM_NAME = {"hisi": "海思竞品", "s1_p": "官方 stage-1（输入位姿）",
            "5k": "本轮 5K", "10k": "本轮 10K"}


def log(m):
    print(m, flush=True)


def load_std(interp_dir):
    p = os.path.join(interp_dir, "periodic_std.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    raise SystemExit(f"❌ 缺 {p}（先跑统计）")


# ════════════════════════════════════════════════════════════════
# 图 1：逐帧 std 曲线（核心证据）
# ════════════════════════════════════════════════════════════════

def fig_curve(data, out):
    im, d = F.canvas()
    F.header(d, "5K/10K 沿内插轨迹呈 12 帧周期性塌陷，竞品与官方恒定",
             "逐帧像素标准差 · 原始机位（竖带）正常、内插帧骤降 → 高斯只在输入机位有内容")

    # 🔴 chartlib Axes：yticks 是纯数值列表，xticks 是 (值, 标签) 对
    ax = Axes(d, box=(150, 230, 1760, 760), xlim=(0, 108), ylim=(0, 90),
              xticks=[(i, str(i)) for i in range(0, 109, 12)],
              yticks=list(range(0, 91, 15)),
              xlabel="轨迹帧号（每 12 帧一个原始机位，其余 11 帧为内插位置）")

    # 原始机位竖带（frame 0,12,...,108）
    for k in range(0, 109, 12):
        ax.vband(max(k - 1.2, 0), min(k + 1.2, 108))

    for a in ARMS:
        ys = data[a]["all"]
        # dot=0：不画数据点（109 帧太密会糊成一片）
        ax.line(list(range(len(ys))), ys, ARM_COLOR[a],
                width=5 if a in ("5k", "10k") else 3, dot=0)

    # 🔴 chartlib legend 的 items 是 (name, color, dashed) 三元组
    # 图例横排放绘图区上方（y<230），避免压住 hisi/s1_p 的高位曲线
    lx = 150
    for a in ARMS:
        d.line([lx, 186, lx + 44, 186], fill=ARM_COLOR[a], width=6)
        F.text(d, (lx + 54, 174), ARM_NAME[a], 20, color=(50, 62, 78))
        lx += 54 + int(d.textlength(ARM_NAME[a], font=F.font(20))) + 56

    # 🔴 2026-12-13：标注与数字条一律从 data 现算，不硬编码
    #    （修 71 号 opacity C0 后机位帧 std 从 30 → 71，硬编码会留旧值误导）
    def _r(a):
        return data[a]["interp_mean"] / data[a]["kp_mean"]

    v10 = np.array(data["10k"]["all"])
    it10 = [v10[i] for i in range(len(v10)) if i % 12 != 0]
    ax.note(1180, 380, f"10K 内插帧 std 最低 {min(it10):.2f}"
                       f"（{'纯白无内容' if min(it10) < 1 else '几乎全白'}）",
            size=23, color=F.RED)
    ax.note(1180, 418, f"5K 内插帧降至机位帧的 {_r('5k')*100:.0f}%",
            size=21, color=F.AMBER)

    # 数字条
    y = 830
    items = []
    for a in ARMS:
        c = F.GREEN if _r(a) > 0.9 else F.RED
        items.append((a, f"机位 {data[a]['kp_mean']:.1f} / 内插 "
                          f"{data[a]['interp_mean']:.1f}", f"比值 {_r(a):.3f}", c))
    x = 150
    for a, l1, l2, c in items:
        F.rrect(d, (x, y, x + 400, y + 96), r=12, fill=F.CARD_FILL, outline=F.CARD_EDGE)
        d.rectangle([x, y + 14, x + 10, y + 82], fill=ARM_COLOR[a])
        F.text(d, (x + 26, y + 14), ARM_NAME[a], 21, color=F.INK, bold=True)
        F.text(d, (x + 26, y + 44), l1, 18, color=F.INK2)
        F.text(d, (x + 26, y + 68), l2, 19, color=c, bold=True)
        x += 420

    F.footer(d, "口径：case1 海思 10 帧（窗口压到 (9,9)，与训练分布 (40,75) 不可比）；"
                "内插轨迹 = 开链 Catmull-Rom + SLERP（与 hisilicon_bench/26 逐行等价）；"
                "5K/10K 的 PLY 为 10 视角高斯全叠加（200 万点），与竞品/官方单份 PLY 口径不同；"
                "opacity 已乘 SH DC 常数 C0（71 号已修）")
    im.save(out, optimize=True)
    log(f"  ✅ {out}")


# ════════════════════════════════════════════════════════════════
# 图 2：机制示意
# ════════════════════════════════════════════════════════════════

def fig_mechanism(out):
    im, d = F.canvas()
    F.header(d, "机制：每视角一层深度图，10 层叠加 ≠ 一个三维场景",
             "补丁 2xplat_stage1c_offset.patch:99-103 · dist=sigmoid(depth)×500，xyz=dist×rayd")

    # 左：自重建训练（uniform+uniform，100% 重叠）
    x0, y0 = 110, 230
    F.rrect(d, (x0, y0, x0 + 820, y0 + 560), r=14, fill=F.CARD_FILL, outline=F.CARD_EDGE)
    d.rectangle([x0, y0 + 16, x0 + 10, y0 + 56], fill=F.RED)
    F.text(d, (x0 + 28, y0 + 16), "自重建训练（本轮第一轮）", 30, bold=True)
    F.text(d, (x0 + 28, y0 + 58), "target 与 input 100% 重叠 → 无新视角监督", 20, color=F.INK2)

    # 画 10 条射线，各带一层深度图薄片（错开高度 = 每视角各一层，互不一致）
    cy = y0 + 300
    for i in range(10):
        px = x0 + 90 + i * 68
        d.line([px, cy + 130, px, cy - 150], fill=F.GRAY, width=2)
        d.ellipse([px - 5, cy + 125, px + 5, cy + 135], fill=F.INDIGO)
        # 薄片高度逐视角不同 → 直观表达「各画各的」
        yy = cy - 150 + (i * 37) % 90
        d.rectangle([px - 26, yy, px + 26, yy + 8], fill=F.RED)
    F.text(d, (x0 + 40, cy + 160), "● 输入机位 10 个", 19, color=F.INDIGO)
    F.text(d, (x0 + 40, cy + 192), "▬ 每视角一层深度图（高度各异 = 互不一致）", 19,
           color=F.RED)
    F.text(d, (x0 + 40, cy + 228), "→ 机位之间没有高斯 = 内插帧空白", 21,
           color=F.RED, bold=True)

    # 右：random target（E3，82.3% 新视角）
    x1 = 990
    F.rrect(d, (x1, y0, x1 + 820, y0 + 560), r=14, fill=F.CARD_FILL, outline=F.CARD_EDGE)
    d.rectangle([x1, y0 + 16, x1 + 10, y0 + 56], fill=F.GREEN)
    F.text(d, (x1 + 28, y0 + 16), "random target（E3 方案）", 30, bold=True)
    F.text(d, (x1 + 28, y0 + 58), "82.3% 监督来自未输入视角 → 强制跨视角一致", 20, color=F.INK2)

    cy = y0 + 300
    for i in range(10):
        px = x1 + 90 + i * 68
        d.line([px, cy + 130, px, cy - 150], fill=F.GRAY, width=2)
        d.ellipse([px - 5, cy + 125, px + 5, cy + 135], fill=F.INDIGO)
        yy = cy - 150 + (i * 37) % 90
        d.rectangle([px - 26, yy, px + 26, yy + 8], fill=F.RED)
    # 目标视角（绿色，夹在机位之间）→ 深度图被迫对齐到同一表面
    for i in range(9):
        px = x1 + 90 + i * 68 + 34
        d.ellipse([px - 5, cy + 125, px + 5, cy + 135], fill=F.GREEN)
        d.line([px, cy + 130, px, cy - 150], fill=F.GREEN, width=1)
        d.rectangle([px - 26, cy - 96, px + 26, cy - 88], fill=F.GREEN)
    F.text(d, (x1 + 40, cy + 160), "● 输入机位  ● 目标视角（新）", 19, color=F.INDIGO)
    F.text(d, (x1 + 40, cy + 192), "▬ 深度图必须对所有相机成立（绿=已对齐）", 19,
           color=F.GREEN)
    F.text(d, (x1 + 40, cy + 228), "→ 消除「贴相机」作弊自由度", 21,
           color=F.GREEN, bold=True)

    # 底部对照条
    y = 830
    F.rrect(d, (110, y, 1810, y + 100), r=12, fill=F.BG_SOFT, outline=F.RULE)
    d.rectangle([110, y + 14, 120, y + 86], fill=F.INDIGO)
    F.text(d, (140, y + 16), "重叠率实测（蒙特卡洛 1 万次，窗口 N∈[41,76]）", 21, bold=True)
    F.text(d, (140, y + 52),
           "uniform+uniform：10/10 重叠（100%）   →   uniform+random：期望 1.77/10 帧（17.7%），"
           "82.3% target 是新视角", 20, color=F.INK2)

    F.footer(d, "代码依据：patches/2xplat_stage1c_offset.patch:99-103（dist=sigmoid(depth)×max_dist=500，"
                "xyz=dist×rayd_gs+rayo_gs）；重叠率来源 finesplat/ABLATION_448_P8_GPP64_NEXT_ROUND.md §6.4")
    im.save(out, optimize=True)
    log(f"  ✅ {out}")


# ════════════════════════════════════════════════════════════════
# 图 3：同帧四臂对比（机位帧 vs 内插帧）
# ════════════════════════════════════════════════════════════════

def fig_grid(interp_dir, out):
    im, d = F.canvas()
    F.header(d, "同一轨迹位置：机位帧正常，内插帧空白",
             "上排 = 原始机位帧（frame 0）· 下排 = 内插帧（frame 6）· 四臂同轨迹同帧号")

    rows = [("原始机位 frame_0000", 0), ("内插位置 frame_0006", 6)]
    tile = 380                      # 🔴 380×2 + 标签/间距 ≈ 990 < 1029（figkit 硬约束）
    y = 176
    for label, fi in rows:
        F.text(d, (110, y), label, 24, bold=True,
               color=F.INK if fi == 0 else F.RED)
        y += 44
        x = 110
        for a in ARMS:
            p = os.path.join(interp_dir, f"frames_{a}", f"frame_{fi:04d}.png")
            if os.path.isfile(p):
                t = Image.open(p).convert("RGB").resize((tile, tile), Image.LANCZOS)
                im.paste(t, (x, y))
                dd = ImageDraw.Draw(im)
                dd.rectangle([x, y, x + 240, y + 34], fill=(27, 42, 65))
                F.text(dd, (x + 10, y + 6), ARM_NAME[a], 20, color=(255, 255, 255))
                # std 标注
                arr = np.asarray(t).astype(np.float32)
                F.text(dd, (x + 10, y + tile - 34),
                       f"std {arr.std():.2f}", 20, color=(255, 255, 255), bold=True)
            x += tile + 30
        y += tile + 22

    F.footer(d, "口径：渲染 704² 白底 alpha 合成（与主榜一致）；std = 整图像素标准差，"
                "0 表示纯白无内容；5K/10K 的 PLY 为 10 视角高斯全叠加，与竞品/官方单份 PLY 口径不同")
    im.save(out, optimize=True)
    log(f"  ✅ {out}")


def main():
    ap = argparse.ArgumentParser(description="周期性空白证据图")
    ap.add_argument("--interp-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = load_std(args.interp_dir)
    log("🚀 74_make_periodic_evidence")
    fig_curve(data, os.path.join(args.out, "fig_periodic_curve.png"))
    fig_mechanism(os.path.join(args.out, "fig_mechanism.png"))
    fig_grid(args.interp_dir, os.path.join(args.out, "fig_evidence_grid.png"))
    log("🎉 Done.")


if __name__ == "__main__":
    main()

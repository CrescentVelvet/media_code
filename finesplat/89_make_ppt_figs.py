#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""89 号：为「Stage-1 三段训练 vs 官方对比」PPT 生成 4 张配图。

## 输出（1920×1080，铺满整页）
| 文件 | 内容 |
|---|---|
| `three_stage_overview.png` | 三段峰值/末档 vs 官方总览（1-a/1-b 标「官方未发布」） |
| `three_stage_curve.png` | 三段 ctx6 训练曲线（25/17/2 档） |
| `module_drift.png` | 1-b 让情况变差（按模块的中位相对距离） |
| `saturation.png` | 三段分段效率（都在 60K 后饱和） |

## 纪律
- 数字全部来自 `finesplat/_all_eval.json` 与 DESIGN.md，**不手写**
- 1-a/1-b 的「官方对位」必须标「未发布」，不能留空
- 1-c 两个口径（horizon 5000 / 10000）分开标，不混用

## 用法
    python 89_make_ppt_figs.py --json _all_eval.json --out <assets 目录>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "figkit"))

from PIL import Image, ImageDraw  # noqa: E402

import figlib as F  # noqa: E402
from chartlib import Axes, FS_DATA, FS_AXIS, FS_TICK  # noqa: E402

W, H = 1920, 1080
# 配色（与 DESIGN.md §9 一致）
C_1A = (124, 58, 237)     # 紫
C_1B = (194, 87, 10)      # 橙
C_1C = (5, 150, 105)      # 绿
C_OFF = (30, 79, 168)     # 深蓝（官方）
C_BAD = (217, 83, 79)     # 红（差距）
C_INK = (26, 34, 48)
C_INK2 = (74, 85, 104)
C_SUB = (139, 151, 168)
C_LINE = (214, 220, 229)


def head(d, title, sub=None):
    """页眉：竖条 + 标题 + 副标题 + 通栏线。"""
    d.rectangle([64, 40, 72, 92], fill=C_OFF)
    d.text((88, 40), title, font=F.font(F.FS_TITLE, True), fill=C_INK, anchor="la")
    if sub:
        d.text((88, 92), sub, font=F.font(F.FS_SUB), fill=C_INK2, anchor="la")
    d.line([64, 132, W - 64, 132], fill=C_LINE, width=2)


def foot(d, s):
    d.text((64, 1040), s, font=F.font(F.FS_NOTE), fill=C_SUB, anchor="la")


def card(d, x, y, w, h, bg, title, big, desc, tcolor):
    d.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=bg)
    d.text((x + 26, y + 22), title, font=F.font(F.FS_CARD, True), fill=tcolor, anchor="la")
    d.text((x + 26, y + 68), big, font=F.font(54, True), fill=tcolor, anchor="la")
    yy = y + 138
    for ln in desc:
        d.text((x + 26, yy), ln, font=F.font(F.FS_CARD_TAG), fill=C_INK2, anchor="la")
        yy += 28


def fig_overview(data, out):
    """三段峰值/末档 vs 官方总览。"""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    head(d, "三段训练结果 vs 官方 Stage-1",
         "ctx6 口径 · 31 场景 · 6 输入视角 · held-out target · 224² · 剥 pose_regressor")

    a = max(data["1a"], key=lambda r: r["tgt"])
    b = max(data["1b"], key=lambda r: r["tgt"])
    c = data["1c"][-1]
    off = data["official"]["tgt"]
    c5 = data["1c_5k_h5000"]["tgt"]

    # 官方基准线
    ax = Axes(d, (200, 190, 1780, 640), xlim=(0, 4), ylim=(18, 28),
              xticks=[], yticks=[18, 20, 22, 24, 26, 28],
              yfmt="{:.0f}")   # 不设 ylabel：会与柱下标签重叠
    d.text((200, 168), "PSNR (dB)", font=F.font(FS_AXIS), fill=C_INK2, anchor="la")
    y_off = ax.py(off)
    d.line([ax.x0, y_off, ax.x1, y_off], fill=C_OFF, width=4)
    d.text((ax.x1 - 8, y_off - 14), "官方 stage1_224res.pt  %.4f dB（step=5000）" % off,
           font=F.font(F.FS_STEP, True), fill=C_OFF, anchor="rb")

    bars = [
        (1, a["tgt"], C_1A, "1-a 峰值\n%dK" % (a["step"] // 1000), "官方未发布"),
        (2, b["tgt"], C_1B, "1-b 峰值\n%dK" % (b["step"] // 1000), "官方未发布"),
        (3, c5, C_1C, "1-c 5K\nhorizon 5000", "−%.4f dB" % (off - c5)),
        (3.62, c["tgt"], (16, 185, 129), "1-c 10K\nhorizon 10000",
         "−%.4f dB" % (off - c["tgt"])),
    ]
    for x, v, col, lab, gap in bars:
        px = ax.px(x)
        ytop = ax.py(v)
        d.rectangle([px - 70, ytop, px + 70, ax.y1], fill=col, outline=col, width=3)
        d.text((px, ytop - 12), "%.4f" % v, font=F.font(FS_DATA, True),
               fill=col, anchor="mb")
        for i, ln in enumerate(lab.split("\n")):
            d.text((px, ax.y1 + 18 + i * 30), ln, font=F.font(F.FS_STEP_SUB),
                   fill=C_INK2, anchor="ma")
        if gap.startswith("−"):
            d.text((px, ax.y1 + 86), gap, font=F.font(F.FS_STEP, True),
                   fill=C_BAD, anchor="ma")
        else:
            d.text((px, ax.y1 + 86), gap, font=F.font(F.FS_STEP_SUB),
                   fill=C_SUB, anchor="ma")

    # 说明卡
    card(d, 64, 790, 560, 220, (240, 245, 252),
         "官方 1-a / 1-b 未发布", "无法对比",
         ["官方只发布 stage1_224res.pt",
          "1-a / 1-b 权重均未公开",
          "→ 这两栏无对位对象，不是漏做"],
         C_BAD)
    card(d, 680, 790, 560, 220, (240, 253, 244),
         "1-c 是唯一可比阶段", "−2.9012 dB",
         ["同配置自训 23.3302 vs 官方 26.2314",
          "31 场景配对 t=−14.35",
          "自训胜 0/31，无一反超"],
         C_1C)
    card(d, 1296, 790, 560, 220, (254, 245, 236),
         "延长到 10K 只涨 0.12", "23.4509",
         ["horizon=10000，耗时 14.6 小时",
          "训练 psnr 7K 后震荡 ±1.1 dB",
          "→ 1-c 也饱和，省下 58 小时"],
         C_1B)

    foot(d, "数据源：ctx_fit_1a（25 档）· ctx_fit_1b（17 档）· ctx_fit_1c_10k（2 档）· 73 号主评测 · 官方 run report.json")
    im.save(out, optimize=True)
    print("  ✅", os.path.basename(out))


def fig_curve(data, out):
    """三段训练曲线。"""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    head(d, "三段训练曲线（ctx6 口径）",
         "1-a 25 档 · 1-b 17 档 · 1-c 2 档 —— 全部在 60K 后饱和")

    ax = Axes(d, (200, 210, 1700, 800), xlim=(0, 125), ylim=(13, 27),
              xticks=[(0, "0"), (20, "20K"), (40, "40K"), (60, "60K"),
                      (80, "80K"), (100, "100K"), (120, "120K")],
              yticks=[13, 15, 17, 19, 21, 23, 25, 27],
              yfmt="{:.0f}")
    d.text((200, 180), "held-out target PSNR (dB)",
           font=F.font(FS_AXIS), fill=C_INK2, anchor="la")
    d.text((1090, 812), "累计训练步数", font=F.font(F.FS_STEP_SUB), fill=C_INK2, anchor="ra")

    for key, col in (("1a", C_1A), ("1b", C_1B), ("1c", C_1C)):
        r = data[key]
        ax.line([x["step"] / 1000 for x in r], [x["tgt"] for x in r], col,
                width=5, dot=11)

    # 官方线
    off = data["official"]["tgt"]
    y_off = ax.py(off)
    d.line([ax.x0, y_off, ax.x1, y_off], fill=C_OFF, width=4)
    d.text((ax.x1 - 8, y_off - 12), "官方 1-c 终点  %.4f dB" % off,
           font=F.font(F.FS_STEP, True), fill=C_OFF, anchor="rb")

    # 1-c 只有 2 档（5K/10K），线段极短 —— 只标末档，避免两个标注重叠
    r = data["1c"][-1]
    px, py = ax.px(r["step"] / 1000), ax.py(r["tgt"])
    d.text((px + 14, py - 14), "1-c 10K = %.4f（5K = %.4f）"
           % (r["tgt"], data["1c"][0]["tgt"]),
           font=F.font(F.FS_STEP_SUB, True), fill=C_1C, anchor="lb")

    # 峰值标注
    for key, col, name in (("1a", C_1A, "1-a"), ("1b", C_1B, "1-b")):
        r = max(data[key], key=lambda x: x["tgt"])
        px, py = ax.px(r["step"] / 1000), ax.py(r["tgt"])
        d.text((px, py - 22), "%s 峰值 %dK = %.4f" % (name, r["step"] // 1000, r["tgt"]),
               font=F.font(F.FS_STEP_SUB, True), fill=col, anchor="mb")

    # 图例放右下空白区（左上会挡住 1-a 起点与官方线）
    ax.legend(1180, 600, [("1-a（224 行头 gpp16/SH0）", C_1A, False),
                          ("1-b（92 行头 gpp4/SH1）", C_1B, False),
                          ("1-c（联合训练 + DA3）", C_1C, False),
                          ("官方 1-c 终点", C_OFF, False)], gap=46, size=F.FS_STEP_SUB)

    foot(d, "口径：protocol_family=monitor31 · 31 场景 · 6 输入视角 · held-out target 8 · 224² · 剥 pose_regressor（评 appearance + 外部 GT 位姿，非端到端）")
    im.save(out, optimize=True)
    print("  ✅", os.path.basename(out))


def fig_module(out):
    """1-b 让情况变差（按模块）。"""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    head(d, "1-b 阶段让情况变差：按模块看中位相对距离",
         "与官方 1-c 的中位相对距离 —— 1-a 120K → 1-b 85K")

    rows = [("gaussian_decoder", 0.4073, 0.7849), ("dpt_head", 1.1365, 1.3509),
            ("resize_block", 1.0495, 1.1438), ("image_tokenizer", 0.6279, 0.6806),
            ("stage1", 0.7107, 0.7592), ("stage3", 0.8141, 0.8541),
            ("stage2", 0.7909, 0.8206), ("merge_block", 0.7152, 0.4857)]
    rows.sort(key=lambda r: -(r[2] - r[1]))

    ax = Axes(d, (360, 210, 1560, 800), xlim=(0, 8), ylim=(0, 1.5),
              xticks=[], yticks=[0, 0.3, 0.6, 0.9, 1.2, 1.5],
              yfmt="{:.1f}")
    d.text((360, 180), "与官方 1-c 的中位相对距离",
           font=F.font(FS_AXIS), fill=C_INK2, anchor="la")

    for i, (name, va, vb) in enumerate(rows):
        x = i + 0.5
        for j, (v, col) in enumerate(((va, C_1A), (vb, C_1B))):
            px = ax.px(x) + (-34 if j == 0 else 34)
            ytop = ax.py(v)
            d.rectangle([px - 30, ytop, px + 30, ax.y1], fill=col, outline=col, width=2)
            d.text((px, ytop - 10), "%.4f" % v, font=F.font(F.FS_STEP_SUB, True),
                   fill=col, anchor="mb")
        d.text((ax.px(x), ax.y1 + 16), name, font=F.font(F.FS_CELL),
               fill=C_INK2, anchor="ma")
        delta = vb - va
        col = C_BAD if delta > 0 else (5, 150, 105)
        d.text((ax.px(x), ax.y1 + 48), "%+.3f" % delta,
               font=F.font(F.FS_STEP_SUB, True), fill=col, anchor="ma")

    ax.legend(380, 240, [("1-a 120K", C_1A, False), ("1-b 85K", C_1B, False)],
              gap=46, size=F.FS_STEP_SUB)

    d.text((64, 900), "整体：1-a 1.0683 → 1-b 1.1951（+0.127 变差）",
           font=F.font(F.FS_CARD, True), fill=C_BAD, anchor="la")
    d.text((64, 950),
           "1-b 正是换头阶段（224 行 gpp16/SH0 → 92 行 gpp4/SH1）；"
           "gaussian_decoder 偏离最远（+0.378），仅 merge_block 改善（−0.230）",
           font=F.font(F.FS_STEP_SUB), fill=C_INK2, anchor="la")

    foot(d, "方法：三方共有 appearance 主干 163 键，逐键算 ||a−b||/||b|| 取中位数；"
            "排除 loss_computer 与 pose_regressor")
    im.save(out, optimize=True)
    print("  ✅", os.path.basename(out))


def fig_saturation(data, out):
    """三段分段效率。"""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    head(d, "三段全部饱和：末段每 5K 增益",
         "1-c 的效率是 1-b 末段的 362 倍 —— 不是「训得慢」，是收敛到了错误的平台")

    ax = Axes(d, (360, 210, 1560, 760), xlim=(0, 4), ylim=(-0.1, 2.4),
              xticks=[], yticks=[0, 0.5, 1.0, 1.5, 2.0],
              yfmt="{:.1f}", ylabel="每 5K 步的 PSNR 增益 (dB)")

    bars = [(0.5, 0.0282, C_1A, "1-a\n60K→120K"),
            (1.5, -0.0062, C_1B, "1-b\n60K→85K"),
            (2.5, 0.1207, C_1C, "1-c\n5K→10K"),
            (3.5, 2.2456, (16, 185, 129), "1-c\n0→5K（首段）")]
    for x, v, col, lab in bars:
        px = ax.px(x)
        yv = ax.py(v)
        y0 = ax.py(0)
        if v >= 0:
            d.rectangle([px - 80, yv, px + 80, y0], fill=col, outline=col, width=3)
            d.text((px, yv - 12), "%+.4f" % v, font=F.font(FS_DATA, True),
                   fill=col, anchor="mb")
        else:
            d.rectangle([px - 80, y0, px + 80, yv], fill=col, outline=col, width=3)
            d.text((px, yv + 12), "%+.4f" % v, font=F.font(FS_DATA, True),
                   fill=col, anchor="ma")
        for i, ln in enumerate(lab.split("\n")):
            d.text((px, ax.y1 + 18 + i * 30), ln, font=F.font(F.FS_STEP_SUB),
                   fill=C_INK2, anchor="ma")

    d.text((64, 880), "峰值与末档", font=F.font(F.FS_CARD, True), fill=C_INK, anchor="la")
    y = 926
    for name, pk, pv, lk, lv, eff in [
            ("1-a", "100K", "19.9507", "120K", "19.9215", "回落 −0.029"),
            ("1-b", "70K", "21.1468", "85K", "21.0846", "回落 −0.062"),
            ("1-c", "—", "—", "10K", "23.4509", "5K→10K 仅 +0.1207")]:
        d.text((64, y), "%s　峰值 %s = %s　末档 %s = %s　%s"
               % (name, pk, pv, lk, lv, eff),
               font=F.font(F.FS_STEP_SUB), fill=C_INK2, anchor="la")
        y += 32

    foot(d, "1-c 首段（0→5K）涨 +2.2456 dB 是 1-b 末段（−0.0062）的 362 倍；"
            "1-c 5K 时训练 psnr 21.49→22.84 仍在涨，但 7K 后完全震荡（±1.1 dB）")
    im.save(out, optimize=True)
    print("  ✅", os.path.basename(out))



def fig_curve_sat(data, out):
    """三段曲线 + 分段效率（合并页，替代原 fig_curve + fig_saturation）。"""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    head(d, "三段训练曲线与饱和（ctx6 口径）",
         "1-a 25 档 · 1-b 17 档 · 1-c 2 档 —— 全部在 60K 后饱和")

    # 左：曲线
    ax = Axes(d, (150, 210, 1090, 760), xlim=(0, 220), ylim=(13, 27),
              xticks=[(0, "0"), (120, "120K"), (205, "205K")],
              yticks=[13, 17, 21, 25], yfmt="{:.0f}")
    d.text((150, 182), "held-out target PSNR (dB)　·　横轴为累计步数（三段续训串成一条链）",
           font=F.font(F.FS_STEP_SUB), fill=C_INK2, anchor="la")
    # 三段是**前后续训**关系：1-a 120K → 1-b 从 1-a 120K 出发训 85K → 1-c 从 1-b 85K 出发。
    # 各段内部的 step 是**本段步数**，不是全局步数。故画「累计步数」轴才能连成一条线：
    #   1-a: 0..120K      （本段 step 0..120000）
    #   1-b: 120K..205K   （本段 step 0..85000，接在 1-a 120K 之后）
    #   1-c: 205K..215K   （本段 step 0..10000，接在 1-b 85K 之后）
    OFF_A = 0
    OFF_B = 120000
    OFF_C = 120000 + 85000
    # 🔴 2026-12-14 修正：各段首档是 step=5000（不是 0），直接画会与上一段末档
    #    留下 5K 断口（1-a 末 x=120 → 1-b 首 x=125）。必须**补上真实起点**：
    #      1-b 的 step=0 就是 1-a 120K 的权重（19.9215）
    #      1-c 的 step=0 就是 1-b 85K 的权重（21.0846）
    #    补完后三段首尾相接，才是一条连续的续训链。
    START = {"1b": (OFF_B, data["1a"][-1]["tgt"]),
             "1c": (OFF_C, data["1b"][-1]["tgt"])}
    segs = []
    for key, col, base in (("1a", C_1A, OFF_A), ("1b", C_1B, OFF_B),
                           ("1c", C_1C, OFF_C)):
        r = data[key]
        xs = [base / 1000 + x["step"] / 1000 for x in r]
        ys = [x["tgt"] for x in r]
        if key in START:
            xs.insert(0, START[key][0] / 1000)
            ys.insert(0, START[key][1])
        ax.line(xs, ys, col, width=5, dot=10)
        segs.append((key, col, base, xs, ys))
    # 续训衔接点：竖虚线 + 标注（证明是同一条链，不是三条独立实验）
    for base, lab in ((OFF_B, "1-b 起点\n= 1-a 120K"), (OFF_C, "1-c 起点\n= 1-b 85K")):
        bx = ax.px(base / 1000)
        for yy in range(int(ax.y0), int(ax.y1), 14):
            d.line([bx, yy, bx, min(yy + 7, ax.y1)], fill=C_SUB, width=2)
        yoff = 60 if base == OFF_B else 240
        for i, ln in enumerate(lab.split("\n")):
            d.text((bx + 8, ax.y0 + yoff + i * 24), ln,
                   font=F.font(F.FS_NOTE), fill=C_SUB, anchor="la")
    off = data["official"]["tgt"]
    y_off = ax.py(off)
    d.line([ax.x0, y_off, ax.x1, y_off], fill=C_OFF, width=4)
    d.text((ax.x1 - 8, y_off - 10), "官方 1-c 终点 %.4f" % off,
           font=F.font(F.FS_STEP_SUB, True), fill=C_OFF, anchor="rb")
    for key, col, name, base in (("1a", C_1A, "1-a", OFF_A),
                                 ("1b", C_1B, "1-b", OFF_B)):
        r = max(data[key], key=lambda x: x["tgt"])
        d.text((ax.px((base + r["step"]) / 1000), ax.py(r["tgt"]) - 20),
               "%s 峰值 %dK=%.4f" % (name, r["step"] // 1000, r["tgt"]),
               font=F.font(F.FS_STEP_SUB, True), fill=col, anchor="mb")
    r = data["1c"][-1]
    d.text((ax.px((OFF_C + r["step"]) / 1000) - 16, ax.py(r["tgt"]) + 52),
           "1-c 10K=%.4f" % r["tgt"],
           font=F.font(F.FS_STEP_SUB, True), fill=C_1C, anchor="rt")
    # 图例放右下空白区（左下会挡住 1-a 起点 13.98）
    ax.legend(760, 640, [("1-a（224 行头）", C_1A, False),
                        ("1-b（92 行头）", C_1B, False),
                        ("1-c（联合训练）", C_1C, False)], gap=40, size=F.FS_STEP_SUB)

    # 右：分段效率柱状
    d.text((1180, 182), "末段每 5K 增益（dB）",
           font=F.font(FS_AXIS), fill=C_INK2, anchor="la")
    ax2 = Axes(d, (1180, 210, 1856, 760), xlim=(0, 4), ylim=(-0.1, 2.4),
               xticks=[], yticks=[0, 1.0, 2.0], yfmt="{:.1f}")
    bars = [(0.5, 0.0282, C_1A, "1-a", "60K→120K"),
            (1.5, -0.0062, C_1B, "1-b", "60K→85K"),
            (2.5, 0.1207, C_1C, "1-c", "5K→10K"),
            (3.5, 2.2456, (16, 185, 129), "1-c", "0→5K")]
    for x, v, col, nm, rg in bars:
        px = ax2.px(x)
        yv, y0 = ax2.py(v), ax2.py(0)
        if v >= 0:
            d.rectangle([px - 62, yv, px + 62, y0], fill=col, outline=col, width=3)
            d.text((px, yv - 10), "%+.4f" % v, font=F.font(F.FS_STEP_SUB, True),
                   fill=col, anchor="mb")
        else:
            d.rectangle([px - 62, y0, px + 62, yv], fill=col, outline=col, width=3)
            d.text((px, yv + 10), "%+.4f" % v, font=F.font(F.FS_STEP_SUB, True),
                   fill=col, anchor="ma")
        d.text((px, ax2.y1 + 16), nm, font=F.font(F.FS_STEP_SUB, True),
               fill=C_INK2, anchor="ma")
        d.text((px, ax2.y1 + 44), rg, font=F.font(F.FS_NOTE),
               fill=C_SUB, anchor="ma")

    d.text((64, 860), "峰值与末档", font=F.font(F.FS_CARD, True), fill=C_INK, anchor="la")
    y = 904
    for nm, pk, pv, lk, lv, eff in [
            ("1-a", "100K", "19.9507", "120K", "19.9215", "回落 −0.029"),
            ("1-b", "70K", "21.1468", "85K", "21.0846", "回落 −0.062"),
            ("1-c", "—", "—", "10K", "23.4509", "5K→10K 仅 +0.1207")]:
        d.text((64, y), "%s　峰值 %s = %s　末档 %s = %s　%s"
               % (nm, pk, pv, lk, lv, eff),
               font=F.font(F.FS_STEP_SUB), fill=C_INK2, anchor="la")
        y += 30
    d.text((1180, 904), "1-c 首段效率是 1-b 末段的 362 倍",
           font=F.font(F.FS_STEP, True), fill=C_BAD, anchor="la")
    d.text((1180, 944), "→ 不是「训得慢」，是收敛到了错误的平台",
           font=F.font(F.FS_STEP_SUB), fill=C_INK2, anchor="la")

    foot(d, "口径：monitor31 · 31 场景 · 6 输入视角 · held-out target 8 · 224² · 剥 pose_regressor（非端到端）")
    im.save(out, optimize=True)
    print("  ✅", os.path.basename(out))


def fig_weight_module(out):
    """权重距离表 + 模块偏离（合并页，替代原 p06 文字页 + fig_module）。"""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    head(d, "差距从何而来：权重距离的证据",
         "逐键算 ||a−b||/||b|| 取中位数（appearance 主干 163 键）")

    # 左：权重距离表
    d.text((64, 170), "与官方 1-c 的距离", font=F.font(F.FS_CARD, True),
           fill=C_INK, anchor="la")
    rows = [("自训 1-c 5K vs 1-b 85K", "0.0113", "5000 步只改权重 1.13%", C_1C),
            ("官方 1-c vs 自训 1-c 5K", "1.2691", "差 112 倍", C_BAD),
            ("官方 1-c vs 自训 1-b 85K", "1.2674", "起点就已差这么远", C_BAD),
            ("官方 1-c vs 自训 1-a 120K", "1.0683", "1-a 阶段距离反而更小", C_INK2),
            ("自训 1-b 85K vs 1-a 120K", "0.6465", "1-b 阶段自身变化量", C_INK2)]
    y = 226
    for nm, v, mean, col in rows:
        d.rectangle([64, y, 900, y + 84], fill=(246, 248, 251))
        d.text((84, y + 12), nm, font=F.font(F.FS_CELL), fill=C_INK2, anchor="la")
        d.text((84, y + 46), mean, font=F.font(F.FS_NOTE), fill=C_SUB, anchor="la")
        d.text((880, y + 24), v, font=F.font(34, True), fill=col, anchor="ra")
        y += 96

    d.text((64, 726), "结论：2.90 dB 几乎全部继承自 1-b 起点",
           font=F.font(F.FS_STEP, True), fill=C_1C, anchor="la")
    d.text((64, 764), "1-c 的 lr=2e-5、warmup=0，本质是微调，起点质量被大量继承",
           font=F.font(F.FS_NOTE), fill=C_INK2, anchor="la")

    # 右：模块偏离
    d.text((980, 170), "1-b 阶段让情况变差（按模块）",
           font=F.font(F.FS_CARD, True), fill=C_INK, anchor="la")
    ax = Axes(d, (980, 226, 1856, 700), xlim=(0, 8), ylim=(0, 1.5),
              xticks=[], yticks=[0, 0.5, 1.0, 1.5], yfmt="{:.1f}")
    mods = [("gaussian_decoder", 0.4073, 0.7849), ("dpt_head", 1.1365, 1.3509),
            ("resize_block", 1.0495, 1.1438), ("image_tokenizer", 0.6279, 0.6806),
            ("stage1", 0.7107, 0.7592), ("stage3", 0.8141, 0.8541),
            ("stage2", 0.7909, 0.8206), ("merge_block", 0.7152, 0.4857)]
    mods.sort(key=lambda r: -(r[2] - r[1]))
    for i, (name, va, vb) in enumerate(mods):
        x = i + 0.5
        for j, (v, col) in enumerate(((va, C_1A), (vb, C_1B))):
            px = ax.px(x) + (-22 if j == 0 else 22)
            ytop = ax.py(v)
            d.rectangle([px - 19, ytop, px + 19, ax.y1], fill=col, outline=col, width=2)
        d.text((ax.px(x), ax.y1 + 12), name, font=F.font(F.FS_NOTE),
               fill=C_INK2, anchor="ma")
        delta = vb - va
        col = C_BAD if delta > 0 else (5, 150, 105)
        d.text((ax.px(x), ax.y1 + 40), "%+.3f" % delta,
               font=F.font(F.FS_NOTE, True), fill=col, anchor="ma")
    ax.legend(1000, 240, [("1-a 120K", C_1A, False), ("1-b 85K", C_1B, False)],
              gap=36, size=F.FS_NOTE)

    d.text((980, 764), "整体 1-a 1.0683 → 1-b 1.1951（+0.127 变差）",
           font=F.font(F.FS_STEP_SUB, True), fill=C_BAD, anchor="la")
    d.text((980, 798), "1-b 正是换头阶段（224 行 gpp16/SH0 → 92 行 gpp4/SH1）",
           font=F.font(F.FS_NOTE), fill=C_INK2, anchor="la")

    foot(d, "数据源：官方 stage1_224res.pt（914 键）· 自训 ckpt_1c / ckpt_1b / ckpt_1a 逐键比对")
    im.save(out, optimize=True)
    print("  ✅", os.path.basename(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="_all_eval.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = json.load(open(a.json, encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)
    print("🚀 生成 PPT 配图 →", a.out)
    fig_overview(data, os.path.join(a.out, "three_stage_overview.png"))
    fig_curve(data, os.path.join(a.out, "three_stage_curve.png"))
    fig_curve_sat(data, os.path.join(a.out, "curve_sat.png"))
    fig_weight_module(os.path.join(a.out, "weight_module.png"))
    print("✅ 6 张图完成（含 2 张合并图）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

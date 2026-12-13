#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""76_make_overlap_fig.py — context/target 重叠率机制图（figkit 1920×1080）。

> 2026-12-13。回答峰哥三问：重叠率怎么算 / (40,75) 是什么 / 与官方差异。
> 全部口径回原文核实（dynamic_dataset.py、dataset_utils.py、官方 yaml、补丁）。

出图：fig_overlap_mechanism.png
用法：python finesplat/76_make_overlap_fig.py --out <fig_dir>
"""
from __future__ import annotations

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPT_DIR), "figkit"))

import numpy as np                                    # noqa: E402
from PIL import Image, ImageDraw                       # noqa: E402

import figlib as F                                     # noqa: E402


def fig_mechanism(out):
    im, d = F.canvas()
    F.header(d, "重叠率怎么来：候选窗口 (40,75) 内抽 10 帧，target 采样方式决定重合度",
             "官方 target=random（我们改成 uniform）→ 100% 重叠；E3 改回 random → 期望 17.7%")

    # ── ① 窗口是什么：一条时间轴 ──
    y0 = 168
    F.text(d, (64, y0), "① 候选窗口：从场景 400 帧里随机截一段连续帧，长度 N 均匀取 41~76",
           21, color=F.INK, bold=True)
    ax_y = y0 + 76
    x0, x1 = 90, 1830
    d.line([x0, ax_y, x1, ax_y], fill=F.RULE, width=3)
    for i in range(0, 41):
        x = x0 + (x1 - x0) * i / 40
        d.line([x, ax_y - 6, x, ax_y + 6], fill=F.GRAY, width=1)
    F.text(d, (x0, ax_y + 14), "帧 0", 16, color=F.INK2)
    F.text(d, (x1 - 40, ax_y + 14), "帧 399", 16, color=F.INK2)
    wx0 = x0 + (x1 - x0) * 0.30
    wx1 = x0 + (x1 - x0) * 0.46
    d.rectangle([wx0, ax_y - 20, wx1, ax_y + 20], fill=(232, 238, 248),
                outline=F.INDIGO, width=2)
    F.text(d, (wx1 + 16, ax_y - 14), "候选窗口 N 帧", 19, color=F.INDIGO, bold=True)
    F.text(d, (wx1 + 16, ax_y + 10),
           "N = frame_dist + 1，frame_dist = randint(40, 76) 均匀",
           15, color=F.INK2)

    # ── ② 两种采样方式对比 ──
    y1 = 318
    for side, (title, color, tag, sel) in enumerate([
        ("② 本轮基线：uniform + uniform", F.RED, "100% 重叠",
         "input = linspace(0, N-1, 10)　target = linspace(0, N-1, 10)　→ 索引数学等价"),
        ("② E3：uniform + random", F.GREEN, "17.7% 重叠",
         "input = linspace(0, N-1, 10)　target = random.choice(N, 10, 无放回)"),
    ]):
        x = 64 + side * 920
        F.rrect(d, (x, y1, x + 872, y1 + 262), r=14, fill=F.CARD_FILL,
                outline=F.CARD_EDGE)
        d.rectangle([x, y1 + 16, x + 10, y1 + 56], fill=color)
        F.text(d, (x + 28, y1 + 16), title, 25, bold=True)
        F.text(d, (x + 28, y1 + 52), sel, 16, color=F.INK2)

        # 画 10 个 input 点 + 10 个 target 点
        ty = y1 + 138
        F.text(d, (x + 28, ty - 34), "input（uniform，两种配置相同）", 16, color=F.INK2)
        n_slots_in = 40
        for i in range(10):
            slot = int(round(i * (n_slots_in - 1) / 9))
            px = x + 60 + slot * (780 - 60) / (n_slots_in - 1)
            d.ellipse([px - 8, ty - 8, px + 8, ty + 8], fill=F.INDIGO)
        ty2 = y1 + 202
        F.text(d, (x + 28, ty2 - 34), "target", 16, color=F.INK2)
        # 🔴 uniform：target 索引 = linspace(0,N-1,10) 与 input 完全相同
        #    random ：target 从 N 个候选里无放回抽 10 个 → 多数落在 input 之间
        #    示意按 0..N-1 连续轴画：input 均匀铺 10 个，random target 大多错位
        n_slots = 40                       # 示意轴细分
        if side == 0:
            tpos = [int(round(i * (n_slots - 1) / 9)) for i in range(10)]
        else:
            rng = np.random.RandomState(777)
            tpos = sorted(rng.choice(n_slots, 10, replace=False).tolist())
        for tp in tpos:
            px = x + 60 + tp * (780 - 60) / (n_slots - 1)
            d.ellipse([px - 8, ty2 - 8, px + 8, ty2 + 8], fill=color,
                      outline=(255, 255, 255), width=2)
        # 重叠标记：target 与 input 位置相同处连线
        in_pos = {int(round(i * (n_slots - 1) / 9)) for i in range(10)}
        n_ov = sum(1 for tp in tpos if tp in in_pos)
        for tp in tpos:
            if tp in in_pos:
                px = x + 60 + tp * (780 - 60) / (n_slots - 1)
                d.line([px, ty + 10, px, ty2 - 10], fill=color, width=2)
        F.text(d, (x + 640, y1 + 18), tag, 22, color=color, bold=True)
        F.text(d, (x + 640, y1 + 48),
               f"本图示意重合 {n_ov}/10 帧" if side else "target 索引 ≡ input 索引",
               15, color=F.INK2)

    # ── ③ 重叠率公式与蒙特卡洛 ──
    y2 = 612
    F.rrect(d, (64, y2, 1856, y2 + 168), r=14, fill=F.BG_SOFT, outline=F.RULE)
    F.text(d, (92, y2 + 16), "③ 重叠率 = 期望重合帧数 / 10", 22, bold=True)
    F.text(d, (92, y2 + 54),
           "random target 从 N 个候选里无放回抽 10 个，与 uniform input 的 10 个位置",
           18, color=F.INK2)
    F.text(d, (92, y2 + 82),
           "重合期望 = 10 × 10 / N = 100 / N；N 均匀取 41~76 → E[100/N] ≈ 1.77 帧 = 17.7%",
           18, color=F.INK2)
    F.text(d, (92, y2 + 116),
           "蒙特卡洛 1 万次（seed=777）：1.772，与理论 1.767 一致　·　"
           "分布：0 帧 12.7% / 1 帧 31.0% / 2 帧 31.1% / 3 帧 18.1% / 4 帧 5.7%",
           17, color=F.INDIGO, bold=True)

    # ── ④ 与官方的差异 ──
    y3 = 812
    F.rrect(d, (64, y3, 1856, y3 + 168), r=14, fill=(253, 243, 242),
            outline=F.RED)
    d.rectangle([64, y3 + 16, 74, y3 + 56], fill=F.RED)
    F.text(d, (92, y3 + 16), "④ 与官方设置的差异（本实验 yaml 偏离了官方）", 22,
           bold=True)
    F.text(d, (92, y3 + 54),
           "官方 train_update_dynamic.yaml:36  target_frame_select_type = random",
           18, color=F.INK)
    F.text(d, (92, y3 + 82),
           "本实验 exp448 yaml:101 改成 uniform —— 理由（yaml:99-100 注释）："
           "「官方是 random，target/input 通常不是同一组帧，PSNR 口径不可解释」",
           17, color=F.INK2)
    F.text(d, (92, y3 + 112),
           "⇒ E3 不是「恢复官方」：官方 target 数是 [6,6,6,1] ≠ input 数，10 视角无官方档。"
           "E3 实为「官方思路(random) + 本地 10v/10tgt 档」的混合",
           17, color=F.RED, bold=True)

    F.footer(d, "源码依据：dynamic_dataset.py:24-30 窗口表 / :161-186 采样 / "
                "dataset_utils.py:151-159 窗口生成 / :179-183 uniform / :219-220 random；"
                "补丁 2xplat_exp448_stop_v10.patch 自标 (40,75) 是**内插设定非官方实测**")
    im.save(out, optimize=True)
    print(f"  ✅ {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("🚀 76_make_overlap_fig")
    fig_mechanism(os.path.join(a.out, "fig_overlap_mechanism.png"))
    print("🎉 Done.")


if __name__ == "__main__":
    main()

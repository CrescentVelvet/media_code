#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""90 号：为 PPT 生成「官方 vs 1-a vs 1-b vs 1-c」内插渲染对比页。

## 素材（全部已在 D 盘，2026-12-14 渲染）
| 臂 | 来源 | 权重 | 高斯数 |
|---|---|---|---|
| 官方 s1_p | `interp_fourway_case1/frames_s1_p` | stage1_224res（step=5000） | 125,440 |
| 自训 1-a | `interp_stage_case1/1a/frames` | ckpt_100000_ema | **501,760**（gpp16） |
| 自训 1-b | `interp_stage_case1/1b/frames` | ckpt_70000_ema | 125,440（gpp4） |
| 自训 1-c 5K | `interp_fourway_case1/frames_5k` | horizon 5000 | 125,440 |
| 自训 1-c 10K | `interp_fourway_case1/frames_10k` | horizon 10000 | 125,440 |

## 🔴 口径限定（PPT 必须写）
- 轨迹：开链 Catmull-Rom + SLERP，10 个 context 机位，12 帧/段 × 9 段 + 1 = 109 帧；
  正放 + 倒放 = 217 视频帧，24 fps，**渲染 704×704**（输入各自 224²）
- **内插视角 = 非输入位置** —— 这是 10 帧数据下唯一可行的「真留出」替代
- ⚠️ **1-a 高斯数 501,760 是 1-b/1-c/官方（125,440）的 4 倍**
  （1-a 是 gpp16、224 行头；1-b 起换成 gpp4、92 行头）——**不能只看 PSNR 归因**
- 1-a/1-b 走 76 号（forward 捕获，不走 PLY 往返）；官方/1-c 走 73 号（PLY 往返）
  —— 两条路径，但都是「同一份高斯换相机看」

## 用法
    python 90_make_interp_compare.py --out <assets 目录>
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "figkit"))

from PIL import Image, ImageDraw  # noqa: E402

import figlib as F  # noqa: E402

W, H = 1920, 1080
C_OFF = (30, 79, 168)
C_1A = (124, 58, 237)
C_1B = (194, 87, 10)
C_1C = (5, 150, 105)
C_1C2 = (16, 185, 129)
C_INK = (26, 34, 48)
C_INK2 = (74, 85, 104)
C_SUB = (139, 151, 168)
C_LINE = (214, 220, 229)
C_BAD = (217, 83, 79)

# 🔴 2026-12-14 踩坑：Windows Python 不认 `/d/...`（那是 Git Bash 的写法），
#    os.path.isfile 全返回 False → 五臂全渲染成「缺帧」。必须写 `D:/`。
ROOT = "D:/output/results/finesplat_results"
# 🔴 2026-12-14 实测：73 号（PLY 往返）渲的 5k/10k 有 61/68 帧**纯色**（std≈0），
#    是渲染 bug，不是拼图问题；1-a/1-b/官方 109 帧全有效。
#    改用 76 号（forward 捕获，不走 PLY）重渲 1-c 5K → 109 帧全有效。
#    10K 本机无剥离件，暂不出（要出需先从服务器拉 1.53GB 剥离件）。
ARMS = [
    ("官方 s1_p", f"{ROOT}/interp_fourway_case1/frames_s1_p", C_OFF,
     "stage1_224res · step 5000", "125,440"),
    ("自训 1-a", f"{ROOT}/interp_stage_case1/1a/frames", C_1A,
     "100K · 224 行头 gpp16", "501,760"),
    ("自训 1-b", f"{ROOT}/interp_stage_case1/1b/frames", C_1B,
     "70K · 92 行头 gpp4", "125,440"),
    ("自训 1-c 5K", f"{ROOT}/interp_stage_case1/1c5k/frames", C_1C,
     "horizon 5000 · 同官方配置", "125,440"),
]


def head(d, title, sub=None):
    d.rectangle([64, 40, 72, 92], fill=C_OFF)
    d.text((88, 40), title, font=F.font(F.FS_TITLE, True), fill=C_INK, anchor="la")
    if sub:
        d.text((88, 92), sub, font=F.font(F.FS_SUB), fill=C_INK2, anchor="la")
    d.line([64, 132, W - 64, 132], fill=C_LINE, width=2)


def foot(d, s):
    d.text((64, 1040), s, font=F.font(F.FS_NOTE), fill=C_SUB, anchor="la")


def fig_strip(frames_idx, out, title, sub):
    """五臂横向条带：同一帧号并排。"""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    head(d, title, sub)

    n = len(ARMS)
    gap = 18
    tw = (W - 128 - gap * (n - 1)) // n      # 单格宽
    th = tw                                    # 方形
    y0 = 176

    for i, (name, fdir, col, desc, ng) in enumerate(ARMS):
        x = 64 + i * (tw + gap)
        # 标题条
        d.rectangle([x, y0, x + tw, y0 + 58], fill=col)
        d.text((x + 12, y0 + 8), name, font=F.font(F.FS_STEP, True),
               fill=(255, 255, 255), anchor="la")
        d.text((x + 12, y0 + 34), desc, font=F.font(F.FS_NOTE),
               fill=(255, 255, 255), anchor="la")
        # 图
        p = os.path.join(fdir, "frame_%04d.png" % frames_idx)
        if not os.path.isfile(p):
            d.rectangle([x, y0 + 58, x + tw, y0 + 58 + th], fill=(240, 242, 246))
            d.text((x + tw // 2, y0 + 58 + th // 2), "缺帧",
                   font=F.font(F.FS_STEP), fill=C_BAD, anchor="mm")
        else:
            t = Image.open(p).convert("RGB").resize((tw, th), Image.LANCZOS)
            im.paste(t, (x, y0 + 58))
        d.rectangle([x, y0 + 58, x + tw, y0 + 58 + th], outline=C_LINE, width=2)
        # 高斯数
        d.text((x + tw // 2, y0 + 58 + th + 10), "高斯数 %s" % ng,
               font=F.font(F.FS_NOTE), fill=C_INK2, anchor="ma")

    yb = y0 + 58 + th + 52
    d.text((64, yb), "内插视角 = 10 个采集机位之间的连续插值，大量帧落在非输入位置",
           font=F.font(F.FS_STEP, True), fill=C_INK, anchor="la")
    d.text((64, yb + 34),
           "高斯若「贴相机」（沿自己的射线自洽），内插帧会露馅：虚影 / 空洞 / 错位。"
           "这是 10 帧数据下唯一可行的真留出替代方案。",
           font=F.font(F.FS_STEP_SUB), fill=C_INK2, anchor="la")
    d.text((64, yb + 70),
           "⚠️ 1-a 高斯数 501,760 是其余三臂（125,440）的 4 倍"
           "（1-a 是 gpp16 / 224 行头，1-b 起换成 gpp4 / 92 行头）—— 不能只看 PSNR 归因",
           font=F.font(F.FS_STEP_SUB, True), fill=C_BAD, anchor="la")
    d.text((64, yb + 102),
           "1-c 5K 画面与 1-b 接近是**预期**：1-c 5000 步只把权重改 1.13%，"
           "视觉差异本就极小 —— 与权重距离证据一致",
           font=F.font(F.FS_STEP_SUB), fill=C_INK2, anchor="la")

    foot(d, "轨迹：开链 Catmull-Rom + SLERP，10 机位 12 帧/段 × 9 段 + 1 = 109 帧，"
            "正放+倒放 217 帧 · 24 fps · 渲染 704×704 · 输入各自 224²")
    im.save(out, optimize=True)
    print("  ✅", os.path.basename(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="6,54,102",
                    help="要出条的帧号（逗号分隔）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("🚀 生成内插对比页 →", a.out)
    for f in [int(x) for x in a.frames.split(",") if x.strip()]:
        fig_strip(f, os.path.join(a.out, "interp_f%04d.png" % f),
                  "内插渲染对比 · 官方 vs 1-a / 1-b / 1-c（第 %d 帧）" % f,
                  "同一轨迹同一帧号四臂并排 · 渲染 704×704 · 主观指标")
    print("✅ 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

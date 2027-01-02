#!/usr/bin/env python3
"""74_e6_2_gate_v2_report.py — E6-2 闸门在本机海思 v2 上的评测汇总（markdown 表）。

本机没有 Hypersim / DL3DV test 清单，90 号（GT 深度）跑不了；按峰哥 2026-12-28 指示全部在
海思 v2 34 例上做：
  · 91 号一致性：v2 每 case 只有 10 帧，用 **8 输入 / 2 目标**（默认 10+10 需 ≥12 帧会全跳过）
    —— gate1_v2/cons91_{a,b}.json
  · 71 号诊断：dist / scale / opacity 分布，前 6 个场景 —— gate1_v2/diag_<label>.json
  · 72 号 self PSNR@704（43 号批量推理的 log，输入 10 视角自一致，与 70 号输入视角全图同口径）
    —— <run>/caseN/log.log

用法：python 74_e6_2_gate_v2_report.py [--root D:/output/results/hisilicon_bench]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st

CKPTS = [("B_start", "起点 E8-1-A1 50K"), ("A1_20000", "A1 20K"), ("A1_40000", "A1 40K"),
         ("A1_60000", "A1 60K"), ("A2_20000", "A2 20K"), ("A2_40000", "A2 40K"),
         ("A2_60000", "A2 60K"), ("B2_60000", "B2 60K"), ("B3_12000", "B3 12K"),
         ("B4_12000", "B4 12K"), ("A5_20000", "A5 20K"), ("A5_30000", "A5 30K"),
         ("A5_40000", "A5 40K"), ("A5_60000", "A5 60K"),
         ("A6_long_5K", "A6-LONG 5K"), ("A6_long_10K", "A6-LONG 10K"),
         ("A6_long_20K", "A6-LONG 20K"), ("A6_long_30K", "A6-LONG 30K"),
         ("A6_long_40K", "A6-LONG 40K"), ("A6_long_50K", "A6-LONG 50K"),
         ("A6_long_60K", "A6-LONG 60K"), ("B006_28000", "TwinSplat B006 28K")]
# 72 号批量推理的产物目录（label）
RUNS = {"B_start": "e8a1_50k_v2", "A1_20000": "e6_2_a1_20k", "A1_40000": "e6_2_a1_40k",
        "A1_60000": "e6_2_a1_60k", "A2_20000": "e6_2_a2_20k", "A2_40000": "e6_2_a2_40k",
        "A2_60000": "e6_2_a2_60k", "B2_60000": "e6_2_b2_60k", "B3_12000": "e6_2_b3_12k",
        "B4_12000": "e6_2_b4_12k", "A5_20000": "e6_2_a5_20k", "A5_30000": "e6_2_a5_30k",
        "A5_40000": "e6_2_a5_40k", "A5_60000": "e6_2_a5_60k",
        "A6_long_5K": "e6_2_a6_long_5k", "A6_long_10K": "e6_2_a6_long_10k",
        "A6_long_20K": "e6_2_a6_long_20k", "A6_long_30K": "e6_2_a6_long_30k",
        "A6_long_40K": "e6_2_a6_long_40k", "A6_long_50K": "e6_2_a6_long_50k",
        "A6_long_60K": "e6_2_a6_long_60k", "B006_28000": "twinsplat_b006_28k"}


def self_psnr(root, run):
    vals = {}
    for lg in glob.glob(os.path.join(root, run, "case*", "log.log")):
        m = re.search(r"self\s+PSNR = ([0-9.]+)", open(lg, encoding="utf-8", errors="replace").read())
        if m:
            vals[os.path.basename(os.path.dirname(lg))] = float(m.group(1))
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/output/results/hisilicon_bench")
    a = ap.parse_args()
    g = os.path.join(a.root, "gate1_v2")

    print("## 91 号 · v2 跨视角深度一致性（8 输入 / 2 目标，34 例）\n")
    print("| ckpt | 一致性 AbsRel↓ | p90↓ | dist cv↓ | 目标视角 PSNR |")
    print("|---|---|---|---|---|")
    cons = {}
    for p in sorted(glob.glob(os.path.join(g, "cons91_*.json"))):
        for lab, v in json.load(open(p, encoding="utf-8"))["ckpts"].items():
            cons[lab] = v["rows"]
    for lab, name in CKPTS:
        rows = cons.get(lab, [])
        if not rows:
            print(f"| {name} | — | — | — | — |")
            continue
        m = lambda k: st.mean(r[k] for r in rows if r.get(k) is not None)
        print(f"| {name} | {m('cons_absrel'):.4f} | {m('cons_p90'):.4f} | {m('dist_cv'):.4f} | {m('psnr'):.2f} |")
    print()
    # 91 号行的 scene 字段只是 basename（opencv_cameras.json），不能当配对键；
    # 两个 json 共用同一 scenes_file、行序一致，按位置配对（已用 dist_p5/p50 核对同 case）。
    for hi, lo, tag in (("A1_60000", "A2_60000", "A1 60K vs A2 60K"), ("A1_20000", "A2_20000", "A1 20K vs A2 20K"),
                        ("B2_60000", "A2_60000", "B2 60K vs A2 60K（B 段起点）"), ("A2_60000", "B_start", "A2 60K vs 起点"),
                        ("B3_12000", "A2_60000", "B3 12K vs A2 60K（几何应逐位相同）"),
                        ("B3_12000", "B_start", "B3 12K vs 起点"),
                        ("A5_60000", "A2_60000", "A5 60K vs A2 60K（A5 起点）"),
                        ("A5_60000", "A1_60000", "A5 60K vs A1 60K"),
                        ("A5_60000", "A5_40000", "A5 60K vs A5 40K"),
                        ("A5_40000", "A5_20000", "A5 40K vs A5 20K")):
        if hi in cons and lo in cons:
            rh, rl = cons[hi], cons[lo]
            if len(rh) != len(rl):
                print(f"- {tag}：行数不一致（{len(rh)} vs {len(rl)}），跳过配对")
                continue
            diffs = [x["cons_absrel"] - y["cons_absrel"] for x, y in zip(rh, rl)]
            if diffs:
                wins = sum(1 for x in diffs if x < 0)
                print(f"- {tag}：AbsRel 配对差 {st.mean(diffs):+.4f}（负 = 前者更一致），{wins}/{len(diffs)} 例前者更好")
    print()

    if "B3_12000" in cons and "A2_60000" in cons:
        rb, ra = cons["B3_12000"], cons["A2_60000"]
        if len(rb) == len(ra):
            keys = ("cons_absrel", "cons_p90", "dist_p5", "dist_p50", "dist_p95", "dist_cv", "opacity_mean")
            mx = max(abs(x[k] - y[k]) for x, y in zip(rb, ra) for k in keys)
            dp = st.mean([x["psnr"] - y["psnr"] for x, y in zip(rb, ra)])
            print(f"- 冻结自检：B3 12K vs A2 60K 七项几何字段逐 case 最大绝对差 = {mx:.3e}"
                  f"（应为 0；目标视角 PSNR 差 {dp:+.2f} dB 属颜色侧）")

    print("## 71 号 · v2 前 6 个场景的高斯分布（输入 768，无渲染）\n")
    print("| ckpt | depth_z 中位 | depth_z p10 | depth_z p90 | scale 中位 | scale p90 | opacity α 中位 |")
    print("|---|---|---|---|---|---|---|")
    for lab, name in CKPTS:
        p = os.path.join(g, f"diag_{lab}.json")
        if not os.path.isfile(p):
            print(f"| {name} | — | — | — | — | — | — |")
            continue
        tl = json.load(open(p, encoding="utf-8"))["ckpt_diag"]["timeline"]
        if not tl:
            print(f"| {name} | 无档位 | | | | | |")
            continue
        t = tl[-1]
        p90 = st.mean(s["depth_z"]["p90"] for s in t["per_scene"]) if t.get("per_scene") else float("nan")
        print(f"| {name} | {t['depth_z_median']:.3f} | {t['depth_z_p10']:.3f} | {p90:.3f} | "
              f"{t['scale_exp_median']:.4f} | {t['scale_exp_p90']:.4f} | {t['opacity_alpha_median']:.2e} |")
    print()

    print("## 72 号 · 海思 v2 34 例 self PSNR@704（输入 10 视角自一致）\n")
    print("| ckpt | n | 均值 | 中位 | min | max |")
    print("|---|---|---|---|---|---|")
    ps = {}
    for lab, name in CKPTS:
        v = self_psnr(a.root, RUNS[lab])
        ps[lab] = v
        if not v:
            print(f"| {name} | 0 | — | — | — | — |")
            continue
        xs = list(v.values())
        print(f"| {name} | {len(xs)} | {st.mean(xs):.4f} | {st.median(xs):.4f} | {min(xs):.2f} | {max(xs):.2f} |")
    print()
    for hi, lo, tag in (("A1_60000", "A2_60000", "A1 60K vs A2 60K"), ("B2_60000", "A2_60000", "B2 60K vs A2 60K"),
                        ("A1_60000", "B_start", "A1 60K vs 起点"), ("B2_60000", "B_start", "B2 60K vs 起点")):
        if ps.get(hi) and ps.get(lo):
            common = sorted(set(ps[hi]) & set(ps[lo]))
            if common:
                d = [ps[hi][c] - ps[lo][c] for c in common]
                print(f"- {tag}：配对差 {st.mean(d):+.4f} dB，{sum(1 for x in d if x > 0)}/{len(d)} 例前者更高")


if __name__ == "__main__":
    main()
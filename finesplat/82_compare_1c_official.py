#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""82 号：自训 1-c 5K vs 官方 `stage1_224res.pt` 逐场景对比（主线核心证据）。

## 主线问题
「按官方配置 + 官方数据集重训的模型，效果是否与官方一致？」
官方发布的 `train/stage1_224res.pt` 就是 **1-c 段的终点**（官方 README 明确它是
Stage-1 训练产物，供 Stage-2 使用）。所以 1-c 5K 是唯一该与它对拍的档位。

## 口径（已核实可比，2026-12-12）
两边都是 `evaluate_stage1_native.py` + `protocol_family=monitor31`：
- 31 场景（官方 `scene_list` 同一份）、6 输入视角、held-out target 8 视角
- 224² 输入、评测器自带 lanczos cover 预处理
- **两边都剥了 `pose_regressor.*`**（72 号），评的是「appearance + 外部 GT 位姿」
- 官方 report 的 `complete_protocol=true` / `scenes_usable=31`

⚠️ 这**不是**端到端分数：评测器从 frames 读 w2c 转 c2w，全程不经过 DA3 的
   `pose_regressor`（`evaluate_stage1_native.py:517-536`）。所以 1-c 在几何上的
   收益不在本数字里，也**不可**与 `13_case_quad.sh` 的 s1_p（端到端）比较。

## 用法
    python 82_compare_1c_official.py \
        --official ~/output/stage1_eval_local_official/6v/official_224res_nopose/run_*/report.json \
        --mine ~/output/stage1_eval_local_twoexpert/collected.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys


def paired_t(xs, ys):
    """配对 t 检验（双侧），返回 (mean_diff, t, n, ci95)。"""
    n = len(xs)
    d = [a - b for a, b in zip(xs, ys)]
    m = statistics.mean(d)
    if n < 2:
        return m, float("nan"), n, (float("nan"), float("nan"))
    sd = statistics.stdev(d)
    if sd == 0:
        return m, float("inf"), n, (m, m)
    se = sd / math.sqrt(n)
    crit = {5: 2.571, 10: 2.228, 20: 2.086, 30: 2.042}.get(n, 1.96 if n >= 30 else 2.0)
    return m, m / se, n, (m - crit * se, m + crit * se)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True,
                    help="官方 run 的 report.json（可含通配）")
    ap.add_argument("--mine", required=True, help="1-c 的 collected.json")
    ap.add_argument("--stage", default="ckpt_1c_5000_nopose",
                    help="collected.json 里要取的 stage label")
    ap.add_argument("--json", default="", help="可选：结果写 json")
    a = ap.parse_args()

    op = a.official
    if "*" in op:
        c = sorted(glob.glob(op))
        if not c:
            sys.exit("❌ 官方 report.json 没匹配到: %s" % op)
        op = c[-1]
    off = json.load(open(op, encoding="utf-8"))
    mine_all = json.load(open(a.mine, encoding="utf-8"))

    if off.get("status") != "succeeded":
        sys.exit("❌ 官方 run status=%s，不是 succeeded" % off.get("status"))
    if not off.get("complete_protocol"):
        sys.exit("❌ 官方 complete_protocol 非 true，口径不完整，不出数")
    stage = None
    for r in mine_all.get("stages", []):
        if r.get("label") == a.stage:
            stage = r
    if stage is None:
        sys.exit("❌ collected.json 里没有 stage %s，现有: %s"
                 % (a.stage, [r.get("label") for r in mine_all.get("stages", [])]))

    print("=== 口径核对 ===")
    print("  官方: label=%s status=%s protocol=%s n_scenes=%d views=%s step=%s"
          % (off.get("label"), off.get("status"), off.get("protocol_family"),
             off.get("n_scenes"), off.get("views"), off.get("step")))
    print("  自训: label=%s  base=%s(%.4f)"
          % (stage["label"], mine_all["base"]["label"], mine_all["base"]["psnr"]))

    off_ps = off["per_scene"]              # {scene_hash: {psnr,lpips,ssim}}
    # 1-c 的 collected 只有汇总，没有 per_scene → 从 6v 下**指定 run** 的 metrics.json 补。
    #
    # 🔴 2026-12-12 踩坑：目录是 6v/<run_label>/<run_ts>/<scene>/metrics.json（**四层**），
    #    早先 glob 写成 `6v/*/*/metrics.json`（三层）→ 命中 0 份，兜底的 recursive
    #    又把 **两个 run**（1-c 与 ctrl_1b85k_via73）的场景混在一起，
    #    导致逐场景配对算出 −5.15 而汇总差是 −2.90，两个数字自相矛盾。
    #    现改为按 run_label 精确定位 + 断言 run 目录唯一。
    mine_dir = os.path.dirname(os.path.abspath(a.mine))
    run_root = os.path.join(mine_dir, "6v", a.stage)
    if not os.path.isdir(run_root):
        sys.exit("❌ 缺 run 目录 %s（6v 下现有: %s）"
                 % (run_root, sorted(os.listdir(os.path.join(mine_dir, "6v")))))
    run_ts = sorted(d for d in os.listdir(run_root)
                    if os.path.isdir(os.path.join(run_root, d)))
    if len(run_ts) != 1:
        sys.exit("❌ %s 下有 %d 个 run_ts，应为 1：%s"
                 % (run_root, len(run_ts), run_ts))
    ms = sorted(glob.glob(os.path.join(run_root, run_ts[0], "*", "metrics.json")))
    if not ms:
        sys.exit("❌ 没找到 metrics.json：%s" % os.path.join(run_root, run_ts[0]))
    print("  自训 run: %s/%s" % (a.stage, run_ts[0]))

    mine_ps = {}
    for p in ms:
        j = json.load(open(p, encoding="utf-8"))
        s = j.get("summary", {})
        name = s.get("scene_name")
        if name:
            mine_ps[name] = {"psnr": s["psnr"], "lpips": s.get("lpips"),
                             "ssim": s.get("ssim")}

    # 🔴 自洽门：逐场景均值必须与 collected 的汇总一致，否则说明取错了 run
    if mine_ps:
        m_mean = statistics.mean(v["psnr"] for v in mine_ps.values())
        if abs(m_mean - stage["psnr"]) > 1e-3:
            sys.exit("❌ 逐场景均值 %.6f 与 collected 汇总 %.6f 不一致（差 %.6f）"
                     "——取错了 run 或漏了场景，拒绝出数"
                     % (m_mean, stage["psnr"], abs(m_mean - stage["psnr"])))
        print("  ✅ 自洽：逐场景均值 %.6f == collected 汇总 %.6f"
              % (m_mean, stage["psnr"]))
    print("  官方 per_scene=%d  自训 per_scene=%d" % (len(off_ps), len(mine_ps)))
    if len(mine_ps) != len(off_ps):
        print("  ⚠️ 逐场景数不等，只能比汇总")

    common = sorted(set(off_ps) & set(mine_ps))
    print("  交集场景: %d" % len(common))

    print()
    print("=== 汇总对比 ===")
    for k in ("psnr", "ssim", "lpips"):
        o = off["mean"][k]
        m = stage[k]
        better = (m > o) if k != "lpips" else (m < o)
        print("  %-6s 官方 %.6f   自训1-c %.6f   差 %+.6f   %s"
              % (k, o, m, m - o, "自训更优" if better else "官方更优"))
    print("  官方 median psnr=%.6f" % off["median"]["psnr"])

    out = {"official_mean": off["mean"], "mine_mean": {k: stage[k] for k in ("psnr","ssim","lpips")}}

    if len(common) >= 5:
        O = [off_ps[c]["psnr"] for c in common]
        M = [mine_ps[c]["psnr"] for c in common]
        d, t, n, ci = paired_t(M, O)
        wins = sum(1 for x, y in zip(M, O) if x > y)
        print()
        print("=== 逐场景配对（PSNR，%d 场景）===" % n)
        print("  自训−官方 均值 %+.4f  t=%.2f  95%%CI[%+.3f,%+.3f]  自训胜 %d/%d"
              % (d, t, ci[0], ci[1], wins, n))
        print("  逐场景差：min %+.3f  median %+.3f  max %+.3f"
              % (min(m - o for m, o in zip(M, O)),
                 statistics.median([m - o for m, o in zip(M, O)]),
                 max(m - o for m, o in zip(M, O))))
        rows = sorted(((mine_ps[c]["psnr"] - off_ps[c]["psnr"], c) for c in common))
        print("  差距最大 5 例（自训最差）：")
        for dd, c in rows[:5]:
            print("    %s  自训 %.3f  官方 %.3f  差 %+.3f"
                  % (c[:16], mine_ps[c]["psnr"], off_ps[c]["psnr"], dd))
        print("  差距最小 5 例（最接近官方）：")
        for dd, c in rows[-5:]:
            print("    %s  自训 %.3f  官方 %.3f  差 %+.3f"
                  % (c[:16], mine_ps[c]["psnr"], off_ps[c]["psnr"], dd))
        out["paired"] = {"mean_diff": d, "t": t, "n": n,
                         "ci95": [ci[0], ci[1]], "mine_wins": wins}

    # 关键：官方 step=5000 与 1-c train_steps=5000 同值，但语义未核实
    print()
    print("=== ⚠️ 引用前必须一起写的限定 ===")
    print("  1. 两边都剥了 pose_regressor，评的是 appearance + 外部 GT 位姿，不是端到端分数。")
    print("  2. 官方 report 的 step=%s 与 1-c 的 train_steps=5000 同值，但官方 step 字段语义未核实" % off.get("step"))
    print("     （官方 ckpt 顶层只有 ['ema','step']，无 param_update_step）。")
    print("  3. 官方 README 明确 stage1_224res.pt 是 Stage-1 训练产物、供 Stage-2 使用，")
    print("     **不是**端到端调优后的 finesplat_224res.pt。")
    print("  4. 1-c 只跑到 5K（官方 1-c 配置也是 train_steps=5000），故步数口径一致；")
    print("     但 1-c 的**起点**是自训 1-b 85K，官方起点是官方自己的 1-b —— 起点不同。")

    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("💾 %s" % a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

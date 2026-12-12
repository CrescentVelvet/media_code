#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""38 号：四方（海思 / 原版224 / 448增训B001 / 896增训B002）统计 + CSV。

## 口径（铁律 1：渲染统一 704，输入各自原生）
| arm | 输入分辨率 | 高斯数 | 渲染 |
|---|---|---|---|
| hisi | 704 | 1,240,064 | 704² |
| fs224 | 224 | 125,440 | 704² |
| fs448 (B001) | 448 | 501,760 | 704² |
| b002 (896) | **896** | **2,007,040** | 704² |

高斯数规律：125,440 × (res/224)² —— 224→125,440、448→501,760（×4）、896→2,007,040（×16）。
2,007,040 = 125,440 × 16 = 125,440 × (896/224)²。**是 patch 数的必然结果，不是额外加密**，
对外必须写明（同 B001 的 4 倍关系）。

## 显著性
同时给 paired t（双侧）与 bootstrap（10000 次重采样、percentile CI）。
两者不一致时以报告里写明的那一种为准，不要混引。

用法：
  python 38_fourway_stats.py [--out /mnt/d/output/results/hisilicon_bench]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics

import numpy as np

ARMS = ("hisi", "fs224", "fs448", "b002")
LABEL = {"hisi": "海思竞品", "fs224": "原版224", "fs448": "448增训B001", "b002": "896增训B002"}


def paired_t(xs, ys):
    """配对 t 检验（双侧）。返回 (mean_diff, t, n, ci_lo, ci_hi)。"""
    d = np.asarray(xs, dtype=np.float64) - np.asarray(ys, dtype=np.float64)
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return m, float("nan"), n, float("nan"), float("nan")
    sd = float(d.std(ddof=1))
    if sd == 0:
        return m, float("inf"), n, m, m
    se = sd / math.sqrt(n)
    t = m / se
    # t 分布双侧 95% 临界值（n-1 自由度），34 例 → df=33
    crit = _t_crit_95(n - 1)
    return m, t, n, m - crit * se, m + crit * se


def _t_crit_95(df):
    """双侧 95% t 临界值，够用的小表 + 大样本近似。"""
    tbl = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
           8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 25: 2.060,
           30: 2.042, 33: 2.034, 40: 2.021, 60: 2.000, 120: 1.980}
    if df in tbl:
        return tbl[df]
    # 线性插值到最近的已知值
    keys = sorted(tbl)
    lo = max(k for k in keys if k < df) if any(k < df for k in keys) else 1
    hi = min(k for k in keys if k > df) if any(k > df for k in keys) else 1.96
    if lo == hi:
        return tbl[lo]
    w = (df - lo) / (hi - lo)
    return tbl[lo] * (1 - w) + tbl[hi] * w


def bootstrap_ci(xs, ys, n_boot=10000, seed=0):
    """配对差的均值 bootstrap percentile 95% CI。"""
    d = np.asarray(xs, dtype=np.float64) - np.asarray(ys, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_summary_csv(path):
    """summary_*.csv（主榜老格式）：case,model,tag,psnr_mean,..."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("status", "ok") != "ok":
                continue
            out[r["case"].replace("_nopose_recentered", "")] = float(r["psnr_mean"])
    return out


def load_render704_json(root, arm):
    """<root>/<arm>/case<N>/render704/psnr.json（25/36 号产物）。"""
    out = {}
    a = os.path.join(root, arm)
    if not os.path.isdir(a):
        return out
    for name in os.listdir(a):
        p = os.path.join(a, name, "render704", "psnr.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            out[d["case"]] = float(d["psnr_mean"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/d/output/results/hisilicon_bench")
    ap.add_argument("--out", default="/mnt/d/output/results/hisilicon_bench")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    hisi = load_summary_csv(os.path.join(a.root, "summary_hisi.csv"))
    fs224 = load_summary_csv(os.path.join(a.root, "summary_fs_s1_p.csv"))
    fs448 = load_render704_json(a.root, "fs448")
    b002 = load_render704_json(a.root, "b002")

    data = {"hisi": hisi, "fs224": fs224, "fs448": fs448, "b002": b002}
    for k, v in data.items():
        print(f"  {LABEL[k]:14s} {len(v):3d} 例")

    cases = sorted(set(hisi) & set(fs224) & set(fs448),
                   key=lambda c: int(c[4:]))
    missing = [c for c in cases if c not in b002]
    if missing:
        print(f"⚠️  b002 缺 {len(missing)} 例: {missing[:8]}（不进四方表）")
    cases4 = [c for c in cases if c in b002]
    print(f"📊 四方对齐 {len(cases4)} 例（三方对齐 {len(cases)} 例）")

    vals = {k: [data[k][c] for c in cases4] for k in ARMS}

    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "fourway.csv")
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["case", *ARMS])
        for i, c in enumerate(cases4):
            w.writerow([c, *["%.4f" % vals[k][i] for k in ARMS]])

    stats = {"n": len(cases4), "cases": cases4,
             "input_resolution": {"hisi": 704, "fs224": 224, "fs448": 448, "b002": 896},
             "n_gaussians": {"hisi": 1240064, "fs224": 125440, "fs448": 501760,
                             "b002": 2007040},
             "render_resolution": [704, 704],
             "evaluation": "10 input views self-consistency, full-image PSNR, white alpha composite"}
    for k in ARMS:
        xs = vals[k]
        stats[k] = {"mean": statistics.mean(xs), "median": statistics.median(xs),
                    "min": min(xs), "max": max(xs)}

    pairs = {}
    for tag, hi, lo in (("b002_vs_fs448", "b002", "fs448"),
                        ("b002_vs_fs224", "b002", "fs224"),
                        ("b002_vs_hisi", "b002", "hisi"),
                        ("fs448_vs_fs224", "fs448", "fs224"),
                        ("fs448_vs_hisi", "fs448", "hisi"),
                        ("fs224_vs_hisi", "fs224", "hisi")):
        m, t, n, lo95, hi95 = paired_t(vals[hi], vals[lo])
        blo, bhi = bootstrap_ci(vals[hi], vals[lo], n_boot=a.boot)
        wins = sum(1 for x, y in zip(vals[hi], vals[lo]) if x > y)
        pairs[tag] = {"mean_diff": m, "t": t, "n": n,
                      "ci95_t": [lo95, hi95], "ci95_boot": [blo, bhi],
                      "wins": wins}
    stats["pairs"] = pairs

    stats_path = os.path.join(a.out, "fourway_stats.json")
    with open(stats_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print()
    print("%-16s %9s %9s %9s %9s" % ("模型", "mean", "median", "min", "max"))
    for k in ARMS:
        s = stats[k]
        print("%-16s %9.4f %9.4f %9.4f %9.4f"
              % (LABEL[k], s["mean"], s["median"], s["min"], s["max"]))
    print()
    for tag in ("b002_vs_fs448", "b002_vs_fs224", "b002_vs_hisi",
                "fs448_vs_fs224", "fs448_vs_hisi"):
        p = pairs[tag]
        print("%-18s %+.4f  t=%+6.2f  t-CI[%+.3f,%+.3f]  boot-CI[%+.3f,%+.3f]  胜 %d/%d"
              % (tag, p["mean_diff"], p["t"], p["ci95_t"][0], p["ci95_t"][1],
                 p["ci95_boot"][0], p["ci95_boot"][1], p["wins"], p["n"]))
    print()
    print(f"💾 {csv_path}")
    print(f"💾 {stats_path}")


if __name__ == "__main__":
    main()

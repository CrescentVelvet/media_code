#!/usr/bin/env python3
"""46_fiveway_stats.py — 五方统计 + CSV（在四方榜基础上加入 B003）。

## 五臂口径（铁律 1：渲染统一 704²，输入各自原生）

| arm | 输入分辨率 | 高斯数 | 相机系 |
|---|---|---|---|
| hisi | 704 | 1,240,064 | 海思端侧系 |
| fs224 | 224 | 125,440 | FineSplat 归一化系 |
| fs448（B001） | 448 | 501,760 | FineSplat 归一化系 |
| b002（896） | 896 | 2,007,040 | FineSplat 归一化系（借 fs448 相机） |
| **b003（448/p8/gpp64）** | **448** | **2,007,040** | **2Xplat 归一化系**（cameras_mvp.json） |

⚠️ **b003 与 b002 高斯数完全相同（都是 2,007,040），但成因不同 —— 这是巧合，不是同一回事**：

| arm | 配方 | patch 网格 | 每视角高斯 | ×10 视角 |
|---|---|---|---|---|
| b002 | 896²/p4/gpp4 | (896/4)² = 224² = 50,176 | 50,176 × 4 = **200,704** | 2,007,040 |
| b003 | 448²/p8/gpp64 | (448/8)² = 56² = 3,136 | 3,136 × 64 = **200,704** | 2,007,040 |

分辨率减半（896→448）恰好被 gpp 放大 16 倍（4→64）抵消，两者每视角都是 200,704。
**对外必须写明**，否则会被读成「两个模型配置一样」或「b003 也是靠分辨率刷高斯」。
（实测 `44_render_b003_704.py` 落盘 `n_gaussians = 2,007,040`，与上表推算一致。）

⚠️ **b003 与 fs448 输入分辨率相同（都是 448）但配方不同**（p8/gpp64 vs p4/gpp4），
    所以「b003 vs fs448」是**同分辨率不同配方**的对照，不是分辨率对照。

## 显著性
同时给 paired t（双侧）与 bootstrap（10000 次重采样、percentile CI）。

用法：
  python 46_fiveway_stats.py [--out /mnt/d/output/results/hisilicon_bench]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

_s38 = import_module("38_fourway_stats")
paired_t = _s38.paired_t
bootstrap_ci = _s38.bootstrap_ci

ARMS = ("hisi", "fs224", "fs448", "b002", "b003")
LABEL = {"hisi": "海思竞品", "fs224": "原版224", "fs448": "448增训B001",
         "b002": "896增训B002", "b003": "448/p8/gpp64 B003"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/d/output/results/hisilicon_bench")
    ap.add_argument("--out", default="/mnt/d/output/results/hisilicon_bench")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    hisi = _s38.load_summary_csv(os.path.join(a.root, "summary_hisi.csv"))
    fs224 = _s38.load_summary_csv(os.path.join(a.root, "summary_fs_s1_p.csv"))
    fs448 = _s38.load_render704_json(a.root, "fs448")
    b002 = _s38.load_render704_json(a.root, "b002")
    b003 = _s38.load_render704_json(a.root, "b003")

    data = {"hisi": hisi, "fs224": fs224, "fs448": fs448,
            "b002": b002, "b003": b003}
    for k in ARMS:
        print(f"  {LABEL[k]:20s} {len(data[k]):3d} 例")

    cases = sorted(set(hisi) & set(fs224) & set(fs448) & set(b002) & set(b003),
                   key=lambda c: int(c[4:]))
    print(f"📊 五方对齐 {len(cases)} 例")
    if len(cases) != 34:
        print(f"⚠️  未满 34 例（缺 {34-len(cases)}）")

    vals = {k: [data[k][c] for c in cases] for k in ARMS}

    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "fiveway.csv")
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["case", *ARMS])
        for i, c in enumerate(cases):
            w.writerow([c, *["%.4f" % vals[k][i] for k in ARMS]])

    # alpha 与高斯数从 psnr.json 读（b003 必读；其余 arm 有就读）
    meta = {}
    for k in ("fs448", "b002", "b003"):
        alphas, gauss = [], []
        for c in cases:
            p = os.path.join(a.root, k, c, "render704", "psnr.json")
            if not os.path.isfile(p):
                continue
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            alphas.append(d.get("alpha_mean", float("nan")))
            gauss.append(d.get("n_gaussians", 0))
        meta[k] = {"alpha_mean": statistics.mean(alphas) if alphas else None,
                   "n_gaussians": gauss[0] if gauss else None}

    stats = {"n": len(cases), "cases": cases,
             "input_resolution": {"hisi": 704, "fs224": 224, "fs448": 448,
                                  "b002": 896, "b003": 448},
             "recipe": {"hisi": "竞品 stage1", "fs224": "p4/gpp4",
                        "fs448": "448² p4/gpp4", "b002": "896² p4/gpp4",
                        "b003": "448² **p8/gpp64**（消融 E3 80K）"},
             "camera_system": {"hisi": "海思端侧系",
                               "fs224": "FineSplat 归一化系",
                               "fs448": "FineSplat 归一化系",
                               "b002": "FineSplat 归一化系（借 fs448）",
                               "b003": "**2Xplat 归一化系**（cameras_mvp.json）"},
             "n_gaussians": {"hisi": 1240064, "fs224": 125440, "fs448": 501760,
                             "b002": 2007040,
                             "b003": meta["b003"]["n_gaussians"]},
             "alpha_mean": {k: meta[k]["alpha_mean"] for k in meta},
             "render_resolution": [704, 704],
             "evaluation": "10 input views self-consistency, full-image PSNR, "
                           "white alpha composite"}
    for k in ARMS:
        xs = vals[k]
        stats[k] = {"mean": statistics.mean(xs), "median": statistics.median(xs),
                    "min": min(xs), "max": max(xs)}

    pairs = {}
    for tag, hi, lo in (("b003_vs_fs448", "b003", "fs448"),
                        ("b003_vs_b002", "b003", "b002"),
                        ("b003_vs_fs224", "b003", "fs224"),
                        ("b003_vs_hisi", "b003", "hisi"),
                        ("b002_vs_fs448", "b002", "fs448"),
                        ("b002_vs_hisi", "b002", "hisi"),
                        ("fs448_vs_fs224", "fs448", "fs224"),
                        ("fs448_vs_hisi", "fs448", "hisi")):
        m, t, n, lo95, hi95 = paired_t(vals[hi], vals[lo])
        blo, bhi = bootstrap_ci(vals[hi], vals[lo], n_boot=a.boot)
        wins = sum(1 for x, y in zip(vals[hi], vals[lo]) if x > y)
        pairs[tag] = {"mean_diff": m, "t": t, "n": n,
                      "ci95_t": [lo95, hi95], "ci95_boot": [blo, bhi],
                      "wins": wins}
    stats["pairs"] = pairs

    # 剔除 case31（896 的已知退例）后的稳健性
    ex = [c for c in cases if c != "case31"]
    if len(ex) < len(cases):
        stats["exclude_case31"] = {
            "n": len(ex),
            **{k: statistics.mean([data[k][c] for c in ex]) for k in ARMS}}
        stats["exclude_case31"]["b003_vs_fs448"] = (
            stats["exclude_case31"]["b003"] - stats["exclude_case31"]["fs448"])
        stats["exclude_case31"]["b003_vs_hisi"] = (
            stats["exclude_case31"]["b003"] - stats["exclude_case31"]["hisi"])

    stats_path = os.path.join(a.out, "fiveway_stats.json")
    with open(stats_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print()
    print("%-22s %9s %9s %9s %9s" % ("模型", "mean", "median", "min", "max"))
    for k in ARMS:
        s = stats[k]
        print("%-22s %9.4f %9.4f %9.4f %9.4f"
              % (LABEL[k], s["mean"], s["median"], s["min"], s["max"]))
    print()
    for tag in ("b003_vs_fs448", "b003_vs_b002", "b003_vs_fs224", "b003_vs_hisi",
                "b002_vs_fs448", "b002_vs_hisi"):
        p = pairs[tag]
        print("%-18s %+.4f  t=%+6.2f  t-CI[%+.3f,%+.3f]  boot-CI[%+.3f,%+.3f]  胜 %d/%d"
              % (tag, p["mean_diff"], p["t"], p["ci95_t"][0], p["ci95_t"][1],
                 p["ci95_boot"][0], p["ci95_boot"][1], p["wins"], p["n"]))
    print()
    print(f"💾 {csv_path}")
    print(f"💾 {stats_path}")


if __name__ == "__main__":
    main()

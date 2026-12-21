#!/usr/bin/env python3
"""62_sixway_e6_stats.py — 六方统计 + CSV（五方 + E6 depth supervision，不含 depth3x / E5）。

由 57 号（E5 cascade 版）复制，只换第六臂的数据目录与文案。

## 六臂口径（铁律 1：渲染统一 704²，输入各自原生）

| arm | 输入 | 配方 | 层数 | 训练步数 |
|---|---|---|---|---|
| hisi | 704 | 竞品 stage1 | — | — |
| fs224 | 224 | p4/gpp4 | 2/4/8 | 官方 |
| fs448（B001） | 448 | p4/gpp4 | 2/4/8 | 46K |
| b002（896） | 896 | p4/gpp4 | 2/4/8 | 46K |
| b003 | 448 | p8/gpp64 | 2/4/8 | **80K（E3）** |
| **b004** | **448** | **p8/gpp64** | **2/4/8（与 B003 相同）** | **E3 80K + E6 续训 120K** |

⚠️ **本脚本的 b004 = E6 depth supervision**（GT 深度监督，仅输入视角，w=1000），
   从 B003（E3 C80K）权重续训 80K。推理结构与 B003 完全相同（2/4/8 层，
   高斯数都 2,007,040），差异 = 深度监督 **+ 多训的 120K 步**，
   两者无法分离（ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md §5 归因 caveat）。
   **不是同步数对比**，汇报时必须带上这句。
   输出 `sixway_e6.csv` / `sixway_e6_stats.json`，**不覆盖** E5 版 / depth3x 版。

用法：
  python 62_sixway_e6_stats.py [--out /mnt/d/output/results/hisilicon_bench]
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

ARMS = ("hisi", "fs224", "fs448", "b002", "b003", "b004")
LABEL = {"hisi": "海思竞品", "fs224": "原版224", "fs448": "448增训B001",
         "b002": "896增训B002", "b003": "448/p8/gpp64 B003",
         "b004": "448/p8/gpp64+E6 depth supervision"}
E6_DIR = "e6_depthsup_120k"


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
    b004 = _s38.load_render704_json(a.root, E6_DIR)

    data = {"hisi": hisi, "fs224": fs224, "fs448": fs448,
            "b002": b002, "b003": b003, "b004": b004}
    for k in ARMS:
        print(f"  {LABEL[k]:26s} {len(data[k]):3d} 例")

    cases = sorted(set(hisi) & set(fs224) & set(fs448) & set(b002)
                   & set(b003) & set(b004), key=lambda c: int(c[4:]))
    print(f"📊 六方对齐 {len(cases)} 例")
    if len(cases) != 34:
        print(f"⚠️  未满 34 例（缺 {34-len(cases)}）")

    vals = {k: [data[k][c] for c in cases] for k in ARMS}

    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "sixway_e6.csv")
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["case", *ARMS])
        for i, c in enumerate(cases):
            w.writerow([c, *["%.4f" % vals[k][i] for k in ARMS]])

    # alpha 与高斯数
    meta = {}
    for k in ("fs448", "b002", "b003", "b004"):
        d = E6_DIR if k == "b004" else k
        alphas, gauss = [], []
        for c in cases:
            p = os.path.join(a.root, d, c, "render704", "psnr.json")
            if not os.path.isfile(p):
                continue
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
            alphas.append(j.get("alpha_mean", float("nan")))
            gauss.append(j.get("n_gaussians", 0))
        meta[k] = {"alpha_mean": statistics.mean(alphas) if alphas else None,
                   "n_gaussians": gauss[0] if gauss else None}

    stats = {"n": len(cases), "cases": cases,
             "input_resolution": {"hisi": 704, "fs224": 224, "fs448": 448,
                                  "b002": 896, "b003": 448, "b004": 448},
             "recipe": {"hisi": "竞品 stage1", "fs224": "224² p4/gpp4",
                        "fs448": "448² p4/gpp4", "b002": "896² p4/gpp4",
                        "b003": "448² p8/gpp64（E3）",
                        "b004": "448² p8/gpp64 + **GT 深度监督（E6，E3 C80K 续训 120K）**"},
             "n_layers": {"fs224": "2/4/8", "fs448": "2/4/8", "b002": "2/4/8",
                          "b003": "2/4/8", "b004": "2/4/8（与 B003 相同）"},
             "train_steps": {"fs448": "46K", "b002": "46K",
                             "b003": "**80K**",
                             "b004": "**E3 80K + E6 续训 120K（非同步数）**"},
             "camera_system": {"hisi": "海思端侧系",
                               "fs224": "FineSplat 归一化系",
                               "fs448": "FineSplat 归一化系",
                               "b002": "FineSplat 归一化系（借 fs448）",
                               "b003": "2Xplat 归一化系（cameras_mvp.json）",
                               "b004": "2Xplat 归一化系（同 b003）"},
             "n_gaussians": {"hisi": 1240064, "fs224": 125440, "fs448": 501760,
                             "b002": 2007040, "b003": meta["b003"]["n_gaussians"],
                             "b004": meta["b004"]["n_gaussians"]},
             "alpha_mean": {k: meta[k]["alpha_mean"] for k in meta},
             "render_resolution": [704, 704],
             "evaluation": "10 input views self-consistency, full-image PSNR, "
                           "white alpha composite"}
    for k in ARMS:
        xs = vals[k]
        stats[k] = {"mean": statistics.mean(xs), "median": statistics.median(xs),
                    "min": min(xs), "max": max(xs)}

    pairs = {}
    for tag, hi, lo in (("b004_vs_b003", "b004", "b003"),
                        ("b004_vs_fs448", "b004", "fs448"),
                        ("b004_vs_b002", "b004", "b002"),
                        ("b004_vs_fs224", "b004", "fs224"),
                        ("b004_vs_hisi", "b004", "hisi"),
                        ("b003_vs_fs448", "b003", "fs448"),
                        ("b003_vs_b002", "b003", "b002"),
                        ("b003_vs_hisi", "b003", "hisi"),
                        ("b002_vs_fs448", "b002", "fs448"),
                        ("b002_vs_hisi", "b002", "hisi")):
        m, t, n, lo95, hi95 = paired_t(vals[hi], vals[lo])
        blo, bhi = bootstrap_ci(vals[hi], vals[lo], n_boot=a.boot)
        wins = sum(1 for x, y in zip(vals[hi], vals[lo]) if x > y)
        pairs[tag] = {"mean_diff": m, "t": t, "n": n,
                      "ci95_t": [lo95, hi95], "ci95_boot": [blo, bhi],
                      "wins": wins}
    stats["pairs"] = pairs

    ex = [c for c in cases if c != "case31"]
    if len(ex) < len(cases):
        stats["exclude_case31"] = {
            "n": len(ex),
            **{k: statistics.mean([data[k][c] for c in ex]) for k in ARMS}}
        stats["exclude_case31"]["b004_vs_b003"] = (
            stats["exclude_case31"]["b004"] - stats["exclude_case31"]["b003"])
        stats["exclude_case31"]["b004_vs_hisi"] = (
            stats["exclude_case31"]["b004"] - stats["exclude_case31"]["hisi"])

    stats_path = os.path.join(a.out, "sixway_e6_stats.json")
    with open(stats_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print()
    print("%-28s %9s %9s %9s %9s" % ("模型", "mean", "median", "min", "max"))
    for k in ARMS:
        s = stats[k]
        print("%-28s %9.4f %9.4f %9.4f %9.4f"
              % (LABEL[k], s["mean"], s["median"], s["min"], s["max"]))
    print()
    for tag in ("b004_vs_b003", "b004_vs_fs448", "b004_vs_b002", "b004_vs_fs224",
                "b004_vs_hisi", "b003_vs_fs448", "b003_vs_hisi"):
        p = pairs[tag]
        print("%-18s %+.4f  t=%+6.2f  t-CI[%+.3f,%+.3f]  boot-CI[%+.3f,%+.3f]  胜 %d/%d"
              % (tag, p["mean_diff"], p["t"], p["ci95_t"][0], p["ci95_t"][1],
                 p["ci95_boot"][0], p["ci95_boot"][1], p["wins"], p["n"]))
    print()
    print("⚠️  b004(E6) = E3 C80K 续训 120K，与 b003 **非同步数**；差异 = 深度监督 + 多训 120K，不可分离。")
    print(f"💾 {csv_path}")
    print(f"💾 {stats_path}")


if __name__ == "__main__":
    main()

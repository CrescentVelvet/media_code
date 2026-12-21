#!/usr/bin/env python3
"""67_fiveway_e8_stats.py — 五方统计 + CSV（海思 / 448 增训 B001 / B003 / E8 26K 旧位姿 / E8 26K 新位姿）。

由 62 号（E7 六方版）改写：去掉原版 224、896 B002、E7，加入 E8 的两个 ckpt。

## 五臂口径（铁律 1：渲染统一 704²，输入各自原生）

| arm | 输入 | 配方 | 层数 | 训练 |
|---|---|---|---|---|
| hisi | 704 | 竞品 stage1 | — | — |
| fs448（B001） | 448 | p4/gpp4 | 2/4/8 | 46K |
| b003 | 448 | p8/gpp64 | 2/4/8 | 80K（E3） |
| **e8_768_26k** | **768** | **p8/gpp16** | 2/4/8 | E3 C80K 续训 **26K**，位姿 **v2（旧）** |
| **e8_768_26k_accpose** | **768** | **p8/gpp16** | 2/4/8 | 同一 ckpt，位姿 **v3_accpose（新）** |

⚠️ E8 两个 ckpt 的评测 yaml 是 `exp768_p8_gpp16_b005_eval.yaml`（scale_bias -6.9 /
opacity_bias -2.0，对齐实际起训值，见该 yaml 头注释）。两个 E8 臂**互为同步数对照**
（旧位姿 vs 新位姿，同权重），但与 B003 **不是同步数**（E8 = E3 C80K + 768 数据 + 再训），归因 caveat
见 ABLATION_768_P8_GPP16.md §7.3。E8 的输入是 768²（主榜里唯一不是 704/448 的），
渲染仍统一 704²，所以 PSNR 可比；但 E8 的 768→704 渲染是「下采样渲染」，
与 B003 的 448→704「上采样渲染」在像素统计上不完全对称，引用时注明。

用法：
  python 67_fiveway_e8_stats.py [--out /mnt/d/output/results/hisilicon_bench]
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

ARMS = ("hisi", "fs448", "b003", "e8_768_26k", "e8_768_26k_accpose")
LABEL = {"hisi": "海思竞品", "fs448": "448增训B001", "b003": "448/p8/gpp64 B003",
         "e8_768_26k": "768/p8/gpp16 E8 26K 旧位姿(v2)", "e8_768_26k_accpose": "768/p8/gpp16 E8 26K 新位姿(v3)"}
# 各臂在 root 下的产物目录（44 号 ARM 名）
DIRS = {"fs448": "fs448", "b003": "b003", "e8_768_26k_accpose": "e8_768_26k_accpose", "e8_768_26k": "e8_768_26k"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/d/output/results/hisilicon_bench")
    ap.add_argument("--out", default="/mnt/d/output/results/hisilicon_bench")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    data = {"hisi": _s38.load_summary_csv(os.path.join(a.root, "summary_hisi.csv"))}
    for k, d in DIRS.items():
        data[k] = _s38.load_render704_json(a.root, d)
    for k in ARMS:
        print(f"  {LABEL[k]:28s} {len(data[k]):3d} 例")

    cases = sorted(set.intersection(*[set(data[k]) for k in ARMS]), key=lambda c: int(c[4:]))
    print(f"📊 五方对齐 {len(cases)} 例")
    if len(cases) != 34:
        print(f"⚠️  未满 34 例（缺 {34-len(cases)}）")
    vals = {k: [data[k][c] for c in cases] for k in ARMS}

    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "fiveway_e8.csv")
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["case", *ARMS])
        for i, c in enumerate(cases):
            w.writerow([c, *["%.4f" % vals[k][i] for k in ARMS]])

    meta = {}
    for k in DIRS:
        alphas, gauss = [], []
        for c in cases:
            p = os.path.join(a.root, DIRS[k], c, "render704", "psnr.json")
            if not os.path.isfile(p):
                continue
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
            alphas.append(j.get("alpha_mean", float("nan")))
            gauss.append(j.get("n_gaussians", 0))
        meta[k] = {"alpha_mean": statistics.mean(alphas) if alphas else None,
                   "n_gaussians": gauss[0] if gauss else None}

    stats = {"n": len(cases), "cases": cases,
             "input_resolution": {"hisi": 704, "fs448": 448, "b003": 448,
                                  "e8_768_26k_accpose": 768, "e8_768_26k": 768},
             "recipe": {"hisi": "竞品 stage1", "fs448": "448² p4/gpp4",
                        "b003": "448² p8/gpp64（E3 80K）",
                        "e8_768_26k_accpose": "768² p8/gpp16（E8 26K，**新位姿 v3_accpose**）",
                        "e8_768_26k": "768² p8/gpp16（E8 26K，旧位姿 v2）"},
             "n_layers": {k: "2/4/8" for k in ARMS if k != "hisi"},
             "train_steps": {"fs448": "46K", "b003": "**80K**",
                             "e8_768_26k_accpose": "**26K**", "e8_768_26k": "**26K**"},
             "camera_system": {"hisi": "海思端侧系", "fs448": "FineSplat 归一化系",
                               "b003": "2Xplat 归一化系（cameras_mvp.json）",
                               "e8_768_26k_accpose": "2Xplat 归一化系（同 b003）",
                               "e8_768_26k": "2Xplat 归一化系（同 b003）"},
             "n_gaussians": {"hisi": 1240064, "fs448": 501760, "b003": meta["b003"]["n_gaussians"],
                             "e8_768_26k_accpose": meta["e8_768_26k_accpose"]["n_gaussians"],
                             "e8_768_26k": meta["e8_768_26k"]["n_gaussians"]},
             "alpha_mean": {k: meta[k]["alpha_mean"] for k in meta},
             "render_resolution": [704, 704],
             "evaluation": "10 input views self-consistency, full-image PSNR, "
                           "white alpha composite"}
    for k in ARMS:
        xs = vals[k]
        stats[k] = {"mean": statistics.mean(xs), "median": statistics.median(xs),
                    "min": min(xs), "max": max(xs)}

    pairs = {}
    for tag, hi, lo in (("e8_accpose_vs_e8_26k", "e8_768_26k_accpose", "e8_768_26k"),
                        ("e8_accpose_vs_b003", "e8_768_26k_accpose", "b003"),
                        ("e8_26k_vs_b003", "e8_768_26k", "b003"),
                        ("e8_accpose_vs_fs448", "e8_768_26k_accpose", "fs448"),
                        ("e8_26k_vs_fs448", "e8_768_26k", "fs448"),
                        ("e8_accpose_vs_hisi", "e8_768_26k_accpose", "hisi"),
                        ("e8_26k_vs_hisi", "e8_768_26k", "hisi"),
                        ("b003_vs_fs448", "b003", "fs448"),
                        ("b003_vs_hisi", "b003", "hisi"),
                        ("fs448_vs_hisi", "fs448", "hisi")):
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
        for tag, hi, lo in (("e8_26k_vs_b003", "e8_768_26k", "b003"),
                            ("e8_accpose_vs_b003", "e8_768_26k_accpose", "b003")):
            stats["exclude_case31"][tag] = (stats["exclude_case31"][hi]
                                            - stats["exclude_case31"][lo])

    stats_path = os.path.join(a.out, "fiveway_e8_stats.json")
    with open(stats_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print()
    print("%-30s %9s %9s %9s %9s" % ("模型", "mean", "median", "min", "max"))
    for k in ARMS:
        s = stats[k]
        print("%-30s %9.4f %9.4f %9.4f %9.4f"
              % (LABEL[k], s["mean"], s["median"], s["min"], s["max"]))
    print()
    for tag, p in pairs.items():
        print("%-20s %+.4f  t=%+6.2f  t-CI[%+.3f,%+.3f]  boot-CI[%+.3f,%+.3f]  胜 %d/%d"
              % (tag, p["mean_diff"], p["t"], p["ci95_t"][0], p["ci95_t"][1],
                 p["ci95_boot"][0], p["ci95_boot"][1], p["wins"], p["n"]))
    print()
    print("⚠️  E8 26K 两臂（旧位姿 v2 / 新位姿 v3）同权重同位姿来源不同，差异只来自位姿；与 B003 非同步数（E3 C80K + 768 + 再训），"
          "差异不能单独归因于分辨率。")
    print(f"💾 {csv_path}")
    print(f"💾 {stats_path}")


if __name__ == "__main__":
    main()

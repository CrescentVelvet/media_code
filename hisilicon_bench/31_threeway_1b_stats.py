#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""31 号：海思 / 官方 s1_p / 自训 1-b 三方对比统计 + 折线图数据。

口径（hisilicon_bench 铁律 1）：输入各模型原生（海思 704 / 官方 224 / 1-b 224），
**渲染统一 704²**，10 个输入视角整图 PSNR，alpha 合成白底。

输出：
  <out>/threeway_1b.csv     逐 case 三方 PSNR + 差值
  <out>/threeway_1b_stats.json  均值/中位/配对 t 检验/胜率
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics


def load(path, key="psnr_mean", status_col=True):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if status_col and r.get("status", "ok") != "ok":
                continue
            c = r["case"].replace("_nopose_recentered", "")
            out[c] = float(r[key])
    return out


def paired_t(xs, ys):
    """配对 t 检验（双侧），返回 (mean_diff, t, n, 95%CI)。"""
    n = len(xs)
    d = [a - b for a, b in zip(xs, ys)]
    m = statistics.mean(d)
    if n < 2:
        return m, float("nan"), n, (float("nan"), float("nan"))
    sd = statistics.stdev(d)
    if sd == 0:
        return m, float("inf"), n, (m, m)
    se = sd / math.sqrt(n)
    t = m / se
    # t 分布 95% 临界值近似（n>=30 用 1.96，小样本查表）
    crit = {5: 2.571, 10: 2.228, 20: 2.086, 30: 2.042}.get(n, 1.96 if n >= 30 else 2.0)
    return m, t, n, (m - crit * se, m + crit * se)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hisi", default="/mnt/d/output/results/hisilicon_bench/summary_hisi.csv")
    ap.add_argument("--s1p", default="/mnt/d/output/results/hisilicon_bench/summary_fs_s1_p.csv")
    ap.add_argument("--my1b", default="/mnt/d/output/results/hisilicon_bench/fs_1b_224/_summary.csv")
    ap.add_argument("--out", default="/mnt/d/output/results/hisilicon_bench")
    a = ap.parse_args()

    hisi = load(a.hisi)
    s1p = load(a.s1p)
    # 1-b 的 csv 无 status 列，rc==0 即成功
    my = {}
    with open(a.my1b, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("rc", "0") != "0":
                continue
            my[r["case"].replace("_nopose_recentered", "")] = float(r["psnr_mean"])

    cases = sorted(set(hisi) & set(s1p) & set(my),
                   key=lambda c: int("".join(ch for ch in c if ch.isdigit()) or 0))
    print("对齐 case: %d（hisi %d / s1p %d / my1b %d）"
          % (len(cases), len(hisi), len(s1p), len(my)))
    if not cases:
        print("❌ 没有对齐的 case")
        return 1

    H = [hisi[c] for c in cases]
    S = [s1p[c] for c in cases]
    M = [my[c] for c in cases]

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "threeway_1b.csv"), "w", encoding="utf-8",
              newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["case", "hisi", "s1_p", "my1b", "s1p_minus_hisi",
                    "my1b_minus_hisi", "my1b_minus_s1p"])
        for i, c in enumerate(cases):
            w.writerow([c, "%.4f" % H[i], "%.4f" % S[i], "%.4f" % M[i],
                        "%.4f" % (S[i] - H[i]), "%.4f" % (M[i] - H[i]),
                        "%.4f" % (M[i] - S[i])])

    stats = {"n": len(cases), "cases": cases}
    for name, xs in (("hisi", H), ("s1_p", S), ("my1b", M)):
        stats[name] = {
            "mean": statistics.mean(xs), "median": statistics.median(xs),
            "min": min(xs), "max": max(xs),
        }
    pairs = {}
    for tag, xs, ys in (("s1p_vs_hisi", S, H), ("my1b_vs_hisi", M, H),
                        ("my1b_vs_s1p", M, S)):
        m, t, n, ci = paired_t(xs, ys)
        wins = sum(1 for x, y in zip(xs, ys) if x > y)
        pairs[tag] = {"mean_diff": m, "t": t, "n": n,
                      "ci95": [ci[0], ci[1]], "wins": wins}
    stats["pairs"] = pairs

    with open(os.path.join(a.out, "threeway_1b_stats.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print()
    print("%-10s %9s %9s %9s" % ("模型", "mean", "median", "min/max"))
    for name, label in (("hisi", "海思竞品"), ("s1_p", "官方 s1_p"), ("my1b", "自训 1-b")):
        s = stats[name]
        print("%-10s %9.4f %9.4f  %.2f/%.2f"
              % (label, s["mean"], s["median"], s["min"], s["max"]))
    print()
    for tag, label in (("s1p_vs_hisi", "官方 s1_p − 海思"),
                       ("my1b_vs_hisi", "自训 1-b − 海思"),
                       ("my1b_vs_s1p", "自训 1-b − 官方 s1_p")):
        p = pairs[tag]
        print("%-22s %+.4f  t=%.2f  CI[%+.3f,%+.3f]  胜 %d/%d"
              % (label, p["mean_diff"], p["t"], p["ci95"][0], p["ci95"][1],
                 p["wins"], p["n"]))
    print()
    print("💾 %s/threeway_1b.csv + threeway_1b_stats.json" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

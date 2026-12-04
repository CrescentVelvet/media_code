#!/usr/bin/env python3
"""gs 平滑程度与 PSNR 损失的相关性分析。

回答：gs4 掉分是否**主要来自平滑**？
  · 若 corr(grad 比, ΔPSNR) 显著为正（grad 比越低、损失越大）→ 平滑是主因
  · 若相关弱 → 平滑只是伴生现象，主因另有其物（结构/融合偏差）
"""
from __future__ import annotations

import csv
import os

import numpy as np

FIG = os.environ.get("FIG", "/mnt/d/output/results/mvp_results/figures")
CSV = os.environ.get("CSV", os.path.expanduser("~/output/mvp_results/mvp8v_summary.csv"))


def norm(s: str) -> str:
    return s.replace("_nopose_recentered", "").replace("case", "")


def main():
    d = np.load(os.path.join(FIG, "gs_stats.npz"), allow_pickle=True)
    cases = [norm(str(c)) for c in d["cases"]]
    rows = {norm(r["case"]): float(r["delta_in"]) for r in csv.DictReader(open(CSV))}
    dl = np.array([rows[c] for c in cases])
    g, hf = d["grad"], d["hf"]

    print(f"n = {len(dl)}")
    print(f"corr(grad 比, ΔPSNR) = {np.corrcoef(g, dl)[0, 1]:+.3f}")
    print(f"corr(hf   比, ΔPSNR) = {np.corrcoef(hf, dl)[0, 1]:+.3f}")
    print("\n按 grad 比分组（越低 = gs4 相对越糊）：")
    for t in (0.85, 0.90, 0.95, 1.01):
        m = g < t
        if m.sum():
            print(f"  grad比<{t:.2f}: n={m.sum():2d}  mean grad {g[m].mean():.3f}  "
                  f"mean ΔPSNR {dl[m].mean():+.3f}")

    # 反例：gs4 反而更好的例子里，平滑是否同样发生
    win = dl > 0
    print(f"\ngs4 反胜的 {win.sum()} 例：mean grad 比 {g[win].mean():.3f}"
          f"（全体 {g.mean():.3f}）  → 平滑在这些例里同样存在")
    print("  这些例:", ", ".join(f"case{c}({v:+.2f})" for c, v in zip(cases, dl) if v > 0))

    # 关键：假设「完全平滑」能解释多少
    print("\n=== 判据：若平滑是主因，grad 比最低的例应损失最大")
    order = np.argsort(g)
    lo5, hi5 = order[:5], order[-5:]
    print(f"  grad 比最低 5 例: ΔPSNR {dl[lo5].mean():+.3f}  ({[cases[i] for i in lo5]})")
    print(f"  grad 比最高 5 例: ΔPSNR {dl[hi5].mean():+.3f}  ({[cases[i] for i in hi5]})")


if __name__ == "__main__":
    main()

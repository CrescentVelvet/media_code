#!/usr/bin/env python3
"""四方法对比图：34 case 折线 + 均值柱状 + 胜率矩阵（供 PPT 内嵌）。

数据源：fair_704_final.json（27/28 号脚本产出的统一口径结果）。
四色沿用 20261204 deck 的设计规范，U-MVP 用新增的绿 #1E965A
（与红 #D9534F / 蓝 #1E4FA8 / 棕橙 #965A14 的 CIELAB 距离都 > 40）。

用法：
  python umvp/29_make_charts.py --json <fair_704_final.json> --out-dir <assets>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 中文字体（WSL 直接读 Windows 字体）
FONT = "/mnt/c/Windows/Fonts/msyh.ttc"
if os.path.exists(FONT):
    from matplotlib import font_manager
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

SERIES = [
    ("hisi", "海思竞品 stage-1", "#D9534F"),
    ("fs_s1_p", "FineSplat Stage-1", "#1E4FA8"),
    ("mvp", "MVP", "#965A14"),
    ("umvp", "U-MVP", "#1E965A"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    with open(a.json, encoding="utf-8") as f:
        d = json.load(f)
    rows = sorted(d["cases"],
                  key=lambda r: int("".join(c for c in r["case"].split("_")[0] if c.isdigit())))
    idx = list(range(1, len(rows) + 1))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── 图 1：逐 case 折线 ──
    fig, ax = plt.subplots(figsize=(12.4, 3.5), dpi=a.dpi)
    for k, name, c in SERIES:
        y = [r.get(k, np.nan) for r in rows]
        ax.plot(idx, y, marker="o", ms=3, lw=1.4, label=name, color=c, alpha=0.9)
    ax.set_xlabel("case 序号", fontsize=10)
    ax.set_ylabel("PSNR (dB)", fontsize=10)
    ax.set_xlim(0.5, len(rows) + 0.5)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(ncol=4, fontsize=9, loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("34 个 case 的输入视角 PSNR（统一 704×704 口径）", fontsize=11, pad=8)
    fig.tight_layout()
    p1 = out / "four_psnr_curves.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ {p1}")

    # ── 图 2：均值柱状 + 逐 case 散点 ──
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=a.dpi)
    means = []
    names = []
    colors = []
    for k, name, c in SERIES:
        v = [r[k] for r in rows if k in r]
        if not v:
            continue
        means.append(np.mean(v))
        names.append(name.replace(" ", "\n", 1))
        colors.append(c)
    bars = ax.bar(range(len(means)), means, color=colors, alpha=0.85, width=0.6)
    for i, (b, m) in enumerate(zip(bars, means)):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.15, f"{m:.2f}",
                ha="center", va="bottom", fontsize=12, fontweight="bold",
                color=colors[i])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(20, max(means) + 1.6)
    ax.set_ylabel("mean PSNR (dB)", fontsize=10)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("四方法 34 case 均值（统一 704×704 白底整图）", fontsize=11, pad=8)
    fig.tight_layout()
    p2 = out / "four_mean_bars.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ {p2}")

    # ── 图 3：胜率热力矩阵 ──
    keys = [k for k, _, _ in SERIES if k in d["summary"]]
    n = len(keys)
    M = np.full((n, n), np.nan)
    W = np.full((n, n), "", dtype=object)
    for i, kr in enumerate(keys):
        for j, kc in enumerate(keys):
            if i == j:
                M[i, j] = 0.0
                W[i, j] = "—"
                continue
            pr = d["pairs"].get(f"{kr}-{kc}")
            if pr:
                M[i, j] = pr["mean_diff"]
                W[i, j] = f"{pr['mean_diff']:+.2f}\n{pr['wins']}/{pr['n']}"
    fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=a.dpi)
    vmax = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0
    im = ax.imshow(M, cmap="RdYlGn", vmin=-vmax, vmax=vmax)
    labels = [dict((k, nm) for k, nm, _ in SERIES)[k] for k in keys]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=9, rotation=20, ha="right")
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(n):
        for j in range(n):
            if W[i, j]:
                ax.text(j, i, W[i, j], ha="center", va="center", fontsize=9,
                        color="white" if abs(M[i, j] or 0) > vmax * 0.55 else "#1A2230")
    ax.set_title("Δmean PSNR（行 − 列）与行胜出数", fontsize=11, pad=8)
    fig.colorbar(im, ax=ax, shrink=0.8, label="dB")
    fig.tight_layout()
    p3 = out / "four_win_matrix.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ {p3}")

    # ── 图 4：UMVP 相对 MVP/海思的逐 case 差 ──
    fig, ax = plt.subplots(figsize=(12.4, 2.8), dpi=a.dpi)
    base = [r.get("mvp") for r in rows]
    um = [r.get("umvp") for r in rows]
    diff = [u - b if (u is not None and b is not None) else np.nan for u, b in zip(um, base)]
    cols = ["#1E965A" if (v is not None and not np.isnan(v) and v >= 0) else "#C0392B"
            for v in diff]
    ax.bar(idx, diff, color=cols, alpha=0.85)
    ax.axhline(0, color="#4A5568", lw=0.9)
    ax.set_xlim(0.4, len(rows) + 0.6)
    ax.set_ylabel("U-MVP − MVP (dB)", fontsize=9)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"逐 case：U-MVP 相对 MVP 的 PSNR 差（正=U-MVP 更好，共 "
                 f"{sum(1 for v in diff if v is not None and not np.isnan(v) and v > 0)} 例为正）",
                 fontsize=10, pad=6)
    fig.tight_layout()
    p4 = out / "umvp_vs_mvp_diff.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ {p4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

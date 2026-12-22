#!/usr/bin/env python3
"""95_make_view_eval_figures.py — E6 视角评测 PPT 配图：输入视角自一致 / 内插 / 外推 / 地板 / 口径示意。

数据：
  六方 CSV（b003 / b004 列 = 海思 34 例输入视角自一致 PSNR@704）
  94 号外推 JSON（DL3DV 960P test 119 例：interp_psnr / extrap_psnr / extrap_dist_ratio）
输出：OUT_DIR 下 fig_self / fig_interp / fig_extrap / fig_floor / fig_protocol .png（1920×900 左右，白底）

Env：SIXWAY_CSV（默认 D:/output/results/hisilicon_bench/sixway_e6.csv）
     EXTRAP_JSON（默认 D:/output/results/finesplat_results/extrap_eval/extrap_20261222_0717.json）
     OUT_DIR（默认与 EXTRAP_JSON 同目录下 figs/）
WSL: ~/miniconda3/envs/finesplat/bin/python 95_make_view_eval_figures.py
"""
import csv
import json
import os

import matplotlib
import numpy as np


def _p(path):
    """Windows 盘符路径在 WSL 下自动换成 /mnt/<盘>/。"""
    if not os.path.exists(path) and len(path) > 2 and path[1:3] == ":/":
        alt = "/mnt/" + path[0].lower() + path[2:]
        if os.path.exists(os.path.dirname(alt)):
            return alt
    return path


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

SIXWAY_CSV = _p(os.environ.get("SIXWAY_CSV", "D:/output/results/hisilicon_bench/sixway_e6.csv"))
EXTRAP_JSON = _p(os.environ.get("EXTRAP_JSON", "D:/output/results/finesplat_results/extrap_eval/extrap_20261222_0717.json"))
OUT_DIR = _p(os.environ.get("OUT_DIR", os.path.join(os.path.dirname(EXTRAP_JSON), "figs")))
os.makedirs(OUT_DIR, exist_ok=True)

for f in ("/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/msyhbd.ttc"):
    if os.path.isfile(f):
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": font_manager.FontProperties(fname="/mnt/c/Windows/Fonts/msyh.ttc").get_name()
    if os.path.isfile("/mnt/c/Windows/Fonts/msyh.ttc") else "sans-serif",
    "axes.unicode_minus": True, "font.size": 13, "axes.edgecolor": "#9AA5B5",
    "axes.labelcolor": "#1A2230", "xtick.color": "#4A5568", "ytick.color": "#4A5568",
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
})
CB, CE = "#1E4FA8", "#E07B1A"      # B = 蓝，E6 = 橙
INK, INK2, GRID = "#1A2230", "#4A5568", "#D6DCE5"


def load_extrap(path):
    """任意一份 94 号 JSON → (xb, xe, ratio, n)。"""
    g = json.load(open(path, encoding="utf-8"))
    B = {r["scene"]: r for r in g["ckpts"]["B"]["rows"]}
    E = {r["scene"]: r for r in g["ckpts"]["E6"]["rows"]}
    ks = [k for k in sorted(B) if "extrap_psnr" in B[k] and "extrap_psnr" in E.get(k, {})]
    return (np.array([B[k]["extrap_psnr"] for k in ks]), np.array([E[k]["extrap_psnr"] for k in ks]),
            np.array([B[k]["extrap_dist_ratio"] for k in ks]), len(ks))


def load():
    rows = list(csv.DictReader(open(SIXWAY_CSV, encoding="utf-8")))
    self_b = np.array([float(r["b003"]) for r in rows])
    self_e = np.array([float(r["b004"]) for r in rows])
    g = json.load(open(EXTRAP_JSON, encoding="utf-8"))
    B = {r["scene"]: r for r in g["ckpts"]["B"]["rows"]}
    E = {r["scene"]: r for r in g["ckpts"]["E6"]["rows"]}
    ks = [k for k in sorted(B) if "extrap_psnr" in B[k] and "extrap_psnr" in E.get(k, {})]
    xb = np.array([B[k]["extrap_psnr"] for k in ks]); xe = np.array([E[k]["extrap_psnr"] for k in ks])
    ratio = np.array([B[k]["extrap_dist_ratio"] for k in ks])
    ki = [k for k in ks if "interp_psnr" in B[k] and "interp_psnr" in E[k]]
    ib = np.array([B[k]["interp_psnr"] for k in ki]); ie = np.array([E[k]["interp_psnr"] for k in ki])
    return (self_b, self_e), (ib, ie), (xb, xe, ratio), len(g["splits"])


def hist_delta(ax, d, title, band=0.5, note=None, lo=-3.0, hi=3.0):
    ax.hist(d, bins=np.arange(-3.0, 3.01, 0.2), color=CE, alpha=0.85, edgecolor="white")
    ax.axvline(0, color=INK2, lw=1)
    ax.axvspan(-band, band, color="#EEF2F8", zorder=0)
    ax.set_xlabel("E6 − B（dB，逐例配对差）")
    ax.set_ylabel("例数")
    ax.set_title(title, loc="left", fontweight="bold", color=INK)
    if note:
        ax.text(0.03, 0.95, note, transform=ax.transAxes, color=INK2, fontsize=11, va="top")
    ax.grid(axis="y", color=GRID, lw=0.6)
    out = int(((d < lo) | (d > hi)).sum())
    if out:
        ax.text(0.97, 0.06, f"{out} 例超出横轴范围（最大 {d.max():+.1f} dB）", transform=ax.transAxes,
                color="#D9534F", fontsize=11, ha="right", va="bottom")


def fig_self(self_):
    b, e = self_
    o = np.argsort(b)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(len(b))
    for i, j in enumerate(o):
        a1.plot([i, i], [b[j], e[j]], color=GRID, lw=1.2, zorder=1)
    a1.scatter(x, b[o], s=26, color=CB, label="B（E3 C80K）", zorder=3)
    a1.scatter(x, e[o], s=26, color=CE, label="E6（e6mix2 120K）", zorder=3)
    a1.set_xlabel("34 例，按 B 的 PSNR 从低到高排列")
    a1.set_ylabel("输入视角自一致 PSNR@704（dB）")
    a1.set_title("逐例对比：31/34 例下降，B 越高的案例掉得越多", loc="left", fontweight="bold", color=INK)
    a1.legend(frameon=False, loc="upper left")
    a1.grid(axis="y", color=GRID, lw=0.6)
    d = e - b
    hist_delta(a2, d, f"配对差：均值 {d.mean():+.2f} dB，中位 {np.median(d):+.2f} dB")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_self.png"), dpi=150)


def fig_scatter(pair, name, title, lim, unit_note, note=None):
    b, e = pair[:2]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
    a1.plot(lim, lim, color=INK2, lw=1, ls="--")
    a1.scatter(b, e, s=22, color=CE, alpha=0.8, edgecolors="none")
    a1.set_xlim(lim); a1.set_ylim(lim)
    a1.set_xlabel("B（dB）"); a1.set_ylabel("E6（dB）")
    a1.set_title(title, loc="left", fontweight="bold", color=INK)
    a1.text(0.04, 0.93, "虚线 = 两者相等；线下方 = E6 更低", transform=a1.transAxes, color=INK2, fontsize=11)
    a1.grid(color=GRID, lw=0.6)
    d = e - b
    hist_delta(a2, d, unit_note, note=note)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"fig_{name}.png"), dpi=150)


def fig_floor(ex):
    xb, xe, _ = ex
    fig, a1 = plt.subplots(figsize=(12.8, 4.6))
    bins = np.arange(6, 20.1, 0.5)
    a1.hist(xb, bins=bins, color=CB, alpha=0.55, label=f"B（均值 {xb.mean():.2f} dB）")
    a1.hist(xe, bins=bins, color=CE, alpha=0.55, label=f"E6（均值 {xe.mean():.2f} dB）")
    a1.axvline(12, color="#D9534F", lw=1.5, ls="--")
    a1.text(12.15, a1.get_ylim()[1] * 0.92, f"12 dB：B 有 {int((xb < 12).sum())}/119 例低于此线",
            color="#D9534F", fontsize=12)
    a1.set_xlabel("外推视角 PSNR（dB，119 例）")
    a1.set_ylabel("例数")
    a1.set_title("两臂的外推视角 PSNR 分布（119 例）", loc="left", fontweight="bold", color=INK)
    a1.legend(frameon=False)
    a1.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_floor.png"), dpi=150)


def fig_protocol():
    """口径示意（非真实轨迹）：输入窗口 / 内插目标 / 外推目标 / 1.5× 半径圈。"""
    rng = np.random.default_rng(3)
    # 由内向外的螺旋：前 60 帧只覆盖内侧一小段，后续帧走到外圈
    u = np.linspace(0, 1, 220)
    ang = 2.3 * np.pi * u + 0.6
    rad = 0.55 + 2.3 * u + 0.06 * np.sin(9 * u)
    traj = np.stack([rad * np.cos(ang), 0.8 * rad * np.sin(ang)], 1)
    traj += rng.normal(0, 0.03, traj.shape)
    win = traj[:60]
    inp = win[np.linspace(0, 59, 10, dtype=int)]
    c = inp.mean(0)
    r = np.linalg.norm(inp - c, axis=1).max()
    d = np.linalg.norm(traj - c, axis=1)
    fig, a1 = plt.subplots(figsize=(12.8, 4.9))
    a1.plot(traj[:, 0], traj[:, 1], color="#B8C2D0", lw=2, label="完整轨迹（示意）")
    a1.plot(win[:, 0], win[:, 1], color="#6B7A90", lw=3, label="前 60 帧（输入窗口）")
    mask = np.ones(60, bool); mask[np.linspace(0, 59, 10, dtype=int)] = False
    a1.scatter(win[mask, 0], win[mask, 1], s=28, color="#14A0A8", label="内插目标：窗口内非输入帧", zorder=4)
    ex = np.where(d > 1.5 * r)[0]
    a1.scatter(traj[ex, 0], traj[ex, 1], s=48, marker="^", color="#D9534F", label="外推目标：质心距 > 1.5× 输入半径", zorder=4)
    a1.add_patch(Circle(c, 1.5 * r, fill=False, color="#D9534F", lw=1.3, ls="--"))
    a1.text(*(c + np.array([0, 1.5 * r]) * 1.02), "1.5× 半径", color="#D9534F", fontsize=11, ha="center")
    a1.scatter(inp[:, 0], inp[:, 1], s=90, marker="s", color="#1E4FA8", label="输入：窗口内均匀 10 帧", zorder=5)
    a1.set_aspect("equal"); a1.axis("off")
    a1.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.68, top=0.95, bottom=0.05)
    fig.savefig(os.path.join(OUT_DIR, "fig_protocol.png"), dpi=150)


def main():
    self_, interp, ex, n_split = load()
    fig_self(self_)
    di = interp[1] - interp[0]
    fig_scatter(interp, "interp", f"内插视角：{len(di)} 例全部落在等值线下方（0 例 E6 更高）",
                (10, 36), f"配对差：均值 {di.mean():+.2f} dB，中位 {np.median(di):+.2f} dB",
                note=f"{int((np.abs(di) < 0.5).sum())} 例在 ±0.5 dB 内（灰带）")
    d = ex[1] - ex[0]
    fig_scatter(ex, "extrap", "外推视角：散点贴着等值线，两臂不可区分",
                (6, 18), f"配对差：均值 {d.mean():+.2f} dB，中位 {np.median(d):+.3f} dB",
                note=f"{int((np.abs(d) < 0.5).sum())}/119 例在 ±0.5 dB 内（灰带）")
    fig_floor(ex)
    fig_protocol()
    mild = _p(os.environ.get("MILD_JSON", ""))
    if mild and os.path.isfile(mild):
        mx = load_extrap(mild)
        dm = mx[1] - mx[0]
        fig_scatter(mx, "extrap_mild", f"温和外推（距离 {mx[2].min():.1f}–{mx[2].max():.1f}× 半径，{mx[3]} 例）：散点仍贴着等值线",
                    (6, 32), f"配对差：均值 {dm.mean():+.2f} dB，中位 {np.median(dm):+.3f} dB",
                    note=f"{int((np.abs(dm) < 0.5).sum())}/{mx[3]} 例在 ±0.5 dB 内（灰带）")
        print("mild:", mx[0].mean().round(3), mx[1].mean().round(3), np.median(dm).round(3), mx[2].mean().round(3))
    print("✅ figs →", OUT_DIR, "| splits", n_split)


if __name__ == "__main__":
    main()

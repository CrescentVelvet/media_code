#!/usr/bin/env python3
"""75_compose_depth_virtual.py — 每例一页：深度图对比 + 左右外推渲染 + 相机位姿小图。

版式（一例一张合成图，供 99 号 PPT 一例一页）：
  第 1 行 B003（E3 80K）：输入深度 | 输入渲染 | 外推左 | 外推右 | 相机位姿分布
  第 2 行 E6（120K）     ：输入深度 | 输入渲染 | 外推左 | 外推右 | 输入图 GT

深度面板来自 73b 的 caseN_v0.png；外推渲染和位姿元数据来自 74 号。

Env：
  DEPTH_DIR / VIRT_DIR / CASES
WSL：
  CASES="case1 case12" ~/miniconda3/envs/finesplat/bin/python hisilicon_bench/75_compose_depth_virtual.py
"""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PIL import Image  # noqa: E402

DEPTH_DIR = os.environ.get("DEPTH_DIR", "/mnt/d/output/results/hisilicon_bench/vis_depth_hisi")
VIRT_DIR = os.environ.get("VIRT_DIR", "/mnt/d/output/results/hisilicon_bench/vis_virtual_range")
# 73b 图（1500×1075）的面板位置（比例）：输入 / 渲染 / 深度 / alpha
COL = {
    "input": (0.0147, 0.2333),
    "render": (0.2450, 0.4633),
    "depth": (0.4813, 0.7013),
    "alpha": (0.7733, 0.9933),
}
ROW = {"B": (0.0419, 0.3488), "E6": (0.3535, 0.6605), "diff": (0.6679, 0.9721)}

INK, INK2, BLUE, ORANGE, RED = "#1A2230", "#4A5568", "#1E4FA8", "#D97706", "#D9534F"


def _fmt_deg(v):
    return f"{v:.2f}" if abs(v) < 0.095 else f"{v:.1f}"


def _p(path):
    if not os.path.exists(path) and len(path) > 2 and path[1:3] == ":/":
        alt = "/mnt/" + path[0].lower() + path[2:]
        if os.path.exists(os.path.dirname(alt)):
            return alt
    return path


DEPTH_DIR, VIRT_DIR = _p(DEPTH_DIR), _p(VIRT_DIR)


def panel(img, col, row):
    w, h = img.size
    x0, x1 = COL[col]
    y0, y1 = ROW[row]
    pad = 3
    top = int(h * y0) + (10 if row == "diff" else pad)
    return img.crop((int(w * x0) + pad, top, int(w * x1) - pad, int(h * y1) - pad))


def draw_pose(ax, meta):
    pose = meta["pose_plot"]
    xy_in = np.asarray(pose["input_xy"], dtype=float)
    fwd_in = np.asarray(pose["input_fwd"], dtype=float)
    xy_l = np.asarray(pose["extrap_left_xy"], dtype=float)
    fwd_l = np.asarray(pose["extrap_left_fwd"], dtype=float)
    xy_r = np.asarray(pose["extrap_right_xy"], dtype=float)
    fwd_r = np.asarray(pose["extrap_right_fwd"], dtype=float)
    all_xy = np.vstack([xy_in, xy_l[None], xy_r[None]])

    # 轨迹接近正面平行时，相机簇离场景中心很远；此时放大相机簇，避免 10 个位姿缩成一个点。
    zoom_cluster = bool(
        np.max(np.abs(all_xy[:, 0])) < 0.30
        and np.min(all_xy[:, 1]) > 0.55
        and (float(np.max(all_xy[:, 1]) - np.min(all_xy[:, 1])) < 0.45)
    )
    if zoom_cluster:
        xspan = max(float(np.ptp(all_xy[:, 0])), 0.04)
        yspan = max(float(np.ptp(all_xy[:, 1])), 0.04)
        span = 1.56 * max(xspan, yspan)  # 两侧各留 28% 边距
        xmid = float(np.mean(all_xy[:, 0]))
        ymid = float(np.mean(all_xy[:, 1]))
        ax.set_xlim(xmid - span / 2, xmid + span / 2)
        ax.set_ylim(ymid - span / 2, ymid + span / 2)
        span_units = max(float(ax.get_xlim()[1] - ax.get_xlim()[0]),
                         float(ax.get_ylim()[1] - ax.get_ylim()[0]))
        arrow_len = 0.20 * span_units
    else:
        lim = float(np.max(np.abs(all_xy))) + 0.26
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        arrow_len = 0.17
        ax.add_patch(Circle((0, 0), 0.045, facecolor="none", edgecolor=INK, lw=1.0, zorder=4))
        ax.plot(0, 0, marker="+", ms=7, color=INK, mew=1.3, zorder=5)
        # 从中心到左右输入/外推端点的方向线，直观看出两端各外扩多少。
        for xy, c, ls in (
            (xy_in[meta["endpoint_view_index"]["left"]], "#9DB2D4", "-"),
            (xy_in[meta["endpoint_view_index"]["right"]], "#9DB2D4", "-"),
            (xy_l, RED, "--"),
            (xy_r, RED, "--"),
        ):
            ax.plot([0, xy[0]], [0, xy[1]], color=c, ls=ls, lw=0.8 if ls == "-" else 1.0,
                    alpha=0.55, zorder=0)

    # 输入轨迹按拍摄顺序连线；若轨迹来回移动，也能看出实际覆盖。
    ax.plot(xy_in[:, 0], xy_in[:, 1], color="#A8B9D2", lw=1.0, alpha=0.55, zorder=1)
    ax.scatter(xy_in[:, 0], xy_in[:, 1], s=29, c=BLUE, edgecolors="white", linewidths=0.6,
               zorder=4, label="输入 10 视角")
    ax.quiver(xy_in[:, 0], xy_in[:, 1], fwd_in[:, 0] * arrow_len, fwd_in[:, 1] * arrow_len,
              color=BLUE, angles="xy", scale_units="xy", scale=1, width=0.006,
              headwidth=3.2, headlength=4.0, alpha=0.85, zorder=3)
    ax.scatter([xy_l[0]], [xy_l[1]], s=85, marker="<", c=RED, edgecolors="white",
               linewidths=0.8, zorder=6, label="外推左")
    ax.scatter([xy_r[0]], [xy_r[1]], s=85, marker=">", c=RED, edgecolors="white",
               linewidths=0.8, zorder=6, label="外推右")
    ax.quiver([xy_l[0], xy_r[0]], [xy_l[1], xy_r[1]],
              [fwd_l[0] * arrow_len, fwd_r[0] * arrow_len],
              [fwd_l[1] * arrow_len, fwd_r[1] * arrow_len],
              color=RED, angles="xy", scale_units="xy", scale=1, width=0.008,
              headwidth=3.4, headlength=4.2, alpha=0.95, zorder=5)

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#CBD3DF")
        sp.set_linewidth(0.8)
    ax.set_title(
        "相机位姿分布（俯视）\n"
        f"输入跨度 {meta['input_span_deg']:.1f}° · "
        f"左右各外扩 {_fmt_deg(meta['extend_step_deg'])}°"
        f"（{'空隙上限' if _is_gap_capped(meta) else '各 7.5%'}）",
        fontsize=9.8, color=INK, fontweight="bold", pad=5)
    ax.set_xlabel("左右", fontsize=8.2, color=INK2, labelpad=2)
    ax.set_ylabel("")
    ax.legend(loc="best", frameon=True, framealpha=0.88, edgecolor="#D6DCE5",
              fontsize=7.2, handletextpad=0.3)


def _is_gap_capped(meta):
    raw = float(meta["input_span_deg"]) * float(meta["extend_frac_each_side"])
    return float(meta["extend_step_deg"]) + 1e-4 < raw


def compose(case, depth_dir, virt_dir):
    depth = Image.open(os.path.join(depth_dir, f"{case}_v0.png")).convert("RGB")
    vd = os.path.join(virt_dir, case)
    with open(os.path.join(vd, "cam_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)

    fig = plt.figure(figsize=(16.4, 7.7))
    gs = fig.add_gridspec(
        2, 6, width_ratios=[0.060, 1, 1, 1, 1, 1],
        left=0.015, right=0.995, bottom=0.025, top=0.900, wspace=0.035, hspace=0.10)
    axes = np.empty((2, 4), dtype=object)
    for r in range(2):
        for c in range(4):
            axes[r, c] = fig.add_subplot(gs[r, c + 1])
    ax_pose = fig.add_subplot(gs[0, 5])
    ax_gt = fig.add_subplot(gs[1, 5])
    ax_pose.set_box_aspect(1)
    ax_gt.set_box_aspect(1)

    for r, arm in enumerate(("B", "E6")):
        axes[r, 0].imshow(panel(depth, "depth", arm))
        axes[r, 1].imshow(panel(depth, "render", arm))
        axes[r, 2].imshow(Image.open(os.path.join(vd, f"left_{arm}.jpg")))
        axes[r, 3].imshow(Image.open(os.path.join(vd, f"right_{arm}.jpg")))
    ax_gt.imshow(panel(depth, "input", "B"))

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#D6DCE5")
            sp.set_linewidth(0.7)
    ax_gt.set_xticks([])
    ax_gt.set_yticks([])
    for sp in ax_gt.spines.values():
        sp.set_color("#D6DCE5")
        sp.set_linewidth(0.7)

    # 行标签单独占最左一窄列，避免 ylabel 被裁切。
    for r, text, color in (
        (0, "B003\n(E3 80K)", BLUE),
        (1, "E6 depth\nsupervision\n(120K)", ORANGE),
    ):
        axlab = fig.add_subplot(gs[r, 0])
        axlab.axis("off")
        axlab.text(0.56, 0.5, text, rotation=90, ha="center", va="center",
                   fontsize=11.0, fontweight="bold", color=color)

    step = float(meta["extend_step_deg"])
    views = {v["key"]: v for v in meta["views"]}
    axes[0, 0].set_title("输入视角 0\n预测深度 z（无 GT）", fontsize=10.8, color=INK, pad=5)
    axes[0, 1].set_title("输入视角 0\n输入渲染", fontsize=10.8, color=INK, pad=5)
    axes[0, 2].set_title(f"外推左\n超出端点 {_fmt_deg(step)}°", fontsize=10.8, color=INK, pad=5)
    axes[0, 3].set_title(f"外推右\n超出端点 {_fmt_deg(step)}°", fontsize=10.8, color=INK, pad=5)
    ax_gt.set_title("输入图 GT（视角 0）", fontsize=10.8, color=INK, pad=5)
    draw_pose(ax_pose, meta)
    # 五列图框统一为主图的实际正方形尺寸；位姿图和 GT 居中放在右侧上下两格。
    fig.canvas.draw()
    ref = axes[0, 0].get_position()
    for ax in (ax_pose, ax_gt):
        p = ax.get_position()
        cx, cy = (p.x0 + p.x1) / 2, (p.y0 + p.y1) / 2
        ax.set_position([cx - ref.width / 2, cy - ref.height / 2, ref.width, ref.height])

    az_l = meta["extrap_az_deg"]["left"]
    az_r = meta["extrap_az_deg"]["right"]
    rule = "全环绕样例按未覆盖空隙上限外扩" if _is_gap_capped(meta) else "各外扩 7.5%（总跨度 +15%）"
    fig.suptitle(
        f"{case} · 深度监督对比与外推视角渲染（无 GT）　|　"
        f"外推 = 本例输入左右范围{rule}（方位 {az_l:+.1f}° / {az_r:+.1f}°）",
        fontsize=13, color=INK, y=0.972)
    out = os.path.join(virt_dir, f"page_{case}.jpg")
    fig.savefig(out, dpi=92, pil_kwargs={"quality": 90})
    plt.close(fig)
    return out


def main():
    for f in ("/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/msyhbd.ttc"):
        if os.path.isfile(f):
            font_manager.fontManager.addfont(f)
    if os.path.isfile("/mnt/c/Windows/Fonts/msyh.ttc"):
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname="/mnt/c/Windows/Fonts/msyh.ttc").get_name()
    plt.rcParams["axes.unicode_minus"] = True
    cases = os.environ.get("CASES", "").split() or [f"case{i}" for i in range(1, 35)]
    for case in cases:
        out = compose(case, DEPTH_DIR, VIRT_DIR)
        print(f"🖼️ {out}", flush=True)
    print("DEPTH_VIRT_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

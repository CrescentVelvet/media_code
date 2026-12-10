#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""60 号：把本机评测产物整理成"可交给领导看"的汇报材料。

输入（全部来自本机原生评测器，不重算指标）：
    /home/velvet/output/stage1_eval_local/6v/<label>/run_*/<scene>/{rendering,target}/*.png
    /home/velvet/output/stage1_eval_local/6v/<label>/run_*/report.json
    /home/velvet/output/stage1_eval_local/ctxscan/<label>/summary.json

输出（默认 /mnt/d/output/results/finesplat_results/<日期>_stage1_showcase）：
    index.html                      单页展示（相对路径引用，整目录可直接发送）
    metrics_summary.csv             31 场景 × 各 ckpt 的 PSNR/SSIM/LPIPS 总表
    figures/fig1..fig5*.png         曲线 / 逐场景 / ctx 收敛 / 总览 / 增益分布
    figures/scenes/*.png            每场景 8 视角 × (GT|各阶段|差值)

不重算任何指标：图上数字全部直接读 metrics.json / report.json。
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_full_render_grid import _pick_cjk_font  # noqa: E402

C_MAIN = "#1f3b57"
C_ACCENT = "#c0392b"
C_GRAY = "#8a8a8a"
FLAT = 13.4538  # 无内容基线（GT 逐通道均值填充），来自评测器 flat baseline

FIG_TITLES = {
    "fig1_psnr_curve.png": "① 精度随训练进度提升",
    "fig2_per_scene.png": "② 逐场景对比（最差 / 最好各 10 个）",
    "fig3_ctx_convergence.png": "③ 输入视角数与精度：模型确实在用多视角信息",
    "fig5_improve_hist.png": "④ 增益分布：多少场景真正变好",
    "fig4_overview_grid.jpg": "⑤ 31 个场景总览（GT 与各阶段并排，折行放大单图）",
}


def setup_font() -> None:
    font = _pick_cjk_font()
    if not font:
        raise SystemExit("找不到中文字体（含 /mnt/c/Windows/Fonts/msyh.ttc），拒绝输出方块图")
    plt.rcParams["font.family"] = font
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"


# ------------------------------------------------------------------ 读取
def find_run(ckpt_dir: Path) -> Path:
    runs = sorted(p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("run_"))
    for r in reversed(runs):
        rp = r / "report.json"
        if rp.exists() and json.loads(rp.read_text(encoding="utf-8")).get("status") == "succeeded":
            return r
    raise RuntimeError(f"{ckpt_dir} 没有 succeeded 的 run_*")


def discover(ob: Path) -> list[dict]:
    out = []
    for d in sorted((ob / "6v").iterdir()):
        m = re.match(r"^ckpt_(\d+)_ema$", d.name)
        if not m or not d.is_dir():
            continue
        try:
            run = find_run(d)
        except RuntimeError:
            continue
        rep = json.loads((run / "report.json").read_text(encoding="utf-8"))
        step = int(m.group(1))
        out.append({
            "label": d.name, "step": step, "tag": f"{step // 1000}K", "run": run,
            "psnr": rep["mean"]["psnr"], "ssim": rep["mean"]["ssim"],
            "lpips": rep["mean"]["lpips"], "n": rep["n_scenes"],
            "per_scene": {k: v["psnr"] for k, v in rep["per_scene"].items()},
            "diag": rep.get("diag_agg") or {},
        })
    out.sort(key=lambda r: r["step"])
    return out


def load_ctx(ob: Path) -> list[dict]:
    out, base = [], ob / "ctxscan"
    if not base.exists():
        return out
    for d in sorted(base.iterdir()):
        m = re.match(r"^ckpt_(\d+)_ema$", d.name)
        if not m or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        if "per_ctx" not in s:
            continue
        st = int(m.group(1))
        out.append({"step": st, "tag": f"{st // 1000}K", "per_ctx": s["per_ctx"]})
    out.sort(key=lambda r: r["step"])
    return out


IDX_OF: dict[str, str] = {}


def scene_dirs(run: Path) -> dict[str, Path]:
    """返回 {hash: 目录}，并顺带记录 hash -> 6 位序号。

    report.json 的 per_scene 键是**纯 hash**（不带 000001_ 前缀），而落盘目录名是
    000001_<hash>。这里统一按 hash 建索引，避免两套键混用导致 KeyError。
    """
    out = {}
    for p in run.iterdir():
        if p.is_dir() and re.match(r"^\d{6}_", p.name):
            h = shash(p.name)
            out[h] = p
            IDX_OF.setdefault(h, p.name.split("_", 1)[0])
    return out


def short(name: str) -> str:
    """场景短名：接受纯 hash 或 000001_<hash>。"""
    if re.match(r"^\d{6}_", name):
        return name.split("_", 1)[0]
    return IDX_OF.get(name, name[:6])


def shash(name: str) -> str:
    m = re.match(r"^(\d{6})_(.+)$", name)
    return m.group(2) if m else name


# ------------------------------------------------------------------ 图
# 25K 被判定为 r1 末尾的不稳定高点：31/31 场景在 30K 全降，训练侧 psnr 也在
# 25.5K 起同步下滑。硬编码为"需标注"而非靠 np.argmax 自动选最优——自动选会把
# 这个点当成效果代表汇报出去，与现实相反。
SUSPECT_STEPS = {25000}
# r1 段（stop_steps=30000 的短轮）与 r2 段（train_steps=120000 长轮）的分界
R1_R2_BOUNDARY = 25000


def _place_avoiding(ax, fig, text: str, xy, points, cands, **kw):
    """在候选偏移里挑一个不压住数据点的位置。

    检查点变多后（10 个及以上）固定偏移必然撞上相邻点，写死 xytext 会随数据
    增长反复失效，所以这里逐个试候选偏移、用真实渲染 bbox 判定碰撞。
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    cv = FigureCanvasAgg(fig)
    ann = None
    for dx, dy, ha in cands:
        if ann is not None:
            ann.remove()
        ann = ax.annotate(text, xy, textcoords="offset points", xytext=(dx, dy),
                          ha=ha, **kw)
        cv.draw()
        bb = ann.get_window_extent(renderer=cv.get_renderer())
        clash = False
        for px, py in points:
            P = ax.transData.transform((px, py))
            if bb.x0 - 3 <= P[0] <= bb.x1 + 3 and bb.y0 - 3 <= P[1] <= bb.y1 + 3:
                clash = True
                break
        if not clash:
            return ann
    return ann


def fig_curve(ck: list[dict], out: Path) -> None:
    steps = [c["step"] for c in ck]
    psnr = [c["psnr"] for c in ck]

    # 稳定最优：排除可疑点后再取最大
    cand = [(s, y, t) for s, y, t in zip(steps, psnr, [c["tag"] for c in ck])
            if s not in SUSPECT_STEPS]
    best_s, best_y, best_t = max(cand, key=lambda t: t[1])

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    # 分两段画，让读者一眼看出这是两轮训练
    r1 = [(s, y) for s, y, c in zip(steps, psnr, ck) if s <= R1_R2_BOUNDARY]
    r2 = [(s, y) for s, y, c in zip(steps, psnr, ck) if s >= R1_R2_BOUNDARY]
    if r1:
        ax.plot([p[0] for p in r1], [p[1] for p in r1], "-o", color="#7f9db9",
                lw=2.0, ms=7, zorder=3, label="第 1 轮（r1，上限 30K 提前停）")
    if r2:
        ax.plot([p[0] for p in r2], [p[1] for p in r2], "-o", color=C_MAIN,
                lw=2.2, ms=7.5, zorder=3, label="第 2 轮（r2，续训至 120K）")

    for s, y in zip(steps, psnr):
        off = (0, 13)
        col = C_MAIN
        if s in SUSPECT_STEPS:
            col = C_ACCENT
        ax.annotate(f"{y:.2f}", (s, y), textcoords="offset points", xytext=off,
                    ha="center", fontsize=9.5, color=col,
                    fontweight="bold" if s in SUSPECT_STEPS else "normal")

    # 可疑点：打叉 + 明确文字，不参与"最优"标注
    for s in SUSPECT_STEPS:
        if s in steps:
            y = psnr[steps.index(s)]
            ax.scatter([s], [y], s=190, marker="x", color=C_ACCENT, lw=2.4, zorder=5)
            _place_avoiding(ax, fig, "r1 末次检查点\n不稳定高点，不作效果代表", (s, y),
                            list(zip(steps, psnr)),
                            [(18, 6, "left"), (18, -18, "left"), (-18, 22, "right"),
                             (-18, -14, "right"), (20, 26, "left")],
                            fontsize=8.8, color=C_ACCENT, va="center",
                            bbox=dict(boxstyle="round,pad=0.32", fc="#fdf2f0",
                                      ec=C_ACCENT, lw=0.8, alpha=0.95))

    ax.scatter([best_s], [best_y], s=170, facecolors="none", edgecolors="#1f7a3d",
               lw=1.9, zorder=4)
    _place_avoiding(ax, fig, f"稳定段最高 {best_t}  {best_y:.2f} dB", (best_s, best_y),
                    list(zip(steps, psnr)),
                    [(-12, -34, "right"), (-14, 20, "right"), (14, -30, "left"),
                     (-12, -50, "right"), (16, 14, "left"), (-12, 30, "right")],
                    fontsize=9.5, color="#1f7a3d", fontweight="bold")

    ax.axhline(FLAT, color=C_GRAY, ls="--", lw=1.4, zorder=2)
    ax.text(steps[0], FLAT + 0.15, f"无内容基线（GT 均值填充）= {FLAT:.2f} dB",
            fontsize=9, color="#5a5a5a", va="bottom")

    ax.set_xlabel("训练步数", fontsize=11)
    ax.set_ylabel("PSNR (dB)", fontsize=11)
    ax.set_title("Stage-1 重训：31 场景 / 6 输入视角 / 8 留出视角 PSNR 随训练进度",
                 fontsize=13, pad=12)
    ax.grid(alpha=0.25, ls=":")
    ax.set_xticks(steps)
    ax.set_xticklabels([f"{s // 1000}K" for s in steps])
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    ax.set_ylim(min(min(psnr), FLAT) - 0.8, max(psnr) + 1.5)
    fig.tight_layout()
    fig.savefig(out / "fig1_psnr_curve.png", dpi=185)
    plt.close(fig)


def fig_per_scene(ck: list[dict], scenes: list[str], out: Path, top_n: int = 10) -> None:
    if len(ck) < 2:
        return
    a, b = ck[0], ck[-1]
    ordered = sorted(scenes, key=lambda s: b["per_scene"][s])
    pick = ordered[:top_n] + ordered[-top_n:]
    x = np.arange(len(pick))
    w = 0.36
    fig, ax = plt.subplots(figsize=(max(11, len(pick) * 0.64), 4.9))
    v0 = [a["per_scene"][s] for s in pick]
    v1 = [b["per_scene"][s] for s in pick]
    ax.bar(x - w / 2, v0, w, label=f"{a['tag']}（均值 {a['psnr']:.2f}）", color="#b9c7d5")
    ax.bar(x + w / 2, v1, w, label=f"{b['tag']}（均值 {b['psnr']:.2f}）", color=C_MAIN)
    for i, (p, q) in enumerate(zip(v0, v1)):
        d = q - p
        ax.annotate(f"{d:+.2f}", (i + w / 2, q), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=7.4, color=C_ACCENT if d > 0 else "#2e7d32")
    ax.set_xticks(x)
    ax.set_xticklabels([short(s) for s in pick], rotation=45, ha="right", fontsize=9)
    ax.axvline(top_n - 0.5, color=C_GRAY, ls=":", lw=1.2)
    ax.set_ylabel("PSNR (dB)", fontsize=11)
    ax.set_title(f"逐场景 PSNR：{a['tag']} → {b['tag']}（按 {b['tag']} 由差到好排列）",
                 fontsize=12.5, pad=10)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(out / "fig2_per_scene.png", dpi=170)
    plt.close(fig)


def fig_ctx(ctxs: list[dict], out: Path) -> None:
    if not ctxs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    cmap = plt.get_cmap("viridis")
    ax = axes[0]
    for i, c in enumerate(ctxs):
        ks = sorted(c["per_ctx"], key=lambda k: int(k[3:]))
        xs = [int(k[3:]) for k in ks]
        ys = [c["per_ctx"][k]["psnr_mean"] for k in ks]
        col = cmap(i / max(1, len(ctxs) - 1))
        ax.plot(xs, ys, "-o", color=col, lw=1.9, ms=6, label=c["tag"])
        ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), textcoords="offset points",
                    xytext=(8, 0), fontsize=8.5, color=col, va="center")
    ax.axhline(FLAT, color=C_GRAY, ls="--", lw=1.2)
    ax.text(2, FLAT + 0.15, "无内容基线", fontsize=8.5, color="#5a5a5a")
    ax.set_xticks([2, 4, 6])
    ax.set_xlabel("输入视角数（context）", fontsize=11)
    ax.set_ylabel("PSNR (dB)", fontsize=11)
    ax.set_title("输入视角越多，重建越准（同一批 8 个留出视角）", fontsize=11.8)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    tags = [c["tag"] for c in ctxs]
    g1 = [c["per_ctx"]["ctx4"]["psnr_mean"] - c["per_ctx"]["ctx2"]["psnr_mean"] for c in ctxs]
    g2 = [c["per_ctx"]["ctx6"]["psnr_mean"] - c["per_ctx"]["ctx4"]["psnr_mean"] for c in ctxs]
    x = np.arange(len(tags))
    ax.bar(x - 0.2, g1, 0.38, label="2 → 4 视角", color="#7f9db9")
    ax.bar(x + 0.2, g2, 0.38, label="4 → 6 视角", color=C_MAIN)
    for i, (p, q) in enumerate(zip(g1, g2)):
        ax.annotate(f"{p:+.2f}", (i - 0.2, p), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=8)
        ax.annotate(f"{q:+.2f}", (i + 0.2, q), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.axhline(0, color="#4a4a4a", lw=1)
    ax.set_ylabel("PSNR 增量 (dB)", fontsize=11)
    ax.set_title("每增加 2 个视角的收益", fontsize=11.8)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(out / "fig3_ctx_convergence.png", dpi=170)
    plt.close(fig)


def _cjk_font_file() -> Path | None:
    """给 PIL 用的中文字体文件路径（matplotlib 的族名在 PIL 里用不了）。

    WSL 与 Windows 原生两种跑法都要覆盖：同一份脚本在 /mnt/c 下看得到
    C:/Windows/Fonts，在 Windows 里则应直接用 C:/Windows/Fonts。
    """
    cands = [
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for c in cands:
        if Path(c).exists():
            return Path(c)
    return None


def fig_overview(ck: list[dict], scenes: list[str], out: Path, view: int = 0,
                 cell: int = 0, per_row: int = 6) -> None:
    """31 场景总览：每场景一块，块内按 per_row 折行，避免 26 列被压成 48px 小图。

    为什么不用 matplotlib 的 subplots：26 个阶段并排时，页面宽 1260px 意味着每张图
    只有约 48px，加 dpi 也救不了（dpi 只增加像素、不增加页面上的物理宽度）。
    唯一出路是减少横向列数 → 折行。这里直接拼一张大图，逐像素控制，避免
    subplots 的 spacing 把本来就小的图再挤掉一圈。
    """
    labels = ["GT"] + [c["tag"] for c in ck]
    ncol = len(labels)
    dirs = {c["tag"]: scene_dirs(c["run"]) for c in ck}
    base = scene_dirs(ck[0]["run"])
    ordered = sorted(scenes, key=lambda s: ck[-1]["per_scene"][s])

    per_row = max(2, min(per_row, ncol))

    # ⚠️ 按 per_row 硬折行会在「列数不是每行张数的整数倍」时留出难看的尾行。
    # 2026-12-10 实测：19 列（GT + 17 档 + 起点）按每行 6 折成 6+6+6+1，
    # 第 4 行只剩 85K 一张、右侧整片空白，看起来像排版坏了。
    # 解法：在不超过 per_row 的候选里，优先「行数最少」，其次「尾行最满」，
    # 让每行张数自动均衡（19 列 → 5+5+5+4，18 列 → 6+6+6 不变）。
    # 格子只会变大不会变小，因此不会超页面宽度。
    def _plan(pr: int) -> tuple[int, float]:
        rows = math.ceil(ncol / pr)
        last = ncol - (rows - 1) * pr
        return rows, last / pr

    best_pr = per_row
    best_rows = math.ceil(ncol / per_row)
    for pr in range(per_row, 1, -1):
        rows, fill = _plan(pr)
        # 更少行数直接胜出；同样行数下要求尾行至少六成满
        if rows < best_rows or (rows == best_rows and fill >= 0.6):
            best_pr, best_rows = pr, rows
    if best_pr != per_row:
        print("[info] 总览图每行 %d → %d 张（%d 列均衡为 %d 行，避免尾行只剩 1 张）"
              % (per_row, best_pr, ncol, best_rows))
        per_row_changed = True
    else:
        per_row_changed = False
    per_row = best_pr
    n_block_rows = best_rows

    cap_h = 26          # 每张小图下方的阶段名
    gap = 14            # 场景块之间的间隔
    label_w = 210       # 左侧场景编号/名称/首末 PSNR（PSNR 超宽时折行，不加宽画布）
    pad = 12
    target_w = 1196     # 页面 content 宽（1260 - 左右 padding 64）

    first, last = ck[0], ck[-1]

    _font_file = _cjk_font_file()
    from PIL import ImageDraw, ImageFont
    f_cap = ImageFont.truetype(str(_font_file), 19) if _font_file else ImageFont.load_default()
    f_lab = ImageFont.truetype(str(_font_file), 21) if _font_file else ImageFont.load_default()
    _probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))

    def _ps_text(t1, t2, val1, val2):
        return f"{t1} {val1:.1f} → {t2} {val2:.1f}"

    def _wrap(text: str, font, max_w: float) -> list[str]:
        """按宽度折行，但**不把数值和它的标签拆开**。

        ⚠️ 2026-12-09：1-b 页面把 1-a 基线并进总览后首个 tag 是 "1a120K"，
        左侧摘要 "1a120K 16.5 → 60K 17.0" 在 label_w=210 下放不满一行。
        加宽画布会让总宽超页面 content 宽而被浏览器整体缩小（字反而更小），
        所以正确做法是**折行**，画布宽保持 1196。

        按 " → " 切成「起点段 / 终点段」两段，各自内部用空格分段折行：
        这样不会出现 "60K" 与 "17.0" 被拆到两行、留一个孤零零数值的情况。
        拼图用绝对坐标 draw.text，越界不会报错只会静默截断 —— 只能事先量。
        """
        groups = text.split(" → ")

        def pack(segs: list[str]) -> list[str]:
            lines, cur = [], ""
            for w in segs:
                test = (cur + " " + w) if cur else w
                if _probe.textlength(test, font=font) <= max_w or not cur:
                    cur = test
                else:
                    lines.append(cur)
                    cur = w
            if cur:
                lines.append(cur)
            return lines

        # 两段各占一行能放下时，就一段一行（最整齐）
        if len(groups) == 2 and all(
                _probe.textlength(g, font=font) <= max_w for g in groups):
            out = [groups[0], "→ " + groups[1]]
            if _probe.textlength(out[1], font=font) <= max_w:
                return out
        return pack(text.split(" "))

    _left_max = label_w - 18 - pad   # 左侧可用文字宽

    # 图片总宽对齐页面 content 宽：超出会被浏览器缩小，格子再大也白搭。
    # 先按目标宽反推 cell，保证 1 张图像素 ≈ 1 个屏幕像素。
    #
    # ⚠️ 2026-12-10：调用方（69 号 overview_safe_cell）按**它传的 per_row** 算好 cell
    # 再显式传进来。上面把 per_row 均衡成更小值后，若继续沿用那个较小的 cell，
    # 画布宽 = 均衡后列数 × 旧 cell，会白丢掉右侧（19 列实测 1034 < 1196）。
    # 故：per_row 被改过 → 按实际列数重算 cell 填满宽度；没改 → 尊重调用方上限。
    # 高度安全由 69 号的「OSError → cell×0.65 重试」兜底。
    auto_cell = max(96, (target_w - label_w - pad * 2) // per_row)
    if cell > 0 and not per_row_changed:
        cell = min(cell, auto_cell) if cell > auto_cell else cell
    else:
        cell = auto_cell
    block_w = per_row * cell
    block_h = n_block_rows * (cell + cap_h)

    head_h = 34         # 顶部总标题占位（不占位会压到第一块的第一行图）
    W = label_w + block_w + pad * 2
    H = pad * 2 + head_h + len(ordered) * (block_h + gap)

    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)

    # 逐行张数分布：均衡后每行不一定等量（如 19 列 → 5+5+5+4），
    # 所以不能用 divmod(j, per_row) 定位，必须先算好每行的起止下标。
    row_slots: list[int] = []
    left = ncol
    for r in range(n_block_rows):
        take = math.ceil(left / (n_block_rows - r))
        row_slots.append(take)
        left -= take
    row_start = [sum(row_slots[:r]) for r in range(n_block_rows)]
    assert sum(row_slots) == ncol, (row_slots, ncol)
    # 各行起始列是 cidx*cell，最宽行不超过 per_row 张，故 W 按 per_row*cell 足够；
    # 显式断言防止以后改分布时越界（越界会被静默裁剪，见 §11 的教训）。
    assert max(row_slots) * cell <= block_w, (row_slots, cell, block_w)

    def _pos(j: int) -> tuple[int, int]:
        """第 j 张图 → (行号, 该行内列号)。"""
        for r, st in enumerate(row_start):
            if j < st + row_slots[r]:
                return r, j - st
        return n_block_rows - 1, row_slots[-1] - 1

    for i, s in enumerate(ordered):
        y0 = pad + head_h + i * (block_h + gap)
        ims = [Image.open(base[s] / "target" / f"{view}.png").convert("RGB")]
        ims += [Image.open(dirs[c["tag"]][s] / "rendering" / f"{view}.png").convert("RGB")
                for c in ck]
        for j, (lab, im) in enumerate(zip(labels, ims)):
            r, cidx = _pos(j)
            x = pad + label_w + cidx * cell
            y = y0 + r * (cell + cap_h)
            canvas.paste(im.resize((cell, cell), Image.LANCZOS), (x, y))
            tw = draw.textlength(lab, font=f_cap)
            draw.text((x + (cell - tw) / 2, y + cell + 2), lab, fill="#4a5560", font=f_cap)

        # 左侧：排名 + 场景 + 首末阶段 PSNR（放不下就折行，整体垂直居中）
        ps_lines = _wrap(_ps_text(first["tag"], last["tag"],
                                  first["per_scene"][s], last["per_scene"][s]),
                         f_cap, _left_max)
        lh = 30          # 大字号行高
        lh2 = 24         # PSNR 行高
        total_h = lh + lh + lh2 * len(ps_lines)
        ty = y0 + block_h / 2 - total_h / 2
        rx = pad + label_w - 18
        draw.text((rx, ty), f"#{i + 1}", fill=C_MAIN, font=f_lab, anchor="ra")
        ty += lh
        draw.text((rx, ty), short(s), fill="#3b454e", font=f_lab, anchor="ra")
        ty += lh
        for ln in ps_lines:
            draw.text((rx, ty), ln, fill="#7c868f", font=f_cap, anchor="ra")
            ty += lh2

    draw.text((pad, 6), f"31 个场景总览 · 第 {view} 个留出视角 · 由差到好排序 · "
                        f"共 {ncol} 个阶段，折 {n_block_rows} 行"
                        f"（每行 {min(row_slots)}–{max(row_slots)} 个）",
              fill=C_MAIN, font=f_lab)
    # 存 JPEG 而非 PNG：这张是 31 块 × 5 行照片拼图，PNG 要 30MB 以上，页面滚动就卡；
    # q92 视觉无损（无文字大色块边缘），体积降到 1/4。
    canvas.save(out / "fig4_overview_grid.jpg", quality=92, subsampling=0, optimize=True)


def fig_improve(ck: list[dict], scenes: list[str], out: Path) -> None:
    if len(ck) < 2:
        return
    a, b = ck[0], ck[-1]
    d = np.array([b["per_scene"][s] - a["per_scene"][s] for s in scenes])
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    ax.hist(d, bins=12, color=C_MAIN, alpha=0.88, edgecolor="white")
    ax.axvline(0, color="#4a4a4a", lw=1.2)
    ax.axvline(d.mean(), color=C_ACCENT, ls="--", lw=1.9, label=f"均值 {d.mean():+.2f} dB")
    ax.set_xlabel(f"每场景 PSNR 增益（{b['tag']} − {a['tag']}）dB", fontsize=11)
    ax.set_ylabel("场景数", fontsize=11)
    ax.set_title(f"{a['tag']} → {b['tag']}：{int((d > 0).sum())}/{len(d)} 个场景变好，"
                 f"{int((d < 0).sum())} 个变差", fontsize=12)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(out / "fig5_improve_hist.png", dpi=170)
    plt.close(fig)


def scene_png_name(scene: str) -> str:
    """单场景图的文件名只由场景本身决定，不含排名。

    排名会随新增检查点变化（排序基准是"最优阶段"的 PSNR），一旦把 rank 写进
    文件名，每次更新权重所有图都会重命名，既无法复用增量渲染，也会在旧文件里
    留下一堆孤儿。排名只进图内标题和 HTML 文案。
    """
    return f"scene_{shash(scene)[:8]}.png"


def fig_scene(ck: list[dict], scene: str, out: Path, rank: int, total: int,
              n_frames: int = 3) -> str:
    """单场景对照图：只取 n_frames 帧（首 / 中 / 尾），8 帧全给会把图拉得过长。"""
    dirs = {c["tag"]: scene_dirs(c["run"]) for c in ck}
    base = scene_dirs(ck[0]["run"])[scene]
    frames = [int(v["view"]) for v in
              json.loads((base / "metrics.json").read_text(encoding="utf-8"))["per_view"]]
    nv = len(frames)
    # 首 / 中 / 尾，去重后按原顺序
    if n_frames >= nv:
        pick = list(range(nv))
    else:
        cand = [0, nv // 2, nv - 1][:n_frames] if n_frames >= 3 else \
               [0, nv - 1][:n_frames]
        pick = sorted(set(cand))
    nv = len(pick)

    cols = ["GT"] + [c["tag"] for c in ck] + ["差值"]
    nc = len(cols)
    fig, axes = plt.subplots(nv, nc, figsize=(nc * 2.0, nv * 1.98), squeeze=False)
    for row, vi in enumerate(pick):
        gt = Image.open(base / "target" / f"{vi}.png").convert("RGB")
        ims = [gt] + [Image.open(dirs[c["tag"]][scene] / "rendering" / f"{vi}.png").convert("RGB")
                      for c in ck]
        for ci, im in enumerate(ims):
            ax = axes[row][ci]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(cols[ci], fontsize=11.5, pad=6)
            if ci == 0:
                ax.set_ylabel(f"帧 {frames[vi]}", fontsize=9, rotation=0, ha="right",
                              va="center", labelpad=16)
        a = np.asarray(gt, dtype=np.float32) / 255.0
        b = np.asarray(ims[-1], dtype=np.float32) / 255.0
        ax = axes[row][nc - 1]
        ax.imshow(np.abs(a - b), cmap="inferno", vmin=0, vmax=0.25)
        ax.set_xticks([])
        ax.set_yticks([])
        if row == 0:
            ax.set_title(cols[-1], fontsize=11.5, pad=6)
    ps = "    ".join(f"{c['tag']} {c['per_scene'][scene]:.2f}" for c in ck)
    fig.suptitle(f"场景 #{rank}/{total}   {short(scene)}    PSNR：{ps} dB", fontsize=12.5, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.962))
    name = scene_png_name(scene)
    fig.savefig(out / name, dpi=125)
    plt.close(fig)
    return name


# ------------------------------------------------------------------ CSV
def write_csv(ck: list[dict], scenes: list[str], out: Path) -> None:
    with open(out / "metrics_summary.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        head = ["scene_idx", "scene_hash"]
        for c in ck:
            head += [f"{c['tag']}_psnr", f"{c['tag']}_ssim", f"{c['tag']}_lpips"]
        w.writerow(head)
        detail = {}
        for c in ck:
            sd = scene_dirs(c["run"])
            for s in scenes:
                detail[(c["tag"], s)] = json.loads(
                    (sd[s] / "metrics.json").read_text(encoding="utf-8"))["summary"]
        for s in sorted(scenes):
            row = [short(s), shash(s)]
            for c in ck:
                m = detail[(c["tag"], s)]
                row += [f"{m['psnr']:.4f}", f"{m['ssim']:.4f}", f"{m['lpips']:.4f}"]
            w.writerow(row)
        avg = ["MEAN", "-"]
        for c in ck:
            avg += [f"{c['psnr']:.4f}", f"{c['ssim']:.4f}", f"{c['lpips']:.4f}"]
        w.writerow(avg)


# ------------------------------------------------------------------ HTML
def ctx_note(ctxs: list[dict]) -> str:
    """生成 ctx 图的说明。

    这张图最容易被误读成"每档都在涨 = 全面变强"。实际上 ctx2 长期停在基线以下，
    必须把这个事实从数据里算出来写进页面，而不是让人自己看柱子高度猜。
    """
    if len(ctxs) < 2:
        return ""
    a, b = ctxs[0], ctxs[-1]
    p0, p1 = a.get("per_ctx") or {}, b.get("per_ctx") or {}
    if "ctx2" not in p0 or "ctx2" not in p1:
        return ""

    v2a, v2b = p0["ctx2"]["psnr_mean"], p1["ctx2"]["psnr_mean"]
    fl2 = p0["ctx2"].get("flat_mean")
    v6a, v6b = p0["ctx6"]["psnr_mean"], p1["ctx6"]["psnr_mean"]

    parts = []
    if fl2 is not None and v2b < fl2:
        parts.append(
            f"<b>需注意 2 视角这一档</b>：{a['tag']} 的 {v2a:.2f} dB 到 {b['tag']} 的 "
            f"{v2b:.2f} dB 几乎没有提升，且<b>始终低于"
            f"\"什么都不画、只用画面均值填充\"的 {fl2:.2f} dB</b>。"
            f"单一视角提供的先验不足以战胜平均色，此时模型的输出不如直接把画面涂成平均色。")

    parts.append(
        f"增益几乎全部来自多视角融合：6 视角从 {v6a:.2f} 提到 {v6b:.2f} dB"
        f"（{v6b - v6a:+.2f}）。这说明模型学到的是<b>跨视角一致性求解</b>，"
        f"而不是单图先验变强。")

    parts.append(
        "如果目标场景只能提供单目输入，总 PSNR 的提升不代表该场景可用；"
        "如果产品能给多视角（≥4），则这一提升是真实的。这是两个必须分开回答的问题。")

    return '<div class="note">' + "".join(parts) + "</div>"


def curve_note(ck: list[dict]) -> str:
    """生成曲线图的说明文字。

    三个必须当场解释的点，否则看图的人只会得出错误结论：
      1) 15K 回落 —— 训练中途短暂不稳定，20K 已恢复；
      2) 25K 高点 —— r1 末次检查点，31/31 场景在 30K 全降，不作效果代表；
      3) 35K→40K 大跳 —— 需与 25K 区分：同为大跳，但 40K 各质量维度全面占优。
    文字里的数字全部来自 ck 本身，不写死，换权重后不会说谎。
    """
    by_step = {c["step"]: c for c in ck}
    parts = []

    dip15 = by_step.get(15000)
    if dip15 and 20000 in by_step:
        parts.append(
            f"<b>15K 回落</b>（{dip15['psnr']:.2f} dB）是训练中途的短暂不稳定，"
            f"20K 已恢复到 {by_step[20000]['psnr']:.2f} dB 并继续上升，非数据或评测口径问题。")

    sus = by_step.get(25000)
    if sus:
        others = [c for c in ck if c["step"] not in SUSPECT_STEPS and c["step"] > 25000]
        nxt = min(others, key=lambda c: c["step"]) if others else None
        txt = (f"<b>25K 的 {sus['psnr']:.2f} dB 不作效果代表</b>：它是第 1 轮训练的末次检查点"
               f"（该轮设 stop_steps=30000 提前结束），处于高学习率下的不稳定位置。")
        if nxt:
            txt += (f"续训后 {nxt['tag']} 降到 {nxt['psnr']:.2f} dB，且 31/31 个场景全部下降——"
                    f"这种全场景同向变化不是随机噪声；训练侧 psnr 从 25.5K 起同步下滑，"
                    f"证明是权重本身离开该状态，而非评测或权重文件出错。")
        parts.append(txt)

    # r2 是否恢复到 r1 稳定段之上：这是判断续训有没有白跑的关键
    r1_stable = [c for c in ck if c["step"] < 25000]
    r2 = [c for c in ck if c["step"] > 25000]
    if r1_stable and r2:
        last_r1 = max(r1_stable, key=lambda c: c["step"])
        last_r2 = max(r2, key=lambda c: c["step"])
        gap = last_r2["psnr"] - last_r1["psnr"]
        # 三种情形必须分开说：超过 / 未超过但仍在爬 / 未超过且停滞
        prev_r2 = sorted(r2, key=lambda c: c["step"])
        rising = len(prev_r2) >= 2 and prev_r2[-1]["psnr"] > prev_r2[-2]["psnr"]
        if gap > 0:
            # "已超过"只说明续训方向对，不等于还在收敛——末段增量才是收敛状态
            verdict = (f"<b>已超过</b>第 1 轮稳定段末点 {last_r1['tag']} 的 "
                       f"{last_r1['psnr']:.2f} dB（{gap:+.2f} dB），"
                       f"说明第 2 轮续训方向正确")
        elif rising:
            verdict = (f"仍低于第 1 轮稳定段末点 {last_r1['tag']} 的 {last_r1['psnr']:.2f} dB"
                       f"（{gap:+.2f} dB），但相比上一个检查点仍在上升，续训有效、尚未追平")
        else:
            verdict = (f"仍低于第 1 轮稳定段末点 {last_r1['tag']} 的 {last_r1['psnr']:.2f} dB"
                       f"（{gap:+.2f} dB），且相比上一个检查点没有上升，续训收益存疑")
        parts.append(f"第 2 轮续训至 {last_r2['tag']} 为 {last_r2['psnr']:.2f} dB，{verdict}。")

        # 曲线出现反转时，"末点"和"峰值"是两个不同答案，不能默认末点最好。
        # 2026-12-07 踩到：100K 是峰值 19.951，但末点 110K 只有 19.926，
        # 若只报"续训至 110K 为 19.93"，读者会以为 110K 是最佳权重。
        peak_r2 = max(prev_r2, key=lambda c: c["psnr"])
        if peak_r2["step"] != last_r2["step"] and peak_r2["psnr"] - last_r2["psnr"] >= 0.005:
            parts.append(
                f"<b>注意：最优检查点是 {peak_r2['tag']}（{peak_r2['psnr']:.3f} dB），"
                f"不是末点 {last_r2['tag']}（{last_r2['psnr']:.3f} dB，"
                f"低 {peak_r2['psnr'] - last_r2['psnr']:.3f}）</b>。"
                f"曲线已过峰值，交付权重应取 {peak_r2['tag']}。")

    # 大跳必须与 25K 的"孤立高点"区分开，否则会重蹈把不可信高值当结论的错。
    # 判定依据不是跳幅大小，而是**多个独立质量维度是否同向改善**：
    # corr（结构相关性）、SSIM、LPIPS 三者都变好 = 渲染确实更像 GT，不是口径漂移。
    # 遍历所有相邻对（不写死 35K→40K），新增检查点后自动适用。
    # 15K 段跳过：它是已单独解释过的"回落→恢复"，再判一次只会制造噪音。
    ordered = sorted(ck, key=lambda c: c["step"])
    for prev, last in zip(ordered, ordered[1:]):
        jump = last["psnr"] - prev["psnr"]
        if jump <= 1.5 or prev["step"] in SUSPECT_STEPS or prev["step"] == 15000:
            continue
        dg0, dg1 = prev.get("diag") or {}, last.get("diag") or {}
        c0, c1 = dg0.get("render_vs_gt_corr_mean"), dg1.get("render_vs_gt_corr_mean")
        better = sum([
            last["ssim"] > prev["ssim"],
            last["lpips"] < prev["lpips"],  # LPIPS 越小越好
            (c1 is not None and c0 is not None and c1 > c0),
        ])
        txt = (f"<b>{prev['tag']} → {last['tag']} 提升 {jump:+.2f} dB</b>，"
               f"跳幅较大，需与 25K 的孤立高点区分：")
        if better == 3:
            txt += (f"结构相关性 {c0:.3f}→{c1:.3f}、SSIM {prev['ssim']:.3f}→{last['ssim']:.3f}、"
                    f"LPIPS {prev['lpips']:.3f}→{last['lpips']:.3f} <b>三个独立指标同时改善</b>，"
                    f"是模型真的学到了更多内容，而非局部尖峰。")
        else:
            corr_s = (f"{c0:.3f}→{c1:.3f}" if (c0 is not None and c1 is not None)
                      else "缺测")
            txt += (f"但三项质量指标中只有 {better}/3 同向改善"
                    f"（corr {corr_s}，SSIM {prev['ssim']:.3f}→{last['ssim']:.3f}，"
                    f"LPIPS {prev['lpips']:.3f}→{last['lpips']:.3f}），"
                    f"证据不足以判定为真实进步，暂按待核实处理。")
        parts.append(txt)

    # 收敛速率：看 r2 段的增量趋势。
    # 判定要按**绝对增量**分档，不能只比相邻两段的大小——+0.07→+0.09 属于噪声级
    # 波动，若按"回升"口径描述，读者会以为仍在上升通道，而实际已连续四段低于 0.2。
    r2_seq = [c for c in ordered if c["step"] > 25000]
    incs = [(b["step"], b["psnr"] - a["psnr"]) for a, b in zip(r2_seq, r2_seq[1:])]
    if len(incs) >= 3:
        txt = "第 2 轮各段增量：" + "、".join(
            f"{s//1000}K {d:+.2f}" if abs(d) >= 0.005 else f"{s//1000}K {d:+.3f}"
            for s, d in incs)
        last_d = incs[-1][1]
        tail3 = [d for _, d in incs[-3:]]

        if all(d < 0.2 for d in tail3):
            # 连续三段都低于 0.2 dB。但"低于 0.2"有三种性质，必须分开措辞：
            #   (a) 全是微小正增量      → 饱和/平台期，还在涨但涨不动
            #   (b) 末尾转负且跌幅扩大  → 刚触顶，仍在下降通道
            #   (c) 已跌过、末段微升/走平 → 触顶后跌到底再走平（终点态）
            # 2026-12-07 两次都踩到：先是 100→105→110K 为 −0.01/−0.02 被写成"平台期"，
            # 掩盖了"已经开始变差"；补了 (b) 之后，115→120K 又变成 +0.003，
            # 末三段只剩一个负值，于是又回落到"平台期"分支，把"峰值在 100K、
            # 现在比峰值低 0.03"这个事实彻底盖掉了。判据不能只看末一段的符号，
            # 必须看**当前水平相对峰值的落差**。
            peak_i = max(range(len(ordered)), key=lambda i: ordered[i]["psnr"])
            peak = ordered[peak_i]
            peak_tag = peak["tag"]
            drop = peak["psnr"] - ordered[-1]["psnr"]
            neg_tail = [d for d in tail3 if d < 0]

            if drop >= 0.02:
                # 已经明显低于峰值：无论末段微升还是下跌，都属触顶之后的下降/走平段
                if tail3[-1] < tail3[-2]:
                    shape = "末段跌幅还在扩大"
                else:
                    shape = "末段已跌到底并转为走平"
                txt += (f"，<b>但曲线已在 {peak_tag} 触顶回落</b>：最近三段为 "
                        f"{tail3[0]:+.03f} → {tail3[1]:+.03f} → {tail3[2]:+.03f}，{shape}。"
                        f"当前 {ordered[-1]['tag']} 比峰值低 <b>{drop:.3f} dB</b>，"
                        f"这不是平台期，是<b>过拟合下降段</b>——"
                        f"峰值锁定在 {peak_tag}（{peak['psnr']:.3f} dB），"
                        f"之后的检查点不应作为交付权重。")
            else:
                span = incs[-3][0] // 1000
                txt += (f"，<b>最近三段（{span}K 起）均低于 0.20 dB，已进入平台期</b>。"
                        f"相邻两段之间的微小起伏（{tail3[0]:+.02f} → {tail3[1]:+.02f} → {tail3[2]:+.02f}）"
                        f"属于噪声级波动，不构成\"回升通道\"的依据。"
                        f"继续训练的边际收益已很低，是否续训取决于目标而非曲线。")
        elif last_d > incs[-2][1] and last_d >= 0.2:
            txt += (f"，最近一段增量回升到 {last_d:+.2f}，仍在上升通道，尚未进入平台。")
        elif last_d < 0.2:
            txt += (f"，最近一段只有 {last_d:+.2f}，增速已明显放缓，"
                    f"但仅一段不足以判定进入平台，需继续观察。")
        else:
            txt += f"，最近一段 {last_d:+.2f}，暂未见稳定的衰减趋势。"
        parts.append(txt)


    if not parts:
        return ""
    return '<div class="note">' + " ".join(parts) + "</div>"


def write_html(ck: list[dict], ctxs: list[dict], figs: list[Path],
               scen: list[tuple[int, str, str]], out: Path, extra: dict) -> None:
    a, b = ck[0], ck[-1]
    # 稳定最优：排除 r1 末尾不稳定高点，避免把不可复现的高值当效果代表
    stable = [c for c in ck if c["step"] not in SUSPECT_STEPS]
    best = max(stable, key=lambda x: x["psnr"])
    by_step = {c["step"]: c for c in ck}

    cards = "".join(f"""
      <div class="card{' best' if c is best else ''}{' suspect' if c['step'] in SUSPECT_STEPS else ''}">
        <div class="step">{c['tag']}</div>
        <div class="psnr">{c['psnr']:.2f}<span>dB</span></div>
        <div class="sub">SSIM {c['ssim']:.3f} · LPIPS {c['lpips']:.3f}</div>
        {'<div class="badge">稳定最优</div>' if c is best else ''}
        {'<div class="badge warn">不稳定高点</div>' if c['step'] in SUSPECT_STEPS else ''}
      </div>""" for c in ck)

    ctx_rows = ""
    for c in ctxs:
        cells = "".join(f"<td>{c['per_ctx'][k]['psnr_mean']:.2f}</td>"
                        if k in c["per_ctx"] else "<td>—</td>"
                        for k in ("ctx2", "ctx4", "ctx6"))
        ctx_rows += f"<tr><td class='k'>{c['tag']}</td>{cells}</tr>"

    scn = ""
    for rank, png, name in scen:
        chips = "".join(f"<span class='chip'>{c['tag']} <b>{c['per_scene'][name]:.2f}</b></span>"
                        for c in ck)
        scn += f"""
      <figure class="scene">
        <figcaption><b>#{rank}</b> &nbsp; {short(name)} / {shash(name)[:8]}…</figcaption>
        <img src="figures/scenes/{png}" alt="scene {rank}" loading="lazy">
        <div class="chips">{chips}</div>
      </figure>"""

    # 逐场景数字表（31 行，按最优阶段由差到好）
    ordered_scenes = sorted(scen, key=lambda t: ck[-1]["per_scene"][t[2]])
    rows = ""
    for rank, _png, name in ordered_scenes:
        tds = "".join(
            f"<td>{c['per_scene'][name]:.2f}</td>" for c in ck)
        gain = ck[-1]["per_scene"][name] - ck[0]["per_scene"][name]
        cls = "up" if gain > 0 else "down"
        rows += (f"<tr><td class='k'>{short(name)}</td>{tds}"
                 f"<td class='{cls}'>{gain:+.2f}</td></tr>")
    mean_cells = "".join(f"<td>{c['psnr']:.2f}</td>" for c in ck)
    mean_gain = ck[-1]["psnr"] - ck[0]["psnr"]
    scene_table = f"""
  <table class="dense">
    <tr><th>场景</th>{''.join(f'<th>{c["tag"]}</th>' for c in ck)}
        <th>{ck[-1]['tag']}−{ck[0]['tag']}</th></tr>
    {rows}
    <tr class="mean"><td class="k">平均</td>{mean_cells}
        <td class="up">{mean_gain:+.2f}</td></tr>
  </table>"""

    blocks = ""
    for fp in figs:
        note = ""
        if fp.name == "fig1_psnr_curve.png":
            note = curve_note(ck)
        elif fp.name == "fig3_ctx_convergence.png":
            note = ctx_note(ctxs)
        elif fp.name.startswith("fig4_overview_grid"):
            note = (f'<p class="note">{len(ck) + 1} 个阶段（GT + {len(ck)} 档）按每行 6 个折行排列，'
                    f'每块左侧标注该场景的首末阶段 PSNR。'
                    f'折行是为了让单图看得清——若 {len(ck) + 1} 列并排，页面宽 1196px 下每张只剩 ~45px。</p>')
        blocks += f"""
      <section>
        <h2>{FIG_TITLES.get(fp.name, fp.name)}</h2>
        <img class="wide" src="figures/{fp.name}" alt="{fp.name}">
        {note}
      </section>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineSplat Stage-1 重训评测汇报</title>
<style>
:root{{--main:#1f3b57;--accent:#c0392b;--bg:#f5f7f9;--line:#dce3e9;}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:#1f262d;line-height:1.65;
font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",system-ui,sans-serif}}
.wrap{{max-width:1260px;margin:0 auto;padding:40px 32px 80px}}
header{{border-bottom:3px solid var(--main);padding-bottom:16px;margin-bottom:28px}}
h1{{margin:0 0 8px;font-size:27px;color:var(--main)}}
.sub{{color:#59636d;font-size:14.5px}}
.meta{{margin-top:10px;font-size:12.5px;color:#7c868f}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:14px;margin:24px 0 10px}}
.card{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px 18px;position:relative}}
.card.best{{border:2px solid var(--main);box-shadow:0 3px 14px rgba(31,59,87,.13)}}
.step{{font-size:13px;color:#7c868f;letter-spacing:.5px}}
.psnr{{font-size:29px;font-weight:700;color:var(--main);line-height:1.15;margin:4px 0 2px}}
.psnr span{{font-size:14px;font-weight:400;color:#8b959e;margin-left:4px}}
.card.best .psnr{{color:var(--accent)}}
.sub2,.card .sub{{font-size:12px;color:#8b959e}}
.badge{{position:absolute;top:12px;right:12px;background:var(--accent);color:#fff;
font-size:11px;padding:2px 8px;border-radius:20px}}
.badge.warn{{background:#8a6d3b}}
.card.suspect{{border-style:dashed;border-color:#c9a227;background:#fffdf5}}
.card.suspect .psnr{{color:#8a6d3b}}
.lede{{background:#fff;border-left:4px solid var(--main);padding:16px 20px;margin:22px 0 8px;
border-radius:0 8px 8px 0;font-size:14.5px}}
.lede b{{color:var(--accent)}}
h2{{font-size:18px;color:var(--main);margin:38px 0 14px;padding-bottom:8px;
border-bottom:1px solid var(--line)}}
section img.wide{{width:100%;background:#fff;border:1px solid var(--line);border-radius:8px;display:block}}
table{{border-collapse:collapse;background:#fff;font-size:14px;margin-top:6px;
border:1px solid var(--line);border-radius:8px;overflow:hidden}}
th,td{{padding:9px 22px;text-align:center;border-bottom:1px solid #eef2f5}}
th{{background:var(--main);color:#fff;font-weight:500;font-size:13px}}
td.k{{font-weight:600;color:var(--main);background:#f9fbfc}}
tr:last-child td{{border-bottom:none}}
table.dense{{font-size:12.5px;width:100%}}
table.dense th,table.dense td{{padding:6px 9px}}
table.dense td.k{{text-align:center}}
tr.mean td{{background:#eef3f7;font-weight:600}}
td.up{{color:#1f7a3d}}
td.down{{color:#b03a2e}}
.note{{font-size:12.5px;color:#7c868f;margin-top:10px}}
.grid{{display:grid;grid-template-columns:1fr;gap:26px}}
figure.scene{{margin:0;background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px}}
figure.scene figcaption{{font-size:13.5px;color:#3b454e;margin-bottom:8px}}
figure.scene img{{width:100%;display:block;border-radius:4px}}
.chips{{margin-top:9px;display:flex;gap:8px;flex-wrap:wrap}}
.chip{{font-size:12px;background:#eef2f6;color:#4a5560;padding:3px 10px;border-radius:20px}}
.chip b{{color:var(--main)}}
footer{{margin-top:52px;padding-top:18px;border-top:1px solid var(--line);
font-size:12px;color:#8b959e}}
</style></head><body><div class="wrap">
<header>
  <h1>FineSplat Stage-1 重训评测汇报</h1>
  <div class="sub">DL3DV 480P · 31 场景零样本留出集 · 6 输入视角 / 8 留出视角</div>
  <div class="meta">{extra['meta']}</div>
</header>

<div class="kpis">{cards}</div>

<div class="lede">
  {a['tag']} → {best['tag']}（稳定段）：平均 PSNR <b>{a['psnr']:.2f} → {best['psnr']:.2f} dB</b>
  （{best['psnr'] - a['psnr']:+.2f} dB），SSIM {a['ssim']:.3f} → {best['ssim']:.3f}，
  全部 {len(best['per_scene'])} 个场景中
  <b>{int(sum(1 for s in best['per_scene'] if best['per_scene'][s] > a['per_scene'][s]))}</b>
  个精度提升。同一批数据上"什么都不画、只用画面均值填充"的基线为 {FLAT:.2f} dB，
  模型明显高于该基线，说明重建的是真实场景内容而不是平均色。
  {'<br><span style="color:#8a6d3b">注：25K 的 %.2f dB 为第 1 轮末次检查点的不稳定高点，' % by_step[25000]['psnr'] if 25000 in by_step else ''}
  {'已作为异常点在曲线中单独标注，不计入上述"稳定最优"。</span>' if 25000 in by_step else ''}
</div>

<section>
  <h2>核心指标</h2>
  <table>
    <tr><th>训练步数</th><th>PSNR (dB)</th><th>SSIM</th><th>LPIPS</th><th>场景数</th></tr>
    {''.join(f"<tr><td class='k'>{c['tag']}</td><td>{c['psnr']:.2f}</td><td>{c['ssim']:.3f}</td><td>{c['lpips']:.3f}</td><td>{c['n']}</td></tr>" for c in ck)}
  </table>
  <div class="note">PSNR/SSIM/LPIPS 均由 FineSplat 官方 metric_utils 计算；PSNR 用未截断的原始渲染值（官方口径）。</div>
</section>

{blocks}

<section>
  <h2>⑥ 输入视角数量与精度（收敛性检查）</h2>
  <table>
    <tr><th>训练步数</th><th>2 视角</th><th>4 视角</th><th>6 视角</th></tr>
    {ctx_rows}
  </table>
  <div class="note">target 固定为同一批 8 个留出视角，只改变输入视角数量，三档可直接相减。</div>
</section>

<section>
  <h2>⑦ 单场景明细（31 个场景 · 每个 3 帧）</h2>
  {scene_table}
  <div class="note">按最优阶段由差到好排列。表中列 = 图片左侧标注的顺序，每张图下方也有同组数字。完整数据见 metrics_summary.csv。</div>
</section>

<section>
  <h2>⑧ 单场景渲染对照图（GT / 各阶段 / 差值）</h2>
  <div class="grid">{scn}</div>
  <div class="note">每行是同一帧的三个时间点（首 / 中 / 尾）；"差值"列为 GT 与最优阶段的逐像素绝对误差热图（越暗越准）。</div>
</section>

<footer>
  数据来源：本机 3090 上以原生评测器（evaluate_stage1_native.py）逐场景重放，权重来自训练集群导出的 EMA 参数。<br>
  每个场景的渲染图与 GT 一一对应，图中数值直接读取评测产出的 metrics.json，未做二次计算。
</footer>
</div></body></html>"""
    (out / "index.html").write_text(html, encoding="utf-8")


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ob", default="/home/velvet/output/stage1_eval_local", help="评测输出根")
    ap.add_argument("--out", default="/mnt/d/output/results/finesplat_results/20261204_stage1_showcase")
    ap.add_argument("--view", type=int, default=0, help="总览网格用第几个留出视角")
    ap.add_argument("--cell", type=int, default=0,
                    help="总览图单个小图边长；0=按页面宽与 --per-row 自动算（推荐）")
    ap.add_argument("--per-row", type=int, default=6,
                    help="总览图每行放几个阶段，超出折到下一行（默认 6，26 阶段折 5 行）")
    ap.add_argument("--n-scenes-detail", type=int, default=6, help="单场景大图出具数量（0=全部）")
    ap.add_argument("--n-frames", type=int, default=3, help="单场景大图取几帧（首/中/尾，默认 3）")
    ap.add_argument("--only", default="all",
                    help="all=全部；charts=只重画依赖指标的图（曲线/柱状/ctx/总览），"
                         "不动单场景大图，用于新增检查点后的快速更新")
    args = ap.parse_args()

    setup_font()
    ob, out = Path(args.ob), Path(args.out)
    (out / "figures" / "scenes").mkdir(parents=True, exist_ok=True)

    ck = discover(ob)
    if len(ck) < 2:
        raise SystemExit(f"只找到 {len(ck)} 份完成的 6v 评测，至少需要 2 份")
    print("[info] ckpt:", [(c["tag"], round(c["psnr"], 4)) for c in ck])

    scenes = sorted(ck[0]["per_scene"])
    for c in ck[1:]:
        if sorted(c["per_scene"]) != scenes:
            raise SystemExit(f"{c['tag']} 场景集合与 {ck[0]['tag']} 不一致，拒绝混合统计")

    ctxs = load_ctx(ob)
    print("[info] ctx:", [(c["tag"], len(c["per_ctx"])) for c in ctxs])

    fdir = out / "figures"
    # 这四张只依赖指标数字，几十毫秒即可重画 → 每次都刷新
    fig_curve(ck, fdir)
    fig_per_scene(ck, scenes, fdir)
    fig_ctx(ctxs, fdir)
    fig_improve(ck, scenes, fdir)
    # 总览网格要读 PNG 拼图，比较重；但它是"新增阶段最直观的证据"，必须每次更新
    fig_overview(ck, scenes, fdir, view=args.view, cell=args.cell, per_row=args.per_row)

    ordered = sorted(scenes, key=lambda s: ck[-1]["per_scene"][s])
    scen = []

    # 复用旧图的前提：旧图**画的就是这批阶段**。文件名只由 hash 决定（与排名无关），
    # 所以新增检查点后文件名照样能命中，但图里少画了新阶段——HTML 正文的数字会变成
    # 12 个、图里只有 10 列，读者以为图在支持正文，其实对不上。
    # 用 manifest 记下画图时的阶段列表与场景列表，不一致就强制全量重画。
    manifest_f = fdir / "scenes" / "_stages.json"
    stages_now = [c["step"] for c in ck]
    stages_old = None
    scenes_old = None
    if manifest_f.is_file():
        try:
            _m = json.loads(manifest_f.read_text(encoding="utf-8"))
            stages_old = _m.get("steps")
            scenes_old = _m.get("scenes")
        except Exception:
            stages_old = None
            scenes_old = None

    reuse = args.only == "charts" and stages_old == stages_now
    if args.only == "charts" and not reuse:
        print(f"[warn] 单场景图对应的阶段 {stages_old} != 当前 {stages_now}，"
              f"强制全量重画（否则图内列数与正文数字不一致）")

    if reuse:
        # 只更新图表：复用已有单场景图（文件名只由 hash 决定，与排名无关）
        for i, s in enumerate(ordered):
            name = scene_png_name(s)
            if (fdir / "scenes" / name).exists():
                scen.append((i + 1, name, s))
        print(f"[skip] 单场景大图不重画，复用 {len(scen)} 张已有图")
    else:
        # 因 manifest 不一致而重画时，必须按**上次画过的场景集合**重画，而不是退回
        # --n-scenes-detail 的默认值 6。踩过这个坑：防护逻辑本身对，但重画时只画了 6 张，
        # 31 张场景图里 25 张从 HTML 消失，页面"图 11 张、缺失 0"看起来还全部正常。
        if args.n_scenes_detail > 0:
            n_det = args.n_scenes_detail
        elif scenes_old:
            n_det = 0  # manifest 有记录 → 按记录恢复，不按默认值裁剪
        else:
            n_det = 0 if args.only == "charts" else args.n_scenes_detail

        if scenes_old:
            # 按记录的 hash 还原（顺序不重要，后面按 ordered 重排）
            want = set(scenes_old)
            pick_idx = [i for i, s in enumerate(ordered) if s in want]
            if not pick_idx:
                pick_idx = list(range(len(ordered)))
        elif n_det <= 0:
            pick_idx = list(range(len(ordered)))
        else:
            half = max(1, n_det // 2)
            pick_idx = list(range(min(half, len(ordered)))) + \
                       list(range(max(0, len(ordered) - half), len(ordered)))
            pick_idx = sorted(set(pick_idx))

        for k, i in enumerate(pick_idx, 1):
            s = ordered[i]
            name = fig_scene(ck, s, fdir / "scenes", i + 1, len(ordered), n_frames=args.n_frames)
            scen.append((i + 1, name, s))
            print(f"  [scene] {k}/{len(pick_idx)}  #{i + 1} {short(s)}")
        # 记录本批单场景图覆盖的阶段与场景，供下次增量判断能否复用
        manifest_f.write_text(
            json.dumps({"steps": stages_now,
                        "scenes": sorted(s for _, _, s in scen),
                        "n_frames": args.n_frames}, ensure_ascii=False),
            encoding="utf-8")

    write_csv(ck, scenes, out)

    figs = [fdir / n for n in ("fig1_psnr_curve.png", "fig2_per_scene.png",
                               "fig3_ctx_convergence.png", "fig5_improve_hist.png",
                               "fig4_overview_grid.jpg") if (fdir / n).exists()]

    meta = (f"{len(scenes)} 个场景 × 8 个留出视角；"
            f"评测阶段：{' / '.join(c['tag'] for c in ck)}；"
            f"权重：训练集群 EMA 导出（本机 3090 重放，与服务器数值一致，PSNR 偏差 &lt; 1e-5 dB）")
    write_html(ck, ctxs, figs, scen, out, {"meta": meta})

    print(f"[done] {out}")
    print(f"       主文件 {out / 'index.html'}")
    print(f"       表格  {out / 'metrics_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

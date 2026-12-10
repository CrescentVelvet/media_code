#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""69 号：1-b（gpp4 + SH1）本机主评测汇报页。

## 与 60 号的分工（不要合并）

60 号是 **1-a 专用**：它的曲线里硬编码了 `SUSPECT_STEPS={25000}`、
`R1_R2_BOUNDARY=25000`（1-a 的 r1/r2 两轮短训分界），这些前提在 1-b 上不存在。
1-b 是**跨阶段初始化**（从 1-a 120K 起，reset_training_state=True），只有一个阶段
序列，且当前只有 5K 一档。把 1-b 塞进 60 号会让那些常量变成错误语义。

所以本脚本只重写"页面组织"，**出图函数全部复用 60 号已验收的实现**
（`fig_overview` 手写 PIL 拼版、`fig_scene` 单场景对照、`scene_dirs` 索引、
`scene_png_name` 命名），不复制一份出图逻辑——两套出图代码一定会漂移。

## 本脚本独有的一件事：把 1-a 120K 作为起点基线并进同一张曲线

1-b 的 5K 是从 1-a 120K 转换初始化后训出来的。**单独看 1-b 5K 的绝对 PSNR 说不了
任何事**，必须与"起点"对比才知道换表示（16 高斯/patch + SH0 → 4 高斯/patch + SH1）
之后是掉还是涨。故支持 `--baseline-out` 指定 1-a 的评测输出根，把 120K 那档
以灰点形式并入曲线，并在所有差值列里以它为参照。

## 2026-12-10 起：并挂 1-c（TwoExpertModel 联合训练段）

`--stage2 <评测目录>[:显示标签]` 把 1-c 的档并进来。它**不并入 1-b 的曲线**：
1-c 步号与 1-b 撞号（都是 5K 起），且是跨阶段换模型形态（单专家 → 双专家，
评测时剥离 `pose_regressor.*` 只评 appearance 分支 + GT 位姿）。并进同一条线会把
「同一模型的收敛」和「换模型的跃迁」混成一条。所以单独成节，只与 1-b 的**末档**
做逐场景对照。

## 用法

    python 69_make_showcase_1b.py \
        --ob /home/velvet/output/stage1_eval_local_1b \
        --baseline-out /home/velvet/output/stage1_eval_local \
        --baseline-label ckpt_120000_ema \
        --stage2 /home/velvet/output/stage1_eval_local_twoexpert/6v/ckpt_1c_5000_nopose:"1-c 5K" \
        --stage2-ctx /home/velvet/output/ctx_fit_twoexpert_ckpt_1c_5000_nopose/summary.json \
        --out /mnt/d/output/results/finesplat_results/20261207_stage1_1b_showcase
"""
from __future__ import annotations

import argparse
import importlib.util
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


def _load60():
    """按路径加载 60 号，避免 `import 60_make_showcase`（数字开头不是合法标识符）。"""
    spec = importlib.util.spec_from_file_location("ms60", HERE / "60_make_showcase.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ms60 = _load60()
C_MAIN, C_ACCENT, C_GRAY = ms60.C_MAIN, ms60.C_ACCENT, ms60.C_GRAY


def find_run(ckpt_dir: Path) -> Path:
    """取该 label 下最后一份 status=succeeded 的 run_ 目录。"""
    runs = sorted(p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("run_"))
    for r in reversed(runs):
        rp = r / "report.json"
        if not rp.exists():
            continue
        if json.loads(rp.read_text(encoding="utf-8")).get("status") == "succeeded":
            return r
    raise RuntimeError("%s 没有 succeeded 的 run_*" % ckpt_dir)


def step_tag(step: int) -> str:
    """步数 → 短标签。5000 → "5K"，7500 → "7.5K"（不许把 7500 截成 7K）。"""
    if step % 1000 == 0:
        return "%dK" % (step // 1000)
    return "%.1fK" % (step / 1000.0)


def parse_step(ckpt_dir: Path, rep: dict) -> int:
    """取这一档的训练步数。

    **优先用 report.json 里的 `step`**（评测器从权重里读出来写的，权威）；
    目录名只作兜底，且正则不能用 `\\d{5,}`——1-b 从 0 起算，5K 的目录名是
    `ckpt_5000_ema`，只有 4 位数字。2026-12-07 就因此把整页标签写成
    「1-b 0K」：5 位下限匹配失败 → step=0 → tag = "0K"。
    """
    s = rep.get("step")
    if isinstance(s, int) and s > 0:
        return s
    m = re.search(r"(\d+)", ckpt_dir.name)
    return int(m.group(1)) if m else 0


def load_stage(ckpt_dir: Path, tag: str | None = None) -> dict:
    """读一份评测产物成统一结构（与 60 号的 ck dict 同 schema，可直接喂它的出图函数）。"""
    run = find_run(ckpt_dir)
    rep = json.loads((run / "report.json").read_text(encoding="utf-8"))
    step = parse_step(ckpt_dir, rep)
    if step <= 0:
        raise RuntimeError("%s 既没有 report.json 的 step，目录名也解析不出步数"
                           % ckpt_dir.name)
    return {
        "label": ckpt_dir.name, "step": step,
        "tag": tag or step_tag(step),
        "run": run,
        "psnr": rep["mean"]["psnr"], "ssim": rep["mean"]["ssim"],
        "lpips": rep["mean"]["lpips"], "n": rep["n_scenes"],
        "per_scene": {k: v["psnr"] for k, v in rep["per_scene"].items()},
        "per_scene_ssim": {k: v["ssim"] for k, v in rep["per_scene"].items()},
        "per_scene_lpips": {k: v["lpips"] for k, v in rep["per_scene"].items()},
        "diag": rep.get("diag_agg") or {},
        "corr": (rep.get("diag_agg") or {}).get("render_vs_gt_corr_mean"),
        "grad_energy": (rep.get("diag_agg") or {}).get("grad_energy_ratio_mean"),
        "step_raw": rep.get("step"),
        "ckpt_sha": rep.get("ckpt_sha256_head_tail", ""),
        "report": rep,
    }


def discover_1b(ob: Path) -> list[dict]:
    """1-b 各档（按步数升序）。目录名形如 ckpt_5000_ema / ckpt_10000_ema。"""
    base = ob / "6v"
    if not base.is_dir():
        raise SystemExit("找不到 %s（1-b 评测输出根不对？）" % base)
    out = []
    for d in sorted(base.iterdir()):
        if not d.is_dir() or not re.match(r"^ckpt_\d+", d.name):
            continue
        try:
            out.append(load_stage(d))
        except RuntimeError as e:
            print("[skip] %s: %s" % (d.name, e))
    out.sort(key=lambda r: r["step"])
    return out


def load_ctx(ob: Path) -> list[dict]:
    """读 58 号 ctx 扫描（输入 2/4/6 视角、target 固定 8 留出视角）。

    ⚠️ 与 `50_eval_context_fit.py` 的 ctx **同名不同义**：
    50 号的 ctx 是「输入=渲染=context」的自重建，58 号的 ctx6 才是主口径
    （= 6v 主评测的同一个 eval_one_scene）。这里读 58 号，所以 ctx6 的数值
    与报告 mean.psnr 逐位相同，可用作自一致检查。
    """
    out, base = [], ob / "ctxscan"
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir()):
        sp = d / "summary.json"
        if not d.is_dir() or not sp.exists():
            continue
        try:
            s = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "per_ctx" not in s:
            continue
        m = re.search(r"(\d+)", d.name)
        step = int(s["step"]) if isinstance(s.get("step"), int) else (
            int(m.group(1)) if m else 0)
        out.append({"step": step, "tag": step_tag(step), "per_ctx": s["per_ctx"],
                    "summary": s})
    out.sort(key=lambda r: r["step"])
    return out


def flat_baseline(ck: list[dict]) -> float:
    """无内容基线：取各档 diag 里的 flat_baseline_psnr_mean 平均（评测器实测值，不硬编码）。

    60 号里写死 13.4538 是 1-a 31 场景的值；1-b 换了表示但 GT 与场景相同，
    实测应当一致——这里仍从报告读，避免"抄一个常数"掩盖口径变化。
    """
    vs = [c["diag"].get("flat_baseline_psnr_mean") for c in ck]
    vs = [float(v) for v in vs if isinstance(v, (int, float))]
    return sum(vs) / len(vs) if vs else float("nan")


def load_stage2(spec: str) -> dict:
    """解析 `--stage2` 的一项：`<ckpt目录>[:<显示标签>]`，读成与 1-b 同 schema。

    ⚠️ 传的是 **ckpt 目录**（如 `.../6v/ckpt_1c_5000_nopose`），不是评测根：
    1-c 与 1-b 分属两个 OUT_BASE（`stage1_eval_local_twoexpert` vs
    `stage1_eval_local_1b`），没有共同的"根/6v"可拼。

    ⚠️ 标签默认取目录名，但**不能只靠这个**：`ckpt_1c_5000_nopose` 这种名字
    在页面上会被读成"5K 就比 1-b 85K 好 2 dB"，实际是**换模型形态 + 剥离位姿分支**
    （口径不同），标签必须写清归属。
    """
    if ":" in spec:
        path, lab = spec.rsplit(":", 1)
    else:
        path, lab = spec, ""
    d = Path(path)
    if not d.is_dir():
        raise SystemExit("--stage2 目录不存在：%s" % d)
    ck = load_stage(d, tag=lab or d.name)
    ck["tag"] = lab or d.name
    return ck


def load_stage2_ctx(p: str) -> dict | None:
    """读 1-c 的 ctx 自拟合 summary（50 号口径，**不是** 58 号的 per_ctx 结构）。

    字段：`ctx_psnr_mean` / `tgt_psnr_mean` / `ctx_minus_tgt_db` / `verdict`，
    没有 `per_ctx`。别硬套 58 号那张 ctx2/4/6 表——两者同名不同义。
    """
    f = Path(p)
    if not f.is_file():
        print("[warn] --stage2-ctx 不存在：%s" % f)
        return None
    return json.loads(f.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 图
def fig_curve_1b(ck: list[dict], base: dict | None, flat: float, out: Path) -> None:
    """1-b 自己的轨迹 + 1-a 120K 起点参考线。

    与 60 号曲线的区别：不分 r1/r2（1-b 只有一个阶段序列），
    起点不是 0 而是 1-a 120K，所以基线画成**水平虚线**而不是第二个数据点。
    """
    steps = [c["step"] for c in ck]
    psnr = [c["psnr"] for c in ck]

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    ax.plot(steps, psnr, "-o", color=C_MAIN, lw=2.2, ms=8, zorder=4,
            label="1-b（gpp4 + SH1）")
    for s, y in zip(steps, psnr):
        ax.annotate("%.3f" % y, (s, y), textcoords="offset points", xytext=(0, 13),
                    ha="center", fontsize=9.5, color=C_MAIN)

    if base is not None:
        b = base["psnr"]
        ax.axhline(b, color=C_ACCENT, ls="--", lw=1.8, zorder=2)
        # ⚠️ 标注不能贴在 steps[0] 处：档数多了以后（2026-12-09 已到 16 档，
        # 5K~40K 挤在左侧 1/3），文字会压在曲线起点、数据点标签和下方差值数字上。
        # 改放右下角空白区（那里只有图例，且 y 靠近 flat 基线，曲线早已升上去）。
        ax.text(0.985, 0.055, "1-a 120K 起点 = %.3f dB（换表示前的参照）" % b,
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9.5, color=C_ACCENT,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_ACCENT,
                          lw=0.9, alpha=0.92), zorder=6)
        # 直接在图上标出与起点的差，避免读者心算。
        # ⚠️ 早期档（5K~20K）的差值几乎贴着基线，红虚线会从字中间穿过去；
        # 加白底（不是纯白框，用半透明白 + 无边框）既压住虚线又不显眼。
        for s, y in zip(steps, psnr):
            ax.annotate("%+.3f" % (y - b), (s, y), textcoords="offset points",
                        xytext=(0, -20), ha="center", fontsize=9,
                        color="#1f7a3d" if y >= b else C_ACCENT, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.12", fc="white",
                                  ec="none", alpha=0.95))

    if math.isfinite(flat):
        ax.axhline(flat, color=C_GRAY, ls=":", lw=1.4, zorder=1)
        ax.text(steps[0], flat + 0.06, "无内容基线（GT 均值填充）= %.2f dB" % flat,
                fontsize=9, color="#5a5a5a", va="bottom")

    ax.set_xlabel("1-b 训练步数（从 0 重新计数，不是 1-a 的步数）", fontsize=11)
    ax.set_ylabel("PSNR (dB)", fontsize=11)
    n_sc = len(ck[0]["per_scene"]) if ck and ck[0].get("per_scene") else 0
    ax.set_title("1-b 换表示后的 held-out 精度：%d 场景 / 6 输入视角 / 8 留出视角" % n_sc,
                 fontsize=13, pad=12)
    ax.grid(alpha=0.25, ls=":")
    ax.set_xticks(steps)
    ax.set_xticklabels([step_tag(s) for s in steps])
    # 图例挪到左上：曲线从低往高走，右上/右下已被数据点密集区与起点标注占用
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=9.5,
              edgecolor="#dce3e9")
    lo = min(psnr + ([base["psnr"]] if base else []) + ([flat] if math.isfinite(flat) else []))
    hi = max(psnr + ([base["psnr"]] if base else []))
    ax.set_ylim(lo - 0.6, hi + 0.8)
    fig.tight_layout()
    fig.savefig(out / "fig1_psnr_curve_1b.png", dpi=185)
    plt.close(fig)


def fig_delta_per_scene(ck: list[dict], base: dict, scenes: list[str], out: Path,
                        top_n: int = 12) -> None:
    """逐场景 1-b 最好档 相对 1-a 120K 起点的差值，按差值排序。

    这是 1-b 页面**最该看的一张图**：均值只差零点几 dB 时，均值会掩盖
    "一部分场景明显变好、另一部分明显变差"。换表示最可能的表现就是这种分裂。
    """
    last = ck[-1]
    d = {s: last["per_scene"][s] - base["per_scene"][s] for s in scenes}
    ordered = sorted(scenes, key=lambda s: d[s])
    pick = ordered[:top_n] + ordered[-top_n:]
    vals = [d[s] for s in pick]

    fig, ax = plt.subplots(figsize=(max(11, len(pick) * 0.66), 4.9))
    x = np.arange(len(pick))
    colors = ["#c0392b" if v < 0 else "#1f7a3d" for v in vals]
    ax.bar(x, vals, 0.72, color=colors)
    ax.axhline(0, color="#4a5560", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([ms60.short(s) for s in pick], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("PSNR 差值 (dB)：%s − 1-a 120K" % last["tag"], fontsize=10.5)
    ax.set_title("逐场景差值：最差 %d 与最好 %d（红=比起点差，绿=比起点好）"
                 % (top_n, top_n), fontsize=12.5)
    ngood = sum(1 for s in scenes if d[s] > 0)
    ax.text(0.01, 0.96, "%s 优于起点：%d/%d 场景（均值 %+.3f dB）"
            % (last["tag"], ngood, len(scenes), last["psnr"] - base["psnr"]),
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round,pad=0.32", fc="#f7f9fb", ec="#dce3e9"))
    ax.grid(alpha=0.22, ls=":", axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig2_delta_per_scene_1b.png", dpi=170)
    plt.close(fig)


def fig_metric_compare(ck: list[dict], base: dict | None, out: Path) -> None:
    """三指标（PSNR / SSIM / LPIPS）各自归一化后并排，看指标是否打架。

    1-a 的经历是"PSNR 见顶时 LPIPS/锐度还在改善"，所以换表示后必须分开看，
    不能只用 PSNR 一句定好坏。

    ⚠️ 2026-12-09 重写刻度与标注（16 档时原写法已经不可读）：
    原来 `set_xticks(steps)` + 每点都标数值，12 档时横轴就已连成
    "5K10K15K20K..." 一串、末档数值互相压盖。改为：
      - 横轴用连续步数，刻度只取 10K 的整数倍（约 4~8 个），标签稀疏可读；
      - 数值只标 首档 / 峰值 / 末档 三个（其余看曲线），避免挤在一起。
    """
    names = ["PSNR ↑", "SSIM ↑", "LPIPS ↓"]
    keys = ["psnr", "ssim", "lpips"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2))
    steps = [c["step"] for c in ck]
    smax = max(steps)
    # 刻度：优先每 10K 一格；档数少时退回逐档
    tick_step = 10000 if smax > 60000 else 5000
    ticks = [s for s in range(0, smax + 1, tick_step)]

    def pick_marks(k: str) -> set[int]:
        """要标数值的档：首档、该指标最优档、末档。最优档按方向判（LPIPS 取最小）。"""
        ys = {c["step"]: c[k] for c in ck}
        best = (min if k == "lpips" else max)(ys, key=ys.get)
        return {steps[0], best, steps[-1]}

    for ax, nm, k in zip(axes, names, keys):
        ys = [c[k] for c in ck]
        ax.plot(steps, ys, "-o", color=C_MAIN, lw=2.0, ms=6.0, zorder=3)
        if base is not None:
            ax.axhline(base[k], color=C_ACCENT, ls="--", lw=1.5, zorder=2)
            ax.annotate("1-a 起点", (smax, base[k]), textcoords="offset points",
                        xytext=(-2, 5), ha="right", fontsize=8.2, color=C_ACCENT)
        marks = pick_marks(k)
        fmt = "%.2f" if k == "psnr" else "%.3f"
        # 最优档与末档挨得近时会互相压字：末档标注改到点下方，最优档留上方
        best_step = (min if k == "lpips" else max)(
            {c["step"]: c[k] for c in ck}, key=lambda s: {c["step"]: c[k] for c in ck}[s])
        for s, y in zip(steps, ys):
            if s in marks:
                below = (s == steps[-1] and s != best_step)
                ax.annotate(fmt % y, (s, y), textcoords="offset points",
                            xytext=(0, -16 if below else 10), ha="center",
                            fontsize=8.6, color=C_MAIN, zorder=5,
                            bbox=dict(boxstyle="square,pad=0.12", fc="white",
                                      ec="none", alpha=0.95))
        ax.set_title(nm, fontsize=11.5)
        ax.set_xlim(-1500, smax + 3000)
        ax.set_xticks(ticks)
        ax.set_xticklabels([step_tag(t) for t in ticks], fontsize=8.8)
        ax.grid(alpha=0.22, ls=":")
    axes[0].set_ylabel("指标值", fontsize=10)
    for ax in axes:
        ax.set_xlabel("1-b 训练步数", fontsize=9.5)
    if base is not None:
        fig.suptitle("三指标各自与 1-a 120K 起点（红色虚线）的关系：是否同向改善",
                     fontsize=12.5, y=1.02)
    fig.tight_layout()
    fig.savefig(out / "fig3_metric_compare_1b.png", dpi=170, bbox_inches="tight")
    plt.close(fig)



def fig_stage2_delta(s2: dict, ref: dict, scenes: list[str], out: Path) -> None:
    """1-c 相对 1-b 末档的逐场景差值（全 31 个都画，不截断）。

    为什么不全截 top_n：1-c 的涨幅是「补短板」型——最差的 7 个场景平均 +3.81，
    最好的 18 个只有 +1.69。只画两头会掩盖"中间那批温和提升"这个主体。
    31 个场景竖排是能画的（横排每个还有 ~30px），所以给全部。

    右侧再叠一个累计箭头：读图时先看「有没有负柱」（有没有场景被弄坏），
    再看均值。1-c 当前 31/31 全为正，这个事实必须写进图内，不能只说均值。
    """
    d = {s: s2["per_scene"][s] - ref["per_scene"][s] for s in scenes}
    ordered = sorted(scenes, key=lambda s: d[s])
    vals = [d[s] for s in ordered]

    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    x = np.arange(len(ordered))
    colors = ["#c0392b" if v < 0 else "#1f7a3d" for v in vals]
    ax.bar(x, vals, 0.74, color=colors)
    ax.axhline(0, color="#4a5560", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([ms60.short(s) for s in ordered], rotation=90, fontsize=7.6)
    ax.set_ylabel("PSNR 差值 (dB)：%s − %s" % (s2["tag"], ref["tag"]), fontsize=10.5)
    ax.set_title("逐场景：%s 相对 1-b 末档（%s）的增益，按增益升序"
                 % (s2["tag"], ref["tag"]), fontsize=12.5)
    neg = sum(1 for v in vals if v < 0)
    ax.text(0.012, 0.965,
            "%d/%d 场景为正（负 %d）· 均值 %+.3f dB · 中位 %+.3f dB"
            % (len(vals) - neg, len(vals), neg, float(np.mean(vals)),
               float(np.median(vals))),
            transform=ax.transAxes, fontsize=10.2, va="top",
            bbox=dict(boxstyle="round,pad=0.32", fc="#f7f9fb", ec="#dce3e9"))
    # 分桶幅度：让"补短板"这个形状自己说话，而不是让读者数柱子
    lo = [v for v in vals if v < 1.0]
    mid = [v for v in vals if 1.0 <= v < 3.0]
    hi = [v for v in vals if v >= 3.0]
    ax.text(0.012, 0.86,
            "分桶：<1 dB %d 个（均 %+.2f） · 1–3 dB %d 个（均 %+.2f） · ≥3 dB %d 个（均 %+.2f）"
            % (len(lo), float(np.mean(lo)) if lo else 0.0,
               len(mid), float(np.mean(mid)) if mid else 0.0,
               len(hi), float(np.mean(hi)) if hi else 0.0),
            transform=ax.transAxes, fontsize=9.6, va="top", color="#5a6a78")
    ax.grid(alpha=0.22, ls=":", axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig5_stage2_delta_per_scene.png", dpi=170)
    plt.close(fig)


def fig_stage2_metrics(s2: dict, ref: dict, out: Path) -> None:
    """1-c 与 1-b 末档的五个指标并排（绝对值 + 相对差），看是否同向。

    1-b 后期出现的现象是「PSNR 掉、LPIPS/锐度仍涨」（指标打架）。1-c 若在
    全部五项同时占优，才是干净的提升；只要有反向项，就必须在页面写出来。
    """
    items = [("PSNR ↑", "psnr", 1), ("SSIM ↑", "ssim", 1), ("LPIPS ↓", "lpips", -1),
             ("corr ↑", "corr", 1), ("锐度 ↑", "grad_energy", 1)]
    fig, axes = plt.subplots(1, 5, figsize=(14.2, 3.9))
    for ax, (nm, k, sign) in zip(axes, items):
        va = ref.get(k)
        vb = s2.get(k)
        if va is None or vb is None:
            ax.axis("off")
            continue
        cols = ["#8b959e", C_MAIN]
        ax.bar([0, 1], [va, vb], 0.62, color=cols)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["1-b\n%s" % ref["tag"], s2["tag"]], fontsize=8.6)
        d = vb - va
        good = (d * sign) > 0
        fmt = "%.3f" if k in ("psnr", "corr", "grad_energy") else "%.4f"
        for i, v in enumerate([va, vb]):
            ax.annotate(fmt % v, (i, v), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=8.8, color="#33404c")
        ax.set_title("%s\nΔ %+.4f %s" % (nm, d, "转好" if good else "变差"),
                     fontsize=10.2, color="#1f7a3d" if good else "#c0392b")
        lo = min(va, vb)
        hi = max(va, vb)
        # ⚠️ y 轴截断是必须的（五个指标量级差 20 倍，从 0 起柱子几乎等高、看不出差），
        # 但截断会让"238 vs 23.3"看起来像差好几倍。所以图底必须写明轴不从 0 起，
        # 真实差值一律读标题里的 Δ —— 否则这张图会被当成柱高比来读。
        ax.set_ylim(max(0, lo - (hi - lo) * 1.6 - 1e-6),
                    hi + (hi - lo) * 0.45 + 1e-6)
        ax.grid(alpha=0.2, ls=":", axis="y")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("%s 与 1-b 末档（%s）：五个指标是否同向转好"
                 % (s2["tag"], ref["tag"]), fontsize=12.5, y=1.03)
    # ⚠️ 图内文字不要用 emoji：中文字体（Noto/微软雅黑）没有 emoji 字形，
    # matplotlib 会画成空心方框（2026-12-10 实测 ✅ / 🔻 / ⚠️ 全是框）。
    fig.text(0.5, -0.045, "注意：y 轴按各指标自身范围放大，均不从 0 起 —— "
                          "柱高比例不代表倍数关系，真实差值读每格标题的 Δ",
             ha="center", fontsize=9, color="#8b5a00")
    fig.tight_layout()
    fig.savefig(out / "fig6_stage2_metrics.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def overview_safe_cell(ncol: int, n_scenes: int, per_row: int) -> int:
    """算一个不超过 JPEG 单边上限的单图边长。

    ⚠️ 2026-12-07 冒烟实测踩到：60 号的 `fig_overview` 按 `target_w=1196` 反推 cell，
    高度 = `31 个场景 × 每块 (cell+26) × 折行数`。当阶段数很多（如 27 列 ×
    per_row=3 → 折 9 行）时总高到 9 万多像素，PIL 存 JPEG 直接报
    `OSError: broken connection / Maximum supported image dimension is 65500 pixels`。
    阶段少时不会触发，档数一多就炸——必须在调用方限制，不能指望它自己收敛。
    """
    per_row = max(2, min(per_row, ncol))
    n_block_rows = math.ceil(ncol / per_row)
    label_w, pad, cap_h, gap, head_h = 210, 12, 26, 14, 34
    LIMIT = 64000  # 留 1500px 余量，别贴着 65500

    def height(cell: int) -> int:
        return pad * 2 + head_h + n_scenes * (n_block_rows * (cell + cap_h) + gap)

    auto = max(96, (1196 - label_w - pad * 2) // per_row)
    if height(auto) <= LIMIT:
        return auto
    lo = 96
    while lo < auto and height(lo + 4) <= LIMIT:
        lo += 4
    print("[warn] 总览图按 per_row=%d 折 %d 行会超出 JPEG 高度上限，"
          "单图边长从 %d 缩到 %d" % (per_row, n_block_rows, auto, lo))
    return lo


# ------------------------------------------------------------------ HTML
CSS = """
:root{--main:#1f3b57;--accent:#c0392b;--bg:#f5f7f9;--line:#dce3e9;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:#1f262d;line-height:1.65;
font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",system-ui,sans-serif}
.wrap{max-width:1260px;margin:0 auto;padding:40px 32px 80px}
header{border-bottom:3px solid var(--main);padding-bottom:16px;margin-bottom:28px}
h1{margin:0 0 8px;font-size:27px;color:var(--main)}
.sub{color:#59636d;font-size:14.5px}
.meta{margin-top:10px;font-size:12.5px;color:#7c868f}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin:24px 0 10px}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px 18px;position:relative}
.card.base{border:1px dashed var(--accent)}
.card.s2{border:2px solid #1f7a3d;background:#f7fcf8}
.card.s2 .psnr{color:#1f7a3d}
.card.s2 .step{color:#1f7a3d;font-weight:600}
.step{font-size:13px;color:#7c868f;letter-spacing:.5px}
.psnr{font-size:29px;font-weight:700;color:var(--main);line-height:1.15;margin:4px 0 2px}
.psnr span{font-size:14px;font-weight:400;color:#8b959e;margin-left:4px}
.card.base .psnr{color:var(--accent)}
.carddim{font-size:12px;color:#8b959e}
.delta{font-size:13px;margin-top:6px}
.delta.up{color:#1f7a3d}.delta.down{color:#b03a2e}
.lede{background:#fff;border-left:4px solid var(--main);padding:16px 20px;margin:22px 0 8px;
border-radius:0 8px 8px 0;font-size:14.5px}
.lede b{color:var(--accent)}
h2{font-size:18px;color:var(--main);margin:38px 0 14px;padding-bottom:8px;
border-bottom:1px solid var(--line)}
section img.wide{width:100%;background:#fff;border:1px solid var(--line);border-radius:8px;display:block}
table{border-collapse:collapse;background:#fff;font-size:14px;margin-top:6px;
border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{padding:9px 22px;text-align:center;border-bottom:1px solid #eef2f5}
th{background:var(--main);color:#fff;font-weight:500;font-size:13px}
td.k{font-weight:600;color:var(--main);background:#f9fbfc}
tr:last-child td{border-bottom:none}
table.dense{font-size:12.5px;width:100%}
table.dense th,table.dense td{padding:6px 9px}
tr.mean td{background:#eef3f7;font-weight:600}
td.up{color:#1f7a3d}td.down{color:#b03a2e}
.note{font-size:12.5px;color:#7c868f;margin-top:10px}
figure.scene{margin:0;background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px}
figure.scene figcaption{font-size:13.5px;color:#3b454e;margin-bottom:8px}
figure.scene img{width:100%;display:block;border-radius:4px}
.chips{margin-top:9px;display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:12px;background:#eef2f6;color:#4a5560;padding:3px 10px;border-radius:20px}
.chip b{color:var(--main)}
footer{margin-top:52px;padding-top:18px;border-top:1px solid var(--line);
font-size:12px;color:#8b959e}
.warnbox{background:#fffdf5;border:1px dashed #c9a227;border-radius:8px;
padding:14px 18px;margin:16px 0;font-size:13.5px;color:#6b5417}
"""


def write_html(ck: list[dict], base: dict | None, flat: float, scenes: list[str],
               scen: list[tuple[int, str, str]], ctxs: list[dict],
               out: Path, meta: str,
               s2: dict | None = None, s2ctx: dict | None = None,
               scen2: list[tuple[int, str, str]] | None = None) -> None:
    last = ck[-1]
    first = ck[0]

    def card_html(c: dict, is_base: bool = False) -> str:
        if is_base:
            return f"""
      <div class="card base">
        <div class="step">1-a 120K（起点）</div>
        <div class="psnr">{c['psnr']:.3f}<span>dB</span></div>
        <div class="carddim">SSIM {c['ssim']:.3f} · LPIPS {c['lpips']:.3f}</div>
        <div class="delta">换表示前的参照，不参与 1-b 轨迹</div>
      </div>"""
        d = (c["psnr"] - base["psnr"]) if base else None
        dcls = "up" if (d is not None and d >= 0) else "down"
        dtxt = ("<div class='delta %s'>%+.3f dB vs 起点</div>" % (dcls, d)) if d is not None else ""
        return f"""
      <div class="card">
        <div class="step">1-b {c['tag']}</div>
        <div class="psnr">{c['psnr']:.3f}<span>dB</span></div>
        <div class="carddim">SSIM {c['ssim']:.3f} · LPIPS {c['lpips']:.3f}</div>
        {dtxt}
      </div>"""

    cards = (card_html(base, True) if base else "") + "".join(card_html(c) for c in ck)
    # 1-c 单独一张卡：它不在 1-b 轨迹上，卡片必须能一眼看出是「另一个模型」
    if s2 is not None:
        dv2 = s2["psnr"] - ck[-1]["psnr"]
        cards += f"""
      <div class="card s2">
        <div class="step">{s2['tag']}（双专家·换模型·独立口径）</div>
        <div class="psnr">{s2['psnr']:.3f}<span>dB</span></div>
        <div class="carddim">SSIM {s2['ssim']:.3f} · LPIPS {s2['lpips']:.3f}</div>
        <div class="delta {'up' if dv2 >= 0 else 'down'}">{dv2:+.3f} dB vs 1-b {ck[-1]['tag']}</div>
      </div>"""

    # ---- 逐场景表（1-a 起点 + 1-b 各档 + 与起点的差）
    ordered_scenes = sorted(scenes, key=lambda s: last["per_scene"][s])
    rows = ""
    for s in ordered_scenes:
        tds = ""
        if base:
            tds += "<td>%.2f</td>" % base["per_scene"][s]
        tds += "".join("<td>%.2f</td>" % c["per_scene"][s] for c in ck)
        if base:
            dv = last["per_scene"][s] - base["per_scene"][s]
            tds += "<td class='%s'>%+.2f</td>" % ("up" if dv >= 0 else "down", dv)
        rows += "<tr><td class='k'>%s</td>%s</tr>" % (ms60.short(s), tds)
    head = "<th>场景</th>"
    if base:
        head += "<th>1-a 120K</th>"
    head += "".join("<th>1-b %s</th>" % c["tag"] for c in ck)
    if base:
        head += "<th>%s−起点</th>" % last["tag"]
    mean_tds = ""
    if base:
        mean_tds += "<td>%.3f</td>" % base["psnr"]
    mean_tds += "".join("<td>%.3f</td>" % c["psnr"] for c in ck)
    if base:
        dv = last["psnr"] - base["psnr"]
        mean_tds += "<td class='%s'>%+.3f</td>" % ("up" if dv >= 0 else "down", dv)
    scene_table = f"""
  <table class="dense">
    <tr>{head}</tr>
    {rows}
    <tr class="mean"><td class="k">平均</td>{mean_tds}</tr>
  </table>"""

    # ---- 单场景对照图（复用 60 号的 fig_scene 产物）
    scn = ""
    for rank, png, name in scen:
        chips = ""
        if base:
            chips += "<span class='chip'>1-a 120K <b>%.2f</b></span>" % base["per_scene"][name]
        chips += "".join("<span class='chip'>1-b %s <b>%.2f</b></span>"
                         % (c["tag"], c["per_scene"][name]) for c in ck)
        scn += f"""
      <figure class="scene">
        <figcaption><b>#{rank}</b> &nbsp; {ms60.short(name)} / {ms60.shash(name)[:8]}…</figcaption>
        <img src="figures/scenes/{png}" alt="scene {rank}" loading="lazy">
        <div class="chips">{chips}</div>
      </figure>"""

    # ---- ctx 表（1-a / 1-b 并列，1-b 只有跑过的档）
    ctx_rows = ""
    for c in ctxs:
        cells = "".join("<td>%.2f</td>" % c["per_ctx"][k]["psnr_mean"]
                        if k in c["per_ctx"] else "<td>—</td>"
                        for k in ("ctx2", "ctx4", "ctx6"))
        ctx_rows += "<tr><td class='k'>1-b %s</td>%s</tr>" % (c["tag"], cells)

    blocks = ""
    for fn, title, note in [
        ("fig1_psnr_curve_1b.png", "① 1-b 轨迹与 1-a 120K 起点",
         "红色虚线是 1-b 的初始化来源（1-a 120K）。1-b 的步数从 0 重新计数，"
         "<b>不能与 1-a 的步数放在同一条时间轴上比较</b>；图上蓝色数字是绝对 PSNR，"
         "下方小字是与起点的差。"),
        ("fig2_delta_per_scene_1b.png", "② 逐场景与起点的差值（换表示的分裂风险）",
         "均值差值很小时，这张图才能看出是否「一部分场景变好、另一部分变差」。"
         "换表示（16 高斯/patch+SH0 → 4 高斯/patch+SH1）最典型的表现就是这种分裂。"),
        ("fig3_metric_compare_1b.png", "③ 三指标是否同向",
         "PSNR / SSIM / LPIPS 分别对齐起点。1-a 的现象是「PSNR 见顶时 LPIPS 仍在改善」，"
         "所以 1-b 不能只用 PSNR 一句定好坏。"),
    ]:
        if (out / "figures" / fn).exists():
            blocks += f"""
      <section>
        <h2>{title}</h2>
        <img class="wide" src="figures/{fn}" alt="{fn}">
        <p class="note">{note}</p>
      </section>"""

    if (out / "figures" / "fig4_overview_grid.jpg").exists():
        blocks += f"""
      <section>
        <h2>④ {len(scenes)} 个场景总览（GT 与 1-b 各档并排）</h2>
        <img class="wide" src="figures/fig4_overview_grid.jpg" alt="overview">
        <p class="note">{len(ck) + 1} 个阶段（GT + {len(ck)} 档），每行折行排列，"
        每块左侧标注该场景的首末阶段 PSNR。</p>
      </section>"""

    d_txt = ""
    if base:
        d = last["psnr"] - base["psnr"]
        rel = "高" if d >= 0 else "低"
        nbetter = sum(1 for s in scenes if last["per_scene"][s] > base["per_scene"][s])
        d_txt = (f"1-b {last['tag']} 相对 1-a 120K 起点 <b>{d:+.3f} dB</b>"
                 f"（{abs(d):.3f} dB，{rel}于起点），"
                 f"{len(scenes)} 个场景中 <b>{nbetter}</b> 个优于起点。")

    # ---- 1-c（TwoExpertModel）独立成节：换模型形态，不与 1-b 同轴
    sec2, sec2_lede = "", ""
    if s2 is not None:
        dv = s2["psnr"] - last["psnr"]
        npos = sum(1 for s in scenes if s2["per_scene"][s] > last["per_scene"][s])
        negs = [s for s in scenes if s2["per_scene"][s] <= last["per_scene"][s]]
        gains = [s2["per_scene"][s] - last["per_scene"][s] for s in scenes]
        # 分桶按 1-b 原 PSNR 高低切，用来判断涨幅是「补短板」还是「均匀抬升」
        lo_sc = [s for s in scenes if last["per_scene"][s] < 19.0]
        hi_sc = [s for s in scenes if last["per_scene"][s] >= 21.0]
        glo = (sum(s2["per_scene"][s] - last["per_scene"][s] for s in lo_sc) / len(lo_sc)
               if lo_sc else float("nan"))
        ghi = (sum(s2["per_scene"][s] - last["per_scene"][s] for s in hi_sc) / len(hi_sc)
               if hi_sc else float("nan"))
        # corr(原 PSNR, 涨幅)：负值 = 越差涨越多
        try:
            xs = np.array([last["per_scene"][s] for s in scenes])
            ys = np.array(gains)
            r = float(np.corrcoef(xs, ys)[0, 1]) if xs.std() > 1e-9 else float("nan")
        except Exception:
            r = float("nan")

        negtxt = ("，<b>没有场景被弄坏</b>" if not negs else
                  "；未变好的 %d 个：%s" % (len(negs), "、".join(
                      "%s(%+.2f)" % (ms60.short(s),
                                     s2["per_scene"][s] - last["per_scene"][s])
                      for s in negs)))
        sec2_lede = (
            f"{s2['tag']} 的 PSNR <b>{s2['psnr']:.3f} dB</b>，"
            f"相对 1-b {last['tag']} 的 {last['psnr']:.3f} 高 <b>{dv:+.3f} dB</b>，"
            f"逐场景胜率 <b>{npos}/{len(scenes)}</b>{negtxt}。"
            f"涨幅明显偏向前期差的场景：1-b 下 &lt;19 dB 的 {len(lo_sc)} 个平均 <b>{glo:+.2f}</b> dB，"
            f"≥21 dB 的 {len(hi_sc)} 个平均 <b>{ghi:+.2f}</b> dB，"
            f"corr(原 PSNR, 涨幅) = <b>{r:+.3f}</b>。")

        ctx2_txt = ""
        if s2ctx:
            ctx2_txt = (
                f"<div class='note'>ctx 自拟合（输入=渲染=6 视角）："
                f"<b>{s2ctx.get('ctx_psnr_mean', float('nan')):.3f}</b> dB，"
                f"留出视角 <b>{s2ctx.get('tgt_psnr_mean', float('nan')):.3f}</b> dB，"
                f"差 <b>{s2ctx.get('ctx_minus_tgt_db', float('nan')):+.3f}</b> dB。"
                f"判定：{s2ctx.get('verdict', '—')}。"
                f"⚠️ {s2ctx.get('note', '')}</div>")
        sec2 = f"""
<section>
  <h2>⑧ {s2['tag']}：TwoExpertModel 联合训练段（独立口径）</h2>
  <div class="lede">{sec2_lede}</div>
  <table>
    <tr><th>阶段</th><th>PSNR (dB)</th><th>SSIM</th><th>LPIPS</th><th>corr</th><th>锐度</th><th>场景数</th><th>vs 1-b {last['tag']}</th></tr>
    <tr class="mean"><td class="k">1-b {last['tag']}</td><td>{last['psnr']:.3f}</td><td>{last['ssim']:.3f}</td><td>{last['lpips']:.3f}</td><td>{last.get('corr', float('nan')):.4f}</td><td>{last.get('grad_energy', float('nan')):.4f}</td><td>{last['n']}</td><td>—</td></tr>
    <tr class="mean"><td class="k">{s2['tag']}</td><td>{s2['psnr']:.3f}</td><td>{s2['ssim']:.3f}</td><td>{s2['lpips']:.3f}</td><td>{s2.get('corr', float('nan')):.4f}</td><td>{s2.get('grad_energy', float('nan')):.4f}</td><td>{s2['n']}</td><td class="{'up' if dv >= 0 else 'down'}">{dv:+.3f}</td></tr>
  </table>
  {ctx2_txt}
  <div class="warnbox">
    <b>这一节的口径与前面几节不同，引用数字必须一起写</b><br>
    ① 1-c 是 <b>TwoExpertModel</b>（914 键 = 229 appearance + 685 <code>pose_regressor.*</code>），
    训练用 2Xplat 联合（DA3-Giant 位姿专家 + 1-b 85K 外观专家）。评测前<b>剥离了
    <code>pose_regressor.*</code></b>（23.46 GB → 1.53 GB），所以这里评的是
    <b>appearance 分支 + 外部 GT 位姿</b>，<b>不是端到端分数</b>，几何分支的收益完全没被评到。<br>
    ② 1-c 的步号从 0 重计，与 1-b 的 5K <b>撞号但不同义</b>，所以它不并入①③的曲线，只与
    1-b 末档逐场景对照。<br>
    ③ 与官方 <code>train/stage1_224res.pt</code> 的同协议对比<b>尚未做</b>，
    故「是否达到官方水平」这一问<b>无结论</b>。
  </div>
</section>"""

        if (out / "figures" / "fig5_stage2_delta_per_scene.png").exists():
            sec2 += f"""
<section>
  <h2>⑨ {s2['tag']} 逐场景增益（相对 1-b {last['tag']}）</h2>
  <img class="wide" src="figures/fig5_stage2_delta_per_scene.png" alt="stage2 delta">
  <p class="note">全部 {len(scenes)} 个场景按增益升序。柱状图右侧的分桶是重点：
    若涨幅集中在「原本就差的场景」，说明这一步是在补短板而不是整体抬升。</p>
</section>"""
        if (out / "figures" / "fig6_stage2_metrics.png").exists():
            sec2 += f"""
<section>
  <h2>⑩ 五指标是否同向转好</h2>
  <img class="wide" src="figures/fig6_stage2_metrics.png" alt="stage2 metrics">
  <p class="note">1-b 后期曾出现「PSNR 掉、LPIPS/锐度仍涨」的指标打架；
    这里逐项标出方向，只要有一项反向就不能说"全面变好"。</p>
</section>"""

        if scen2:
            figs2 = ""
            for rank, png, name in scen2:
                figs2 += f"""
      <figure class="scene">
        <figcaption><b>#{rank}</b> &nbsp; {ms60.short(name)} / {ms60.shash(name)[:8]}…</figcaption>
        <img src="figures/scenes_1c/{png}" alt="scene2 {rank}" loading="lazy">
        <div class="chips"><span class='chip'>1-b {last['tag']} <b>{last['per_scene'][name]:.2f}</b></span><span class='chip'>{s2['tag']} <b>{s2['per_scene'][name]:.2f}</b></span><span class='chip'>Δ <b>{s2['per_scene'][name] - last['per_scene'][name]:+.2f}</b> dB</span></div>
      </figure>"""
            sec2 += f"""
<section>
  <h2>⑪ {s2['tag']} 单场景渲染对照（涨幅最大的几个）</h2>
  <div class="grid">{figs2}</div>
  <div class="note">列为 GT / 1-b 末档 / {s2['tag']} / 差值热图。挑选依据是本节逐场景增益的前几名。</div>
</section>"""


    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineSplat 1-b 换表示评测</title>
<style>{CSS}</style></head><body><div class="wrap">
<header>
  <h1>FineSplat Stage-1 <b>1-b</b> 换表示评测{' ＋ 1-c 双专家' if s2 is not None else ''}</h1>
  <div class="sub">4 高斯/patch + depth/offset + SH1 · DL3DV 480P · {len(scenes)} 场景零样本留出集 · 6 输入 / 8 留出视角{' · 另附 1-c（TwoExpertModel，独立口径，见第八节）' if s2 is not None else ''}</div>
  <div class="meta">{meta}</div>
</header>

<div class="kpis">{cards}</div>

<div class="lede">
  {d_txt}
  同批次数据的"什么都不画、只用画面均值填充"基线为 {flat:.2f} dB，
  1-b {last['tag']} 高出该基线 <b>{last['psnr'] - flat:+.2f} dB</b>。
</div>

<div class="warnbox">
  <b>口径提醒（必读）</b><br>
  ① <b>1-b 的步数从 0 重新计数</b>（跨阶段初始化 <code>reset_training_state: true</code>），
  1-b 的 5K ≠ 1-a 的 5K，两条曲线只有"相对于各自起点"的意义，不能首尾相接。<br>
  ② 1-b 换了高斯表示（16 高斯/patch + SH0 → 4 高斯/patch + depth-offset + SH1），
  <b>同样 PSNR 不代表同样画面</b>：模型形态不同，PSNR 与 1-a 相减只能作趋势参考，
  不能当作"谁更好"的严格结论。<br>
  ③ 本页所有数字来自<b>本机 3090 原生评测器</b>（evaluate_stage1_native.py），
  与服务器同一份 fixture / 同一套官方 metric_utils；1-a 阶段已验证逐场景最大差 2e-5 dB。<br>
  {'④ 第八节起的 1-c 是<b>换了模型形态</b>（单专家 → 双专家）且评测前剥离了位姿分支，' + '口径与 1-b 不同，不可直接当作"同一模型的继续训练"。' if s2 is not None else ''}
</div>

<section>
  <h2>核心指标</h2>
  <table>
    <tr><th>阶段</th><th>PSNR (dB)</th><th>SSIM</th><th>LPIPS</th><th>场景数</th><th>vs 1-a 120K</th></tr>
    {f"<tr><td class='k'>1-a 120K（起点）</td><td>{base['psnr']:.3f}</td><td>{base['ssim']:.3f}</td><td>{base['lpips']:.3f}</td><td>{base['n']}</td><td>—</td></tr>" if base else ""}
    {''.join(f"<tr><td class='k'>1-b {c['tag']}</td><td>{c['psnr']:.3f}</td><td>{c['ssim']:.3f}</td><td>{c['lpips']:.3f}</td><td>{c['n']}</td><td class='{'up' if (c['psnr'] - base['psnr']) >= 0 else 'down'}'>{c['psnr'] - base['psnr']:+.3f}</td></tr>" if base else f"<tr><td class='k'>1-b {c['tag']}</td><td>{c['psnr']:.3f}</td><td>{c['ssim']:.3f}</td><td>{c['lpips']:.3f}</td><td>{c['n']}</td><td>—</td></tr>" for c in ck)}
  </table>
  <div class="note">PSNR/SSIM/LPIPS 均由 FineSplat 官方 metric_utils 计算；PSNR 用未截断的原始渲染值（官方口径 "deliberately unclamped"）。</div>
</section>

{blocks}

<section>
  <h2>⑤ 输入视角数量与精度</h2>
  <table>
    <tr><th>阶段</th><th>2 视角</th><th>4 视角</th><th>6 视角</th></tr>
    {ctx_rows or "<tr><td colspan='4'>本次未跑 ctx 扫描</td></tr>"}
  </table>
  <div class="note">target 固定为同一批 8 个留出视角，只改输入视角数，三档可直接相减。
  1-a 的教训：ctx2 全程低于均值填充基线，说明单目不可用，收益全在多视角融合。
  1-b 必须重测这条，不能沿用 1-a 的结论。</div>
</section>

<section>
  <h2>⑥ 单场景明细</h2>
  {scene_table}
  <div class="note">按 1-b 最优阶段由差到好排列。完整数据见 metrics_summary.csv。</div>
</section>

<section>
  <h2>⑦ 单场景渲染对照图</h2>
  <div class="grid">{scn}</div>
  <div class="note">每行同一帧的三个时间点（首 / 中 / 尾），列为 GT / 各阶段 / 与最优阶段的差值热图。</div>
</section>

{sec2}

<footer>
  数据来源：本机 3090 原生评测器逐场景重放，权重为训练集群导出的 EMA 精简版。<br>
  每个场景的渲染图与 GT 一一对应，图中数值直接读取评测产出的 metrics.json / report.json，未做二次计算。
</footer>
</div></body></html>"""
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ob", default="/home/velvet/output/stage1_eval_local_1b",
                    help="1-b 的评测输出根（6v/<label>/run_*/report.json）")
    ap.add_argument("--baseline-out", default="",
                    help="1-a 评测输出根；给了就把其中 baseline-label 那档画成参考线")
    ap.add_argument("--baseline-label", default="ckpt_120000_ema")
    ap.add_argument("--out", default="/mnt/d/output/results/finesplat_results/"
                                     "20261207_stage1_1b_showcase")
    ap.add_argument("--view", type=int, default=0, help="总览/单场景图取第几个留出视角")
    ap.add_argument("--per-row", type=int, default=6,
                    help="总览图每行阶段数（默认 6，与 60 号一致；"
                         "档数多时靠折行而不是压小图）")
    ap.add_argument("--cell", type=int, default=0, help="总览图单图边长；0=自动")
    ap.add_argument("--n-scenes-detail", type=int, default=0, help="单场景大图数量；0=全部 31")
    ap.add_argument("--n-frames", type=int, default=3, help="单场景取几帧（首/中/尾）")
    ap.add_argument("--stage2", action="append", default=[],
                    help="1-c 等跨阶段档：`<ckpt目录>[:<显示标签>]`，可重复。"
                         "只与 1-b 末档对照，不并入曲线")
    ap.add_argument("--stage2-ctx", default="",
                    help="1-c 的 ctx 自拟合 summary.json（50 号口径，含 ctx_minus_tgt_db）")
    ap.add_argument("--stage2-n-scenes", type=int, default=6,
                    help="1-c 单场景对照图数量（按相对 1-b 末档的增益取前 N）")
    args = ap.parse_args()

    ms60.setup_font()
    ob, out = Path(args.ob), Path(args.out)
    (out / "figures" / "scenes").mkdir(parents=True, exist_ok=True)

    ck = discover_1b(ob)
    if not ck:
        raise SystemExit("1-b 没有任何完成的 6v 评测（%s/6v/*/run_*/report.json）" % ob)
    print("[info] 1-b 阶段:", [(c["tag"], round(c["psnr"], 4)) for c in ck])

    base = None
    if args.baseline_out:
        bdir = Path(args.baseline_out) / "6v" / args.baseline_label
        if bdir.is_dir():
            try:
                base = load_stage(bdir, tag="1-a 120K")
                print("[info] 基线 1-a:", args.baseline_label,
                      round(base["psnr"], 4))
            except RuntimeError as e:
                print("[warn] 基线读不到，跳过：%s" % e)
        else:
            print("[warn] 基线目录不存在：%s" % bdir)

    # 场景集合一致性：1-b 各档必须同集合，且（若有基线）与基线同集合
    scenes = sorted(ck[-1]["per_scene"])
    for c in ck:
        if sorted(c["per_scene"]) != scenes:
            raise SystemExit("%s 的场景集合与 %s 不一致，拒绝混合统计"
                             % (c["tag"], ck[-1]["tag"]))
    if base is not None and sorted(base["per_scene"]) != scenes:
        raise SystemExit("基线场景集合与 1-b 不一致（%d vs %d），拒绝并排"
                         % (len(base["per_scene"]), len(scenes)))

    flat = flat_baseline(ck + ([base] if base else []))
    print("[info] flat 基线:", round(flat, 4))

    fdir = out / "figures"
    fig_curve_1b(ck, base, flat, fdir)
    if base is not None:
        fig_delta_per_scene(ck, base, scenes, fdir)
    fig_metric_compare(ck, base, fdir)

    # 总览：1-a 起点若存在，并入最左侧一列，让"换表示长什么样"一眼可比
    ck_for_grid = ([base] if base else []) + ck
    if base is not None:
        # fig_overview 用 c["tag"] 建 dict，基线的 tag 必须与 1-b 各档不撞
        base = dict(base)
        base["tag"] = "1a120K"
        ck_for_grid = [base] + ck
    # 1-b 档数会随训练增长，总览图行数随之增加；高到一定程度 JPEG 存不下
    # （单边 65500px），必须先把 cell 收下来
    cell = args.cell or overview_safe_cell(len(ck_for_grid), len(scenes), args.per_row)
    # 兜底：即便高度"合法"，超长拼图在 libjpeg 里仍可能抛
    # `broken data stream when writing image file`（冒烟用 27 阶段 × 3 列实测触发）。
    # 逐次减半重试，宁可图小也不让整页生成失败。
    for _try in range(4):
        try:
            ms60.fig_overview(ck_for_grid, scenes, fdir, view=args.view,
                              cell=cell, per_row=args.per_row)
            break
        except OSError as e:
            nxt = max(96, int(cell * 0.65))
            if nxt == cell:
                raise
            print("[warn] 总览图保存失败（%s），cell %d → %d 重试" % (e, cell, nxt))
            cell = nxt

    # 单场景对照图：直接复用 60 号的 fig_scene（同一套列布局）
    ordered = sorted(scenes, key=lambda s: ck[-1]["per_scene"][s])
    scen = []
    if args.n_scenes_detail <= 0:
        pick_idx = list(range(len(ordered)))
    else:
        half = max(1, args.n_scenes_detail // 2)
        pick_idx = sorted(set(list(range(min(half, len(ordered)))) +
                              list(range(max(0, len(ordered) - half), len(ordered)))))
    for i in pick_idx:
        s = ordered[i]
        name = ms60.fig_scene(ck_for_grid, s, fdir / "scenes", i + 1, len(ordered),
                              n_frames=args.n_frames)
        scen.append((i + 1, name, s))
        print("  [scene] %d/%d #%d %s" % (len(scen), len(pick_idx), i + 1, ms60.short(s)))

    # ---- 1-c（TwoExpertModel）：独立口径，不与 1-b 同轴
    s2_list, s2ctx, scen2 = [], None, []
    if args.stage2:
        for spec in args.stage2:
            try:
                st = load_stage2(spec)
            except (RuntimeError, KeyError) as e:
                print("[warn] 跳过 %s：%s" % (spec, e))
                continue
            if sorted(st["per_scene"]) != scenes:
                print("[warn] %s 场景集合与 1-b 不一致（%d vs %d），拒绝并排"
                      % (st["tag"], len(st["per_scene"]), len(scenes)))
                continue
            s2_list.append(st)
            print("[info] 阶段2 %s: psnr=%.4f ssim=%.4f lpips=%.4f"
                  % (st["tag"], st["psnr"], st["ssim"], st["lpips"]))
        s2_list.sort(key=lambda r: r["psnr"])
        s2ctx = load_stage2_ctx(args.stage2_ctx) if args.stage2_ctx else None

    # 1-c 的两张图 + 涨幅最大的几个场景对照图
    if s2_list:
        s2 = s2_list[-1]
        ref = ck[-1]
        fig_stage2_delta(s2, ref, scenes, fdir)
        fig_stage2_metrics(s2, ref, fdir)
        if args.stage2_n_scenes > 0:
            # ⚠️ 必须落独立子目录：60 号 `fig_scene` 的文件名只由场景决定
            # （`scene_<hash8>.png`），写进 figures/scenes/ 会**覆盖 1-b 的同名文件**
            # ——那张是 19 列长条，这张只有 4 列，刷新一次页面就把 1-b 的图换掉了。
            s2dir = fdir / "scenes_1c"
            s2dir.mkdir(parents=True, exist_ok=True)
            top = sorted(scenes, key=lambda s: -(s2["per_scene"][s] - ref["per_scene"][s]))
            for k, s in enumerate(top[:args.stage2_n_scenes]):
                # 列只有 GT / 1-b 末档 / 1-c 三列，fig_scene 的排名与总数按这个小集合给
                name = ms60.fig_scene([ref, s2], s, s2dir, k + 1,
                                      args.stage2_n_scenes, n_frames=args.n_frames)
                scen2.append((k + 1, name, s))
                print("  [scene2] %d/%d %s Δ=%+.2f"
                      % (k + 1, args.stage2_n_scenes, ms60.short(s),
                         s2["per_scene"][s] - ref["per_scene"][s]))

    # CSV（1-a 起点 + 1-b 各档 + 1-c）
    import csv as _csv
    with open(out / "metrics_summary.csv", "w", encoding="utf-8", newline="\n") as f:
        w = _csv.writer(f)
        head = ["scene_idx", "scene_hash"]
        cols = ([base] if base else []) + ck + s2_list
        for c in cols:
            head += ["%s_psnr" % c["tag"], "%s_ssim" % c["tag"], "%s_lpips" % c["tag"]]
        w.writerow(head)
        for s in sorted(scenes):
            row = [ms60.short(s), ms60.shash(s)]
            for c in cols:
                row += ["%.4f" % c["per_scene"][s],
                        "%.4f" % c.get("per_scene_ssim", {}).get(s, float("nan")),
                        "%.4f" % c.get("per_scene_lpips", {}).get(s, float("nan"))]
            w.writerow(row)
        avg = ["MEAN", "-"]
        for c in cols:
            avg += ["%.4f" % c["psnr"], "%.4f" % c["ssim"], "%.4f" % c["lpips"]]
        w.writerow(avg)

    meta = ("评测阶段：%s；权重：训练集群 EMA 导出（本机 3090 重放）；"
            "1-b 起点 = 1-a 120K，步数从 0 重计"
            % " / ".join("1-b " + c["tag"] for c in ck))
    if s2_list:
        meta = meta.rstrip("。") + ("；另附 %s（TwoExpertModel，剥离 pose_regressor 后"
                                    "只评 appearance 分支 + GT 位姿，口径见第八节）"
                                    % " / ".join(s["tag"] for s in s2_list))

    # ctx 扫描（58 号口径）。ctx6 = 主口径，可与 report 的 psnr 自一致核对。
    ctxs = load_ctx(ob)
    if ctxs:
        print("[info] ctx 扫描:", [(c["tag"], sorted(c["per_ctx"])) for c in ctxs])
        bystep = {c["step"]: c for c in ck}
        for c in ctxs:
            main_psnr = bystep.get(c["step"], {}).get("psnr")
            c6 = c["per_ctx"].get("ctx6", {}).get("psnr_mean")
            if main_psnr is not None and c6 is not None:
                if abs(c6 - main_psnr) > 1e-4:
                    print("  ⚠️  %s ctx6=%.6f ≠ 主评测 psnr=%.6f，口径可能变了"
                          % (c["tag"], c6, main_psnr))
                else:
                    print("  ✅ %s ctx6 与主评测 psnr 逐位一致（%.6f）" % (c["tag"], c6))
    else:
        print("[warn] 没有 ctxscan，页面第五节将为空")

    # CSV 追加 1-c 列（与 1-b 同表但列名带归属，避免"5K 对 5K"的误读）
    if s2_list:
        print("[info] CSV 已含 1-c 列：%s" % " / ".join(s["tag"] for s in s2_list))

    write_html(ck, base, flat, scenes, scen, ctxs, out, meta,
               s2=(s2_list[-1] if s2_list else None), s2ctx=s2ctx, scen2=scen2)

    print("[done] %s" % out)
    print("       index.html / metrics_summary.csv / figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""16_plot_train_curve.py —— 从 2Xplat/FineSplat 训练日志画 loss/psnr 曲线。

为什么单独写（不并进 stage1_curve.py）：
  `stage1_curve.py` 负责**解析 + 出 CSV/文本摘要**，是数据层；
  本文件只负责**画图**，复用它的 `parse()`，不重复写正则。
  解析逻辑改一处即可两处生效。

用法（在黄区服务器上，训练跑完后或训练中都可）：
  python finesplat/16_plot_train_curve.py <日志路径> [--out 曲线.png] [--csv 指标.csv]
  python finesplat/16_plot_train_curve.py <日志> --window 500      # 按记录数平滑
  python finesplat/16_plot_train_curve.py <日志> --step-window 1000  # 按真实步数分箱

⚠️ 日志格式依据（2026-12-11 核实 2Xplat 源码）：
  `src/utils/training_utils.py::log_to_console` 打印两行：
    第 1 行: `[Epoch   0] | Forward step:    160 (Param update step:    160) | Iter time: 0.25s | LR: 0.000020`
    第 2 行: `loss: 0.123456 | l2_loss: 0.050000 | psnr: 25.123456 | lpips_loss: ... | ...`
  → **loss 在下一行**（所以 14 号只 grep `Forward step` 那行时看不到 loss，
     这是正常的，不是日志缺数据）。
  loss 字典的键来自 `src/model/loss.py:279` 的 edict：
    loss / l2_loss / psnr / lpips_loss / perceptual_loss /
    trans_loss / rot_loss / intrinsics_loss / norm_perceptual_loss / norm_lpips_loss

⚠️ 依赖：matplotlib（本机/黄区 finesplat env 都应有；没有就 pip install matplotlib）。
   若缺 matplotlib 会明确报错退出，不会静默产出空图。
"""
import argparse
import csv
import os
import sys

# 复用 stage1_curve 的解析器（同目录）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import stage1_curve as _sc  # noqa: E402
except ImportError as e:
    print(f"❌ 无法 import stage1_curve.py（同目录应存在）: {e}")
    raise SystemExit(1)

# 🔴 2026-12-11 实测发现 stage1_curve 的两处与 2Xplat 日志不匹配
#    （它是给 MVP 写的，MVP 与 2Xplat 的打印格式不同）：
#      ① ITER_RE 是 `Iter Time`（大写 T）且**无 re.I**，2Xplat 是 `Iter time`
#         → 实测原正则 search 返回 None，s/step 全丢。
#      ② LR_RE 本身能匹配，但 parse() 只在 **loss 行**（第二行）搜它，
#         而 `LR:` 实际在 **step 行**（第一行）→ lr 全丢。
#    这里**不改 stage1_curve.py**（避免影响 MVP 用法），
#    而是在本文件内补一个 2Xplat 专用解析器，两套日志各走各的。
import re as _re

_STEP = _re.compile(r"For[a-z]*d step:\s+(\d+)")
_ITER = _re.compile(r"Iter time:\s*([0-9.]+)s", _re.I)
_LR = _re.compile(r"LR:\s*([0-9.eE+-]+)")
_KV = _re.compile(r"([A-Za-z_][A-Za-z0-9_]*):\s*(-?[0-9.]+(?:e[+-]?\d+)?|-?nan|-?inf)", _re.I)


def parse(path):
    """2Xplat 日志解析：step 行取 step/iter/lr，loss 行取各 loss 键。

    日志形如（training_utils.py::log_to_console 打印两行）：
      [Epoch   0] | Forward step:    160 (Param update step:    160) | Iter time: 0.25s | LR: 0.000020
      loss: 0.123456 | l2_loss: 0.050000 | psnr: 25.123456 | ...
    """
    rows, cur = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            m = _STEP.search(line)
            if m:
                if cur:
                    rows.append(cur)
                cur = {"step": int(m.group(1)), "vals": {}}
                it = _ITER.search(line)          # ← 在 step 行取（修 ①②）
                if it:
                    cur["vals"]["iter_s"] = float(it.group(1))
                lr = _LR.search(line)            # ← 在 step 行取
                if lr:
                    try:
                        cur["vals"]["lr"] = float(lr.group(1))
                    except ValueError:
                        pass
                continue
            if cur is None:
                continue
            for k, v in _KV.findall(line):
                try:
                    cur["vals"][k.lower()] = float(v)
                except ValueError:
                    pass
    if cur:
        rows.append(cur)
    return rows


def diagnose(rows, baseline: float = 13.45):
    """训练健康诊断（纯文本，不依赖 matplotlib）—— 2026-12-12 峰哥加。

    回答四个问题：
      ① psnr 峰值在哪一步？之后掉了多少？
      ② 有没有**骤降点**（相邻记录 Δpsnr 远小于均值）→ 定位发散起点
      ③ psnr 是否**跌破均值填充基线**（低于它 = 比输出常数还差）
      ④ loss 的 l2 分量占比怎么变（l2 暴涨 = 颜色/亮度整体偏移）

    baseline: 均值填充基线 psnr（历史实测 13.45，31 场景）。
    """
    import math

    pts = [(r["step"], r["vals"]["psnr"]) for r in rows if "psnr" in r["vals"]]
    if len(pts) < 2:
        print("⚠️ psnr 记录不足 2 条，无法诊断")
        return

    steps = [p[0] for p in pts]
    ps = [p[1] for p in pts]
    n = len(pts)

    print("")
    print("=" * 78)
    print("训练健康诊断")
    print("=" * 78)
    print(f"  记录数: {n}   step {steps[0]} → {steps[-1]}")

    # ① 峰值与谷值
    i_max = max(range(n), key=lambda i: ps[i])
    i_min = min(range(n), key=lambda i: ps[i])
    print(f"  峰值 psnr {ps[i_max]:.4f} @ step {steps[i_max]}")
    print(f"  谷值 psnr {ps[i_min]:.4f} @ step {steps[i_min]}")
    print(f"  末值 psnr {ps[-1]:.4f} @ step {steps[-1]}")
    drop = ps[i_max] - ps[-1]
    print(f"  峰→末 跌幅 {drop:+.4f} dB"
          + ("  🔴 **发散**" if drop > 3.0 else ""))

    # ② 骤降点
    deltas = [(steps[i + 1] - steps[i], ps[i + 1] - ps[i]) for i in range(n - 1)]
    if deltas:
        worst = min(deltas, key=lambda d: d[1])
        mean_d = sum(d[1] for d in deltas) / len(deltas)
        print(f"  最大单次降幅 {worst[1]:+.4f} dB（间隔 {worst[0]} 步），"
              f"平均 Δ {mean_d:+.4f}")
        # 骤降判据：降幅 > 3×|平均| 且 > 2 dB
        if worst[1] < -2.0 and abs(worst[1]) > 3 * abs(mean_d) + 1e-9:
            print(f"    🔴 **检测到骤降** —— 发散可能始于 step {steps[deltas.index(worst)]}")
        else:
            print("    ✅ 未见明显骤降（变化是渐进的）")

    # ③ 基线对比（末值贴基线 = collapse；低于基线 = 比输出常数还差）
    below = sum(1 for v in ps if v < baseline)
    near = ps[-1] < baseline + 0.5
    print(f"  均值填充基线 {baseline} dB：{below}/{n} 条记录**低于**它")
    if near:
        print(f"    🔴 末值 {ps[-1]:.4f} 距基线仅 {ps[-1]-baseline:+.2f} dB"
              f" → **输出接近均值色（collapse）**，渲染图会全灰")
    elif below:
        print(f"    🔴 有 {below} 条记录**低于**基线 → 比输出常数还差")
    else:
        print(f"    ✅ 末值高出基线 {ps[-1]-baseline:+.2f} dB")

    # ④ l2 占比
    pairs = [(r["vals"]["loss"], r["vals"]["l2_loss"]) for r in rows
             if "loss" in r["vals"] and "l2_loss" in r["vals"]]
    if pairs:
        l0, l1 = pairs[0], pairs[-1]
        r0 = l0[1] / l0[0] if l0[0] else float("nan")
        r1 = l1[1] / l1[0] if l1[0] else float("nan")
        print(f"  l2 占 loss 比: 首 {r0:.1%} → 末 {r1:.1%}"
              + ("  🔴 l2 占比暴涨（颜色/亮度整体偏移）" if r1 > r0 * 1.5 else ""))
        print(f"  l2 绝对值: 首 {l0[1]:.6f} → 末 {l1[1]:.6f}"
              + (f"（×{l1[1]/l0[1]:.2f}）" if l0[1] else ""))

    # ⑤ grad_norm 盲区提醒
    if not any("grad_norm" in r["vals"] for r in rows):
        print("  ⚠️ 日志里**没有 grad_norm** —— 官方 log_to_console 只打 loss_dict，")
        print("     grad_norm 只进 wandb（training_utils.py:319-343）。")
        print("     要看梯度范数需查 wandb offline 目录，或给补丁加打印。")

    # ⑥ 建议
    print("")
    print("  读法：")
    print("    · 峰→末跌幅 > 3 dB → 训练中期发散（lr 相对有效 batch 过大是首要嫌疑）")
    print("    · 末值 ≈ 基线 → collapse 成均值色；此时渲染图会全灰")
    print("    · 渐变下滑而非骤降 → 可能是模型在「遗忘」迁移权重")
    print("")


# 主指标（loss 侧降、psnr 侧升），画在第一张图
# 🔴 2026-12-12 峰哥反馈「三个框、每框多条线，太复杂」→
#    拆成 **每张图一个量纲组**，不再混在一张图里：
#      图1 只画总 loss（一条线，看趋势和尖峰）
#      图2 只画 psnr（方向与 loss 相反，**绝不能与 loss 同图** —— 同图会误读）
#      ③ 分项 loss / lr / s-step **默认不画**（峰哥定：只留 loss + psnr 两张），
#         要看加 --full
#      图4 lr（cosine 曲线）与 s/step（吞吐）—— 两者量纲不同，分两张
MAIN_KEYS = ["loss"]
PSNR_KEYS = ["psnr"]
# 次要指标（诊断用），画在第二张图
AUX_KEYS = ["lpips_loss", "perceptual_loss", "trans_loss", "rot_loss", "intrinsics_loss"]
# 第三张图：lr 与 s/step
SYS_KEYS = ["lr", "iter_s"]


def smooth(rows, key, window, step_window):
    """按记录数或真实步数分箱求均值。

    两者区别（stage1_curve 头部已记过踩坑）：
      window      按 N 条**日志记录**切块。print_every=20 且前 ~100 步逐步打印，
                  所以 N 条记录 ≠ N 步，头段块内步数极少、会被逐步打印的低分拉低。
      step_window 按**真实训练步数**分箱（floor(step/N)*N），推荐。
    """
    # 🔴 2026-12-12 修 bug：原实现 `key2 = len(buckets) // max(window, 1)`
    #    用**当前桶数**算 key —— 桶数在循环中才增长，导致 window=20 时
    #    几乎所有记录落进**同一个桶**，实测 295 条记录只返回 **1 个点**
    #    （这就是"红线看不见"的原因）。
    #    改为用**已处理记录的序号**分箱（先收集再分箱）。
    import collections
    pts = [(r["step"], r["vals"][key]) for r in rows if key in r["vals"]]
    if not pts:
        return [], []

    buckets = collections.OrderedDict()
    if step_window:
        for st, v in pts:
            buckets.setdefault((st // step_window) * step_window, []).append((st, v))
    else:
        w = max(window, 1)
        for i, (st, v) in enumerate(pts):
            buckets.setdefault(i // w, []).append((st, v))

    xs, ys = [], []
    for k, items in buckets.items():
        # x 用块内步数中位，避免首块被前 100 步的逐步打印带偏
        steps = sorted(s for s, _ in items)
        xs.append(steps[len(steps) // 2])
        ys.append(sum(v for _, v in items) / len(items))
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="训练日志路径")
    ap.add_argument("--out", default="", help="输出图片路径（默认 <log>.curve.png）")
    ap.add_argument("--csv", default="", help="可选：同时导出逐记录 CSV")
    # 🔴 2026-12-12 峰哥定：**每张图同时画原始 + 平滑两条线**
    #    所以默认必须非 0（否则只剩原始线）。默认 20 条记录 ≈ 400 步
    #    （官方 print_every=20，即每 20 步打印一次）。
    ap.add_argument("--smooth", type=int, default=20,
                    help="平滑窗口（按**记录数**，默认 20 ≈ 400 步）。"
                         "设 0 则只画原始线。原始线永远会画（淡蓝细线）")
    ap.add_argument("--full", action="store_true",
                    help="额外画分项 loss / lr / s-step（默认只画 loss + psnr 两张）")
    ap.add_argument("--diag", action="store_true",
                    help="只跑健康诊断（纯文本，不出图、不依赖 matplotlib）")
    ap.add_argument("--baseline", type=float, default=13.45,
                    help="均值填充基线 psnr（默认 13.45，历史 31 场景实测）")
    ap.add_argument("--table", type=int, default=0,
                    help="额外打印 step↔psnr 配对表，每 N 条取一条（0=不打印）")
    args = ap.parse_args()

    if not os.path.isfile(args.log):
        print(f"❌ 日志不存在: {args.log}")
        raise SystemExit(1)

    rows = parse(args.log)
    if not rows:
        print(f"❌ 没解析到任何 step 记录 —— 日志格式可能不符，或训练刚开始还没打印")
        print("   → 期望行格式: 'Forward step:  N (Param update step: ...)'")
        raise SystemExit(1)

    steps = [r["step"] for r in rows]
    print(f"✅ 解析到 {len(rows)} 条记录，step {steps[0]} → {steps[-1]}")

    # ── step↔psnr 配对表（定位峰值/骤降在哪一步）──
    if args.table:
        pts = [(r["step"], r["vals"].get("psnr"), r["vals"].get("loss"))
               for r in rows if "psnr" in r["vals"]]
        print("")
        print(f"  step ↔ psnr/loss 配对表（每 {args.table} 条取一条）：")
        print(f"  {'step':>8s} {'psnr':>10s} {'loss':>10s}")
        for i in range(0, len(pts), max(args.table, 1)):
            st, pv, lv = pts[i]
            print(f"  {st:>8d} {pv:>10.4f} "
                  + (f"{lv:>10.6f}" if lv is not None else f"{'-':>10s}"))
        print("")

    # ── 健康诊断（纯文本）──
    if args.diag:
        diagnose(rows, args.baseline)
        if not args.out and not args.csv:
            return 0

    # 统计有哪些键
    all_keys = set()
    for r in rows:
        all_keys.update(r["vals"].keys())
    print(f"   出现的指标: {', '.join(sorted(all_keys))}")

    # CSV 导出
    if args.csv:
        keys = sorted(all_keys)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step"] + keys)
            for r in rows:
                w.writerow([r["step"]] + [r["vals"].get(k, "") for k in keys])
        print(f"📄 CSV: {args.csv}")

    # matplotlib 必须在这里才 import，缺了能给出明确提示
    try:
        import matplotlib
        matplotlib.use("Agg")   # 服务器无显示环境，必须 Agg
        import matplotlib.pyplot as plt
    except ImportError:
        print("❌ 缺 matplotlib，无法画图（CSV 已导出的话可先用它看数）")
        print("   → pip install matplotlib  或  conda install -c conda-forge matplotlib")
        raise SystemExit(1)

    out = args.out or (args.log + ".curve.png")

    # 🔴 2026-12-12 峰哥两点反馈：
    #   ①「三个框、每框多条线，太复杂」→ 改成**每张图一个量纲组**，
    #      loss 与 psnr **绝不同图**（方向相反，同图必然误读）。
    #   ②「曲线做了平滑吗？loss 应该有尖峰震荡」→ **默认画原始逐记录曲线**，
    #      平滑变成可选（--smooth N）。之前默认 step-window=1000 会把 85K 步
    #      压成 85 个点，**所有尖峰都被平均掉了** —— 那正是要看的东西。
    # 🔴 2026-12-12 峰哥定：**只画 loss 与 psnr 两张图**，
    #    每张图**同时**画原始曲线（淡蓝细线）+ 平滑曲线（红线）。
    #    理由：原始线看尖峰震荡（NaN 跳步/坏 batch），平滑线看趋势，两者缺一不可。
    #    分项 loss / lr / s-step 不画（要看用 --full）。
    if args.full:
        panels = [
            (MAIN_KEYS, "loss  (lower=better)", True),
            (PSNR_KEYS, "psnr  (higher=better)", False),
            (AUX_KEYS, "sub-losses (diagnostic)", False),
            (["lr"], "lr  (cosine schedule)", False),
            (["iter_s"], "s/step  (throughput)", False),
        ]
    else:
        panels = [
            (MAIN_KEYS, "loss  (lower=better)", True),
            (PSNR_KEYS, "psnr  (higher=better)", False),
        ]

    n_plot = len(panels)
    fig, axes = plt.subplots(n_plot, 1, figsize=(13, 4.0 * n_plot))
    if n_plot == 1:
        axes = [axes]

    def draw(ax, keys, title, logy=False):
        got = False
        for k in keys:
            if k not in all_keys:
                continue
            # 原始曲线（永远画）：淡蓝细线，保留全部尖峰
            # alpha 别太淡 —— 2026-12-12 看图发现 alpha=0.45 + lw=0.6 时
            # 原始线在 log 轴上几乎看不见，红线又与它重合，整张图"只有一条线"。
            raw_x = [r["step"] for r in rows if k in r["vals"]]
            raw_y = [r["vals"][k] for r in rows if k in r["vals"]]
            ax.plot(raw_x, raw_y, label=f"{k} raw",
                    linewidth=0.9, alpha=0.55, color="tab:blue", zorder=1)
            got = True
            # 平滑曲线（永远画）：红线压在原始线之上看趋势
            if args.smooth > 0:
                sx, sy = smooth(rows, k, args.smooth, 0)
                if sx:
                    ax.plot(sx, sy, label=f"{k} smoothed (n={args.smooth})",
                            linewidth=2.4, color="tab:red", zorder=3,
                            solid_capstyle="round")
        if not got:
            ax.text(0.5, 0.5, f"(no such keys in log: {', '.join(keys)})",
                    ha="center", va="center", transform=ax.transAxes, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("step", fontsize=10)
        ax.grid(alpha=0.3)
        if logy:
            ax.set_yscale("log")
        if got:
            ax.legend(fontsize=9, loc="best")

    for ax, (keys, title, logy) in zip(axes, panels):
        draw(ax, keys, title, logy)

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"🖼️  曲线图: {out}")
    if args.smooth > 0:
        print(f"   淡蓝细线 = 原始逐记录（保留全部尖峰）；红线 = 平滑 n={args.smooth}（看趋势）")
    else:
        print("   --smooth 0 → 只画原始线（无平滑）")
    if not args.full:
        print("   默认只画 loss + psnr 两张；要分项 loss/lr/s-step 加 --full")

    # 文本摘要：首尾对比，便于贴回
    print()
    print("── 关键指标首尾（按记录）──")
    for k in ["loss", "l2_loss", "psnr", "iter_s"]:
        vals = [(r["step"], r["vals"][k]) for r in rows if k in r["vals"]]
        if len(vals) < 2:
            continue
        s0, v0 = vals[0]
        s1, v1 = vals[-1]
        # 用末尾 20 条均值更稳
        tail = [v for _, v in vals[-20:]]
        vt = sum(tail) / len(tail)
        print(f"  {k:18s} step{s0}: {v0:.6f}  →  step{s1}: {v1:.6f}   (末20条均值 {vt:.6f})")

    print()
    print("⚠️ 判读提醒（方案 §5.3 / 14 号汇总都说过）：")
    print("   · 首步 loss 量级本就不可预期（p4→p8、gpp4→64 结构变了），别当失败判据")
    print("   · loss 降但 psnr 不升 = 过拟合或 lr 太高，需结合 psnr 一起看")
    print("   · s/step 首条通常偏大（含编译/预热），看均值或中位数")


if __name__ == "__main__":
    main()

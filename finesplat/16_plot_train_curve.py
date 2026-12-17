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


def diagnose(rows, baseline: float = 13.45, batch: int = 1):
    """训练健康诊断（纯文本，不依赖 matplotlib）—— 2026-12-12 峰哥加。

    🔴 **必须区分两类波动**（2026-12-12 修正，原版混在一起报「发散」）：
      · **单 batch 场景难度波动**：训练日志的 psnr 是**一个 batch**（batch 个场景）
        的值，不同场景难度差异极大 → ±10 dB 的**来回震荡是正常的**。
      · **真 collapse**：psnr **低于均值填充基线** —— 输出比常数还差，
        此时渲染图会全灰。这是唯一需要担心的。

    baseline: 均值填充基线 psnr（历史实测 13.45，31 场景）。
    batch   : 每卡 batch（用于解释波动幅度；仅作提示，不参与判定）。
    """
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
    print(f"  每条记录 = 1 个 batch（batch={batch}）→ 单条 psnr 的场景难度波动是正常的")

    # ── ① collapse 判定（唯一真正要担心的）──
    below = [i for i in range(n) if ps[i] < baseline]
    print("")
    print("  ① collapse 判定（psnr < 均值填充基线）")
    print(f"     基线 {baseline} dB（输出均值色的模型就是这个数）")
    if below:
        print(f"     🔴 **{len(below)}/{n} 条记录低于基线**（占 {len(below)/n:.1%}）")
        # 连续段统计
        runs, cur_run = [], [below[0]]
        for k in below[1:]:
            if k == cur_run[-1] + 1:
                cur_run.append(k)
            else:
                runs.append(cur_run)
                cur_run = [k]
        runs.append(cur_run)
        runs.sort(key=len, reverse=True)
        print(f"     最长连续 {len(runs[0])} 条"
              f"（step {steps[runs[0][0]]} → {steps[runs[0][-1]]}）")
        worst_i = min(below, key=lambda i: ps[i])
        print(f"     最差 {ps[worst_i]:.4f} dB @ step {steps[worst_i]}")
        if len(below) / n > 0.05:
            print("     → 🔴 **collapse 比例 > 5%：模型确实在往常数输出掉**")
        else:
            print("     → ⚠️ 少量记录低于基线可能是难场景，需结合曲线看")
    else:
        print(f"     ✅ 无记录低于基线（最低 {min(ps):.4f}）")

    # ── ② 波动幅度（区分场景难度 vs 优化不稳）──
    deltas = [ps[i + 1] - ps[i] for i in range(n - 1)]
    up = sum(1 for d in deltas if d > 0)
    dn = sum(1 for d in deltas if d < 0)
    import statistics
    sd = statistics.pstdev(ps) if n > 1 else 0.0
    print("")
    print("  ② 波动幅度")
    print(f"     上升 {up} 段 / 下降 {dn} 段   整体标准差 {sd:.2f} dB")
    print(f"     峰 {max(ps):.4f} @ step {steps[ps.index(max(ps))]}"
          f"   谷 {min(ps):.4f} @ step {steps[ps.index(min(ps))]}")
    print(f"     峰谷差 {max(ps)-min(ps):.2f} dB")
    if up > 0 and dn > 0 and abs(up - dn) / max(up + dn, 1) < 0.35:
        print("     → 升/降段数接近 = **来回震荡**（优化器在两侧跳），"
              "不是单调退化")
        print("       ⚠️ 能爬回高位说明模型没坏；崩了的模型爬不回来")
    elif dn > up * 2:
        print("     → 下降段远多于上升段 = **单调退化**，需查 lr/数据")
    else:
        print("     → 变化相对平稳")

    # ── ③ 末段趋势（比首尾对比更有意义）──
    tail_n = max(min(n // 10, 200), 10)
    tail = ps[-tail_n:]
    head = ps[:tail_n]
    print("")
    print("  ③ 末段 vs 首段")
    print(f"     首 {tail_n} 条均值 {sum(head)/len(head):.4f}   "
          f"末 {tail_n} 条均值 {sum(tail)/len(tail):.4f}   "
          f"Δ {sum(tail)/len(tail) - sum(head)/len(head):+.4f} dB")
    if sum(tail) / len(tail) < baseline + 0.5:
        print(f"     🔴 **末段均值贴近基线** → 模型 collapse 成均值色（渲染图会全灰）")
    elif sum(tail) / len(tail) < sum(head) / len(head) - 3.0:
        print("     🔴 末段明显低于首段 → 训练后期发散")
    else:
        print("     ✅ 末段未明显退化")

    # ── ④ l2 占比 ──
    pairs = [(r["vals"]["loss"], r["vals"]["l2_loss"]) for r in rows
             if "loss" in r["vals"] and "l2_loss" in r["vals"]]
    if pairs:
        l0, l1 = pairs[0], pairs[-1]
        r0 = l0[1] / l0[0] if l0[0] else float("nan")
        r1 = l1[1] / l1[0] if l1[0] else float("nan")
        print("")
        print("  ④ l2 占 loss 比")
        print(f"     首 {r0:.1%} → 末 {r1:.1%}"
              + ("  🔴 暴涨（颜色/亮度整体偏移）" if r1 > r0 * 1.5 else ""))

    # ── ⑤ grad_norm 盲区 ──
    if not any("grad_norm" in r["vals"] for r in rows):
        print("")
        print("  ⚠️ 日志里**没有 grad_norm** —— 官方 log_to_console 只打 loss_dict，")
        print("     grad_norm 只进 wandb（training_utils.py:319-343）。")

    # ── ⑥ 读法 ──
    print("")
    print("  读法：")
    print("    · 单条 psnr 的 ±10 dB 来回震荡 = **正常**（场景难度差异 + 小 batch）")
    print("    · 真要担心的是**低于基线**的记录占比 > 5% → collapse")
    print("    · 升/降段数接近且能爬回高位 = 优化不稳（lr 相对有效 batch 过大），")
    print("      模型没坏；崩了的模型爬不回来")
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
# 🔴 2026-12-17 E7 alpha 图组（峰哥要求，--alpha 开关）。
#   三个键由 `12c_register_alpha_bg_model.py` 写进 loss_metrics（`:315/317/318`）：
#     alpha_dense_loss  |1-α|.mean()（**仅 alpha_dense_loss_weight>0 时才有**，E3 语义下缺）
#     alpha_mean        α 均值（E7 判据「alpha 向 1 饱和」的落点）
#     alpha_sat         |α-0.5|.mean()（**越大越接近二值化**，E7 核心判据）
#   ⚠️ `parse()` 用 `_KV.findall` **动态收所有 `键: 值`**（`:90`），所以数据早就在
#   rows 里了，缺的只是「绘图没把它们列进 panels」——不是解析问题。
#   ⚠️ **dense_loss 独立栏 + log y 轴**（默认）：共享 y 轴时 autoscale 被 mean≈1
#   撑满 [0,1.05]，dense_loss 的 0.001 量级波动被压扁；偶发 0.05 尖峰又会把
#   线性轴撑大 20 倍让基线波动与平滑斜率不可见——log 轴同时解决两者。
#   ⚠️ mean/sat 默认**不画**（--alpha-stat 加回）：稳态无波动且信息冗余——
#   alpha_mean = 1 − alpha_dense_loss 严格镜像；sat 在两端分布下恒定 0.5。
#   数值以控制台摘要输出（mean/min/max），要看绝对数值用 --csv 导出。
ALPHA_LOSS_KEYS = ["alpha_dense_loss"]
ALPHA_STAT_KEYS = ["alpha_mean", "alpha_sat"]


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
    #    所以默认必须非 0（否则只剩原始线）。
    # 🔴 2026-12-14 峰哥定：默认 20 → 50 条记录 ≈ 1000 步（官方 print_every=20）。
    #    只影响趋势红线；原始线永远画全部尖峰，diagnose() 用原始逐条记录不受影响。
    ap.add_argument("--smooth", type=int, default=50,
                    help="平滑窗口（按**记录数**，默认 50 ≈ 1000 步）。"
                         "设 0 则只画原始线。原始线永远会画（淡蓝细线）；"
                         "健康诊断用原始记录，不受本参数影响")
    ap.add_argument("--full", action="store_true",
                    help="额外画分项 loss / lr / s-step（默认只画 loss + psnr 两张）")
    ap.add_argument("--alpha", action="store_true",
                    help="额外画 E7 alpha 图组（alpha_dense_loss 独立栏，log y 轴）。"
                         "日志里没有这些键时自动跳过（E3 基线无 alpha）")
    ap.add_argument("--alpha-stat", action="store_true",
                    help="在 --alpha 基础上追加 alpha_mean/alpha_sat 栏。"
                         "默认关（2026-12-17 峰哥实测：稳态下无波动，且信息冗余——"
                         "alpha_mean = 1 − alpha_dense_loss 严格镜像；"
                         "sat≈0.5 在两端分布下恒定）")
    ap.add_argument("--diag", action="store_true",
                    help="只跑健康诊断（纯文本，不出图、不依赖 matplotlib）")
    ap.add_argument("--baseline", type=float, default=13.45,
                    help="均值填充基线 psnr（默认 13.45，历史 31 场景实测）")
    ap.add_argument("--batch", type=int, default=1,
                    help="每卡 batch（仅用于解释波动幅度，不参与判定）")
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
        diagnose(rows, args.baseline, args.batch)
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

    # 🔴 2026-12-17 E7 alpha 图组（--alpha）：**与 loss/psnr 同一张图，上中下三栏**
    #   （峰哥定：不要单独出图，alpha 要和 loss/psnr 一起对着看趋势）
    #   只在日志**确实有这些键**时才加第三栏 —— E3 基线（alpha_dense_loss_weight=0）
    #   的日志里没有 alpha_dense_loss（12c:310 的 `if self._alpha_dense_w > 0.0` 门），
    #   硬加会得到空子图。alpha_mean/alpha_sat 在白背景下也可能缺。
    if args.alpha:
        _has = {k for k in (ALPHA_LOSS_KEYS + ALPHA_STAT_KEYS) if k in all_keys}
        if not _has:
            print("⚠️ --alpha 指定了，但日志里没有 alpha_* 键 —— "
                  "这是 E3/白背景基线日志（alpha_dense_loss_weight=0），跳过 alpha 栏")
        else:
            _miss = [k for k in (ALPHA_LOSS_KEYS + ALPHA_STAT_KEYS) if k not in _has]
            if _miss:
                print(f"ℹ️  alpha 键缺失（跳过）：{_miss}")
            # 🔴 2026-12-17 二次修订（峰哥实测反馈）：
            #    ① stat 默认**不画**——稳态下无波动且信息冗余（mean=1−dense_loss
            #    严格镜像，sat 在两端分布下恒定 0.5），改控制台摘要输出；
            #    ② dense_loss 用 **log y 轴**——真实日志偶发 0.05 尖峰（≈5% 像素
            #    空洞的场景 batch），线性轴 autoscale 被尖峰撑大 20 倍后基线波动
            #    （0.001–0.0025）又不可见、平滑斜率被尖峰主导；log 轴下基线波动
            #    与尖峰同图可见（dense_loss 全为正，无 log(0) 问题）。
            # 🔴 标题**只用 ASCII**：matplotlib 默认字体不含中文，实测「更二值化」
            #    与箭头渲染成方框（豆腐块）。同理不用 →/↑。
            _stat = [k for k in ALPHA_STAT_KEYS if k in _has]
            _loss = [k for k in ALPHA_LOSS_KEYS if k in _has]
            if _loss:
                panels.append((_loss,
                               "alpha dense loss  (lower=better, log scale)",
                               True))
            if _stat:
                # 文本摘要：哨兵指标不画图但数值不丢（均值/范围/最大偏离）
                for k in _stat:
                    vals = [r["vals"][k] for r in rows if k in r["vals"]]
                    if vals:
                        print(f"  ℹ️ {k}: mean={sum(vals)/len(vals):.6f} "
                              f"min={min(vals):.6f} max={max(vals):.6f}")
                if args.alpha_stat:
                    panels.append((_stat,
                                   "alpha stat  (mean->1 / sat up, binary=0.5)",
                                   False))
                    print(f"✅ alpha stat 栏追加（--alpha-stat）：{_stat}")
                else:
                    print(f"  ℹ️ alpha_mean/alpha_sat 默认不画（信息冗余，见上摘要；"
                          f"--alpha-stat 可加回）")
            print(f"✅ alpha 栏已加（dense_loss 独立 log 轴：{_loss}）")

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
        print("   ⚠️ 平滑只影响红线；健康诊断用原始逐条记录，峰值/骤降判定不受影响")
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

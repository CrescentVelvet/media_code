#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""81 号：解析 warm/cold 两臂日志，做暖启动对照判定。

## 为什么要单独写解析器

1-a 的 4 个桶（6/12/24/32 视角）轮换，**单条 loss 波动极大**：
warm 臂实测 step 100 loss=0.229、step 180 loss=0.136 —— 同一条曲线内差 0.09。
直接比首末两点会被桶轮换噪声淹没。所以本脚本：
  1. 按**步数窗口**取均值（如 1-20 / 181-200），而不是单点
  2. 同时给出整体斜率（最小二乘）与首末窗口差
  3. 报「桶间标准差」作为噪声基线——**若两臂差值小于桶噪声，判为无差异**

## 判据（写死，避免事后找理由）

| 条件 | 结论 |
|---|---|
| 末窗口 warm 优于 cold 且差值 > 2×桶噪声 | **支持**「官方 1-a 可能暖启动」假设 |
| 末窗口差值 ≤ 2×桶噪声 | **无法区分**，假设不成立也不否定 |
| 末窗口 warm 劣于 cold | **反对**假设 |

⚠️ 无论哪种结论，都**不能**直接说「这就是 6.3dB 差距的原因」——
   200 步 ≪ 120K，且这是 train 数据上的训练 loss，不是 held-out PSNR。

## 用法

    python 81_compare_warmstart_ab.py --dir /data/sata/00950754/warmstart_ab
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys

PAT = ("Param update step: +([0-9]+)[)] * [|] *Iter [Tt]ime: *([0-9.]+)s * [|] *"
       "LR: *([0-9.eE+-]+) *loss: *([0-9.]+) * [|] *l2_loss: *([0-9.]+) * [|] *"
       "psnr: *([0-9.]+)")


def parse(path):
    """返回 [{step, iter, lr, loss, l2, psnr}]，按 step 升序。"""
    if not os.path.isfile(path):
        return []
    txt = open(path, errors="replace").read().replace("\n", " ")
    out = []
    for m in re.findall(PAT, txt):
        out.append({"step": int(m[0]), "iter": float(m[1]), "lr": float(m[2]),
                    "loss": float(m[3]), "l2": float(m[4]), "psnr": float(m[5])})
    out.sort(key=lambda r: r["step"])
    return out


def window(rows, lo, hi):
    """步数闭区间 [lo,hi] 内的均值与样本数。

    ⚠️ `print_every: 20` 只在 20 的倍数打印，所以 20 步宽的窗口通常**只有 1 条**记录，
    std 无定义（实得 0.0）—— 直接用会让「超过 2× 噪声」恒成立。调用方改用
    `buckets()` 按实际打印点分组，保证每桶样本数 >= 3。
    """
    sel = [r for r in rows if lo <= r["step"] <= hi]
    if not sel:
        return None
    return {
        "n": len(sel),
        "loss": statistics.mean(r["loss"] for r in sel),
        "psnr": statistics.mean(r["psnr"] for r in sel),
        "loss_std": statistics.stdev(r["loss"] for r in sel) if len(sel) > 1 else 0.0,
        "psnr_std": statistics.stdev(r["psnr"] for r in sel) if len(sel) > 1 else 0.0,
    }


def buckets(rows, per):
    """按**实际打印点**分桶，每桶 `per` 条记录（不是按步数区间）。

    1-a 的 `print_every: 20`，200 步只有约 10 条打印记录；按步数切窗口会得到
    大量单样本窗口（std=0），噪声基线失效。故按记录数分桶。
    """
    out = []
    for i in range(0, len(rows), per):
        seg = rows[i:i + per]
        if len(seg) < 2:          # 至少 2 条才有 std
            continue
        out.append((seg[0]["step"], seg[-1]["step"], {
            "n": len(seg),
            "loss": statistics.mean(r["loss"] for r in seg),
            "psnr": statistics.mean(r["psnr"] for r in seg),
            "loss_std": statistics.stdev(r["loss"] for r in seg),
            "psnr_std": statistics.stdev(r["psnr"] for r in seg),
        }))
    return out


def slope(rows, key):
    """最小二乘斜率（每步变化），用于看整体趋势方向。"""
    n = len(rows)
    if n < 2:
        return float("nan")
    xs = [r["step"] for r in rows]
    ys = [r[key] for r in rows]
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/data/sata/00950754/warmstart_ab")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--per", type=int, default=3,
                    help="每桶记录数（>=2 才有 std；默认 3）")
    ap.add_argument("--json", default="", help="可选：结果写 json")
    a = ap.parse_args()

    arms = {}
    for arm in ("warm", "cold"):
        rows = parse(os.path.join(a.dir, "%s_%d.log" % (arm, a.steps)))
        if not rows:
            print("❌ %s 臂无数据（缺 %s_%d.log 或格式不符）"
                  % (arm, arm, a.steps))
            return 1
        arms[arm] = rows
        print("%-5s 解析 %d 条  step %d..%d"
              % (arm, len(rows), rows[0]["step"], rows[-1]["step"]))

    print()
    print("=== 分桶均值（每桶 %d 条**打印记录**，非步数区间）===" % a.per)
    print("  ⚠️ print_every=20 → 200 步只有约 10 条记录；按步数切窗会得到单样本桶，")
    print("     std 无定义（实得 0.0）会让「超过 2× 噪声」恒成立。故按记录数分桶。")
    print("  %-12s %10s %10s %10s %10s" % ("step 区间", "warm loss", "cold loss", "warm psnr", "cold psnr"))
    bw, bc = buckets(arms["warm"], a.per), buckets(arms["cold"], a.per)
    n_b = min(len(bw), len(bc))
    if n_b < 2:
        print("❌ 桶数不足 %d（warm %d / cold %d），无法判定" % (2, len(bw), len(bc)))
        return 1
    wins = []
    for i in range(n_b):
        (lo, hi, w), (_, _, c) = bw[i], bc[i]
        wins.append((lo, hi, w, c))
        print("  %-12s %10.4f %10.4f %10.4f %10.4f"
              % ("%d-%d" % (lo, hi), w["loss"], c["loss"], w["psnr"], c["psnr"]))

    _, _, w_last, c_last = wins[-1]
    _, _, w_first, c_first = wins[0]
    d_loss = c_last["loss"] - w_last["loss"]      # 正 = warm 更低（更好）
    d_psnr = w_last["psnr"] - c_last["psnr"]      # 正 = warm 更高（更好）
    # 噪声基线：两臂末窗口内的标准差均值（桶轮换导致）
    noise_loss = (w_last["loss_std"] + c_last["loss_std"]) / 2
    noise_psnr = (w_last["psnr_std"] + c_last["psnr_std"]) / 2

    print()
    print("=== 判定 ===")
    print("  末窗口 warm loss=%.4f  cold loss=%.4f  差(cold-warm)=%+.4f"
          % (w_last["loss"], c_last["loss"], d_loss))
    print("  末窗口 warm psnr=%.4f  cold psnr=%.4f  差(warm-cold)=%+.4f"
          % (w_last["psnr"], c_last["psnr"], d_psnr))
    print("  桶噪声基线：loss_std=%.4f  psnr_std=%.4f" % (noise_loss, noise_psnr))
    print("  整体斜率：warm loss %+.3e/步  cold loss %+.3e/步"
          % (slope(arms["warm"], "loss"), slope(arms["cold"], "loss")))
    print("  整体斜率：warm psnr %+.3e/步  cold psnr %+.3e/步"
          % (slope(arms["warm"], "psnr"), slope(arms["cold"], "psnr")))
    print()

    if noise_loss <= 0 or noise_psnr <= 0:
        print("  ⛔ 噪声基线为 0（末桶样本不足），**拒绝判定**——需加大 --per 或加步数")
        print("     这正是首版判出 SUPPORT 的 bug：单样本桶 std=0 使 2× 噪声门槛恒为 0。")
        return 2

    if d_loss > 2 * noise_loss and d_psnr > 2 * noise_psnr:
        verdict = "SUPPORT"
        msg = ("支持「官方 1-a 可能暖启动」假设：warm 臂末窗口 loss 低 %.4f、"
               "psnr 高 %.4f，均超过 2× 桶噪声" % (d_loss, d_psnr))
    elif d_loss < -2 * noise_loss:
        verdict = "AGAINST"
        msg = "反对假设：warm 臂末窗口 loss 反而更高 %.4f" % (-d_loss)
    else:
        verdict = "INCONCLUSIVE"
        msg = ("无法区分：末窗口差值（loss %+.4f / psnr %+.4f）未超过 2× 桶噪声"
               "（loss %.4f / psnr %.4f）" % (d_loss, d_psnr, noise_loss, noise_psnr))
    print("  🔴 结论: %s" % verdict)
    print("  %s" % msg)
    print()
    print("⚠️ 200 步 ≪ 120K，且这是 train loss 不是 held-out PSNR；")
    print("   无论哪种结论都不能直接归因为 6.3dB 差距的来源。")

    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump({
                "verdict": verdict, "message": msg,
                "last_window": {"warm": w_last, "cold": c_last},
                "first_window": {"warm": w_first, "cold": c_first},
                "diff_loss_cold_minus_warm": d_loss,
                "diff_psnr_warm_minus_cold": d_psnr,
                "noise_loss_std": noise_loss, "noise_psnr_std": noise_psnr,
                "slope_warm_loss": slope(arms["warm"], "loss"),
                "slope_cold_loss": slope(arms["cold"], "loss"),
                "n_warm": len(arms["warm"]), "n_cold": len(arms["cold"]),
            }, f, ensure_ascii=False, indent=2)
        print("💾 %s" % a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

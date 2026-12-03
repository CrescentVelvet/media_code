#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""53_ctx_convergence.py — 用 ctx 曲线判断模型是否收敛。

收敛的判据不是「ctx PSNR 高」，而是：
  (1) 增益率随 step 衰减 → 边际收益递减，接近平台
  (2) 同场景内各 context 视角质量趋同 → 表示已经稳定拟合
  (3) ctx 与 tgt 差距缩小 → 表示不再靠过拟合输入视角

不收敛的表现正好相反：增益率不降反升、逐视角离散度大、ctx 明显好于 tgt。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="含 curve.json 的目录")
    ap.add_argument("--out", default="", help="汇总 json 输出（默认写 root/ctx_convergence.json）")
    args = ap.parse_args()

    cp = os.path.join(args.root, "curve.json")
    if not os.path.isfile(cp):
        print("ERROR: 缺 %s" % cp)
        return 1
    rows = json.load(open(cp, encoding="utf-8"))
    rows.sort(key=lambda d: int(d.get("step") or 0))

    steps = np.array([int(d["step"]) for d in rows], dtype=float)
    ctx = np.array([d["ctx_psnr_mean"] for d in rows], dtype=float)
    tgt = np.array([d["tgt_psnr_mean"] for d in rows], dtype=float)
    ctx_gain = np.array([d["ctx_gain_over_flat_db"] for d in rows], dtype=float)

    print("=" * 78)
    print("ctx 收敛分析（%d 个 ckpt）" % len(rows))
    print("=" * 78)
    print("\n[1] 增益率（每 1K 步的 ctx PSNR 增量）")
    print("  %9s %9s %10s %12s" % ("step", "ctx", "ΔPSNR", "Δ/1K步"))
    rates = []
    for i in range(1, len(rows)):
        ds = steps[i] - steps[i - 1]
        dp = ctx[i] - ctx[i - 1]
        r = dp / ds * 1000.0 if ds > 0 else float("nan")
        rates.append(r)
        print("  %9d %9.3f %+10.3f %+12.3f" % (steps[i], ctx[i], dp, r))
    rates = np.array(rates, dtype=float)

    # 后半段 vs 前半段增益率：收敛则后半段更小
    half = max(1, len(rates) // 2)
    r_first = float(np.nanmean(rates[:half]))
    r_last = float(np.nanmean(rates[half:]))
    print("\n  前半段平均 %+.3f dB/1K ；后半段平均 %+.3f dB/1K" % (r_first, r_last))
    if r_last < r_first * 0.7:
        trend = "递减 → 接近平台，倾向已收敛"
    elif r_last > r_first * 1.3:
        trend = "递增 → 远未收敛（还在加速学）"
    else:
        trend = "基本持平 → 线性改善，未见饱和"
    print("  趋势判读：%s" % trend)

    # ---- [2] 逐视角一致性
    print("\n[2] 同场景内 context 视角一致性（收敛后应趋同）")
    print("  %9s %10s %10s %10s" % ("step", "view_std", "scene_std", "min_view"))
    cons = []
    for d in rows:
        per = d.get("per_scene") or []
        vstds, smeans = [], []
        for s in per:
            pv = s.get("ctx", {}).get("per_view_psnr") or []
            if len(pv) >= 2:
                vstds.append(float(np.std(pv)))
                smeans.append(float(np.mean(pv)))
        if not vstds:
            print("  %9s %10s %10s %10s" % (d.get("step"), "-", "-", "-"))
            continue
        vs = float(np.mean(vstds))
        ss = float(np.std(smeans))
        mn = float(np.min([min(s["ctx"]["per_view_psnr"]) for s in per
                           if s.get("ctx", {}).get("per_view_psnr")]))
        cons.append((vs, ss))
        print("  %9s %10.3f %10.3f %10.3f" % (d.get("step"), vs, ss, mn))
    if len(cons) >= 2:
        v0, v1 = cons[0][0], cons[-1][0]
        print("\n  场景内视角 std：%.3f → %.3f（%s）"
              % (v0, v1, "下降=趋于一致" if v1 < v0 else "未下降"))

    # ---- [3] ctx 与 tgt 的差距
    print("\n[3] ctx − tgt（收敛且不过拟合输入时，应趋近 0 或略负）")
    print("  %9s %10s" % ("step", "ctx-tgt"))
    for d in rows:
        print("  %9s %+10.3f" % (d.get("step"), d["ctx_psnr_mean"] - d["tgt_psnr_mean"]))
    gaps = np.array([d["ctx_psnr_mean"] - d["tgt_psnr_mean"] for d in rows])
    print("\n  |gap| 最大 %.3f dB，均值 %.3f dB" % (np.abs(gaps).max(), np.abs(gaps).mean()))

    # ---- 总结
    print("\n" + "=" * 78)
    converged = (r_last < r_first * 0.7) and (abs(gaps).mean() < 0.3)
    if converged:
        print("判定：**已收敛**（增益率衰减且 ctx≈tgt）")
    else:
        print("判定：**未收敛**")
        if r_last >= r_first * 0.7:
            print("  - 增益率未衰减（后半段 %+.3f vs 前半段 %+.3f dB/1K），还在持续变好"
                  % (r_last, r_first))
        if abs(gaps).mean() >= 0.3:
            print("  - ctx 与 tgt 差距偏大，需查是否在过拟合输入视角")
        print("  - 结论：继续训练仍有明显收益空间，不应以当前 ckpt 收尾")
    print("=" * 78)

    out = args.out or os.path.join(args.root, "ctx_convergence.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "steps": steps.tolist(),
            "ctx_psnr": ctx.tolist(),
            "tgt_psnr": tgt.tolist(),
            "ctx_gain_over_flat": ctx_gain.tolist(),
            "rate_per_1k": rates.tolist(),
            "rate_first_half": r_first,
            "rate_last_half": r_last,
            "rate_trend": trend,
            "ctx_minus_tgt_max_abs": float(np.abs(gaps).max()),
            "converged": bool(converged),
        }, f, ensure_ascii=False, indent=2)
    print("写入 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stage1_eval_summary.py —— 汇总 ctx_fit_all/curve.json 的效果曲线并给判读。

为什么单独写：36 号只读汇总要展示「ctx/tgt PSNR + ctx-flat 增益 + ge_ratio」，
并自动判断是否停滞、ctx 与 tgt 是否脱钩。这些判据逻辑放脚本里才能被复用和
回归测试，别散在 shell 的 grep/awk 里。

用法：
  python stage1_eval_summary.py <curve.json> [--ctx-tgt-tol 0.5] [--stall 0.2]
"""
import argparse
import json
import sys

FIELDS = (
    ("step", "step", "{:>10d}"),
    ("ctx_psnr_mean", "ctx", "{:>10.3f}"),
    ("tgt_psnr_mean", "tgt", "{:>10.3f}"),
    ("ctx_minus_tgt_db", "ctx-tgt", "{:>+10.3f}"),
    ("ctx_gain_over_flat_db", "ctx-flat", "{:>+10.3f}"),
    ("tgt_gain_over_flat_db", "tgt-flat", "{:>+10.3f}"),
    ("ctx_ge_ratio", "ctx_ge", "{:>10.4f}"),
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("curve_json")
    ap.add_argument("--ctx-tgt-tol", type=float, default=0.5,
                    help="|ctx-tgt| 超过该值视为脱钩（默认 0.5 dB）")
    ap.add_argument("--stall", type=float, default=0.2,
                    help="ctx 增益环比增幅低于该值视为停滞（默认 0.2 dB）")
    args = ap.parse_args()

    try:
        rows = json.load(open(args.curve_json, encoding="utf-8"))
    except FileNotFoundError:
        print(f"❌ 找不到 {args.curve_json}")
        return 1
    except json.JSONDecodeError as e:
        print(f"❌ curve.json 解析失败: {e}")
        return 1
    if not rows:
        print("⚠️  curve.json 是空数组，还没有任何评测点")
        return 0

    rows.sort(key=lambda r: r.get("step", 0))

    # 表头
    hdr = "  ".join(f"{name:>10}" for _, name, _ in FIELDS)
    print(f"  {hdr}   判读")
    prev_gain = None
    stall_streak = 0
    flags = []
    for r in rows:
        cells = []
        for key, _, fmt in FIELDS:
            v = r.get(key)
            if v is None:
                cells.append(f"{'-':>10}")
            else:
                cells.append(fmt.format(v))
        # 逐行判读
        tags = []
        dm = r.get("ctx_minus_tgt_db")
        if dm is not None and abs(dm) > args.ctx_tgt_tol:
            tags.append(f"⚠️脱钩{dm:+.2f}")
            flags.append(f"{r['step']}: |ctx-tgt|={abs(dm):.3f} > {args.ctx_tgt_tol}")
        g = r.get("ctx_gain_over_flat_db")
        if g is not None and prev_gain is not None:
            delta = g - prev_gain
            if delta < args.stall:
                stall_streak += 1
                tags.append(f"增益{delta:+.2f}")
            else:
                stall_streak = 0
        if g is not None:
            prev_gain = g
        print(f"  {'  '.join(cells)}   {' '.join(tags)}")

    # 总体判读
    best = max(rows, key=lambda r: r.get("ctx_psnr_mean") or -1e9)
    last = rows[-1]
    print("")
    print(f"  点数 {len(rows)}  首点 {rows[0]['step']}  末点 {last['step']}")
    print(f"  峰值 step={best['step']}  ctx={best['ctx_psnr_mean']:.3f}  "
          f"增益={best['ctx_gain_over_flat_db']:+.3f}")
    drop = (last.get("ctx_psnr_mean") or 0) - (best.get("ctx_psnr_mean") or 0)
    if last["step"] != best["step"]:
        print(f"  末点相对峰值 {drop:+.3f} dB"
              + ("  ← 尚未回到峰值" if drop < -0.5 else "  ← 已接近/超过峰值"))

    if stall_streak >= 2:
        print(f"  ❌ 停滞告警：连续 {stall_streak} 个评测点 ctx 增益增幅 < {args.stall} dB")
    for f in flags:
        print(f"  ⚠️  {f}")

    # 与 tgt 的胜负关系：ctx 是拟合集，正常应 ctx >= tgt 或非常接近
    if last.get("ctx_minus_tgt_db") is not None:
        dm = last["ctx_minus_tgt_db"]
        if abs(dm) <= args.ctx_tgt_tol:
            print(f"  ✅ ctx 与 tgt 基本重合（末点差 {dm:+.3f} dB）")
        else:
            print(f"  ⚠️  ctx 与 tgt 脱钩（末点差 {dm:+.3f} dB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

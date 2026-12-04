#!/usr/bin/env python3
"""评测结果的横向诊断：给定若干 step，输出 PSNR/SSIM/LPIPS/corr/grad 与逐场景方向。

为什么要它：单看总分容易被大跳骗过去。这里同时给三样东西——
逐场景上升计数（是不是全场景同向）、像素级结构相关性、ctx 各档及其相对
"GT 均值填充"基线的增益（`gain_over_flat`，正数才说明真的画出了内容）。

用法：
    python 66_diag_steps.py 45000 50000 55000
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

OB = Path("/home/velvet/output/stage1_eval_local")


def load_run(kind: str, step: int) -> Path | None:
    d = OB / kind / f"ckpt_{step}_ema"
    if not d.is_dir():
        return None
    runs = sorted(d.glob("run_*"))
    for r in reversed(runs):
        if (r / "report.json").is_file():
            return r
    return None


def main() -> int:
    steps = [int(x) for x in sys.argv[1:]]
    if not steps:
        print("need steps")
        return 1

    print(f"{'step':>7s} {'PSNR':>7s} {'SSIM':>6s} {'LPIPS':>6s} {'corr':>6s} {'grad':>6s} {'n':>4s}")
    rows = []
    for s in steps:
        r = load_run("6v", s)
        if r is None:
            print(f"{s:>7d}  （无报告）")
            continue
        rep = json.loads((r / "report.json").read_text(encoding="utf-8"))
        m = rep["mean"]
        dg = rep.get("diag_agg") or {}
        corr = dg.get("render_vs_gt_corr_mean")
        grad = dg.get("grad_energy_ratio_mean")
        rows.append((s, rep))
        print(f"{s:>7d} {m['psnr']:>7.3f} {m['ssim']:>6.3f} {m['lpips']:>6.3f} "
              f"{(f'{corr:.3f}' if corr is not None else '-'):>6s} "
              f"{(f'{grad:.3f}' if grad is not None else '-'):>6s} {rep['n_scenes']:>4d}")

    # 逐场景方向
    print("\n逐场景方向（相对前一个 step）：")
    for (s0, r0), (s1, r1) in zip(rows, rows[1:]):
        a = {k: v["psnr"] for k, v in r0["per_scene"].items()}
        b = {k: v["psnr"] for k, v in r1["per_scene"].items()}
        keys = sorted(set(a) & set(b))
        up = sum(1 for k in keys if b[k] > a[k])
        diffs = sorted(b[k] - a[k] for k in keys)
        print(f"  {s0} -> {s1}: 上升 {up}/{len(keys)}  "
              f"max {diffs[-1]:+.2f}  min {diffs[0]:+.2f}  "
              f"中位 {diffs[len(diffs) // 2]:+.2f}  均值 {sum(diffs) / len(diffs):+.2f}")

    # ctx
    print("\nctx 扫描：")
    for s in steps:
        ck = OB / "ctxscan" / f"ckpt_{s}_ema"
        f = ck / "summary.json"
        if not f.is_file():
            print(f"  {s}: （无 summary）")
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        per = d.get("per_ctx") or d
        line = []
        for k in sorted(per, key=lambda x: int(x.replace("ctx", "")) if x.startswith("ctx") else 99):
            v = per[k]
            if isinstance(v, dict) and "psnr_mean" in v:
                g = v.get("gain_over_flat")
                seg = f"{k}={v['psnr_mean']:.2f}"
                if isinstance(g, (int, float)):
                    seg += f"({g:+.2f})"
                line.append(seg)
        print(f"  {s}: " + "  ".join(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

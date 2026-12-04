#!/usr/bin/env python3
"""8 视角实验总汇总：input-view 重建 + held-out target 两条口径 × gs{2,4}。

产出 $MOCA_ROOT/mvp8v_summary.csv，并打印三层对照：

  A. input-view PSNR（8 视角输入自身重建）
  B. held-out target PSNR（8 输入 + 2 留出，官方口径）
  C. 主榜 10 视角 input-view（既有结论，仅供参考，不可横向排比）

**口径纪律**：
  - A 与 B 不可混比：A 只覆盖被观测视角，B 只覆盖未观测视角，两者难度不同。
  - 三者都不可与海思 / FineSplat 主榜横向排比：视角数、评测视野都不同。
  - 组内 gs4 vs gs2 才是干净对照（输入视角完全相同）。

Env vars:
  MOCA_ROOT  默认 ~/output/mvp_results
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

MOCA_ROOT = Path(os.environ.get("MOCA_ROOT", os.path.expanduser("~/output/mvp_results")))


def load(sub: str, fname: str, key: str) -> dict[str, dict]:
    out = {}
    d = MOCA_ROOT / sub
    if not d.is_dir():
        return out
    for p in sorted(d.glob(f"case*/{fname}")):
        j = json.loads(p.read_text(encoding="utf-8"))
        out[j["case"]] = {"psnr": j[key], "alpha": j.get("alpha_mean", float("nan"))}
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def cidx(case: str) -> int:
    digits = "".join(ch for ch in case.split("_")[0] if ch.isdigit())
    return int(digits) if digits else 0


def main() -> int:
    in4 = load("mvp8v_gs4", "psnr.json", "psnr_mean")
    in2 = load("mvp8v_gs2", "psnr.json", "psnr_mean")
    t4 = load("mvp8t_gs4", "psnr_target.json", "psnr_target_mean")
    t2 = load("mvp8t_gs2", "psnr_target.json", "psnr_target_mean")
    m10 = load("mvp", "psnr.json", "psnr_mean")

    cases = sorted(set(in4) | set(in2) | set(t4) | set(t2), key=cidx)
    if not cases:
        raise SystemExit(f"❌ 没找到 8 视角结果：{MOCA_ROOT}/mvp8v_gs*/")

    rows, d_in, d_t = [], [], []
    print(f"\n{'case':<24} {'IN gs2':>8} {'IN gs4':>8} {'Δin':>7} "
          f"{'TGT gs2':>8} {'TGT gs4':>8} {'Δtgt':>7}")
    print("-" * 78)
    for c in cases:
        a = in2.get(c, {}).get("psnr")
        b = in4.get(c, {}).get("psnr")
        e = t2.get(c, {}).get("psnr")
        f = t4.get(c, {}).get("psnr")
        di = (b - a) if (a is not None and b is not None) else None
        dt = (f - e) if (e is not None and f is not None) else None
        if di is not None:
            d_in.append(di)
        if dt is not None:
            d_t.append(dt)
        rows.append({
            "case": c,
            "in_gs2": "" if a is None else round(a, 4),
            "in_gs4": "" if b is None else round(b, 4),
            "delta_in": "" if di is None else round(di, 4),
            "tgt_gs2": "" if e is None else round(e, 4),
            "tgt_gs4": "" if f is None else round(f, 4),
            "delta_tgt": "" if dt is None else round(dt, 4),
            "ref_10v_gs2": "" if c not in m10 else round(m10[c]["psnr"], 4),
        })
        fmt = lambda x: "—" if x is None else f"{x:.3f}"
        print(f"{c:<24} {fmt(a):>8} {fmt(b):>8} "
              f"{('—' if di is None else f'{di:+.2f}'):>7} "
              f"{fmt(e):>8} {fmt(f):>8} "
              f"{('—' if dt is None else f'{dt:+.2f}'):>7}")
    print("-" * 78)

    mi2, mi4 = mean([in2.get(c, {}).get("psnr") for c in cases]), mean([in4.get(c, {}).get("psnr") for c in cases])
    mt2, mt4 = mean([t2.get(c, {}).get("psnr") for c in cases]), mean([t4.get(c, {}).get("psnr") for c in cases])
    print(f"{'mean':<24} {mi2:>8.3f} {mi4:>8.3f} {mi4-mi2:>+7.3f} "
          f"{mt2:>8.3f} {mt4:>8.3f} {mt4-mt2:>+7.3f}")

    print(f"\n【A】input-view（8 视角自身）: gs4 {mi4:.3f} / gs2 {mi2:.3f} → {mi4-mi2:+.3f} dB"
          f"；gs4 更好 {sum(1 for x in d_in if x > 0)}/{len(d_in)}")
    print(f"【B】held-out target（8+2）: gs4 {mt4:.3f} / gs2 {mt2:.3f} → {mt4-mt2:+.3f} dB"
          f"；gs4 更好 {sum(1 for x in d_t if x > 0)}/{len(d_t)}")
    print(f"     区间 {min(d_t):+.3f}～{max(d_t):+.3f}，中位 {sorted(d_t)[len(d_t)//2]:+.3f}")
    print(f"【C】主榜 10 视角 / gs2（历史口径，勿横向排比）: {mean([m10[c]['psnr'] for c in cases if c in m10]):.3f}")

    out = MOCA_ROOT / "mvp8v_summary.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n📄 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

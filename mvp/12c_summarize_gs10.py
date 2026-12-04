#!/usr/bin/env python3
"""10 视角（主榜口径）下的 group_size 扫描汇总：gs ∈ {1,2,5,10}。

主榜现状是 gs=2（目录 mvp/）。官方 gs=4 在 10 视角下不合法，
由 gs=5（2 组×5 视角）与 gs=10（1 组×10 视角）夹逼。

同时打印 8 视角的 held-out 结果，判断 gs 的影响是否只发生在 input-view 口径。

Env vars:
  MOCA_ROOT  默认 ~/output/mvp_results
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

MOCA_ROOT = Path(os.environ.get("MOCA_ROOT", os.path.expanduser("~/output/mvp_results")))
SUBS = [("1", "mvp10g_gs1"), ("2", "mvp"), ("5", "mvp10g_gs5"), ("10", "mvp10g_gs10")]


def load(sub):
    out = {}
    d = MOCA_ROOT / sub
    if not d.is_dir():
        return out
    for p in d.glob("case*/psnr.json"):
        j = json.loads(p.read_text(encoding="utf-8"))
        out[j["case"]] = {"psnr": j["psnr_mean"], "alpha": j.get("alpha_mean", 0)}
    return out


def cidx(c):
    s = "".join(ch for ch in c.split("_")[0] if ch.isdigit())
    return int(s) if s else 0


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    data = {g: load(sub) for g, sub in SUBS}
    if not data["2"]:
        raise SystemExit("❌ 缺主榜 gs=2 结果（mvp/）")
    cases = sorted(data["2"], key=cidx)
    gs = [g for g, _ in SUBS]

    print(f"\n【10 视角 / input-view】n={len(cases)}")
    header = f"{'case':<24}" + "".join(f"{'gs' + g:>9}" for g in gs)
    print(header)
    print("-" * len(header))
    rows = []
    for c in cases:
        vals = [data[g].get(c, {}).get("psnr") for g in gs]
        rows.append({"case": c, **{f"gs{g}": "" if v is None else round(v, 4)
                                   for g, v in zip(gs, vals)}})
        print(f"{c:<24}" + "".join(
            f"{('—' if v is None else f'{v:.3f}'):>9}" for v in vals))
    print("-" * len(header))
    means = [mean([data[g].get(c, {}).get("psnr") for c in cases]) for g in gs]
    print(f"{'mean':<24}" + "".join(f"{m:>9.3f}" for m in means))
    print(f"{'Δ vs gs2':<24}" + "".join(f"{m - means[1]:>+9.3f}" for m in means))
    alphas = [mean([data[g].get(c, {}).get("alpha") for c in cases]) for g in gs]
    print(f"{'alpha':<24}" + "".join(f"{a:>9.4f}" for a in alphas))

    # 8 视角 held-out 补充
    t2 = load8 = {}
    for g, sub in [("2", "mvp8t_gs2"), ("4", "mvp8t_gs4")]:
        d = MOCA_ROOT / sub
        if d.is_dir():
            vals = []
            for p in d.glob("case*/psnr_target.json"):
                vals.append(json.loads(p.read_text(encoding="utf-8"))["psnr_target_mean"])
            if vals:
                t2[g] = mean(vals)
    if t2:
        print(f"\n【8 视角 / held-out target（8 输入 + 2 留出）】")
        for g in sorted(t2):
            print(f"  gs={g:<3} {t2[g]:.3f} dB")

    out = MOCA_ROOT / "mvp10g_sweep.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n📄 {out}")


if __name__ == "__main__":
    main()

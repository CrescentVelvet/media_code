#!/usr/bin/env python3
"""在主榜 10 视角口径下，逐 gs 档位重算 MVP vs 海思 / s1_p。

目的：主榜的 +0.80 dB 是在 gs=2 下测的。官方 gs=4 在 10 视角下不合法，
用 gs=5（2 组×5 视角）作最近合法代理，量化「配置偏离本身值多少 dB」。

Env vars:
  MOCA_ROOT  FIG_ROOT
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

MOCA_ROOT = Path(os.environ.get("MOCA_ROOT", os.path.expanduser("~/output/mvp_results")))
FIG_ROOT = Path(os.environ.get("FIG_ROOT", "/mnt/d/output/results/hisilicon_bench"))
SUBS = [("1", "mvp10g_gs1"), ("2", "mvp"), ("5", "mvp10g_gs5"), ("10", "mvp10g_gs10")]


def read_ref(tag):
    p = FIG_ROOT / f"summary_{tag}.csv"
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as f:
        return {r["case"]: float(r["psnr_mean"]) for r in csv.DictReader(f)
                if r.get("status") == "ok"}


def load(sub):
    out = {}
    d = MOCA_ROOT / sub
    if d.is_dir():
        for p in d.glob("case*/psnr.json"):
            out[json.loads(p.read_text(encoding="utf-8"))["case"]] = \
                json.loads(p.read_text(encoding="utf-8"))["psnr_mean"]
    return out


def main():
    hisi = read_ref("hisi")
    fsp = read_ref("fs_s1_p")
    data = {g: load(s) for g, s in SUBS}
    base = data["2"]
    cases = sorted(base, key=lambda c: int("".join(ch for ch in c.split("_")[0] if ch.isdigit())))
    cs_h = [c for c in cases if c in hisi]
    cs_p = [c for c in cases if c in fsp]

    print(f"主榜 10 视角 · n={len(cases)}（海思可比 {len(cs_h)}，s1_p 可比 {len(cs_p)}）")
    print(f"  海思 mean {sum(hisi[c] for c in cs_h)/len(cs_h):.3f}")
    print(f"\n{'gs':<5} {'MVP mean':>9} {'Δ vs 海思':>10} {'胜/负':>9} "
          f"{'Δ vs s1_p':>10} {'胜/负':>9}")
    print("-" * 60)
    rows = []
    for g, _ in SUBS:
        d = data[g]
        m = sum(d[c] for c in cases) / len(cases)
        dh = [d[c] - hisi[c] for c in cs_h]
        dp = [d[c] - fsp[c] for c in cs_p]
        wh = sum(1 for x in dh if x > 0)
        wp = sum(1 for x in dp if x > 0)
        print(f"{g:<5} {m:>9.3f} {sum(dh)/len(dh):>+10.3f} {f'{wh}/{len(dh)-wh}':>9} "
              f"{sum(dp)/len(dp):>+10.3f} {f'{wp}/{len(dp)-wp}':>9}")
        rows.append({"gs": g, "mvp_mean": round(m, 4),
                     "delta_vs_hisi": round(sum(dh) / len(dh), 4),
                     "win_hisi": wh, "lose_hisi": len(dh) - wh,
                     "delta_vs_s1p": round(sum(dp) / len(dp), 4),
                     "win_s1p": wp, "lose_s1p": len(dp) - wp})

    out = MOCA_ROOT / "mvp10g_vs_ref.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n📄 {out}")
    print("\n注：gs=4 在 10 视角下不合法（10%4≠0），gs=5 为最近合法代理；"
          "\n    8 视角下实测 gs=2→gs=4 = −1.187 dB，与 gs=2→gs=5 的 −1.174 dB 高度一致。")


if __name__ == "__main__":
    main()

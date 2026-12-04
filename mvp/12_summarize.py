#!/usr/bin/env python3
"""汇总 34 case 的 MVP 结果，并与海思主榜同表对比。

输出：
  $MOCA_ROOT/mvp/summary_mvp.csv     case,psnr_mean,alpha_mean,n_views,status
  stdout 打印与 hisilicon_bench 的并排对照

Env vars:
  MOCA_ROOT   默认 ~/output/mvp_results
  FIG_ROOT    海思主榜 summary 所在目录，默认 /mnt/d/output/results/hisilicon_bench
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

MOCA_ROOT = Path(os.environ.get("MOCA_ROOT", os.path.expanduser("~/output/mvp_results")))
FIG_ROOT = Path(os.environ.get("FIG_ROOT", "/mnt/d/output/results/hisilicon_bench"))


def read_mvp() -> list[dict]:
    rows = []
    for p in sorted((MOCA_ROOT / "mvp").glob("case*/psnr.json"), key=lambda x: x.parent.name):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append({
            "case": d["case"],
            "psnr_mean": round(float(d["psnr_mean"]), 4),
            "alpha_mean": round(float(d.get("alpha_mean", float("nan"))), 4),
            "n_views": int(d["n_views"]),
            "status": "ok",
        })
    return rows


def read_ref(tag: str) -> dict:
    p = FIG_ROOT / f"summary_{tag}.csv"
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as f:
        return {r["case"]: r for r in csv.DictReader(f) if r.get("status") == "ok"}


def main() -> int:
    rows = read_mvp()
    if not rows:
        sys.exit(f"❌ 没找到结果：{MOCA_ROOT}/mvp/*/psnr.json")

    out_csv = MOCA_ROOT / "mvp" / "summary_mvp.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "psnr_mean", "alpha_mean", "n_views", "status"])
        w.writeheader()
        w.writerows(rows)

    hisi = read_ref("hisi")
    fsp = read_ref("fs_s1_p")
    vals = [r["psnr_mean"] for r in rows]
    mean = sum(vals) / len(vals)
    vals_sorted = sorted(vals)
    med = vals_sorted[len(vals_sorted) // 2]

    print(f"\n📊 MVP 汇总（{len(rows)} case）→ {out_csv}")
    print(f"   mean {mean:.3f}  median {med:.3f}  min {min(vals):.3f}  max {max(vals):.3f}")

    if hisi and fsp:
        print(f"\n{'case':<28} {'海思':>8} {'s1_p':>8} {'MVP':>8}  {'MVP-海思':>9}")
        print("-" * 68)
        diffs_h, diffs_p, win_h, win_p = [], [], 0, 0
        for r in rows:
            c = r["case"]
            h = float(hisi[c]["psnr_mean"]) if c in hisi else None
            p = float(fsp[c]["psnr_mean"]) if c in fsp else None
            m = r["psnr_mean"]
            dh = m - h if h is not None else None
            dp = m - p if p is not None else None
            if dh is not None:
                diffs_h.append(dh)
                win_h += dh > 0
            if dp is not None:
                diffs_p.append(dp)
                win_p += dp > 0
            print(f"{c:<28} {(f'{h:.3f}' if h else '—'):>8} {(f'{p:.3f}' if p else '—'):>8} "
                  f"{m:>8.3f}  {(f'{dh:+.3f}' if dh is not None else '—'):>9}")
        print("-" * 68)
        if diffs_h:
            print(f"MVP vs 海思: 均值差 {sum(diffs_h)/len(diffs_h):+.3f} dB,"
                  f" MVP 胜 {win_h}/{len(diffs_h)}")
        if diffs_p:
            print(f"MVP vs s1_p: 均值差 {sum(diffs_p)/len(diffs_p):+.3f} dB,"
                  f" MVP 胜 {win_p}/{len(diffs_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""合并两段式评测结果（umvp env 跑 hisi/fs/umvp，mvp env 跑 mvp），出最终四方表。

为什么要两段：MVP 定制 gsplat 只在 mvp env（torch 2.4.1）、UMVP 只在 umvp env
（torch 2.9.1），CUDA 扩展按 ABI 编译不能同进程。口径靠「各自都渲染 704² 并与
原图 704² GT 比」来保证一致，不靠共用同一次进程。

用法：
  python umvp/28_merge_fair.py \
      --a .../fair_704_umvpenv.json --b .../fair_704_mvpenv.json \
      --out .../fair_704_final.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

KEYS = [("hisi", "海思竞品 stage-1"), ("fs_s1_p", "FineSplat Stage-1"),
        ("mvp", "MVP"), ("umvp", "U-MVP")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="umvp env 的结果（hisi/fs/umvp）")
    ap.add_argument("--b", required=True, help="mvp env 的结果（mvp）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    merged: dict[str, dict] = {}
    proto = None
    for p in (a.a, a.b):
        p = Path(p)
        if not p.is_file():
            sys.exit(f"❌ 输入不存在: {p}")
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        proto = proto or d.get("protocol")
        for r in d["cases"]:
            slot = merged.setdefault(r["case"], {"case": r["case"]})
            for k, _ in KEYS:
                if k in r:
                    slot[k] = r[k]

    rows = [merged[k] for k in sorted(merged,
            key=lambda c: int("".join(ch for ch in c.split("_")[0] if ch.isdigit())))]
    print("=" * 90)
    print("四方法公平横评（统一口径：渲染 704² vs 原图 704² GT，10 个输入视角）")
    print("=" * 90)
    print(f"{'方法':<20}{'n':>4}{'mean':>9}{'median':>9}{'min':>9}{'max':>9}{'胜海思':>10}")
    print("-" * 90)
    summary = {}
    base = [r["hisi"] for r in rows if "hisi" in r]
    for k, name in KEYS:
        vals = [r[k] for r in rows if k in r]
        if not vals:
            continue
        common = [r for r in rows if k in r and "hisi" in r]
        wins = sum(1 for r in common if r[k] > r["hisi"])
        summary[k] = {"name": name, "n": len(vals), "mean": st.mean(vals),
                      "median": st.median(vals), "min": min(vals), "max": max(vals)}
        wtxt = f"{wins}/{len(common)}" if k != "hisi" else "—"
        print(f"{name:<20}{len(vals):>4}{st.mean(vals):>9.3f}{st.median(vals):>9.3f}"
              f"{min(vals):>9.3f}{max(vals):>9.3f}{wtxt:>10}")

    keys = [k for k, _ in KEYS if k in summary]
    print("\n两两比较（Δmean = 行 − 列，括号＝行胜出数）")
    print(f"{'':<14}" + "".join(f"{k:>20}" for k in keys))
    pairs = {}
    for kr in keys:
        line = f"{kr:<14}"
        for kc in keys:
            if kr == kc:
                line += f"{'—':>20}"
                continue
            common = [r for r in rows if kr in r and kc in r]
            if not common:
                line += f"{'—':>20}"
                continue
            diffs = [r[kr] - r[kc] for r in common]
            wins = sum(1 for d in diffs if d > 0)
            pairs[f"{kr}-{kc}"] = {"n": len(diffs), "mean_diff": st.mean(diffs),
                                    "wins": wins, "min": min(diffs), "max": max(diffs)}
            line += f"{st.mean(diffs):>+11.3f}({wins}/{len(diffs)})"
        print(line)

    out = {"protocol": proto or {"size": 704}, "summary": summary,
           "pairs": pairs, "cases": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n✅ {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

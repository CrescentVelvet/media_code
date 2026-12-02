#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""recheck_existing_eval.py —— 用**已有推理产物**复跑判定段（不重跑 GPU 推理）。

用途：改判定逻辑（如 summary/逐帧均值容差）后，需要验证新判据对真实产物是
通过还是失败，但重跑一次推理要 9 分钟以上。本脚本直接扫描既有 out_base 的
per-scene metrics.json，套用 evaluate_stage1.collect_metrics + 同一套判定，
输出判据结论与逐项差值。

注意：这不是评测入口，不产生新结论；它只回答「同一批产物在新判据下的判定」。

用法：
  python recheck_existing_eval.py <evaluate_stage1.py> <run_dir> <fixture.json>
退出码 0 = 全部场景通过新判据；1 = 有场景不合格（打印原因）。
"""
import json
import os
import sys
import importlib.util

EV = sys.argv[1]
RUN = sys.argv[2]
FIX = sys.argv[3]

spec = importlib.util.spec_from_file_location("evmod", EV)
evmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evmod)

fixture = evmod.load_fixture(FIX)
recs = evmod.collect_metrics(RUN)
print(f"扫描 {RUN}: {len(recs)} 个含 metrics.json 的场景目录")

bad = []
maxdiff = {k: 0.0 for k in evmod.METRICS}
for r in recs:
    s = r["scene"]
    if s not in fixture:
        bad.append(f"{s[:12]}: 不在 fixture")
        continue
    tgt = set(fixture[s]["target"])
    if len(r["views"]) != len(tgt):
        bad.append(f"{s[:12]}: per_view len {len(r['views'])} != {len(tgt)}")
        continue
    if set(r["views"]) != tgt:
        bad.append(f"{s[:12]}: view 集合不符")
        continue
    if not r["per_view_ok"]:
        bad.append(f"{s[:12]}: per_view 非有限")
        continue
    for k in evmod.METRICS:
        pm = r["pv_mean"].get(k)
        if pm is None:
            bad.append(f"{s[:12]}: {k} 均值不可算")
            continue
        d = abs(r["metrics"][k] - pm)
        maxdiff[k] = max(maxdiff[k], d)
        if d > evmod.AGG_TOL[k]:
            bad.append(f"{s[:12]}: {k} |summary-mean|={d:.2e} > tol {evmod.AGG_TOL[k]:.0e}")
    if r["issues"]:
        bad.append(f"{s[:12]}: {r['issues'][0]}")

print("\n各指标 |summary - mean(per_view)| 最大值（真实产物）:")
for k in evmod.METRICS:
    tol = evmod.AGG_TOL[k]
    mark = "OK" if maxdiff[k] <= tol else "OVER"
    print(f"  {k:6s} max|diff|={maxdiff[k]:.3e}  容差={tol:.0e}  [{mark}]")

if bad:
    print(f"\n== 不合格 {len(bad)} 项（前 10）==")
    for b in bad[:10]:
        print("  " + b)
    sys.exit(1)
print(f"\n== 全部 {len(recs)} 场景通过新判据 ==")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本机 vs 服务器 评测报告对拍（字段名按 report.json 实际结构：顶层 mean/median）。

判据：mean PSNR 差 < 0.05 dB；逐场景 |差| 极小；符号一致。
用法：python 56_compare_reports.py <local_report.json> <server_report.json>
"""
import json
import sys

lp, sp = sys.argv[1], sys.argv[2]
L = json.load(open(lp, encoding="utf-8"))
S = json.load(open(sp, encoding="utf-8"))

print("=" * 72)
print("本机  %s | step %s | n %s | complete %s | %.1fs"
      % (L.get("status"), L.get("step"), L.get("n_scenes"),
         L.get("complete_protocol"), L.get("infer_seconds") or 0))
print("服务器 %s | step %s | n %s | complete %s | %.1fs"
      % (S.get("status"), S.get("step"), S.get("n_scenes"),
         S.get("complete_protocol"), S.get("infer_seconds") or 0))

lm, sm = L.get("mean") or {}, S.get("mean") or {}
lmed, smed = L.get("median") or {}, S.get("median") or {}
print("-" * 72)
print("%-10s %14s %14s %12s" % ("指标", "本机", "服务器", "差异"))
for k in sorted(set(lm) | set(sm)):
    lv, sv = lm.get(k), sm.get(k)
    if isinstance(lv, (int, float)) and isinstance(sv, (int, float)):
        print("%-10s %14.6f %14.6f %+12.6f" % ("mean." + k, lv, sv, lv - sv))

d = L.get("diag_agg") or {}
sd = S.get("diag_agg") or {}
for k in ("flat_baseline_psnr_mean", "render_vs_gt_corr_mean",
          "grad_energy_ratio_mean", "raw_min", "raw_max"):
    lv, sv = d.get(k), sd.get(k)
    if isinstance(lv, (int, float)) and isinstance(sv, (int, float)):
        print("%-10s %14.6f %14.6f %+12.6f" % ("diag." + k, lv, sv, lv - sv))

lps = L.get("per_scene") or {}
sps = S.get("per_scene") or {}
common = sorted(set(lps) & set(sps))
print("-" * 72)
print("共同场景 %d 个" % len(common))
if not common:
    print("⚠️ 无共同场景")
    sys.exit(1)

diffs = []
sign_ok = 0
lmean = lm.get("psnr", 0.0)
smean = sm.get("psnr", 0.0)
for sid in common:
    dd = lps[sid]["psnr"] - sps[sid]["psnr"]
    diffs.append((abs(dd), sid, dd))
    if (lps[sid]["psnr"] - lmean >= 0) == (sps[sid]["psnr"] - smean >= 0):
        sign_ok += 1

diffs.sort(reverse=True)
print("逐场景 PSNR 差异最大的 5 个：")
for a, sid, dd in diffs[:5]:
    print("  %s… 本机 %.6f 服务器 %.6f  差 %+.6f"
          % (sid[:14], lps[sid]["psnr"], sps[sid]["psnr"], dd))

mx = diffs[0][0] if diffs else 0
avg = sum(a for a, _, _ in diffs) / len(diffs) if diffs else 0
mean_diff = abs(lmean - smean)
c1 = mean_diff < 0.05
c2 = sign_ok >= 29
c3 = mx < 0.05
print("-" * 72)
print("逐场景 |差|: max %.8f  mean %.8f" % (mx, avg))
print("符号一致: %d/%d" % (sign_ok, len(common)))
print("-" * 72)
print("判据1 mean 差 < 0.05 dB     : %.8f -> %s" % (mean_diff, "PASS" if c1 else "FAIL"))
print("判据2 符号一致 >= 29/31     : %d/%d -> %s" % (sign_ok, len(common), "PASS" if c2 else "FAIL"))
print("判据3 逐场景 max|差| < 0.05 : %.8f -> %s" % (mx, "PASS" if c3 else "FAIL"))
print("=" * 72)
ok = c1 and c2 and c3
print("结论:", "✅ 对拍通过，本机可出正式数字" if ok else "❌ 未通过，本机数字仅限同机比较")
sys.exit(0 if ok else 1)

#!/usr/bin/env bash
# 汇总本机所有已评 ckpt 的 6v 指标，输出一张表
set -o pipefail
PY=/home/velvet/miniconda3/envs/mvp/bin/python
"$PY" - <<'EOF'
import glob, json, os
base = "/home/velvet/output/stage1_eval_local/6v"
rows = []
for d in sorted(glob.glob(os.path.join(base, "ckpt_*_ema"))):
    runs = sorted(glob.glob(os.path.join(d, "run_*")))
    if not runs:
        continue
    p = os.path.join(runs[-1], "report.json")
    try:
        r = json.load(open(p, encoding="utf-8"))
    except Exception:
        continue
    m = r.get("mean") or {}
    dg = r.get("diag_agg") or {}
    rows.append({
        "step": r.get("step"),
        "psnr": m.get("psnr"),
        "ssim": m.get("ssim"),
        "lpips": m.get("lpips"),
        "flat": dg.get("flat_baseline_psnr_mean"),
        "corr": dg.get("render_vs_gt_corr_mean"),
        "ge": dg.get("grad_energy_ratio_mean"),
        "nf": len(r.get("near_flat_scenes") or []),
        "p": p,
    })

def num(v):
    return float(v) if isinstance(v, (int, float)) else float("nan")

rows = [r for r in rows if r["psnr"] is not None]
rows.sort(key=lambda r: int(r["step"]) if str(r["step"]).isdigit() else 0)
print("%8s %10s %9s %9s %9s %8s %6s %5s" %
      ("step", "PSNR", "dPSNR", "SSIM", "LPIPS", "corr", "ge", "nf"))
prev = None
for r in rows:
    ps = num(r["psnr"])
    d = "" if prev is None else "%+9.4f" % (ps - prev)
    print("%8s %10.4f %9s %9.4f %9.4f %8.3f %6.3f %3d/%d" %
          (r["step"], ps, d, num(r["ssim"]), num(r["lpips"]),
           num(r["corr"]), num(r["ge"]), r["nf"], 31))
    prev = ps
if len(rows) >= 2:
    print("\n跨度 %s → %s: %+.4f dB" %
          (rows[0]["step"], rows[-1]["step"], num(rows[-1]["psnr"]) - num(rows[0]["psnr"])))
EOF

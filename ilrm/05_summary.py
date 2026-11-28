#!/usr/bin/env python3
"""汇总 RESULTS_DIR 下所有 metrics.json 为 markdown 表（复现实验对照用）。

用法: python 05_summary.py [results_dir]
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "output/ilrm_results"
rows = []
for p in sorted(root.glob("*/metrics.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    rows.append(d)

if not rows:
    sys.exit(f"❌ {root} 下没有 metrics.json")

hdr = ["scene", "ckpt", "in/tgt", "res", "crop", "gaussians", "PSNR", "PSNR_in", "SSIM", "SSIM_in", "LPIPS", "LPIPS_in", "peak_GB"]
print("| " + " | ".join(hdr) + " |")
print("|" + "|".join(["---"] * len(hdr)) + "|")


def f(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


for d in rows:
    print("| " + " | ".join([
        d.get("scene", "?"),
        d.get("ckpt", "?").replace("ilrm_undistort_dl3dv", "wide").replace(".pt", "").replace(".ckpt", ""),
        f"{d.get('n_input')}/{d.get('n_target')}",
        f"{d.get('resolution', ['?', '?'])[0]}x{d.get('resolution', ['?', '?'])[1]}",
        d.get("crop_mode", "?"),
        str(d.get("n_gaussians", "?")),
        f(d.get("psnr")),
        f(d.get("psnr_input_views")),
        f(d.get("ssim"), 3),
        f(d.get("ssim_input_views"), 3),
        f(d.get("lpips"), 3),
        f(d.get("lpips_input_views"), 3),
        f(d.get("peak_mem_gb")),
    ]) + " |")

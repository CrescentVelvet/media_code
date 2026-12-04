#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""打印某 label 最新 report.json 的关键字段（身份链核对用）。"""
import glob
import json
import os
import sys

label = sys.argv[1]
base = "/home/velvet/output/stage1_eval_local/6v"
runs = sorted(glob.glob(os.path.join(base, label, "run_*")))
if not runs:
    sys.exit("no run dir for label=%s under %s" % (label, base))
p = os.path.join(runs[-1], "report.json")
r = json.load(open(p, encoding="utf-8"))
print("path        :", p)
print("step        :", r.get("step"))
print("status      :", r.get("status"))
print("n_scenes    :", r.get("n_scenes"))
print("ckpt        :", r.get("ckpt"))
print("ckpt_sha256 :", r.get("ckpt_sha256_16m"))
print("ema_keys    :", r.get("ema_keys"))
print("n_params    :", r.get("n_params"))
print("prope2/3    :", r.get("model", {}).get("prope_grid_stage2"),
      r.get("model", {}).get("prope_grid_stage3"))
m = r.get("mean") or {}
print("mean psnr   :", round(m.get("psnr", float("nan")), 6))
print("mean ssim   :", round(m.get("ssim", float("nan")), 6))
print("mean lpips  :", round(m.get("lpips", float("nan")), 6))
print("near_flat   :", len(r.get("near_flat_scenes") or []), "/", r.get("n_scenes"))

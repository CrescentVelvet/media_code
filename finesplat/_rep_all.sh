#!/usr/bin/env bash
set -o pipefail
PY=/home/velvet/miniconda3/envs/mvp/bin/python
S=/mnt/c/code/media_code/finesplat/_rep.py
for L in ckpt_5000_ema ckpt_10000_ema ckpt_12000_ema ckpt_15000_ema ckpt_20000_ema; do
  echo "===== $L"
  "$PY" "$S" "$L" 2>&1 | grep -aE "^step|mean psnr|near_flat|^ckpt  |^path"
done

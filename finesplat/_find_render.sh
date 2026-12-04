#!/usr/bin/env bash
# 列出两个 ckpt 同一场景的渲染图路径
set -o pipefail
B=/home/velvet/output/stage1_eval_local/6v
for L in ckpt_12000_ema ckpt_15000_ema ckpt_20000_ema; do
  R=$(ls -d "$B/$L"/run_* 2>/dev/null | tail -1)
  D=$(ls -d "$R"/032dee9f* 2>/dev/null | tail -1)
  echo "$L: $D"
  ls "$D/rendering" 2>/dev/null | head -3
done

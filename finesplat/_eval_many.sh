#!/usr/bin/env bash
# 批量评测本机已有的 ema ckpt
set -o pipefail
MC=/mnt/c/code/media_code
for s in "$@"; do
  f="/home/velvet/ckpt/stage1_1a_ema/ckpt_$(printf '%016d' "$s")_ema.pt"
  if [ ! -s "$f" ]; then echo "SKIP $s 本地无 $f"; continue; fi
  echo "=== 评测 $s"
  CKPT="$f" LABEL="ckpt_${s}_ema" bash "$MC/finesplat/55_eval_local_31.sh" > "/tmp/e$s.log" 2>&1
  echo "  EXIT=$?"
  grep -aE "PSNR   mean|flat baseline|near-flat" "/tmp/e$s.log" | tail -3
done

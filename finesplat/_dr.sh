#!/usr/bin/env bash
set -o pipefail
B=/home/velvet/output/stage1_eval_local/6v/ckpt_15000_ema
R=$(ls -d "$B"/run_* 2>/dev/null | tail -1)
echo "R=$R"
ls "$R" | head -8
echo "--- dirs"
find "$R" -maxdepth 1 -type d | head -6
echo "--- 找一个场景目录"
S=$(find "$R" -maxdepth 1 -type d -name "0*" | head -1)
echo "S=$S"
ls "$S" 2>/dev/null | head -6

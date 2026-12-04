#!/usr/bin/env bash
# 把指定场景在多个 ckpt 下的渲染图/目标图复制到 Windows 侧便于查看
set -o pipefail
B=/home/velvet/output/stage1_eval_local/6v
OUT=/mnt/c/code/media_code/finesplat/_cmp
SCENE="${1:-073f5a9b98}"
mkdir -p "$OUT"
for L in ckpt_12000_ema ckpt_15000_ema ckpt_20000_ema; do
  R=$(ls -d "$B/$L"/run_* 2>/dev/null | tail -1)
  S=$(find "$R" -maxdepth 1 -type d -name "*${SCENE}*" 2>/dev/null | head -1)
  [ -z "$S" ] && { echo "miss $L"; continue; }
  mkdir -p "$OUT/$L"
  cp "$S/rendering/0.png" "$OUT/$L/render0.png" 2>/dev/null
  cp "$S/target/0.png"    "$OUT/$L/target0.png" 2>/dev/null
  echo "$L -> $OUT/$L"
  ls "$S/rendering" 2>/dev/null | wc -l
done
ls -R "$OUT" | head -20

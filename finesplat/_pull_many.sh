#!/usr/bin/env bash
# 顺序拉多个精简 ckpt
set -o pipefail
BASE=/data/sata/00950754/stage1_formal/ckpt_1a_ema
PULL=/mnt/c/code/media_code/finesplat/_pull_chunked.sh
for s in "$@"; do
  f="ckpt_$(printf '%016d' "$s")_ema.pt"
  if [ -s "/home/velvet/ckpt/stage1_1a_ema/$f" ]; then
    echo "SKIP $f 已存在"
    continue
  fi
  echo "=== 拉 $f"
  bash "$PULL" "$BASE/$f" "$f" 6291456 16
  echo "RC_$s=$?"
done
echo ALL_DONE

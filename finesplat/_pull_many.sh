#!/usr/bin/env bash
# 顺序拉多个精简 ckpt（落点默认 D:\output\model\finesplat，可用 DEST 覆盖）
set -o pipefail
BASE=/data/sata/00950754/stage1_formal/ckpt_1a_ema
PULL=/mnt/c/code/media_code/finesplat/65_pull_ckpt.sh
DEST="${DEST:-/mnt/d/output/model/finesplat}"
for s in "$@"; do
  f="ckpt_$(printf '%016d' "$s")_ema.pt"
  if [ -s "$DEST/$f" ]; then
    echo "SKIP $f 已存在"
    continue
  fi
  echo "=== 拉 $f"
  DEST="$DEST" bash "$PULL" "$BASE/$f" "$f" 2097152 48
  echo "RC_$s=$?"
done
echo ALL_DONE

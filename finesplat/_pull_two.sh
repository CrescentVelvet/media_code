#!/usr/bin/env bash
# 拉 10000 / 12000 两份精简 ckpt（4MB 小片 + 16 并发）
set -uo pipefail
D=/home/velvet/ckpt/stage1_1a_ema
R=/data/sata/00950754/stage1_formal/ckpt_1a_ema
S=/mnt/c/code/media_code/finesplat/50_pull_small_pieces.sh

mkdir -p "$D"
for f in ckpt_0000000000010000_ema.pt ckpt_0000000000012000_ema.pt; do
  if [ -f "$D/$f" ] && [ "$(stat -c%s "$D/$f" 2>/dev/null)" = "1531859806" ]; then
    echo "⏭️  $f 已完成"
    continue
  fi
  echo ""
  echo "########## $f ##########"
  REMOTE="$R/$f" DEST_DIR="$D" PIECE_MB=4 JOBS=16 RETRIES=12 bash "$S" || echo "⚠️  $f 未完成"
done
echo ""
ls -la "$D" | grep "\.pt"

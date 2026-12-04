#!/usr/bin/env bash
# 固定拉 12K 精简 ckpt（避免命令行传路径被吞）
set -o pipefail
R=/data/sata/00950754/stage1_formal/ckpt_1a_ema/ckpt_0000000000012000_ema.pt
bash /mnt/c/code/media_code/finesplat/_pull_chunked.sh "$R" ckpt_0000000000012000_ema.pt 6291456 16
echo "PULL12_EXIT=$?"

#!/usr/bin/env bash
# 查官方 test_scenes.txt 140 场景在 DL3DV-ALL-480P 原始卷中的覆盖
set -u
RAW=/data/sata/00950754/dl3dv/DL3DV-ALL-480P
LIST=/data/00950754/repos/FineSplat/src/data/DL3DV/test_scenes.txt
n=0; miss=0
> /data/00950754/output/eval_prototype/test_missing.txt
while read -r s; do
  [ -z "$s" ] && continue
  n=$((n+1))
  found=$(ls -d "$RAW"/*/"$s" 2>/dev/null | head -1)
  if [ -z "$found" ]; then
    miss=$((miss+1))
    echo "$s" >> /data/00950754/output/eval_prototype/test_missing.txt
  fi
done < "$LIST"
echo "total=$n missing=$miss"

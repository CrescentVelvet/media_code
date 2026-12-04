#!/usr/bin/env bash
# 分块并行拉单个 ckpt（抗高丢包链路）
# 用法: bash _pull_chunked.sh <远端文件> <本地文件名> [chunk_bytes] [parallel]
set -o pipefail
REMOTE="${1:?need remote path}"
OUTNAME="${2:?need out name}"
CH="${3:-6291456}"
PAR="${4:-16}"
DEST="${DEST:-/mnt/d/output/model/finesplat}"
PART="$DEST/.part_$OUTNAME"
mkdir -p "$DEST"

SIZE=$(ssh -n -o BatchMode=yes h100 "stat -c%s $REMOTE" 2>/dev/null)
if [ -z "$SIZE" ]; then echo "ERR 取不到远端大小"; exit 1; fi
echo "remote size=$SIZE chunk=$CH par=$PAR"
N=$(( (SIZE + CH - 1) / CH ))
echo "chunks=$N"

rm -rf "$PART"; mkdir -p "$PART"

fetch_chunk() {
  local i="$1" o l a
  o=$(( i * CH ))
  l=$CH
  if [ $(( o + l )) -gt "$SIZE" ]; then l=$(( SIZE - o )); fi
  for a in 1 2 3 4 5 6 7 8; do
    ssh -n -o BatchMode=yes -o Compression=no -o ConnectTimeout=20 \
        h100 "dd if=$REMOTE bs=64k skip=$(( o / 65536 )) count=$(( (l + 65535) / 65536 )) 2>/dev/null" \
        > "$PART/c.$i" 2>/dev/null
    if [ -s "$PART/c.$i" ] && [ "$(stat -c%s "$PART/c.$i")" -eq "$l" ]; then
      return 0
    fi
    rm -f "$PART/c.$i"
    sleep 1
  done
  echo "FAIL chunk $i"
  return 1
}
export -f fetch_chunk
export PART CH SIZE REMOTE

seq 0 $(( N - 1 )) | xargs -P "$PAR" -I{} bash -c 'fetch_chunk {}'

got=$(ls "$PART"/c.* 2>/dev/null | wc -l)
echo "chunks 完成 $got/$N"
if [ "$got" -ne "$N" ]; then
  echo "INCOMPLETE 缺 $(( N - got )) 块，重跑本脚本会自动跳过已有块吗？否——需先补"
  exit 2
fi

echo "拼接..."
( for i in $(seq 0 $(( N - 1 ))); do cat "$PART/c.$i"; done ) > "$DEST/$OUTNAME"
sz=$(stat -c%s "$DEST/$OUTNAME")
if [ "$sz" -ne "$SIZE" ]; then echo "SIZE_MISMATCH $sz != $SIZE"; exit 3; fi
echo "sha256:"
sha256sum "$DEST/$OUTNAME"
echo "OK $DEST/$OUTNAME"

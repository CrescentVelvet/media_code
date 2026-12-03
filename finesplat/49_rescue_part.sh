#!/usr/bin/env bash
# 49 号：补齐单个大块（把一个块再切成小块并行，专门对付"某块特别难传"）。
#
# 场景：46_parallel_pull.sh 大部分块已好，只剩个别块反复失败（实测 part.002
# 跑了 8 分钟只走 1MB）。此时整块重传不划算，把它再切细并行即可。
#
# 用法：
#   bash 49_rescue_part.sh <PART_INDEX> <DESIRED_BYTES>
# 环境：
#   REMOTE, DEST_DIR, PARTS（与 46 一致，用来算 chunk）
#   SUB=8 子块数
set -uo pipefail
IDX="${1:?需要 PART_INDEX}"
WANT="${2:?需要 DESIRED_BYTES}"
REMOTE="${REMOTE:?}"
DEST_DIR="${DEST_DIR:?}"
PARTS="${PARTS:-32}"
SUB="${SUB:-8}"

SSH="ssh -i /home/velvet/.ssh/id_ed25519_h100 -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o Compression=no"
HOST="${H100_HOST:-h100}"
BASE=$(basename "$REMOTE")
WORK="$DEST_DIR/.parts_$BASE"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

RSIZE=$($SSH "$HOST" "stat -c%s '$REMOTE'" | tr -d '\r')
CHUNK=$(( (RSIZE + PARTS - 1) / PARTS ))
OFF=$(( IDX * CHUNK ))
log "part.$IDX  offset=$OFF want=$WANT sub=$SUB"

TGT="$WORK/part.$(printf %03d "$IDX")"
SUBCHUNK=$(( (WANT + SUB - 1) / SUB ))
log "子块大小 $SUBCHUNK"

# 每个子块独立连接、独立重试
fetch_sub() {
  local k="$1"
  local soff=$(( OFF + k * SUBCHUNK ))
  local slen=$SUBCHUNK
  [ $(( k * SUBCHUNK + slen )) -gt "$WANT" ] && slen=$(( WANT - k * SUBCHUNK ))
  [ "$slen" -le 0 ] && return 0
  local sf="$WORK/.sub_${IDX}_$(printf %02d "$k")"
  [ -f "$sf" ] && [ "$(stat -c%s "$sf")" = "$slen" ] && return 0
  local a=1
  while [ "$a" -le 8 ]; do
    $SSH "$HOST" "dd if='$REMOTE' bs=64K iflag=skip_bytes,count_bytes skip=$soff count=$slen 2>/dev/null" > "$sf.tmp" 2>/dev/null
    local got; got=$(stat -c%s "$sf.tmp" 2>/dev/null || echo 0)
    if [ "$got" = "$slen" ]; then mv "$sf.tmp" "$sf"; log "  ✅ sub$k"; return 0; fi
    log "  ↻ sub$k $got/$slen 第$a 次"
    rm -f "$sf.tmp"; sleep $((a*2)); a=$((a+1))
  done
  return 1
}

FAIL=0
for ((k=0; k<SUB; k++)); do
  fetch_sub "$k" || FAIL=$((FAIL+1))
done
[ "$FAIL" -eq 0 ] || { echo "❌ $FAIL 个子块失败，重跑本脚本"; exit 1; }

# 合并子块
: > "$TGT.tmp"
for ((k=0; k<SUB; k++)); do
  sf="$WORK/.sub_${IDX}_$(printf %02d "$k")"
  [ -f "$sf" ] && cat "$sf" >> "$TGT.tmp"
done
got=$(stat -c%s "$TGT.tmp")
[ "$got" = "$WANT" ] || { echo "❌ 合并后 $got != $WANT"; rm -f "$TGT.tmp"; exit 1; }
mv "$TGT.tmp" "$TGT"
rm -f "$WORK"/.sub_${IDX}_*
log "✅ part.$IDX 补齐 ($got bytes)"

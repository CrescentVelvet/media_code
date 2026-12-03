#!/usr/bin/env bash
# 50 号：细粒度并行拉取（小块 + 高并发 + 逐小片重试）。
#
# 为什么不用 46 号的 48MB 大块：实测 33% 丢包下，48MB 的 dd 单次几乎必然失败
# （10000 那份 52 分钟只拿到 56%，14 块完全为 0）。块越大，单次失败概率越高，
# 而失败即整块作废。
#
# 本脚本：切成 4MB 小片，每片独立重试（失败只重传 4MB）。片小 → 单次成功率高
# → 有效吞吐反而更高。
#
# 用法：
#   REMOTE=... DEST_DIR=... [PIECE_MB=4] [JOBS=16] bash 50_pull_small_pieces.sh
set -uo pipefail
REMOTE="${REMOTE:?需要 REMOTE}"
DEST_DIR="${DEST_DIR:?需要 DEST_DIR}"
PIECE_MB="${PIECE_MB:-4}"
JOBS="${JOBS:-16}"
RETRIES="${RETRIES:-10}"

SSH="ssh -i /home/velvet/.ssh/id_ed25519_h100 -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o Compression=no"
HOST="${H100_HOST:-h100}"
BASE=$(basename "$REMOTE")
WORK="$DEST_DIR/.pieces_$BASE"
OUT="$DEST_DIR/$BASE"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

RSIZE=$($SSH "$HOST" "stat -c%s '$REMOTE'" | tr -d '\r')
[ -n "$RSIZE" ] && [ "$RSIZE" -gt 0 ] || { echo "❌ 取不到远端大小"; exit 1; }
PSIZE=$(( PIECE_MB * 1024 * 1024 ))
NP=$(( (RSIZE + PSIZE - 1) / PSIZE ))
log "size=$RSIZE piece=${PIECE_MB}MB 共 $NP 片，并发 $JOBS"

mkdir -p "$WORK"

fetch_piece() {
  local i="$1"
  local off=$(( i * PSIZE ))
  local len=$PSIZE
  [ $(( off + len )) -gt "$RSIZE" ] && len=$(( RSIZE - off ))
  local f="$WORK/p.$(printf %06d "$i")"
  # 已完整则跳过
  if [ -f "$f" ] && [ "$(stat -c%s "$f" 2>/dev/null)" = "$len" ]; then return 0; fi
  local a=1
  while [ "$a" -le "$RETRIES" ]; do
    $SSH "$HOST" "dd if='$REMOTE' bs=256K iflag=skip_bytes,count_bytes skip=$off count=$len 2>/dev/null" \
      > "$f.tmp" 2>/dev/null
    local got; got=$(stat -c%s "$f.tmp" 2>/dev/null || echo 0)
    if [ "$got" = "$len" ]; then mv "$f.tmp" "$f"; return 0; fi
    rm -f "$f.tmp"
    a=$((a+1))
    sleep 1
  done
  return 1
}

# 进度统计
DONE=0
T0=$(date +%s)

FAIL=0
i=0
running=0
for ((i=0; i<NP; i++)); do
  fetch_piece "$i" &
  running=$((running+1))
  if [ "$running" -ge "$JOBS" ]; then
    wait -n 2>/dev/null || FAIL=$((FAIL+1))
    running=$((running-1))
    DONE=$((DONE+1))
    if [ $((DONE % 40)) -eq 0 ]; then
      local_got=$(du -sb "$WORK" 2>/dev/null | awk '{print $1}')
      EL=$(( $(date +%s) - T0 + 1 ))
      log "进度 $DONE/$NP，已获取 $(awk -v b="$local_got" 'BEGIN{printf "%.2f", b/1e9}') GB，$(awk -v b="$local_got" -v t="$EL" 'BEGIN{printf "%.0f", b/t/1024}') KB/s"
    fi
  fi
done
wait

# 校验并补缺
log "校验..."
MISS=""
for ((i=0; i<NP; i++)); do
  off=$(( i * PSIZE )); len=$PSIZE
  [ $(( off + len )) -gt "$RSIZE" ] && len=$(( RSIZE - off ))
  f="$WORK/p.$(printf %06d "$i")"
  got=0; [ -f "$f" ] && got=$(stat -c%s "$f" 2>/dev/null || echo 0)
  [ "$got" = "$len" ] || MISS="$MISS $i"
done

if [ -n "$MISS" ]; then
  log "补缺 $(echo $MISS | wc -w) 片（串行，避免再抢）"
  for i in $MISS; do fetch_piece "$i" || { echo "❌ p.$i 补不上"; exit 1; }; done
fi

# 拼接
log "拼接 → $OUT"
: > "$OUT.tmp"
for ((i=0; i<NP; i++)); do
  cat "$WORK/p.$(printf %06d "$i")" >> "$OUT.tmp"
done
got=$(stat -c%s "$OUT.tmp")
[ "$got" = "$RSIZE" ] || { echo "❌ 拼接 $got != $RSIZE"; rm -f "$OUT.tmp"; exit 1; }
mv "$OUT.tmp" "$OUT"

# sha256
log "sha256 对拍..."
L=$(sha256sum "$OUT" | awk '{print $1}')
R=$($SSH "$HOST" "sha256sum '$REMOTE'" | awk '{print $1}' | tr -d '\r')
if [ "$L" = "$R" ]; then
  log "✅ sha256 一致 ${L:0:16}..."
  rm -rf "$WORK"
  log "🎉 $OUT"
else
  echo "❌ sha256 不一致 local=${L:0:16} remote=${R:0:16}"
  exit 1
fi

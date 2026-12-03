#!/usr/bin/env bash
# 48 号：补齐缺失块 → 拼接 → sha256 对拍。
#
# 用于 46_parallel_pull.sh 遗留的现场：大部分块已完好，只有少数块缺失/不全，
# 不值得整个文件重来。本脚本只补缺的块，然后拼接校验。
#
# 用法：
#   REMOTE=/path/file.pt DEST_DIR=/dest [PARTS=32] bash 48_patch_and_concat.sh
set -uo pipefail
REMOTE="${REMOTE:?需要 REMOTE=远端文件}"
DEST_DIR="${DEST_DIR:?需要 DEST_DIR=本地目录}"
PARTS="${PARTS:-32}"

SSH="ssh -i /home/velvet/.ssh/id_ed25519_h100 -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o Compression=no"
HOST="${H100_HOST:-h100}"
BASE=$(basename "$REMOTE")
WORK="$DEST_DIR/.parts_$BASE"
OUT="$DEST_DIR/$BASE"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

RSIZE=$($SSH "$HOST" "stat -c%s '$REMOTE'" | tr -d '\r')
[ -n "$RSIZE" ] && [ "$RSIZE" -gt 0 ] || { echo "❌ 取不到远端大小"; exit 1; }
CHUNK=$(( (RSIZE + PARTS - 1) / PARTS ))
log "size=$RSIZE chunk=$CHUNK parts=$PARTS"

mkdir -p "$WORK"

# ---- 找缺失块并补 ----
MISS=""
for ((i=0; i<PARTS; i++)); do
  off=$(( i * CHUNK )); want=$CHUNK
  [ $(( off + want )) -gt "$RSIZE" ] && want=$(( RSIZE - off ))
  [ "$want" -le 0 ] && continue
  f="$WORK/part.$(printf %03d "$i")"
  got=0; [ -f "$f" ] && got=$(stat -c%s "$f" 2>/dev/null || echo 0)
  [ "$got" = "$want" ] || MISS="$MISS $i"
done

if [ -n "$MISS" ]; then
  log "需补块:$MISS"
  for i in $MISS; do
    off=$(( i * CHUNK )); want=$CHUNK
    [ $(( off + want )) -gt "$RSIZE" ] && want=$(( RSIZE - off ))
    f="$WORK/part.$(printf %03d "$i")"
    rm -f "$f" "$f.tmp"
    for a in 1 2 3 4 5 6; do
      $SSH "$HOST" "dd if='$REMOTE' bs=1M iflag=skip_bytes,count_bytes skip=$off count=$want 2>/dev/null" > "$f.tmp" 2>/dev/null
      got=$(stat -c%s "$f.tmp" 2>/dev/null || echo 0)
      if [ "$got" = "$want" ]; then mv "$f.tmp" "$f"; log "  ✅ part.$(printf %03d "$i") 补齐"; break; fi
      log "  ↻ part.$(printf %03d "$i") $got/$want 第$a 次"
      rm -f "$f.tmp"; sleep $((a*5))
    done
    [ -f "$f" ] || { echo "❌ part.$i 补不齐，稍后重跑"; exit 1; }
  done
else
  log "所有块已完整"
fi

# ---- 拼接 ----
log "拼接 → $OUT"
: > "$OUT.tmp"
for ((i=0; i<PARTS; i++)); do
  f="$WORK/part.$(printf %03d "$i")"
  [ -f "$f" ] && cat "$f" >> "$OUT.tmp"
done
got=$(stat -c%s "$OUT.tmp")
[ "$got" = "$RSIZE" ] || { echo "❌ 拼接后 $got != $RSIZE"; rm -f "$OUT.tmp"; exit 1; }
mv "$OUT.tmp" "$OUT"

# ---- sha256 对拍 ----
log "sha256 对拍（本地）..."
L=$(sha256sum "$OUT" | awk '{print $1}')
log "sha256 对拍（远端）..."
R=$($SSH "$HOST" "sha256sum '$REMOTE'" | awk '{print $1}' | tr -d '\r')
if [ "$L" = "$R" ]; then
  log "✅ 一致 ${L:0:16}..."
  rm -rf "$WORK"
  log "🎉 $OUT ($(awk -v s=$RSIZE 'BEGIN{printf "%.2f", s/1073741824}') GB)"
else
  echo "❌ 不一致 local=${L:0:16} remote=${R:0:16}"
  exit 1
fi

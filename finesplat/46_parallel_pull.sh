#!/usr/bin/env bash
# 14 号：分块并行拉文件（应对高 RTT + 高丢包链路）。
#
# 诊断（2026-12-03 实测 WSL→迪拜）：
#   RTT 147ms、丢包 33%
#   - dd 单流大块：50MB / 3s ≈ 17MB/s（链路本身不慢）
#   - rsync 单流传 ckpt：1.53GB 跑 12 分钟只走 26MB ≈ 36KB/s
#   - 逐小文件 tar：1h 只走 87MB
#   结论：单条 TCP 流在丢包下窗口涨不上去（BDP 大 + 丢包 → 拥塞窗口反复回退），
#   但链路总带宽是够的。→ 用**多条并行连接各取一段**，把丢包损失摊到多个流上。
#
# 做法：
#   1. 远端 split 成 N 个固定块（默认 16 块）
#   2. 本机 N 个并发 ssh 各拉一块（每块独立重试）
#   3. 校验：拼接后总大小 == 远端原始大小；sha256 比对
#   4. 块已存在且大小正确则跳过（续传）
#
# 用法：
#   wsl -d Ubuntu2404 -- bash .../14_parallel_pull.sh \
#     REMOTE=/path/file.pt DEST_DIR=/dest [PARTS=16] [JOBS=8]
set -uo pipefail

REMOTE="${REMOTE:?需要 REMOTE=远端文件路径}"
DEST_DIR="${DEST_DIR:?需要 DEST_DIR=本地目录}"
PARTS="${PARTS:-16}"
JOBS="${JOBS:-8}"
RETRIES="${RETRIES:-5}"
KEEP_PARTS="${KEEP_PARTS:-0}"

SSH="ssh -i /home/velvet/.ssh/id_ed25519_h100 -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o Compression=no"
HOST="${H100_HOST:-h100}"

BASE=$(basename "$REMOTE")
mkdir -p "$DEST_DIR"
WORK="$DEST_DIR/.parts_$BASE"
mkdir -p "$WORK"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# ---- 远端总大小 ----
RSIZE=$($SSH "$HOST" "stat -c%s '$REMOTE'" 2>/dev/null | tr -d '\r')
[ -n "$RSIZE" ] && [ "$RSIZE" -gt 0 ] 2>/dev/null || { echo "❌ 取不到远端大小"; exit 1; }
log "远端 $REMOTE  size=$RSIZE ($(awk -v s=$RSIZE 'BEGIN{printf "%.2f", s/1073741824}') GB)"
log "分 $PARTS 块，$JOBS 并发"

# 每块字节数（向上取整）
CHUNK=$(( (RSIZE + PARTS - 1) / PARTS ))
log "每块约 $CHUNK 字节"

# ---- 逐块下载（并发受 JOBS 限制）----
fetch_part() {
  local idx="$1" off="$2" len="$3"
  local f="$WORK/part.$(printf %03d "$idx")"
  local want=$len
  [ -s "$f" ] && [ "$(stat -c%s "$f")" = "$want" ] && return 0
  local a=1
  while [ "$a" -le "$RETRIES" ]; do
    $SSH "$HOST" "dd if='$REMOTE' bs=1M iflag=skip_bytes,count_bytes skip=$off count=$len 2>/dev/null" \
      > "$f.tmp" 2>/dev/null
    local got; got=$(stat -c%s "$f.tmp" 2>/dev/null || echo 0)
    if [ "$got" = "$want" ]; then mv "$f.tmp" "$f"; return 0; fi
    log "  ↻ part$idx $got/$want 第$a 次"
    rm -f "$f.tmp"; sleep $((a*5)); a=$((a+1))
  done
  return 1
}

i=0
running=0
FAILED=0
for ((i=0; i<PARTS; i++)); do
  off=$(( i * CHUNK ))
  len=$CHUNK
  [ $(( off + len )) -gt "$RSIZE" ] && len=$(( RSIZE - off ))
  [ "$len" -le 0 ] && continue

  fetch_part "$i" "$off" "$len" &
  running=$((running+1))
  if [ "$running" -ge "$JOBS" ]; then
    wait -n 2>/dev/null || FAILED=$((FAILED+1))
    running=$((running-1))
  fi
done
wait

# ---- 校验块完整性 ----
log "校验块..."
MISS=0
for ((i=0; i<PARTS; i++)); do
  f="$WORK/part.$(printf %03d "$i")"
  off=$(( i * CHUNK )); len=$CHUNK
  [ $(( off + len )) -gt "$RSIZE" ] && len=$(( RSIZE - off ))
  [ "$len" -le 0 ] && continue
  if [ ! -f "$f" ] || [ "$(stat -c%s "$f")" != "$len" ]; then
    log "  ❌ part$i 缺失或不完整"; MISS=$((MISS+1))
  fi
done
if [ "$MISS" -gt 0 ]; then
  echo "❌ $MISS 块不完整，重跑本脚本续传（块会跳过已完成的）"
  exit 1
fi

# ---- 拼接 ----
OUT="$DEST_DIR/$BASE"
log "拼接 → $OUT"
cat "$WORK"/part.* > "$OUT.tmp"
got=$(stat -c%s "$OUT.tmp")
if [ "$got" != "$RSIZE" ]; then
  echo "❌ 拼接后 $got != $RSIZE"
  rm -f "$OUT.tmp"; exit 1
fi
mv "$OUT.tmp" "$OUT"

# ---- sha256 对拍 ----
log "sha256 对拍中（大文件需一会儿）..."
L=$(sha256sum "$OUT" | awk '{print $1}')
R=$($SSH "$HOST" "sha256sum '$REMOTE'" 2>/dev/null | awk '{print $1}' | tr -d '\r')
if [ "$L" = "$R" ]; then
  log "✅ sha256 一致: ${L:0:16}..."
else
  echo "❌ sha256 不一致！local=${L:0:16} remote=${R:0:16}"
  exit 1
fi

[ "$KEEP_PARTS" = "1" ] || rm -rf "$WORK"
log "🎉 完成: $OUT ($(awk -v s=$RSIZE 'BEGIN{printf "%.2f", s/1073741824}') GB)"

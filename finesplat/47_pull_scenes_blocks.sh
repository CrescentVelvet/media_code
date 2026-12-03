#!/usr/bin/env bash
# 12 号：场景数据拉取（远端打包成单个 tar，整块传输）。
#
# 诊断依据（2026-12-03 实测）：
#   - 链路本身不慢：dd 传 50MB 只用 3s ≈ 17MB/s
#   - 但 RTT 147ms、丢包 33%，**小文件**传输被 per-file 往返拖死：
#     逐场景 tar 流 1h 只走 87MB；分场景传 15min 只完成 1 个（35MB）
#   - 结论：瓶颈是「文件数 × RTT」不是「字节数」
#
# 因此策略改为：
#   1. 远端把整个场景（opencv_cameras.json + images_8）打成一个 .tar
#   2. 用一条连接把 tar 整块拉到本机（大块顺序流，几乎不受 per-file 开销影响）
#   3. 本机解开、校验、放进正式位置；tar 保留以便重试续用
#   4. 场景级幂等：已就位跳过；tar 已存在则跳过重传直接解包
set -uo pipefail

HOST="${H100_HOST:-h100}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_h100}"
R_SCENES="${R_SCENES:-/data/sata/00950754/dl3dv/dl3dv_480_fs/test}"
R_LIST="${R_LIST:-/data/00950754/code/media_code/finesplat/monitor31_scenes.txt}"
D_SCENES="${D_SCENES:-/home/velvet/datasets/dl3dv_480_fs/test}"
D_TAR="${D_TAR:-/home/velvet/datasets/dl3dv_480_fs/_tars}"

RETRIES=4
while [ $# -gt 0 ]; do
  case "$1" in
    --retries) RETRIES="${2:?}"; shift 2 ;;
    --dest)    D_SCENES="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *)         echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "❌ $*" >&2; exit 1; }
SSH="ssh -i $SSH_KEY -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o Compression=no"

mkdir -p "$D_SCENES" "$D_TAR"
IDS=$($SSH "$HOST" "cat $R_LIST" | tr -d '\r')
TOTAL=$(echo "$IDS" | wc -l)
log "清单 $TOTAL 项"

pull_block() {
  local sid="$1" tarf="$D_TAR/$1.tar" tmp="$D_SCENES/$1.tmp" dst="$D_SCENES/$1"
  local attempt=1
  while [ "$attempt" -le "$RETRIES" ]; do
    if [ ! -s "$tarf" ]; then
      # 远端先打包到自己的 /tmp，避免边打边传时流被 Intent 打断导致半截
      $SSH "$HOST" "cd $R_SCENES && tar -cf /tmp/_pull_$sid.tar $sid/opencv_cameras.json $sid/images_8 && ls -l /tmp/_pull_$sid.tar | awk '{print \$5}'" 2>/dev/null | tail -1 > /tmp/.want_size_$sid
      local want; want=$(cat /tmp/.want_size_$sid 2>/dev/null)
      if [ -z "$want" ] || [ "$want" -lt 1000 ] 2>/dev/null; then
        log "  ↻ $sid 远端打包失败（size=$want），${attempt} 次"; sleep $((attempt*8)); attempt=$((attempt+1)); continue
      fi
      # 大块传输单场景 tar
      if ! $SSH "$HOST" "cat /tmp/_pull_$sid.tar; rm -f /tmp/_pull_$sid.tar" > "$tarf.part" 2>/dev/null; then
        rm -f "$tarf.part"; sleep $((attempt*8)); attempt=$((attempt+1)); continue
      fi
      local got; got=$(stat -c%s "$tarf.part" 2>/dev/null || echo 0)
      if [ "$got" != "$want" ]; then
        log "  ↻ $sid 大小不符 $got != $want，重传"; rm -f "$tarf.part"; sleep $((attempt*8)); attempt=$((attempt+1)); continue
      fi
      mv "$tarf.part" "$tarf"
    fi
    # 解包到 tmp 再改名，防残包被当完整
    rm -rf "$tmp"; mkdir -p "$tmp"
    if tar -xf "$tarf" -C "$tmp" 2>/dev/null \
       && [ -f "$tmp/$sid/opencv_cameras.json" ] && [ -d "$tmp/$sid/images_8" ] \
       && [ "$(find "$tmp/$sid/images_8" -name '*.png' | wc -l)" -gt 0 ]; then
      rm -rf "$dst"; mv "$tmp/$sid" "$dst"; rm -rf "$tmp"; rm -f "$tarf"
      return 0
    fi
    log "  ↻ $sid 解包校验失败，重来"; rm -rf "$tmp" "$tarf"; sleep $((attempt*8)); attempt=$((attempt+1))
  done
  rm -rf "$tmp"; return 1
}

OK=0; FAIL=0; SKIP=0; BAD=""
i=0
for sid in $IDS; do
  i=$((i+1))
  if [ -f "$D_SCENES/$sid/opencv_cameras.json" ] && [ -d "$D_SCENES/$sid/images_8" ]; then
    SKIP=$((SKIP+1)); printf "\r[%2d/%2d] ⏭️  %s" "$i" "$TOTAL" "${sid:0:10}"; continue
  fi
  printf "\r[%2d/%2d] ⬇️  %s ..." "$i" "$TOTAL" "${sid:0:10}"
  if pull_block "$sid"; then OK=$((OK+1)); else FAIL=$((FAIL+1)); BAD="$BAD $sid"; fi
done
echo
GOT=$(find "$D_SCENES" -maxdepth 2 -name opencv_cameras.json | wc -l)
log "新拉 $OK / 跳过 $SKIP / 失败 $FAIL | 就位 $GOT/$TOTAL"
[ "$FAIL" -eq 0 ] || { echo "失败:$BAD" >&2; exit 1; }

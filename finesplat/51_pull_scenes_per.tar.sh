#!/usr/bin/env bash
# 51 号：拉 monitor31 场景（每场景一个 tar，单场景单连接，带重试）。
#
# 与 47 号的区别：47 把 31 个场景打成一条长流，长流在 33% 丢包下会被重置（实测
# 1 小时中断）。本脚本每场景独立连接，断只断一个场景。tar 本身是压缩包，单个
# 场景通常 20~130MB，单连接可承受。
#
# 幂等：已就位的场景跳过，重跑即续传。
set -uo pipefail
HOST="${H100_HOST:-h100}"
SSH_KEY="${SSH_KEY:-/home/velvet/.ssh/id_ed25519_h100}"
R_SCENES="${R_SCENES:-/data/sata/00950754/dl3dv/dl3dv_480_fs/test}"
R_LIST="${R_LIST:-/data/00950754/code/media_code/finesplat/monitor31_scenes.txt}"
D_SCENES="${D_SCENES:-/home/velvet/datasets/dl3dv_480_fs/test}"
RETRIES="${RETRIES:-6}"

SSH="ssh -i $SSH_KEY -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o Compression=no"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

mkdir -p "$D_SCENES"
IDS=$($SSH "$HOST" "cat $R_LIST" | tr -d '\r')
TOTAL=$(echo "$IDS" | wc -l)
log "清单 $TOTAL 项"

pull_one() {
  local sid="$1"
  local dst="$D_SCENES/$sid"
  local tmp="$D_SCENES/.tmp_$sid"
  [ -f "$dst/opencv_cameras.json" ] && [ -d "$dst/images_8" ] && return 0
  local a=1
  while [ "$a" -le "$RETRIES" ]; do
    rm -rf "$tmp"; mkdir -p "$tmp"
    if $SSH "$HOST" "cd $R_SCENES && tar -cf - $sid/opencv_cameras.json $sid/images_8 2>/dev/null" \
         | tar -xf - -C "$tmp" 2>/dev/null; then
      if [ -f "$tmp/$sid/opencv_cameras.json" ] && [ -d "$tmp/$sid/images_8" ] \
         && [ "$(find "$tmp/$sid/images_8" -name '*.png' 2>/dev/null | wc -l)" -gt 0 ]; then
        rm -rf "$dst"; mv "$tmp/$sid" "$dst"; rm -rf "$tmp"
        return 0
      fi
    fi
    rm -rf "$tmp"
    log "  ↻ ${sid:0:10} 第 $a/$RETRIES 次"
    sleep $((a*3)); a=$((a+1))
  done
  return 1
}

OK=0; SKIP=0; FAIL=0; BAD=""
i=0
for sid in $IDS; do
  i=$((i+1))
  if [ -f "$D_SCENES/$sid/opencv_cameras.json" ] && [ -d "$D_SCENES/$sid/images_8" ]; then
    SKIP=$((SKIP+1)); printf "\r[%2d/%2d] ⏭️  %s" "$i" "$TOTAL" "${sid:0:10}"; continue
  fi
  printf "\r[%2d/%2d] ⬇️  %s ..." "$i" "$TOTAL" "${sid:0:10}"
  if pull_one "$sid"; then OK=$((OK+1)); else FAIL=$((FAIL+1)); BAD="$BAD $sid"; fi
done
echo
GOT=$(find "$D_SCENES" -maxdepth 2 -name opencv_cameras.json 2>/dev/null | wc -l)
log "新拉 $OK / 跳过 $SKIP / 失败 $FAIL | 就位 $GOT/$TOTAL"
[ "$FAIL" -eq 0 ] || { echo "失败:$BAD" >&2; exit 1; }

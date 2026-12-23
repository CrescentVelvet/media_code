#!/usr/bin/env bash
# 74 号：把本机 D 盘的 E8-1-A1 50K 权重（E6-2-A2 的暖启起点）传到蓝区 H100 **SSD**。
#
# 在 WSL 里跑（Windows 侧没有 rsync）：
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/74_e8a1_ckpt_upload.sh            # 传输（断点续传）
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/74_e8a1_ckpt_upload.sh --verify   # 只做 sha256 对拍
#
# 源（本机，4.11 GB）：
#   /mnt/d/dataset/测试数据/前馈重建训练结果/E8-1-A1-ABLATION_768_P8_GPP16/stage1_768b_p8g16_step_0050000.pt
# 落点（SSD，权重进 SSD 的约定）：
#   /data/00950754/model/exp448/e8_1_a1_50k/stage1_768b_p8g16_step_0050000.pt  + .sha256
#
# 与 57 号同款纪律：rsync --partial --append-verify 断点续传；传完两端 sha256 必须一致，否则退出码 6。
set -uo pipefail

HOST="${H100_HOST:-69.48.159.15}"; USER_NAME="${H100_USER:-00950754}"; PORT="${H100_PORT:-22}"
SRC="${SRC:-/mnt/d/dataset/测试数据/前馈重建训练结果/E8-1-A1-ABLATION_768_P8_GPP16/stage1_768b_p8g16_step_0050000.pt}"
DEST_DIR="${DEST_DIR:-/data/00950754/model/exp448/e8_1_a1_50k}"
BASENAME="$(basename "$SRC")"
WIN_KEY="/mnt/c/Users/wangyufeng/.ssh/id_ed25519_h100"; WSL_KEY="$HOME/.ssh/id_ed25519_h100"
VERIFY_ONLY=0; [ "${1:-}" = "--verify" ] && VERIFY_ONLY=1

log() { echo "[$(date '+%F %T')] $*"; }
die() { log "❌ $*"; exit "${2:-1}"; }

[ -f "$SRC" ] || die "缺源文件: $SRC" 2
if [ ! -f "$WSL_KEY" ]; then
    [ -f "$WIN_KEY" ] || die "找不到 ssh 私钥: $WSL_KEY / $WIN_KEY" 2
    mkdir -p "$(dirname "$WSL_KEY")"; cp "$WIN_KEY" "$WSL_KEY"; chmod 600 "$WSL_KEY"
    log "已从 Windows 侧复制私钥 → $WSL_KEY"
fi
SSH_CMD="ssh -p $PORT -i $WSL_KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25"
RSYNC_SSH="ssh -p $PORT -i $WSL_KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25"

SIZE=$(stat -c %s "$SRC")
log "源: $SRC ($SIZE B ≈ $(awk -v s=$SIZE 'BEGIN{printf "%.2f", s/1073741824}') GiB)"
log "落点: $USER_NAME@$HOST:$DEST_DIR/$BASENAME"
$SSH_CMD "$USER_NAME@$HOST" "mkdir -p '$DEST_DIR' && df -h /data/00950754 | tail -1" || die "远端 mkdir 失败" 3
REMOTE_SIZE=$($SSH_CMD "$USER_NAME@$HOST" "stat -c %s '$DEST_DIR/$BASENAME' 2>/dev/null || echo 0")
log "远端已有: $REMOTE_SIZE B"

if [ "$VERIFY_ONLY" = "0" ] && [ "$REMOTE_SIZE" != "$SIZE" ]; then
    T0=$(date +%s)
    # VPN 链路约 1 MB/s 且会掉线（12-23 实测 76 MB 后 ssh 255），必须带退避重试；--append-verify 续传
    RETRIES="${RETRIES:-40}"; BACKOFF="${BACKOFF:-20}"
    for attempt in $(seq 1 "$RETRIES"); do
        log "🚀 rsync 第 $attempt 次（断点续传）"
        rsync -a --partial --append-verify --info=progress2 -e "$RSYNC_SSH" "$SRC" "$USER_NAME@$HOST:$DEST_DIR/" \
            2>&1 | tr '\r' '\n' | awk 'NR%60==0 || /to-check/' | sed 's/^/    /'
        RC=${PIPESTATUS[0]}
        [ "$RC" = "0" ] && break
        log "⚠️ rsync 退出码 $RC，${BACKOFF}s 后重试（已传部分保留在远端）"
        sleep "$BACKOFF"
    done
    [ "$RC" = "0" ] || die "rsync 重试 $RETRIES 次仍失败，已传部分保留在远端，重跑本脚本续传" 4
    RC_S=$REMOTE_SIZE; [ "$RC_S" = "0" ] && RC_S=$SIZE
    EL=$(( $(date +%s) - T0 )); log "⏱ 传输耗时 ${EL}s，均速 $(awk -v b=$((SIZE-RC_S)) -v t=$EL 'BEGIN{if(t>0) printf "%.1f", b/t/1048576; else print "na"}') MB/s"
fi

log "🔍 本地 sha256 …"; LOCAL_SHA=$(sha256sum "$SRC" | cut -d' ' -f1)
log "🔍 远端 sha256 …"; REMOTE_SHA=$($SSH_CMD "$USER_NAME@$HOST" "sha256sum '$DEST_DIR/$BASENAME'" | cut -d' ' -f1)
echo "$LOCAL_SHA  $BASENAME" > "$(dirname "$SRC")/$BASENAME.sha256"
$SSH_CMD "$USER_NAME@$HOST" "echo '$LOCAL_SHA  $BASENAME' > '$DEST_DIR/$BASENAME.sha256'"
log "   local : $LOCAL_SHA"
log "   remote: $REMOTE_SHA"
[ "$LOCAL_SHA" = "$REMOTE_SHA" ] || die "sha256 不一致，传坏或传错" 6
log "🎉 一致：$DEST_DIR/$BASENAME（$(awk -v s=$SIZE 'BEGIN{printf "%.2f", s/1073741824}') GiB）"

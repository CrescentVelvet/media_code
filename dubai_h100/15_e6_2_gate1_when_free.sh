#!/usr/bin/env bash
# 15 号（可选）：等到有 ≥1 卡空闲的节点时再提交 14 号闸门 1（见 _env.sh free_gpu_max）。
# 2026-12-25 作业 FAILED 事件已由管理员定位为账号未绑定文件系统并修复；不想频繁提交时可直接 sbatch 14 号。
# 用法（后台）：DUBAI_DIR=<仓>/dubai_h100 E6_2_STAGE=A2 nohup bash dubai_h100/15_e6_2_gate1_when_free.sh >/dev/null 2>&1 &
set -o pipefail
DUBAI_DIR="${DUBAI_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_DIR="${DUBAI_MC:-$(dirname "$DUBAI_DIR")}"
source "$DUBAI_DIR/_env.sh"
export DUBAI_DIR DUBAI_MC="$REPO_DIR"
STAGE="${E6_2_STAGE:-A2}"
ST="$E6_2_BASE/logs/gate1_${STAGE}_status.txt"
mkdir -p "$E6_2_BASE/logs"
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
log "GATE1_WAIT_START stage=$STAGE"
while [ "$(free_gpu_max)" -lt 1 ]; do sleep 60; done
log "GATE1_FREE 最大单节点空闲 GPU=$(free_gpu_max)，提交 14 号"
J=$(cd "$E6_2_BASE/logs" && sbatch --job-name="e6_2_${STAGE}_gate1" --export=ALL "$DUBAI_DIR/14_e6_2_gate1_job.bash" 2>&1) \
    && log "GATE1_SUBMITTED $J" || log "GATE1_SUBMIT_FAIL $J"
sleep 90
if squeue -h -o '%j' | grep -q "e6_2_${STAGE}_gate1"; then log "GATE1_RUNNING/STARTED"; else log "GATE1_VANISHED 作业未能在 90 s 内启动（被清？），重新等待"; exec bash "$0"; fi

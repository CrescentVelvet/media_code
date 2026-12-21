#!/usr/bin/env bash
# 65 号：Slurm 不可用时（`sbatch` 报 DNS SRV / Could not establish a configuration source），
# 在本 GPU 节点上**直接**以 nohup 跑 61 / 62 / 63 号。脚本本体不改：它们对 $SLURM_JOB_ID 都有
# `:-manual` 兜底，日志统一落 $E8_BASE/logs/direct_<stage>_<时间>.log。
#
# 用法（节点上；环境变量与 sbatch --export=ALL 同一套）：
#   bash canada_h100/65_e8_direct.sh gate     # 61 号（CPU）
#   E8_SMOKE_BATCH=1 bash canada_h100/65_e8_direct.sh smoke   # 62 号（8 卡）
#   bash canada_h100/65_e8_direct.sh formal   # 63 号（8 卡；E8_DIRECT=1 → 超时/中断用 nohup 自动续跑）
# 看进度：tail -f /data/sata/00950754/stage1_e8/logs/direct_<stage>_*.log；停：pkill -f 13_exp448_train.py
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${E8_BASE:-/data/sata/00950754/stage1_e8}"
mkdir -p "$BASE/logs"
case "${1:-}" in
    gate)   JOB=61_e8_gate_job.bash ;;
    smoke)  JOB=62_e8_smoke_job.bash ;;
    formal) JOB=63_e8_formal_job.bash ;;
    *) echo "用法: $0 gate|smoke|formal"; exit 1 ;;
esac
for v in E8_E3_CKPT E8_DATA_LIST E8_TEST_LIST E8_INIT_CKPT E8_SMOKE_BATCH E8_BATCH E8_RESUME E8_REPO_2X E8_PY; do
    [ -n "${!v:-}" ] && export "$v" || true
done
export E8_DIRECT=1
LOG="$BASE/logs/direct_${1}_$(date +%Y%m%d_%H%M%S).log"
echo "🚀 直跑 $JOB → $LOG"
echo "   E8_DATA_LIST=${E8_DATA_LIST:-（未设）}  E8_INIT_CKPT=${E8_INIT_CKPT:-（默认 61 产物）}"
nohup bash "$SCRIPT_DIR/$JOB" > "$LOG" 2>&1 &
echo "   pid $!  （已脱离会话；退出 ssh 不影响）"

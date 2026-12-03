#!/usr/bin/env bash
# 57 号：按顺序拉全部 5 份精简 ckpt，拉完一份立刻评测一份（补全曲线）。
#
# 顺序：10K → 12K → 15K → 20K（5K 已就位）。12K 提前因为它是历史对拍基准，
# 拿到即可验证与服务器 14.628 是否一致；20K 是最新进度。
#
# 每份流程：分片并行拉 → sha256 对拍 → 31 场景评测 → 记录数字。
# 幂等：已就位的 ckpt 跳过下载；已有评测报告的 ckpt 可跳过评测（--no-eval）。
#
# 用法：
#   wsl -d Ubuntu2404 -- bash .../57_pull_and_eval_all.sh            # 全流程
#   ... --no-eval        # 只拉不评
#   ... --only 12000     # 只处理某一份
set -uo pipefail
HOST="${H100_HOST:-h100}"
R_CKPT="${R_CKPT:-/data/sata/00950754/stage1_formal/ckpt_1a_ema}"
D_CKPT="${D_CKPT:-/home/velvet/ckpt/stage1_1a_ema}"
PULL=/mnt/c/code/media_code/finesplat/50_pull_small_pieces.sh
EVAL=/mnt/c/code/media_code/finesplat/55_eval_local_31.sh
PY=/home/velvet/miniconda3/envs/mvp/bin/python
EXPECT_SIZE=1531859806

DO_EVAL=1
ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-eval) DO_EVAL=0; shift ;;
    --only)    ONLY="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *)         echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

log() { echo "[$(date '+%H:%M:%S')] $*"; }
mkdir -p "$D_CKPT"

# 顺序：12K 先（对拍基准），再 10K/15K/20K
STEPS="12000 10000 15000 20000"
[ -n "$ONLY" ] && STEPS="$ONLY"

for s in $STEPS; do
  name=$(printf "ckpt_%016d_ema.pt" "$s")
  dst="$D_CKPT/$name"
  if [ -f "$dst" ] && [ "$(stat -c%s "$dst" 2>/dev/null)" = "$EXPECT_SIZE" ]; then
    log "⏭️  $name 已就位"
  else
    log "===== 拉取 $name ====="
    REMOTE="$R_CKPT/$name" DEST_DIR="$D_CKPT" PIECE_MB=4 JOBS=16 RETRIES=12 \
      bash "$PULL" || { log "❌ $name 拉取未完成，稍后重跑续传"; continue; }
  fi

  if [ "$DO_EVAL" = "1" ]; then
    log "===== 评测 $name ====="
    CKPT="$dst" LABEL="ckpt_${s}_ema" bash "$EVAL" 2>&1 | tail -22
  fi
done

log "===== 汇总 ====="
ls -la "$D_CKPT"/*.pt 2>/dev/null

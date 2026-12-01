#!/usr/bin/env bash
# stage1ab_launch.sh —— FineSplat Stage-1 1-a/1-b 段启动器（MVP 仓内运行）
#
# 训练语义 100% 使用 MVP 仓官方 train_stage3.py（桶化训练循环：动态桶 sampler +
# EMA + cosine 调度 + 周期 ckpt），本脚本只负责：
#   1. 进入 MVP 仓根目录（train_stage3.py 以仓根为 cwd，data_path/api_key_path
#      均为仓内相对路径）；
#   2. wandb 离线（服务器无 API key；setup.init_wandb_and_backup 强制要求 key 文件，
#      stage1ab_setup.py 已生成占位 key，WANDB_MODE=offline 保证不联网）；
#   3. torchrun 拉起 train_stage3.py。
#
# 用法：
#   source <conda env activate>        # 由调用方（sbatch 包装/手动）先激活 mvp env
#   stage1ab_launch.sh <config.yaml> [额外 torchrun 参数...]
# 环境变量：MVP_ROOT（必填）、NPROC（默认 8，对齐官方 8 卡）
set -eo pipefail

CONFIG="${1:?用法: stage1ab_launch.sh <config.yaml> [torchrun 额外参数...]}"
shift || true
MVP_ROOT="${MVP_ROOT:?请设置 MVP_ROOT（MVP 仓工作副本根目录）}"
NPROC="${NPROC:-8}"

cd "$MVP_ROOT"
export WANDB_MODE=offline
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

echo "=== Stage-1 a/b launch ==="
echo "MVP_ROOT=$MVP_ROOT  CONFIG=$CONFIG  NPROC=$NPROC  HOST=$(hostname)"
python -c "import torch, gsplat; print('torch', torch.__version__, '| gsplat', gsplat.__version__, '| gpus', torch.cuda.device_count())"

exec torchrun --nproc_per_node "$NPROC" --master_port "${MASTER_PORT:-29611}" \
  train_stage3.py --config "$CONFIG" "$@"

#!/usr/bin/env bash
# 12a_sa_train_noslurm.sh —— 无 Slurm 的真实训练入口（直接 torchrun）
#
# 仅在管理员允许直接运行训练的节点使用。不提交作业、不后台保活、不自动重启。
#   ./12a_sa_train_noslurm.sh --gpus 0,1,2,3,4,5,6,7 --iters 250000 --dry-run
#   ./12a_sa_train_noslurm.sh --gpus 0,1,2,3,4,5,6,7 --iters 250000
#   ./12a_sa_train_noslurm.sh --gpus 0 --iters 100 --ckpt-every 100
#   ./12a_sa_train_noslurm.sh --rundir /path/to/run --resume
#
# Python 启动器负责参数检查、torchrun 和日志；训练主体只有 10_sa_train.py 一份。
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "🚀 SplatAnything 无 Slurm 训练"
echo "  📁 入口: $SCRIPT_DIR/12a_sa_train_noslurm.py"
echo "  🎮 模式: 直接 torchrun（不调用 Slurm）"
echo "  ⚠️ 请确认当前节点允许直接运行训练；Ctrl-C 收尾"
exec python3 "$SCRIPT_DIR/12a_sa_train_noslurm.py" "$@"

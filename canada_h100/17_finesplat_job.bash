#!/usr/bin/env bash
# 17_finesplat_job.bash — FineSplat 训练的 Slurm 作业本体（由 17_finesplat_train.sh 提交，别直接 sbatch）
#
# 训练主体 = 算法目录的 finesplat/22_train.sh（本目录只做集群薄壳，不复制训练代码）。
# env 由入口透传：FS_PHASE / FS_NPROC / FS_STEPS / FS_RUN / FS_SMOKE / TRAIN_EXPERIMENTS
set -eo pipefail   # ⚠️ 不要 -u（conda activate-gcc 引用未定义 SYS_SYSROOT）

#SBATCH -J fs_train
#SBATCH -p h100a011
#SBATCH --gres=gpu:8
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH --time=168:00:00
#SBATCH -o /data/00950754/logs/%x_%j.out

MY_ROOT=/data/00950754
source "$MY_ROOT/envs/activate_finesplat.sh"

FS_DIR="$MY_ROOT/code/media_code/finesplat"
[ -d "$FS_DIR" ] || { echo "❌ 缺 $FS_DIR，先 git pull"; exit 1; }

export PHASE="${FS_PHASE:-stage2}"
export NPROC="${FS_NPROC:-8}"
export RUN_NAME="${FS_RUN:-finesplat_dl3dv_${FS_PHASE:-stage2}}"
# ⚠️ set -e 下 `[ cond ] && cmd` cond 为假返回 1 会直接终止脚本，必须用 if
if [ -n "${FS_STEPS:-}" ]; then export STEPS="$FS_STEPS"; fi
if [ "${FS_SMOKE:-0}" = "1" ]; then export SMOKE=1; fi
# ckpt 落点重定向到 sata（/data 只剩 ~700G；e2e 全量 ckpt 22.5GB/次）。
# 官方 train_out_dir() 原生读 train.out_dir（eval_paths.py:85），布局不变。
export TRAIN_EXPERIMENTS="${TRAIN_EXPERIMENTS:-/data/sata/00950754/finesplat/analysis}"
# 自我留档：2026-12-01 冒烟 FAILED(1:0) 且 slurm -o 产物被集群机制清掉、sacct 也查不到，
# 教训 → 无论 -o 是否幸存，都把 stdout/stderr tee 一份到 sata 自己的 logs 目录
FS_SELFLOG="$TRAIN_EXPERIMENTS/logs/fs_${SLURM_JOB_ID:-local}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$(dirname "$FS_SELFLOG")"
exec > >(tee -a "$FS_SELFLOG") 2>&1
echo "📝 self-log: $FS_SELFLOG"
# DL3DV 转换数据根（23_prepare_dl3dv.py 默认 --out）：不 export 的话 22_train.sh
# 会退回 $HOME/datasets/finesplat_human_tr 自有数据
export FINESPLAT_TRAIN_DATA="${FS_TRAIN_DATA:-/data/sata/00950754/dl3dv/dl3dv_480_fs}"

echo "=== FS job $SLURM_JOB_ID on $(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
echo "PHASE=$PHASE NPROC=$NPROC RUN=$RUN_NAME SMOKE=${SMOKE:-0} steps=${STEPS:-<配置默认>}"
echo "DATA=$FINESPLAT_TRAIN_DATA OUT=$TRAIN_EXPERIMENTS"
echo "========================================="

cd "$FS_DIR"
bash 22_train.sh

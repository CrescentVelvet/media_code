#!/usr/bin/env bash
# 17_finesplat_job.bash — FineSplat 训练的 Slurm 作业本体（由 17_finesplat_train.sh 提交，别直接 sbatch）
#
# 训练主体 = 算法目录的 finesplat/22_train.sh（本目录只做集群薄壳，不复制训练代码）。
# env 由入口透传：FS_PHASE / FS_NPROC / FS_STEPS / FS_RUN / FS_SMOKE / TRAIN_EXPERIMENTS
#SBATCH -J fs_train
#SBATCH -p h100a011
#SBATCH --gres=gpu:8
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH --time=168:00:00
#SBATCH -o /data/00950754/logs/%x_%j.out

# Slurm 遇到第一条 shell 命令后停止解析 #SBATCH，set 必须放在指令块后。
set -o pipefail

MY_ROOT=/data/00950754
source "$MY_ROOT/envs/activate_finesplat.sh" || { echo "❌ FineSplat 环境激活失败" >&2; exit 1; }

FS_DIR="$MY_ROOT/code/media_code/finesplat"
[ -d "$FS_DIR" ] || { echo "❌ 缺 $FS_DIR，先 git pull"; exit 1; }

export PHASE="${FS_PHASE:-stage2}"
export NPROC="${FS_NPROC:-8}"
export RUN_NAME="${FS_RUN:-finesplat_dl3dv_${FS_PHASE:-stage2}}"
if [ -n "${FS_STEPS:-}" ]; then export STEPS="$FS_STEPS"; fi
if [ "${FS_SMOKE:-0}" = "1" ]; then export SMOKE=1; fi
# ckpt 落点重定向到 sata（/data 只剩 ~700G；e2e 全量 ckpt 22.5GB/次）。
# 官方 train_out_dir() 原生读 train.out_dir（eval_paths.py:85），布局不变。
export TRAIN_EXPERIMENTS="${TRAIN_EXPERIMENTS:-/data/sata/00950754/finesplat/analysis}"
# 自我留档：早期 #SBATCH 位于 set 后，-o 没生效，不能据此认定集群删日志。
# 仍保留 sata 副本，便于按作业号定位 stdout/stderr。
FS_SELFLOG="$TRAIN_EXPERIMENTS/logs/fs_${SLURM_JOB_ID:-local}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$(dirname "$FS_SELFLOG")" || { echo "❌ 无法创建日志目录" >&2; exit 1; }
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

# gsplat 1.5.3 wheel 不带预编译 .so，第一次光栅化才 lazy JIT。torchrun 多 rank
# 会并发进同一条 cpp_extension 编译路径、互删重建 build 目录 → 编译中的 rank
# cwd 消失，报 "getcwd() failed" + nvcc 写不出 ProjectionEWA3DGSPacked.cuda.o.d
# （2026-12-01 冒烟 201392679 实测，09:17 起 09:18 挂）。
# 修：开跑前单进程先 import _C 触发一次编译并落缓存（首编约 5~15 分钟，计入 WALL）。
echo "🔧 gsplat CUDA 扩展预热编译（单进程，防多 rank 并发 JIT 互踩）"
python - <<'PY' || exit 1
import sys
try:
    from gsplat.cuda._backend import _C
    if _C is None:
        raise RuntimeError("gsplat CUDA 后端未加载")
    print("✅ gsplat _C 就绪（缓存命中）")
except Exception as e:
    print(f"⚠️ 首编失败: {e}", file=sys.stderr)
    # 上次多 rank 并发 JIT 可能留了残锁/半编目录，清掉重试一次
    import importlib.util, os, shutil
    spec = importlib.util.find_spec("gsplat")
    if spec and spec.submodule_search_locations:
        bd = os.path.join(list(spec.submodule_search_locations)[0], "cuda", "build")
        if os.path.isdir(bd):
            shutil.rmtree(bd)
            print(f"🗑️ 已清残编目录 {bd}", file=sys.stderr)
    from gsplat.cuda._backend import _C
    if _C is None:
        raise RuntimeError("重试后 gsplat CUDA 后端仍未加载")
    print("✅ gsplat _C 就绪（重编成功）")
PY

cd "$FS_DIR" || exit 1
bash 22_train.sh

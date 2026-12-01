#!/bin/bash
#SBATCH -J fs_s1_verify
#SBATCH -p h100a011
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH -o /data/00950754/output/stage1_speedtest/logs/verify_%j.out

# FineSplat Stage-1 复审收尾验收（依赖 18 号测速作业释放 GPU 后运行）：
#   V1. 1-c 内参梯度检查（twoxplat env，QitaoZhao gsplat fork）
#   V2. 1-b 断点恢复等价性对照（mvp env，含 EMA/optimizer/scheduler 恢复与终止退出）
#
# 用法：
#   sbatch --dependency=afterany:<测速jobid> 19_stage1_verify_job.bash
set -o pipefail

BASE=/data/00950754/output/stage1_speedtest
FS=/data/00950754/code/media_code/finesplat
mkdir -p "$BASE/verify"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"

echo "===== V1: 1-c intrinsic gradient check ====="
source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/twoxplat
cd /data/00950754/repos/2Xplat
TORCH_CUDA_ARCH_LIST="9.0" /data/00950754/envs/twoxplat/bin/python \
    "$FS/test_stage1c_intrinsic_grad.py" --xplat-root /data/00950754/repos/2Xplat \
    > "$BASE/verify/v1_intrinsic_grad.log" 2>&1
echo "V1_EXIT=$?"
tail -15 "$BASE/verify/v1_intrinsic_grad.log"
conda deactivate

echo "===== V2: 1-b resume equivalence ====="
conda activate /data/00950754/envs/mvp
PYBIN=/data/00950754/envs/mvp/bin/python bash "$FS/stage1b_resume_equiv.sh" \
    /data/00950754/repos/MVP \
    /data/00950754/code/media_code/finesplat/configs/stage1/app_backbone_finetune.server.yaml \
    "$BASE/verify/resume_equiv" > "$BASE/verify/v2_resume_equiv.log" 2>&1
echo "V2_EXIT=$?"
tail -25 "$BASE/verify/v2_resume_equiv.log"
conda deactivate

echo "VERIFY_DONE $(date -Is)"

#!/bin/bash
#SBATCH -J da3_memprobe
#SBATCH -p h100a011
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -o /data/00950754/output/stage1_retest_1c/logs/%x_%j.out

# 22_da3_memprobe_job.bash —— DA3-giant 显存解剖探针（1-c OOM 定位证据）
set -eo pipefail
cd /data/00950754/repos/2Xplat
PYTHONPATH=/data/00950754/repos/2Xplat \
    /data/00950754/envs/twoxplat/bin/python /data/00950754/code/media_code/finesplat/probe_da3_memory.py
echo "PROBE_DONE $(date -Is)"

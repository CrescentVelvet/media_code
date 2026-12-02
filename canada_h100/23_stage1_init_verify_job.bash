#!/bin/bash
#SBATCH --job-name=stage1_init_verify
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=/data/00950754/output/stage1_speedtest/logs/sbatch_%j.out

# 初始化与模型验收（执行计划关）：官方 stage1_224res.pt strict 对拍 +
# 1-b→c 直通 + DA3 非空 + ckpt_1a 结构。单卡即可（只加载权重，不训练）。
set -o pipefail
cd /data/00950754/repos/2Xplat
/data/00950754/envs/twoxplat/bin/python /data/00950754/code/media_code/finesplat/verify_stage1_init.py \
    --repo /data/00950754/repos/2Xplat \
    --yaml /data/00950754/output/stage1_retest_1c/yaml/1c_kept_full.yaml \
    --official-ckpt /data/00950754/model/finesplat/train/stage1_224res.pt \
    --ckpt-1-b /data/00950754/output/stage1_speedtest/ckpt_1b/ckpt_0000000000000140.pt \
    --ckpt-1-a /data/00950754/output/stage1_speedtest/ckpt_1a/ckpt_0000000000000180.pt \
    --da3 /data/00950754/weights/da3_giant.safetensors \
    --out /data/00950754/output/stage1_speedtest/verify/init_verify_report.json
rc=$?
echo "VERIFY_EXIT=$rc"
exit $rc

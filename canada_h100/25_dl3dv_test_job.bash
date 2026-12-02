#!/bin/bash
#SBATCH --job-name=dl3dv_test_conv
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/data/00950754/logs/dl3dv_test_%j.out
# 25 号：官方 test 140 场景转换（评测闭环数据前提）
#   23 号脚本 --subset test 落点 /data/sata/00950754/dl3dv/dl3dv_480_fs/test/
#   不动 train_scenes.txt；结束打印 test 就绪/缺口清单
#   dry 预检（2026-12-02）：140 zip 命中、134 ok、6 fail（5 无 transforms.json、1 缺 319 png，上游缺失）
set -u
PROT=/data/00950754/output/eval_prototype
mkdir -p "$PROT" /data/00950754/logs
# PROT 若已有新脚本（scp 上传）则不覆盖；否则从仓库代码目录取
[ -f "$PROT/23_prepare_dl3dv.py" ] || cp /data/00950754/code/media_code/finesplat/23_prepare_dl3dv.py "$PROT/"
/data/00950754/envs/finesplat/bin/python "$PROT/23_prepare_dl3dv.py" \
  --scenes-file /data/00950754/repos/FineSplat/src/data/DL3DV/test_scenes.txt \
  --volumes 1K,2K,3K,4K,5K,6K,7K,8K,9K,10K,11K \
  --subset test --workers 16
echo "CONVERT_EXIT=$?"

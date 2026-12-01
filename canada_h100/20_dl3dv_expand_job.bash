#!/bin/bash
#SBATCH -J dl3dv_expand
#SBATCH -p h100a011
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o /data/00950754/logs/%x_%j.out

# 20_dl3dv_expand_job.bash —— DL3DV 2915→10350 扩转薄壳（2026-12-02 执行计划数据关）
# 转换主体在 finesplat/23_prepare_dl3dv.py（本壳只做提交与清单重建）。
# dry-run 已确认：10350 zip 全匹配，待转 7431 + 已转 2916，3 个上游残缺 zip
# （5dcbbc14…/dbe5cf54…/df6d30b8… png missing，无法补齐，见作业日志与 diff manifest）。
set -eo pipefail

PY=/data/00950754/envs/finesplat/bin/python
FS=/data/00950754/code/media_code/finesplat
OUT=/data/sata/00950754/dl3dv/dl3dv_480_fs
OFFICIAL=/data/00950754/repos/FineSplat/src/data/DL3DV/train_scenes.txt

echo "== 扩转开始 $(date -Is) job=$SLURM_JOB_ID =="
"$PY" "$FS/23_prepare_dl3dv.py" \
    --src /data/sata/00950754/dl3dv/DL3DV-ALL-480P \
    --out "$OUT" \
    --scenes-file "$OFFICIAL" \
    --volumes 1K,2K,3K,4K,5K,6K,7K,8K,9K,10K,11K \
    --workers 16

echo "== 重建 MVP/2Xplat 数据清单 $(date -Is) =="
# MVP data_path 逐行 opencv_cameras.json 路径（其余部署步骤幂等重跑）
"$PY" "$FS/stage1ab_setup.py" --mvp-root /data/00950754/repos/MVP \
    --data-txt /data/00950754/repos/MVP/data/dl3dv_train.txt \
    --scene-json-list "$OUT/train_scenes.txt" \
    --scene-json-dir "$OUT/train"
# 2Xplat 同格式清单（= stage1c_setup install_data_list 语义）
cp /data/00950754/repos/MVP/data/dl3dv_train.txt \
   /data/00950754/repos/2Xplat/src/data/dl3dv_train.txt
wc -l /data/00950754/repos/MVP/data/dl3dv_train.txt "$OUT/train_scenes.txt"
echo "== 完成 $(date -Is) =="

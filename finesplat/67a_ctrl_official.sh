#!/usr/bin/env bash
# 67a 对照：官方权重跑进 67 号同一条管线，用来判定 19.35 dB 是模型水平还是管线 bug。
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code
CASES="/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2"

CASE="${CASE:-case1_nopose_recentered}"

cd "$MC/finesplat" || exit 1
echo "=== 官方权重对照：$CASE"
"$PY" 67a_ctrl_official_in_my_pipeline.py \
  --case-dir "$CASES/$CASE" --sh-degree "${SH:-1}" 2>&1 | tail -25
RC=${PIPESTATUS[0]}
echo "EXIT=$RC"
exit "$RC"

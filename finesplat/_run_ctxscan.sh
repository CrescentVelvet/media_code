#!/usr/bin/env bash
# 用法: bash _run_ctxscan.sh <ckpt_filename> <label> [limit] [counts]
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code

CK="$1"
LB="$2"
LIM="${3:-0}"
COUNTS="${4:-2,4,6}"
CKPT_DIR="${CKPT_DIR:-/mnt/d/output/model/finesplat}"

cd "$MC/finesplat" || exit 1
EXTRA=""
if [ "$LIM" -gt 0 ]; then EXTRA="--limit $LIM"; fi
"$PY" 58_ctx_scan.py \
  --repo /mnt/c/code/MVP \
  --fs-repo /home/velvet/repos/FineSplat \
  --config "$MC/finesplat/configs/stage1/app_backbone_pretrain.server.yaml" \
  --ckpt "$CKPT_DIR/$CK" \
  --data-root /home/velvet/datasets/dl3dv_480_fs \
  --scene-set monitor31 --ctx-counts "$COUNTS" $EXTRA \
  --out-base /home/velvet/output/stage1_eval_local \
  --label "$LB" 2>&1 | grep -avE "Input image size|LPIPS|Loading model|Setting up"
echo "CTXSCAN_EXIT=${PIPESTATUS[0]}"

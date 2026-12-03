#!/usr/bin/env bash
# 本机完整 31 场景评测（strict）
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code
CKPT="${CKPT:-/home/velvet/ckpt/stage1_1a_ema/ckpt_0000000000005000_ema.pt}"
LABEL="${LABEL:-ckpt_5000_ema}"

cd "$MC/finesplat" || exit 1
echo "=== ckpt: $CKPT"
echo "=== label: $LABEL"
"$PY" evaluate_stage1_native.py \
  --repo /mnt/c/code/MVP \
  --fs-repo /home/velvet/repos/FineSplat \
  --config /mnt/c/code/media_code/finesplat/configs/stage1/app_backbone_pretrain.server.yaml \
  --ckpt "$CKPT" \
  --data-root /home/velvet/datasets/dl3dv_480_fs \
  --scene-set monitor31 --views 6 --strict \
  --out-base /home/velvet/output/stage1_eval_local \
  --label "$LABEL" 2>&1 | tail -45
echo "EVAL_EXIT=${PIPESTATUS[0]}"

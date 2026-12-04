#!/usr/bin/env bash
# 本机评测冒烟：2 场景 × 1 ckpt，验证整条链路能出数
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code

# 只跑本地已有的两个场景（避免 --strict 因为缺 29 个场景而直接失败）
SC=/tmp/local_scenes.txt
ls -d /home/velvet/datasets/dl3dv_480_fs/test/*/ 2>/dev/null \
  | xargs -n1 basename \
  | grep -v '^\.' \
  | grep -v '\.tmp$' > "$SC"
echo "=== 本地场景清单（$(wc -l < $SC) 项）"
cat "$SC" | sed 's/^/  /'

cd "$MC/finesplat" || exit 1
echo ""
echo "=== 开始评测（非 strict，2 场景子集）"
"$PY" evaluate_stage1_native.py \
  --repo /mnt/c/code/MVP \
  --fs-repo /home/velvet/repos/FineSplat \
  --config /mnt/c/code/media_code/finesplat/configs/stage1/app_backbone_pretrain.server.yaml \
  --ckpt /home/velvet/ckpt/stage1_1a_ema/ckpt_0000000000005000_ema.pt \
  --data-root /home/velvet/datasets/dl3dv_480_fs \
  --scene-set "$SC" --views 6 \
  --out-base /home/velvet/output/stage1_eval_local \
  --label ckpt_5000_ema 2>&1 | tail -30
echo "EVAL_EXIT=${PIPESTATUS[0]}"

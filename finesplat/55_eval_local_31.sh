#!/usr/bin/env bash
# 本机完整 31 场景评测（strict）
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code
CKPT="${CKPT:-/mnt/d/output/model/finesplat/ckpt_0000000000005000_ema.pt}"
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

# ⚠️ 必须把评测器的退出码传出去。原来只 echo "EVAL_EXIT=..."，
# 脚本自身始终 exit 0，导致 64 号里 `rc=$?` 永远是 0——评测失败也会继续
# 重画图表并报"校验通过"。2026-12-07 就因此把一份 corrupted 的 ckpt 当成功：
# report.json 里写着 status=failed、只有 1301 字节，页面却显示一切正常。
EVAL_RC=${PIPESTATUS[0]}
echo "EVAL_EXIT=$EVAL_RC"
exit "$EVAL_RC"

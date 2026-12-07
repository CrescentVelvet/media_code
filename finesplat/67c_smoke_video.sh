#!/usr/bin/env bash
# 67 号冒烟：单场景、每段 1 帧、224²，只验证链路能跑通 + 与评测 PNG 对拍。
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code
CASES="/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2"

CKPT="${CKPT:-/mnt/d/output/model/finesplat/ckpt_0000000000120000_ema.pt}"
EXPECT="${EXPECT:-5b91be72f2767449}"
CASE="${CASE:-case1_nopose_recentered}"
SHORT="${CASE%%_*}"
OUT="${OUT:-/mnt/d/output/results/finesplat_results/_smoke67/$SHORT}"

cd "$MC/finesplat" || exit 1
echo "=== ckpt: $CKPT"
echo "=== case: $CASE → $OUT"

"$PY" 67_render_stage1_video.py \
  --ckpt "$CKPT" \
  --case-dir "$CASES/$CASE" \
  --out "$OUT" \
  --size 224 --frames-per-seg 1 --fps 12 --bitrate 2M \
  --expect-sha256 "$EXPECT" \
  --ref-rendering "$CASES/$CASE/finesplat/s1_p/000001_$SHORT/rendering" 2>&1 | tail -40
RC=${PIPESTATUS[0]}
echo "EXIT=$RC"
exit "$RC"

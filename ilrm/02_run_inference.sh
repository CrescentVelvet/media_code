#!/usr/bin/env bash
# 02_run_inference.sh — 自有 capture 上跑 iLRM wide 分支前向（高斯 PLY + 留出视角渲染 + 指标）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

if [ -z "${CAP_DIR:-}" ]; then
    echo "❌ 需要 CAP_DIR（含 cameras.npz 与 images/）" >&2
    exit 1
fi
export CAP_DIR
export SCENE_NAME="${SCENE_NAME:-$(basename "$CAP_DIR")}"
export N_INPUT="${N_INPUT:-12}"
export CKPT="${CKPT:-$CKPT_DL3DV_16V}"
export OUT="${OUT:-$RESULTS_DIR/$SCENE_NAME}"
export RESIZE_H="${RESIZE_H:-544}"
export RESIZE_W="${RESIZE_W:-960}"
export CROP_MODE="${CROP_MODE:-anchor}"
export CROP_ANCHOR_Y="${CROP_ANCHOR_Y:-0.5}"
export FACE_BOX_JSON="${FACE_BOX_JSON:-$CAP_DIR/face_boxes.json}"
export SAVE_PLY="${SAVE_PLY:-1}"

echo "🚀 [02] iLRM 前向: $SCENE_NAME"
echo "  🖼️  capture : $CAP_DIR"
echo "  🏋️  ckpt    : $CKPT"
echo "  🎯 views    : input=$N_INPUT"
echo "  📐 crop     : $CROP_MODE anchor_y=$CROP_ANCHOR_Y  ${RESIZE_H}x${RESIZE_W}"
echo "  💾 output   : $OUT"

if [ ! -f "$CKPT" ]; then
    echo "❌ 权重不存在: $CKPT（先跑 01_download_models.sh）" >&2
    exit 1
fi

python "$SCRIPT_DIR/02_run_inference.py"
if [ $? -ne 0 ]; then
    echo "❌ FAILED" >&2
    exit 1
fi
echo "🎉 Done."

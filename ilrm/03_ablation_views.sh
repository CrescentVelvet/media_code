#!/usr/bin/env bash
# 03_ablation_views.sh — 同一采集上的对照：裁剪方式（中心裁切 / 直接拉伸）× 输入视图数
# 目的：把"域差距（近景人物 vs DL3DV 场景）"与"输入处理（竖图被裁掉 57% 视野）"分开
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

CAP="${CAP_DIR:?需要 CAP_DIR（含 cameras.npz + images/）}"
SCENE_PREFIX="${SCENE_PREFIX:-ablation}"
MODES="${MODES:-center stretch}"
VIEWS="${VIEWS:-12 15}"

for mode in $MODES; do
    for n in $VIEWS; do
        scene="${SCENE_PREFIX}_${n}v_${mode}"
        echo ""
        echo "======== $scene ========"
        CAP_DIR="$CAP" SCENE_NAME="$scene" N_INPUT="$n" CROP_MODE="$mode" \
            OUT="$RESULTS_DIR/$scene" python "$SCRIPT_DIR/02_run_inference.py" 2>&1 \
            | grep -E "PSNR|自洽|PLY|⚠️|❌"
    done
done
echo ""
echo "🎉 ablation done → $RESULTS_DIR"

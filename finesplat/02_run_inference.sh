#!/usr/bin/env bash
# 02_run_inference.sh — 自有图片目录 → FineSplat 前馈高斯（PLY + 渲染 + 指标）
#
# 默认位姿-free（DA3 预测位姿与内参）。target 缺省用 context 图自身，得到的是
# 「重渲染自一致」指标，不是新视角泛化；要用留出视角请给 TARGET_DIR。
#
# 三档可选（详见 build_run_config.py 头部）：
#   CAMERA_MODE   pred_pose_pred_intr（默认）| gt_pose_gt_intr | pred_pose_gt_intr
#   POSES_JSON    位姿已知时给 cameras.json（配 CAMERA_MODE=gt_pose_gt_intr）
#   STAGE2_STEPS  覆盖精修步数（官方 4；1/2 是消融点）
#   STAGE1_ONLY=1 只用 Stage 1（需 STAGE1_CKPT，见 09_make_stage1_ckpt.py）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

IMAGES_DIR="${IMAGES_DIR:?❌ 指定 IMAGES_DIR=/path/to/images}"
TARGET_DIR="${TARGET_DIR:-}"
SCENE_NAME="${SCENE_NAME:-$(basename "$(dirname "$IMAGES_DIR")")}"
NUM_VIEWS="${NUM_VIEWS:-6}"
NUM_TARGET="${NUM_TARGET:-0}"
POSE_OPT="${POSE_OPT:-0}"
EPA_STEPS="${EPA_STEPS:-200}"
RESIZE="${RESIZE:-224}"
CAMERA_MODE="${CAMERA_MODE:-pred_pose_pred_intr}"
POSES_JSON="${POSES_JSON:-}"
STAGE2_STEPS="${STAGE2_STEPS:-}"
STAGE1_ONLY="${STAGE1_ONLY:-0}"
STAGE1_CKPT="${STAGE1_CKPT:-}"

# 默认输出目录按口径命名，免得三档结果互相覆盖
if [ -z "${OUT_DIR:-}" ]; then
    case "$CAMERA_MODE" in
        gt_pose_gt_intr)  MODE_TAG="posed" ;;
        pred_pose_gt_intr) MODE_TAG="predpose_gtintr" ;;
        *)                MODE_TAG="unposed" ;;
    esac
    [ "$POSES_JSON" != "" ] && [ "$MODE_TAG" = "unposed" ] && MODE_TAG="posed"
    [ "$STAGE1_ONLY" = "1" ] && MODE_TAG="${MODE_TAG}_s1only"
    [ -n "$STAGE2_STEPS" ] && MODE_TAG="${MODE_TAG}_s${STAGE2_STEPS}"
    [ "$POSE_OPT" = "1" ] && MODE_TAG="${MODE_TAG}_epa"
    OUT_DIR="$RESULTS_DIR/$SCENE_NAME/$MODE_TAG"
fi

[ -d "$IMAGES_DIR" ] || { echo "❌ 图片目录不存在: $IMAGES_DIR" >&2; exit 1; }
[ -f "$WEIGHT_PATH" ] || { echo "❌ 缺权重 $WEIGHT_PATH，先跑 01_download_models.sh" >&2; exit 1; }
[ -f "$FINESPLAT_REPO/src/model/stage1.py" ] || { echo "❌ 缺官方仓 $FINESPLAT_REPO" >&2; exit 1; }
[ "$STAGE1_ONLY" = "1" ] && [ ! -f "$STAGE1_CKPT" ] && {
    echo "❌ STAGE1_ONLY=1 但 STAGE1_CKPT 不存在: $STAGE1_CKPT（先跑 09_make_stage1_ckpt.py）" >&2
    exit 1
}
mkdir -p "$OUT_DIR"

echo "🚀 [02] FineSplat 前馈重建"
echo "  📁 context: $IMAGES_DIR (${NUM_VIEWS}v)"
echo "  🎯 target : ${TARGET_DIR:-同 context（自一致）}"
echo "  🏋️ 权重   : ${STAGE1_CKPT:-$WEIGHT_PATH}$([ "$STAGE1_ONLY" = "1" ] && echo ' (Stage 1 only)')"
echo "  💾 输出   : $OUT_DIR"
echo "  🔧 camera_mode=$CAMERA_MODE  EPA=$POSE_OPT (${EPA_STEPS} 步)  resize=${RESIZE}"
echo "  🧩 stage2.num_steps=${STAGE2_STEPS:-官方默认(4)}${POSES_JSON:+  poses=$POSES_JSON}"

export FINESPLAT_REPO IMAGES_DIR TARGET_DIR SCENE_NAME NUM_VIEWS NUM_TARGET
export OUT_DIR WEIGHT_PATH RESIZE
export CAMERA_MODE POSES_JSON STAGE2_STEPS STAGE1_ONLY STAGE1_CKPT
export POSE_NOISE_DEG="${POSE_NOISE_DEG:-0}" POSE_NOISE_SEED="${POSE_NOISE_SEED:-0}"
export CFG_OUT="$OUT_DIR/run_config.yaml"
python "$SCRIPT_DIR/build_run_config.py" || exit 1
# EPA 步数是 inference.epa_steps，官方 yaml 默认 200；显式传一次以便调参可追溯
EPA_ARGS=()
[ "$POSE_OPT" = "1" ] && EPA_ARGS=("inference.epa_steps=$EPA_STEPS")

cd "$FINESPLAT_REPO" || exit 1
PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}" python -m src.commands.inference_finesplat \
    --config "$CFG_OUT" "${EPA_ARGS[@]}"
RC=$?
if [ $RC -ne 0 ]; then echo "❌ 推理失败 exit=$RC" >&2; exit $RC; fi

echo "🎉 Done: $OUT_DIR"
echo "   PLY     : $OUT_DIR/000001_$SCENE_NAME/point_cloud.ply"
echo "   相机    : $OUT_DIR/000001_$SCENE_NAME/cameras.json"
echo "   渲染    : $OUT_DIR/000001_$SCENE_NAME/{target,rendering}/"
echo "   metrics : $OUT_DIR/000001_$SCENE_NAME/metrics.json"

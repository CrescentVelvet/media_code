#!/usr/bin/env bash
# 10_ablation_matrix.sh — 三轴消融：Stage-2 步数 × 位姿来源（含扰动） × EPA
#
# 固定 context/target 划分，只改推理口径，输出一张表。默认跑在留出视角上
# （新视角泛化才是选型依据；自一致只做一次对照）。
#
# 需要的输入：
#   CTX    context 图片目录（如 ~/output/fs_holdout/ctx）
#   TGT    target 图片目录（如 ~/output/fs_holdout/tgt）
#   POSES  上一次位姿-free 运行导出的 cameras.json（"给定位姿"组要用）
#   STAGE1_CKPT  09_make_stage1_ckpt.py 的产物
#
# 用法：
#   CTX=... TGT=... POSES=... STAGE1_CKPT=... bash finesplat/10_ablation_matrix.sh
# 注意：这里不能用 `set -u`——conda activate 的脚本会引用未定义变量，直接中止。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

CTX="${CTX:?❌ 指定 CTX=/path/to/ctx}"
TGT="${TGT:?❌ 指定 TGT=/path/to/tgt}"
POSES="${POSES:-}"
STAGE1_CKPT="${STAGE1_CKPT:-}"
NUM_VIEWS="${NUM_VIEWS:-6}"
NUM_TARGET="${NUM_TARGET:-8}"
SCENE_NAME="${SCENE_NAME:-ablation}"
ROOT="${ROOT:-$RESULTS_DIR/$SCENE_NAME/ablation}"
SECTIONS="${SECTIONS:-ABCD}"   # 分两趟跑时用（先 AB 拿到 cameras.json，再 CD）
mkdir -p "$ROOT"
echo "📂 输出根目录：$ROOT"

export CTX TGT POSES NUM_VIEWS NUM_TARGET SCENE_NAME

# tag → 额外环境变量
run_case() {
    local tag="$1"; shift
    local out="$ROOT/$tag"
    rm -rf "$out"
    echo "▶ $tag"
    env IMAGES_DIR="$CTX" TARGET_DIR="$TGT" OUT_DIR="$out" "$@" \
        bash "$SCRIPT_DIR/02_run_inference.sh" > "$ROOT/$tag.log" 2>&1
    if [ $? -ne 0 ]; then
        echo "  ❌ 失败，见 $ROOT/$tag.log" >&2
        return 1
    fi
    # 日志里的 Average 顺序是 psnr,lpips,ssim（无表头，见 NOTES §6）
    awk -F'[:,]' '/^Average:/ {printf "  psnr=%.3f  ssim=%.4f  lpips=%.4f\n", $2, $4, $3}' \
        "$ROOT/$tag.log"
    return 0
}

echo "=== A. Stage-2 精修步数（位姿-free） ==="
if [[ "$SECTIONS" == *A* ]]; then
    [ -n "$STAGE1_CKPT" ] && run_case s1_only STAGE1_ONLY=1 STAGE1_CKPT="$STAGE1_CKPT" CAMERA_MODE=pred_pose_pred_intr
    run_case s2_1 CAMERA_MODE=pred_pose_pred_intr STAGE2_STEPS=1
    run_case s2_2 CAMERA_MODE=pred_pose_pred_intr STAGE2_STEPS=2
    run_case s2_4 CAMERA_MODE=pred_pose_pred_intr
fi

echo "=== B. EPA（测试时位姿对齐，只动位姿） ==="
[[ "$SECTIONS" == *B* ]] && run_case s2_4_epa CAMERA_MODE=pred_pose_pred_intr POSE_OPT=1

if [ -n "$POSES" ] && [[ "$SECTIONS" == *C* ]]; then
    echo "=== C. 位姿给定（用同一次运行的 DA3 相机当「真值」） ==="
    run_case posed_0 CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$POSES"
    run_case posed_epa CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$POSES" POSE_OPT=1
fi

if [ -n "$POSES" ] && [[ "$SECTIONS" == *D* ]]; then
    echo "=== D. 给定 context 位姿加旋转扰动（target 不动） ==="
    for deg in 0.5 1 2 5; do
        run_case "posed_noise${deg}" CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$POSES" \
            POSE_NOISE_DEG="$deg" POSE_NOISE_SEED=0
    done
fi

echo
echo "=== 汇总（留出视角 ${NUM_TARGET} 张，${NUM_VIEWS} context） ==="
printf "%-16s %8s %8s %8s %10s\n" tag psnr ssim lpips gaussians
for d in $(ls -d "$ROOT"/*/ 2>/dev/null | sort); do
    tag="$(basename "$d")"
    log="$ROOT/$tag.log"
    [ -f "$log" ] || continue
    row=$(awk -F'[:,]' '/^Average:/ {printf "%.3f %.4f %.4f", $2, $4, $3}' "$log" | tail -1)
    n=$(grep -oE "saved [0-9]+ Gaussians" "$log" | head -1 | awk '{print $2}')
    printf "%-16s %8s %8s %8s %10s\n" "$tag" ${row:-"- - -"} "${n:--}"
done

#!/usr/bin/env bash
# instantgs/07_tune_floaters.sh — 表面粗糙 / 漂浮物（floaters）调参对照
#
# 峰哥 2026-12-25 目检：海思 case 重建「物体表面粗糙，还有漂浮 float」。
#
# ⚠️ 先说清前提（前面实测已证）：
#   海思每 case 只有 10 张图（InstantGS 8 训练 / 2 测试）+ COLMAP 604~2728 稀疏点，
#   train 40.67 / test 14.78 dB —— **这是过拟合，不是欠拟合**。
#   粗糙与 floaters 正是过拟合的典型表现，所以下面的参数只能改善**观感**，
#   不会提升泛化（test PSNR）。报数时必须标注。
#
# 调的参数（都是官方已有开关，已回源码确认生效）：
#   --prune_max_scale      默认 0.0（**关闭**）→ 相对场景 extent 的最大尺度剪枝，
#                          这是 3DGS 清 floaters 的标准手段（schedule.py:35 乘 extent）
#   --prune_min_opacity    默认 0.05 → 提高可剪掉更多半透明漂浮物
#   --optimizer_prune_fraction 默认 0.25 → 提高可剪掉更多低贡献高斯
#   --lambda_opacity_entropy  默认 0.03 → 压低不重要高斯的不透明度
#   --lambda_scale_reg     默认 1e-07 → 尺度正则，抑制过大高斯
#
# ⚠️ 已知雷区（前面踩过）：
#   Quality 档的剪枝参数（每 50 步剪一次 + prune_min_opacity 0.01 +
#   optimizer_prune_fraction 0.1）在本场景把高斯剪到只剩 2131 个 —— 场景尺度
#   radius≈1.035（官方场景 3~6）差 3~5 倍，密度阈值等比收紧。**不要照搬 Quality 档**。
#
# 用法：
#   bash instantgs/07_tune_floaters.sh hisi/case1_nopose_recentered
#   VARIANTS="A B C" bash instantgs/07_tune_floaters.sh hisi/case1_nopose_recentered
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

SCENE="${1:?用法: bash 07_tune_floaters.sh <scene，如 hisi/case1_nopose_recentered>}"
SRC="$INSTANTGS_DATA_DIR/$SCENE"
ITERS="${ITERS:-1000}"
BASE_FLAGS="-i images --compact_box_mult 0.25 --lambda_dssim 0.65"
NAME="$(echo "$SCENE" | tr '/' '_')"
SUMMARY="${SUMMARY:-/tmp/instantgs_tune_${NAME}.txt}"

if [ ! -f "$SRC/sparse/0/images.bin" ]; then
    echo "❌ 场景不存在或未转换: $SRC" >&2
    exit 1
fi

# 变体定义：name|额外参数
# ⚠️ prune_max_scale 的阈值 = prune_max_scale × extent（schedule.py:35），
#    而 extent = get_scene_radius()（相机中心到均值中心最大距离 ×1.1）。
#    海思 case1 实测：extent = 4.86 m，但高斯尺寸 exp(scale) 分布是
#      p50=0.072  p90=0.334  p99=1.030  max=9.185 （米）
#    → prune_max_scale 0.01 阈值仅 0.049 m，会剪掉 68% 高斯；0.005 → 92%；0.001 → 99.97%
#    所以要清 floaters 只能取 **p99 以上**，即阈值 ≥ 1.0 m → prune_max_scale ≥ 0.21。
#    首轮实测 prune_max_scale=0.01 把高斯剪到 39 个（剪过头），C/D/E 因剪到 0 个直接抛
#    `long_axis_split_and_prune: kept Gaussians must be at least 1, got 0`。
#
# A = 基线（官方 Deep Blending 档）
# B = prune_max_scale 0.25（≈只剪 >1.2m 的巨型 floater，p99 以上）
# C = B + prune_min_opacity 0.1（剪半透明漂浮物）
# D = C + optimizer_prune_fraction 0.4 + opacity 熵 0.05
# E = D + scale_reg 1e-05（抑制过大高斯 → 表面更平滑）
# F = 只 scale_reg 1e-05（不剪枝，最保守的「表面粗糙」对策）
declare -A VARIANT_ARGS=(
  [A]=""
  [B]="--prune_max_scale 0.25"
  [C]="--prune_max_scale 0.25 --prune_min_opacity 0.1"
  [D]="--prune_max_scale 0.25 --prune_min_opacity 0.1 --optimizer_prune_fraction 0.4 --lambda_opacity_entropy 0.05"
  [E]="--prune_max_scale 0.25 --prune_min_opacity 0.1 --optimizer_prune_fraction 0.4 --lambda_opacity_entropy 0.05 --lambda_scale_reg 1e-05"
  [F]="--lambda_scale_reg 1e-05"
)
declare -A VARIANT_DESC=(
  [A]="基线（官方默认）"
  [B]="+prune_max_scale 0.25（剪 >1.2m 巨型 floater）"
  [C]="B+prune_min_opacity 0.1（剪半透明）"
  [D]="C+optimizer_prune 0.4 +opacity熵 0.05"
  [E]="D+scale_reg 1e-05"
  [F]="仅 scale_reg 1e-05（不剪枝）"
)
VARIANTS="${VARIANTS:-A B C D E F}"

echo "=============================================================="
echo " InstantGS floaters / 粗糙 调参对照"
echo " 官方 HEAD : $(git -C "$INSTANTGS_DIR" rev-parse --short HEAD)"
echo " 场景      : $SRC"
echo " 迭代数    : $ITERS   固定: $BASE_FLAGS"
echo " GPU       : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " 变体      : $VARIANTS"
echo " 汇总      : $SUMMARY"
echo "=============================================================="

cd "$INSTANTGS_DIR" || exit 1
: > "$SUMMARY"

for V in $VARIANTS; do
    EXTRA="${VARIANT_ARGS[$V]}"
    DESC="${VARIANT_DESC[$V]}"
    MD="$INSTANTGS_RESULTS_DIR/tune_${NAME}_${V}"
    echo ""
    echo "──────── 变体 $V: $DESC ────────"
    echo "  参数: $BASE_FLAGS $EXTRA"
    mkdir -p "$MD"

    # shellcheck disable=SC2086
    python -u train.py -s "$SRC" -m "$MD" --eval --iterations "$ITERS" $BASE_FLAGS $EXTRA \
        > "/tmp/igs_tune_${NAME}_${V}.log" 2>&1 || {
        echo "  ❌ 训练失败，见 /tmp/igs_tune_${NAME}_${V}.log"; continue; }

    python -u render.py -m "$MD" --iteration "$ITERS" --skip_metrics \
        > "/tmp/igs_tune_${NAME}_${V}_render.log" 2>&1 || true
    python -u render.py -m "$MD" --iteration "$ITERS" --render_train --skip_test \
        > "/tmp/igs_tune_${NAME}_${V}_train.log" 2>&1 || true

    python "$SCRIPT_DIR/07b_eval_variant.py" "$MD" "$ITERS" "$V" "$DESC" "$EXTRA" \
        | tee -a "$SUMMARY"
done

echo ""
echo "=============================================================="
echo " 汇总"
echo "=============================================================="
cat "$SUMMARY"
echo ""
echo "⚠️ 判读提醒："
echo "   - train PSNR 下降、test PSNR 上升 = 泛化变好（真的有效）"
echo "   - train/test 同时下降 = 剪过头，把有效高斯也剪了"
echo "   - train 基本不变 = 参数没起作用（该参数对本场景不敏感）"
echo "   - 这些参数改善的是**观感**（floaters/粗糙），不解决 8 视角过拟合的本质"
echo ""
echo "看效果：SuperSplat 打开 point_cloud_standard.ply（先跑 09_ply_to_standard.sh）"
echo "   或 instantgs-viewer -m <模型目录>"

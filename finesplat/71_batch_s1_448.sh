#!/usr/bin/env bash
# 71_batch_s1_448.sh — 448² 高分辨率增训权重（FineSplat Stage-1）批量前馈重建
#
# 与 17_batch_s1_sfm.sh / 19_ablation_viewcount.sh 的关系：
#   同一套 02_run_inference.sh 后端、同一份海思端侧位姿（gt_pose_gt_intr）、同一批 10 个采集视角。
#   唯一变量是**模型 + 输入分辨率**：
#     官方 FineSplat-224  → RESIZE=224，权重 stage1_from_finesplat_224res.pt
#     448 增训            → RESIZE=448，权重 finesplat_448res_hr_stage1_B001.pt
#
# ## 为什么必须 STAGE2_STEPS=0
#
# 448 权重只有 Stage-1 的 229 个键（无 pose_regressor、无 stage2 的 error./lifter.），
# 阶段二那 4 步 refiner 对它是 0 增益。且 `stage2.py:296` 的 `lifter` 采样把
# `size=self.image_size` 与 patch 网格绑定，非 224 分辨率下必触发 CUDA device-side assert
# （704 也踩过，见 20_render_ablation_704.py 头注释）。
#
# 已在 224 上用官方 s1_p 权重实测 num_steps=4 与 num_steps=0 **逐位相同**
# （PSNR 28.094852447509766 / LPIPS 0.08984375 / SSIM 0.9337952733039856），
# 因为零初始化 head 下该 refiner 就是恒等映射。故 448 走 num_steps=0 与官方口径等价，
# 不是「偷工减料跳过 stage-2」。
#
# 用法：
#   bash finesplat/71_batch_s1_448.sh                    # 全部 34 例
#   CASES="case1 case6" bash finesplat/71_batch_s1_448.sh
#   FORCE=1 bash finesplat/71_batch_s1_448.sh            # 重跑已有结果
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/fs448}"
CKPT="${CKPT:-$WHEEL_FINESPLAT_DIR/finesplat_448res_hr_stage1_B001.pt}"
RESIZE="${RESIZE:-448}"
FORCE="${FORCE:-0}"

# 默认取全部 case，顺序按数字
if [ -z "${CASES:-}" ]; then
    CASES=$(ls -d "$DATA_ROOT"/case*_nopose_recentered 2>/dev/null \
        | sed 's|.*/\(case[0-9]*\)_nopose_recentered|\1|' \
        | sort -V | tr '\n' ' ')
fi

[ -f "$CKPT" ] || { echo "❌ 缺 448 权重: $CKPT" >&2
    echo "   权重应放在 \$WHEEL_FINESPLAT_DIR（默认 /mnt/d/wheel/finesplat/）" >&2; exit 1; }

echo "🚀 [71] 448² 增训权重批量重建"
echo "  📁 数据   : $DATA_ROOT"
echo "  🏋️ 权重   : $CKPT"
echo "  📐 分辨率 : ${RESIZE}²（模型原生输入）"
echo "  📷 位姿   : 海思端侧（gt_pose_gt_intr），与主榜 s1_p 同源"
echo "  🧩 stage2 : num_steps=0（零初始化 head，恒等；见脚本头注释）"
echo "  💾 输出   : $OUT_ROOT"
echo "  🎯 cases  : $(echo $CASES | wc -w) 个"

mkdir -p "$OUT_ROOT"
OK=0; SKIP=0; FAIL=0; FAILED=""

for CASE in $CASES; do
    CASE_DIR="$DATA_ROOT/${CASE}_nopose_recentered"
    [ -d "$CASE_DIR" ] || { echo "⏭️  跳过 $CASE：无目录" >&2; SKIP=$((SKIP+1)); continue; }

    OUT="$OUT_ROOT/$CASE"
    if [ -f "$OUT/000001_$CASE/metrics.json" ] && [ "$FORCE" != "1" ]; then
        echo "⏭️  [$CASE] 已有结果，跳过"
        SKIP=$((SKIP+1)); continue
    fi

    CAM=$(ls "$CASE_DIR"/finesplat/*_cameras_finesplat.json 2>/dev/null | head -1)
    if [ -z "$CAM" ]; then
        echo "⏭️  跳过 $CASE：无海思位姿 JSON（先跑 11_convert_hisilicon_cameras.py）" >&2
        SKIP=$((SKIP+1)); continue
    fi

    mkdir -p "$OUT"
    echo
    echo "🔄 [$CASE] resize=${RESIZE}"
    env IMAGES_DIR="$CASE_DIR/images" SCENE_NAME="$CASE" NUM_VIEWS=10 \
        TARGET_DIR= NUM_TARGET=0 \
        OUT_DIR="$OUT" RESIZE="$RESIZE" \
        CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$CAM" \
        STAGE1_ONLY=1 STAGE1_CKPT="$CKPT" STAGE2_STEPS=0 \
        bash "$SCRIPT_DIR/02_run_inference.sh" \
        >"$OUT/log.log" 2>&1
    RC=$?
    if [ $RC -ne 0 ]; then
        echo "  ❌ [$CASE] 失败 rc=$RC，见 $OUT/log.log" >&2
        FAIL=$((FAIL+1)); FAILED="$FAILED $CASE"
        continue
    fi
    echo "  ✅ [$CASE] $(grep -E '^Average:' "$OUT/log.log" | tail -1) | $(grep -oE 'saved [0-9]+ Gaussians' "$OUT/log.log" | tail -1)"
    OK=$((OK+1))
done

echo
echo "=== 汇总 ==="
echo "  ✅ 成功 $OK | ⏭️ 跳过 $SKIP | ❌ 失败 $FAIL"
[ -n "$FAILED" ] && echo "  失败案例:$FAILED"
echo "  产物根: $OUT_ROOT"
echo "  下一步: python hisilicon_bench/25_render_448_704.py（统一 704 渲染 + PSNR）"

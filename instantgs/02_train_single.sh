#!/usr/bin/env bash
# instantgs/02_train_single.sh — 单场景训练 + 渲染（最小验证入口）
#
# 官方基准参数（README 表格 / full_eval.py）：
#   Mip-NeRF360 outdoor: -i images_4 --compact_box_mult 0.25 --lambda_dssim 0.65
#   Mip-NeRF360 indoor : -i images_2 --compact_box_mult 0.25 --lambda_dssim 0.65
#   Tanks&Temples      : -i images   --compact_box_mult 0.7  --lambda_dssim 1
#   Deep Blending      : -i images   --compact_box_mult 0.25 --lambda_dssim 0.65
# 默认 1000 步；--preset quality 是 1600 步 + 大 batch（论文 Quality 档）。
# 测试集口径：每 8 张留 1 张（dataset_readers.py 的 rows[::8]）。
#
# ⚠️ 报数口径：论文的「训练时间」**不含** structure tensor 预计算，
#    train.py 单独报 structure_tensor_time_sec。对外报数要写清。
#
# 用法：
#   bash instantgs/02_train_single.sh db/playroom
#   bash instantgs/02_train_single.sh tandt/truck
#   bash instantgs/02_train_single.sh mipnerf360/bicycle
#   PRESET=quality bash instantgs/02_train_single.sh db/playroom
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

SCENE="${1:?用法: bash 02_train_single.sh <db/playroom|tandt/truck|mipnerf360/bicycle|custom>}"
PRESET="${PRESET:-default}"

# 自有数据（Remy 采集包经 03_convert_capture.sh 转出的 COLMAP 场景）。
# 传 custom 时必须给 CUSTOM_SCENE 指向转换输出目录；相机已是去畸变 PINHOLE，
# 参数按 Deep Blending 档（官方对 360 环拍类场景的默认选择）。
if [ "$SCENE" = "custom" ]; then
    SRC="${CUSTOM_SCENE:?传 custom 时必须设 CUSTOM_SCENE=<03_convert_capture.sh 的输出目录>}"
    NAME="$(basename "$SRC")"
    TAG="$NAME"
    FLAGS="-i images --compact_box_mult ${CUSTOM_BOX_MULT:-0.25} --lambda_dssim ${CUSTOM_LAMBDA_DSSIM:-0.65}"
else
    SRC="$INSTANTGS_DATA_DIR/$SCENE"
    NAME="$(basename "$SCENE")"
    TAG="$(echo "$SCENE" | tr '/' '_')"
fi

if [ ! -d "$SRC" ]; then
    echo "❌ 场景不存在: $SRC" >&2
    echo "   官方数据: bash instantgs/01_download_data.sh minimal" >&2
    echo "   自有数据: bash instantgs/03_convert_capture.sh <采集包> <名字>" >&2
    exit 1
fi
# InstantGS 只读 COLMAP 二进制（utils/colmap.py:27-30），txt 会在运行时才炸
if [ ! -f "$SRC/sparse/0/images.bin" ]; then
    echo "❌ 缺少 $SRC/sparse/0/images.bin —— InstantGS 只读 COLMAP 二进制格式" >&2
    echo "   若只有 txt，请用 03_convert_capture.sh 重新转换" >&2
    exit 1
fi

# 按数据集选官方基准参数（custom 已在上面设定）
if [ "$SCENE" != "custom" ]; then
case "$SCENE" in
    mipnerf360/bicycle|mipnerf360/flowers|mipnerf360/garden|mipnerf360/stump|mipnerf360/treehill)
        FLAGS="-i images_4 --compact_box_mult 0.25 --lambda_dssim 0.65" ;;
    mipnerf360/room|mipnerf360/counter|mipnerf360/kitchen|mipnerf360/bonsai)
        FLAGS="-i images_2 --compact_box_mult 0.25 --lambda_dssim 0.65" ;;
    tandt/*)
        FLAGS="-i images --compact_box_mult 0.7 --lambda_dssim 1" ;;
    db/*)
        FLAGS="-i images --compact_box_mult 0.25 --lambda_dssim 0.65" ;;
    *)
        echo "⚠️ 未知场景 $SCENE，按 Deep Blending 参数跑" >&2
        FLAGS="-i images --compact_box_mult 0.25 --lambda_dssim 0.65" ;;
esac
fi
if [ "$PRESET" = "quality" ]; then
    ITERS=1600
    MODEL_DIR="$INSTANTGS_RESULTS_DIR/${TAG}_quality"
    # 与 full_eval.py 的 quality_args 保持一致
    QARGS="--batch_sizes 8 2 --batch_size_until_iter 900 --res_downscales 8 4 2 \
           --res_downscale_until_iter 400 500 750 --sh_degree_iterations 50 150 300 \
           --structure_densification_interval 100 --densify_until_iter 900 \
           --prune_iterations 400 450 500 550 600 650 700 750 800 850 900 950 1000 \
           --prune_min_opacity 0.01 --optimizer_prune_fraction 0.1 --lambda_opacity_entropy 0.001 \
           --densify_grad_consistency_threshold_mult 1.15 --structure_child_scale_power 0.5 \
           --densify_child_shrink 0.2 --densify_child_opacity_scale 0.5 --position_lr_final 0.000001 \
           --scaling_lr_init 0.02 --scaling_lr_final 0.005 --lambda_l2 15"
else
    ITERS=1000
    MODEL_DIR="$INSTANTGS_RESULTS_DIR/$TAG"
    QARGS=""
fi

echo "=============================================================="
echo " InstantGS 单场景训练"
echo " 官方 HEAD : $(git -C "$INSTANTGS_DIR" rev-parse --short HEAD)"
echo " 场景      : $SCENE  → $SRC"
echo " 预设      : $PRESET ($ITERS iters)"
echo " 参数      : $FLAGS"
echo " 输出      : $MODEL_DIR"
echo " GPU       : $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
echo "=============================================================="

cd "$INSTANTGS_DIR" || exit 1
mkdir -p "$MODEL_DIR"

# shellcheck disable=SC2086
python -u train.py -s "$SRC" -m "$MODEL_DIR" --eval --iterations "$ITERS" $FLAGS $QARGS \
    2>&1 | tee "/tmp/instantgs_${TAG}_${PRESET}.log"
RC=${PIPESTATUS[0]}

if [ $RC -ne 0 ]; then
    echo ""
    echo "❌ 训练失败 (rc=$RC)，完整日志: /tmp/instantgs_${TAG}_${PRESET}.log" >&2
    exit $RC
fi

echo ""
echo "=== results.json ==="
cat "$MODEL_DIR/results.json" 2>/dev/null || echo "(无 results.json)"

echo ""
echo "=== 渲染测试视角 ==="
python -u render.py -m "$MODEL_DIR" --iteration "$ITERS" \
    2>&1 | tee "/tmp/instantgs_${TAG}_${PRESET}_render.log"
RRC=${PIPESTATUS[0]}
[ $RRC -ne 0 ] && echo "⚠️ render.py 退出码 $RRC" >&2

echo ""
echo "=== 训练后 results.json（含测试指标）==="
python - "$MODEL_DIR/results.json" "$ITERS" <<'PY'
import json, sys
path, iters = sys.argv[1], sys.argv[2]
with open(path) as f:
    d = json.load(f)
key = f"ours_{iters}"
m = d.get(key, {})
print(f"  指标键 {key}:")
for k in ("PSNR", "SSIM", "LPIPS"):
    if k in m:
        print(f"    {k:6s} {float(m[k]):.4f}")
for k in ("train_time_sec", "gaussian_number", "structure_tensor_time_sec", "peak_memory_bytes"):
    if k in m:
        print(f"    {k:26s} {m[k]}")
PY

echo ""
echo "🎉 完成: $MODEL_DIR"
echo "   训练日志: /tmp/instantgs_${TAG}_${PRESET}.log"
echo "   ⚠️ 对外报数请标注：RTX 3090 (sm_86)，非论文的 RTX 5090；"
echo "      train_time_sec 不含 structure_tensor_time_sec。"

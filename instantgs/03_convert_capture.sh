#!/usr/bin/env bash
# instantgs/03_convert_capture.sh — Remy/Harmony 采集包 → InstantGS COLMAP 场景
#
# 为什么不直接用 som_human/01_convert_capture.sh：
#   那个输出 COLMAP **txt**（D-3DGS 读 txt），InstantGS 的 utils/colmap.py
#   **只有 read_*_binary**，且 sparse_directory() 明确找 sparse/0/images.bin
#   （utils/colmap.py:27-30）。所以本目录的 03_convert_capture.py 在同一套
#   去畸变/位姿逻辑后多一步 `colmap model_converter --output_type BIN`。
#
# 采集包格式（Remy 标准包）：
#   RAW_DIR/{transforms.json, image/*.heic, pcd.ply}
#
# 用法：
#   bash instantgs/03_convert_capture.sh <采集包路径> [输出场景名] [max_frames]
# 例：
#   bash instantgs/03_convert_capture.sh \
#     "/mnt/d/dataset/测试数据/稠密重建人像测试数据-含佳佳-55组/04261d80bb344c6dab1e301073742c9b" \
#     remy_0426 40
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

RAW_DIR="${1:?用法: bash 03_convert_capture.sh <采集包路径> [输出场景名] [max_frames]}"
SCENE_NAME="${2:-custom_scene}"
MAX_FRAMES="${3:-0}"
KEEP_FRAC="${KEEP_FRAC:-0.90}"

OUT_DIR="$INSTANTGS_DATA_DIR/custom/$SCENE_NAME"

echo "=============================================================="
echo " 采集包 → InstantGS COLMAP 场景"
echo "  输入  : $RAW_DIR"
echo "  输出  : $OUT_DIR"
echo "  帧数  : $([ "$MAX_FRAMES" -gt 0 ] && echo "前 $MAX_FRAMES 帧" || echo 全部)"
echo "  点云  : keep_frac=$KEEP_FRAC"
echo "=============================================================="

if [ ! -d "$RAW_DIR" ]; then
    echo "❌ 采集包不存在: $RAW_DIR" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
python "$SCRIPT_DIR/03_convert_capture.py" \
    --raw_dir "$RAW_DIR" \
    --out_dir "$OUT_DIR" \
    --keep_frac "$KEEP_FRAC" \
    --max_frames "$MAX_FRAMES"
RC=$?

if [ $RC -ne 0 ]; then
    echo "" >&2
    echo "❌ 转换失败 (rc=$RC)" >&2
    exit $RC
fi

echo ""
echo "🎉 转换完成"
echo "   训练: CUSTOM_SCENE=$OUT_DIR bash instantgs/02_train_single.sh custom"

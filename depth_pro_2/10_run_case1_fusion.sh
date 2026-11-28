#!/usr/bin/env bash
# case1 融合实验：A 朴素拼接 / B SIFT 逐帧尺度校正拼接 / C TSDF 位姿融合 + 诊断。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

export CASE_DIR="${CASE_DIR:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered}"
export OUT_DIR="${OUT_DIR:-$CASE_DIR/depth_pro_2}"
export SFM_NPZ="${SFM_NPZ:-$CASE_DIR/colmap_sfm_results/cameras.npz}"
# 点云统一进子目录，样例根目录只留各算法的主 PLY
export PLY_DIR="${PLY_DIR:-$CASE_DIR/depth_pro_2_pointcloud}"
export VOXEL_MM="${VOXEL_MM:-6}"

if [ ! -f "$OUT_DIR/depth/09.npz" ]; then
    echo "❌ ERROR: run 09_run_case1_inference.sh first" >&2
    exit 1
fi

echo "🚀 [10] case1 fusion arms + pose diagnostics"
echo "  📁 out: $OUT_DIR"
echo "  📐 voxel: ${VOXEL_MM}mm"
python "$SCRIPT_DIR/run_case1_fusion.py"
if [ $? -ne 0 ]; then
    echo "❌ FAILED" >&2
    exit 1
fi
echo "🎉 Done."

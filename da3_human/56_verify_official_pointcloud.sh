#!/usr/bin/env bash
# 56_verify_official_pointcloud.sh — 官方反投影函数/官方 exporter 复核 55 号手写点云。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_env.sh"

: "${CASE:=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered}"
: "${PROCESS_RES:=704}"
: "${OUT_DIR:=$CASE/depthanything3_pointcloud}"
export CASE PROCESS_RES OUT_DIR DA3_MODEL_DIR

echo "🚀 [56] 官方点云复核"
echo "  📁 案例: $CASE"
echo "  📦 落盘: $OUT_DIR/da3_depth.npz"
python "$SCRIPT_DIR/56_verify_official_pointcloud.py" 2>&1 | tee "$OUT_DIR/logs/verify_official.log"
RC=${PIPESTATUS[0]}
if [ "$RC" -ne 0 ]; then
    echo "❌ 复核失败，详见 $OUT_DIR/logs/verify_official.log" >&2
    exit "$RC"
fi
echo "🎉 Done."

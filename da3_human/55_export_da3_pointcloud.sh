#!/usr/bin/env bash
# 55_export_da3_pointcloud.sh — 重跑原生 DA3（RGB-only 全 10 图），导出深度反投影点云。
# 与高斯同条件同世界，用于单独评估 DA3 深度几何；不写高斯、不训练。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_env.sh"

: "${CASE:=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered}"
: "${PROCESS_RES:=704}"
: "${CONF_PCTS:=0,40,80}"
: "${MAX_DIST:=0}"
: "${PREFIX:=pointcloud}"
: "${OUT_DIR:=$CASE/depthanything3_pointcloud}"
export CASE PROCESS_RES CONF_PCTS MAX_DIST PREFIX OUT_DIR DA3_MODEL_DIR

if [ ! -f "$DA3_MODEL_DIR/model.safetensors" ]; then
    echo "❌ 权重缺失: $DA3_MODEL_DIR" >&2
    exit 1
fi
if [ ! -d "$CASE" ]; then
    echo "❌ 案例目录不存在: $CASE" >&2
    exit 1
fi

mkdir -p "$OUT_DIR/logs"
echo "🚀 [55] DA3 深度反投影点云"
echo "  📁 案例: $CASE"
echo "  🤖 权重: $DA3_MODEL_DIR"
echo "  📐 process_res=$PROCESS_RES, conf 档=$CONF_PCTS, max_dist=${MAX_DIST}m"
echo "  💾 输出: $OUT_DIR/${PREFIX}_conf*.ply"
python "$SCRIPT_DIR/55_export_da3_pointcloud.py" 2>&1 | tee "$OUT_DIR/logs/pointcloud.log"
RC=${PIPESTATUS[0]}
if [ "$RC" -ne 0 ]; then
    echo "❌ 导出失败，详见 $OUT_DIR/logs/pointcloud.log" >&2
    exit "$RC"
fi
echo "🎉 Done."

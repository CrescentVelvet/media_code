#!/usr/bin/env bash
# 55_export_da3_pointcloud.sh — 原生 DA3 深度反投影点云，支持 rgb / capture / sfm 三种相机输入。
# 三条模式坐标链路不同：rgb 需事后 Sim(3)，capture/sfm 由官方归一后禁止再套 Sim(3)。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_env.sh"

: "${CASE:=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered}"
: "${MODES:=rgb}"
: "${PROCESS_RES:=704}"
: "${CONF_PCTS:=0,40,80}"
: "${MAX_DIST:=0}"
: "${OUT_DIR:=$CASE/depthanything3_pointcloud/modes}"
: "${VERIFY_SCALE:=1}"
: "${OVERWRITE:=0}"
export CASE MODES PROCESS_RES CONF_PCTS MAX_DIST OUT_DIR VERIFY_SCALE OVERWRITE DA3_MODEL_DIR

if [ ! -f "$DA3_MODEL_DIR/model.safetensors" ]; then
    echo "❌ 权重缺失: $DA3_MODEL_DIR" >&2
    exit 1
fi
if [ ! -d "$CASE" ]; then
    echo "❌ 案例目录不存在: $CASE" >&2
    exit 1
fi

mkdir -p "$OUT_DIR/logs"
echo "🚀 [55] DA3 深度反投影点云（三模式）"
echo "  📁 案例: $CASE"
echo "  🎛️ 模式: $MODES"
echo "  🤖 权重: $DA3_MODEL_DIR"
echo "  📐 process_res=$PROCESS_RES, conf 档=$CONF_PCTS, max_dist=${MAX_DIST}m"
echo "  🔬 深度缩放复核: VERIFY_SCALE=$VERIFY_SCALE"
echo "  💾 输出: $OUT_DIR/<mode>/pointcloud_conf*.ply"
python "$SCRIPT_DIR/55_export_da3_pointcloud.py" 2>&1 | tee "$OUT_DIR/logs/pointcloud_$(echo "$MODES" | tr ',' '_').log"
RC=${PIPESTATUS[0]}
if [ "$RC" -ne 0 ]; then
    echo "❌ 导出失败，详见 $OUT_DIR/logs/" >&2
    exit "$RC"
fi
echo "🎉 Done."

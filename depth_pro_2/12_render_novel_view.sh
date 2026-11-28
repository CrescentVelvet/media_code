#!/usr/bin/env bash
# 新机位渲染：四臂点云绕主体竖直轴旋 DEG 度后渲染，暴露“自视角恒等”幻觉。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

export CASE_DIR="${CASE_DIR:?CASE_DIR is required (sample dir, WSL path)}"
export OUT_DIR="${OUT_DIR:-$CASE_DIR/depth_pro_2}"
export PLY_DIR="${PLY_DIR:-$CASE_DIR/depth_pro_2_pointcloud}"
export DEG="${DEG:-25}"

echo "🚀 [12] novel-view render"
echo "  📁 case: $CASE_DIR"
echo "  🔄 deg:  ${DEG}"
python "$SCRIPT_DIR/render_novel_view.py"
if [ $? -ne 0 ]; then
    echo "❌ FAILED" >&2
    exit 1
fi
echo "🎉 Done."

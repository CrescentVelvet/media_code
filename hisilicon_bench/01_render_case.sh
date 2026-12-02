#!/usr/bin/env bash
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

export CASE_DIR="${CASE_DIR:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered}"
export MODEL="${MODEL:-hisi}"
export OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench}"
export TAG="${TAG:-$MODEL}"
export BG="${BG:-1.0}"
echo "🚀 [01_render_case] model=$MODEL bg=$BG"
echo "  📂 $CASE_DIR"
python "$SCRIPT_DIR/01_render_case.py"
if [ $? -ne 0 ]; then
    echo "❌ FAILED" >&2
    exit 1
fi
echo "🎉 Done."

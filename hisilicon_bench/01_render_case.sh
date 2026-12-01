#!/usr/bin/env bash
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

export CASE_DIR="${CASE_DIR:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered}"
export PLY_NAME="${PLY_NAME:-}"
export OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench}"
export TAG="${TAG:-hisi_stage1}"
echo "🚀 [01_render_case] $CASE_DIR"
echo "  📦 PLY: ${PLY_NAME:-<auto stage1>}"
python "$SCRIPT_DIR/01_render_case.py"
if [ $? -ne 0 ]; then
    echo "❌ FAILED" >&2
    exit 1
fi
echo "🎉 Done."

#!/usr/bin/env bash
# case1 十帧输入包：prior 米制位姿 + stage1 K，图像逐字节拷贝。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

export CASE_DIR="${CASE_DIR:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered}"
export OUT_DIR="${OUT_DIR:-$CASE_DIR/depth_pro_2}"

echo "🚀 [07] prepare case1 input package"
echo "  📁 case: $CASE_DIR"
echo "  💾 out:  $OUT_DIR"
python "$SCRIPT_DIR/prepare_case1.py"
if [ $? -ne 0 ]; then
    echo "❌ FAILED" >&2
    exit 1
fi
echo "🎉 Done."

#!/usr/bin/env bash
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

export DATASET_ROOT="${DATASET_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
export OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench}"
export MODEL="${MODEL:-hisi}"
export TAG="${TAG:-$MODEL}"
export BG="${BG:-1.0}"
export ONLY="${ONLY:-}"

echo "🚀 [02_run_batch] model=$MODEL tag=$TAG"
python "$SCRIPT_DIR/02_run_batch.py"
if [ $? -ne 0 ]; then
    echo "❌ FAILED" >&2
    exit 1
fi
echo "🎉 Done."

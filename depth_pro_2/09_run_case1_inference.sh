#!/usr/bin/env bash
# case1 十帧 H+ 联合推理（T=10，官方 infer 只吃 RGB+fx，位姿仅用于输出反投影）。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

export CASE_DIR="${CASE_DIR:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered}"
export OUT_DIR="${OUT_DIR:-$CASE_DIR/depth_pro_2}"
export DEPTH_PRO_2_DIR="${DEPTH_PRO_2_DIR:-$HOME/repos/ml-depth-pro-2}"
# _env.sh 给的默认 CKPT 在 /mnt/c 路径下不存在时（REPO_DIR 位于 /mnt/c），回退到 WSL 模型目录
if [ ! -f "${CKPT_PATH:-}" ]; then
    export CKPT_PATH="$HOME/model/depth_pro_2/depthpro2-h-eivtm5w7m5.pt"
fi
if [ ! -f "${FOV_CKPT_PATH:-}" ]; then
    export FOV_CKPT_PATH="$HOME/model/depth_pro_2/depthpro2-fov-ew55zg4kq7.pt"
fi
export OFFICIAL_REVISION="${OFFICIAL_REVISION:-aa389cbb0b74341664ed663a0966c859905cd6c0}"
# INDEPENDENT=1 → 十次 T=1 独立前向（写到 depth_t1/），用于区分联合推理与尺度漂移
export INFER_MODE="${INFER_MODE:-joint}"
if [ "${INDEPENDENT:-0}" = "1" ]; then
    export INFER_MODE=independent
fi

if [ ! -f "$OUT_DIR/manifest.json" ]; then
    echo "❌ ERROR: run 07_prepare_case1.sh first" >&2
    exit 1
fi
for f in "$CKPT_PATH" "$FOV_CKPT_PATH"; do
    if [ ! -f "$f" ]; then
        echo "❌ ERROR: checkpoint not found: $f" >&2
        exit 1
    fi
done

echo "🚀 [09] case1 ${INFER_MODE} inference"
echo "  🤖 H+: $CKPT_PATH"
echo "  🎮 GPU: ${GPU:-default}"
python "$SCRIPT_DIR/run_case1_inference.py"
if [ $? -ne 0 ]; then
    echo "❌ FAILED" >&2
    exit 1
fi
echo "🎉 Done."

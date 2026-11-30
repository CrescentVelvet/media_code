#!/usr/bin/env bash
# 01_download_models.sh — 下载官方权重并挂到官方仓的 pretrained_weights/
#
# 官方只发三个 ckpt（HuggingFace HyebinKim/FineSplat）：
#   finesplat_224res.pt   Stage1 + Stage2 端到端，评测用（默认只下这个）
#   train/stage1_224res.pt / train/stage2_224res.pt  训练用（WITH_TRAIN=1）
# 权重里已含 DA3 位姿分支（full_state），评测不需要单独的 da3_giant.safetensors。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

WITH_TRAIN="${WITH_TRAIN:-0}"
FORCE="${FORCE:-0}"

[ -d "$FINESPLAT_REPO/src" ] || { echo "❌ 缺官方仓 $FINESPLAT_REPO，先跑 00a_setup_env.sh" >&2; exit 1; }
mkdir -p "$MODEL_DIR" "$PRETRAINED_DIR"

HF_CLI=""
if command -v hf >/dev/null 2>&1; then HF_CLI="hf"
elif command -v huggingface-cli >/dev/null 2>&1; then HF_CLI="huggingface-cli"
else
    echo "📦 安装 huggingface_hub CLI"
    pip install --index-url "${PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}" -q huggingface_hub || exit 1
    HF_CLI="hf"
fi

# huggingface.co 在本机会漂移（2026-11-30 实测直连 000、hf-mirror 200）。镜像可用 HF_ENDPOINT 指定：
#   HF_ENDPOINT=https://hf-mirror.com bash finesplat/01_download_models.sh
if [ -n "${HF_ENDPOINT:-}" ]; then
    export HF_ENDPOINT
    echo "🌐 使用镜像 $HF_ENDPOINT"
fi

echo "🚀 [01] 下载 FineSplat 权重 → $MODEL_DIR（finesplat_224res.pt ≈ 5.6 GB）"
if [ -f "$MODEL_DIR/finesplat_224res.pt" ] && [ "$FORCE" != "1" ]; then
    echo "⏭️  已存在 finesplat_224res.pt（FORCE=1 可重下）"
else
    $HF_CLI download HyebinKim/FineSplat finesplat_224res.pt --local-dir "$MODEL_DIR" || exit 1
fi
if [ "$WITH_TRAIN" = "1" ]; then
    $HF_CLI download HyebinKim/FineSplat --include 'train/*' --local-dir "$MODEL_DIR" || exit 1
fi

# 官方 yaml 里的路径是相对仓根的 pretrained_weights/xxx.pt，这里用软链指过去
ln -sfn "$MODEL_DIR/finesplat_224res.pt" "$PRETRAINED_DIR/finesplat_224res.pt"
[ -d "$MODEL_DIR/train" ] && ln -sfn "$MODEL_DIR/train" "$PRETRAINED_DIR/train"
echo "✅ 挂载: $PRETRAINED_DIR/finesplat_224res.pt -> $MODEL_DIR/finesplat_224res.pt"

echo "🔍 校验 checkpoint 结构"
python "$SCRIPT_DIR/05_inspect_ckpt.py" --ckpt "$MODEL_DIR/finesplat_224res.pt" || exit 1
echo "🎉 Done. 下一步: bash finesplat/02_run_inference.sh"

#!/usr/bin/env bash
# 18_prepare_train_assets.sh — 备齐「训练」专用资源（推理链路的 01_ 只下 finesplat_224res.pt）
#
# 官方训练需要三样东西，且都必须落在【官方仓根的 pretrained_weights/】——
# train_finesplat.py 里 inference.ckpt_path / PerceptualLoss 的 .mat 都是相对仓根的
# 硬编码路径（loss.py:107 写死 "pretrained_weights/imagenet-vgg-verydeep-19.mat"，
# 且训练 cwd 必须是仓根），所以这里用软链把 MODEL_DIR 的大权重挂进去，.mat 直接下。
#
#   1) train/stage1_224res.pt  (6.15 GB)  —— Stage-2 训练时冻结的 Stage 1 底座
#   2) train/stage2_224res.pt  (55.65 MB) —— e2e 训练 init_stage2_ckpt（Stage-2 热启动）
#   3) imagenet-vgg-verydeep-19.mat (548 MB) —— PerceptualLoss(VGG19 MatConvNet) 用
#
# 用法：bash finesplat/18_prepare_train_assets.sh          # 全部
#       ONLY=mat bash finesplat/18_prepare_train_assets.sh # 只补 .mat
#       ONLY=train bash finesplat/18_prepare_train_assets.sh
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

FORCE="${FORCE:-0}"
ONLY="${ONLY:-all}"

[ -d "$FINESPLAT_REPO/src" ] || { echo "❌ 缺官方仓 $FINESPLAT_REPO，先跑 00a_setup_env.sh" >&2; exit 1; }
mkdir -p "$MODEL_DIR/train" "$PRETRAINED_DIR"
cd "$FINESPLAT_REPO" || exit 1

if [ -n "${HF_ENDPOINT:-}" ]; then export HF_ENDPOINT; echo "🌐 HF 镜像 $HF_ENDPOINT"; fi
HF_CLI=""
if command -v hf >/dev/null 2>&1; then HF_CLI="hf"
elif command -v huggingface-cli >/dev/null 2>&1; then HF_CLI="huggingface-cli"
else
    echo "📦 安装 huggingface_hub CLI"
    # pip 源：境内默认清华；迪拜机房清华 12s 超时 → 服务器 env 里 export PYPI_INDEX=https://pypi.org/simple
    : "${PYPI_INDEX:=https://pypi.tuna.tsinghua.edu.cn/simple}"
    pip install --index-url "$PYPI_INDEX" -q huggingface_hub || exit 1
    HF_CLI="hf"
fi

# ---- 1/2) 训练权重（HF 分卷下大文件，与 01a_chunk_download 同思路；这里先走 hf 原生断点续传）----
if [ "$ONLY" = "all" ] || [ "$ONLY" = "train" ]; then
    echo "🚀 [18] 下载训练权重 → $MODEL_DIR/train"
    for f in stage1_224res.pt stage2_224res.pt; do
        if [ -f "$MODEL_DIR/train/$f" ] && [ "$FORCE" != "1" ]; then
            echo "⏭️  已存在 train/$f"
        else
            $HF_CLI download HyebinKim/FineSplat "train/$f" --local-dir "$MODEL_DIR" || exit 1
        fi
    done
    # 官方 yaml 的 inference.ckpt_path / init_stage2_ckpt 都指向 pretrained_weights/train/*
    ln -sfn "$MODEL_DIR/train" "$PRETRAINED_DIR/train"
    echo "✅ 挂载: $PRETRAINED_DIR/train -> $MODEL_DIR/train"
    ls -la "$MODEL_DIR/train"
fi

# ---- 3) VGG19 MatConvNet 感知损失权重（.mat，非 HF，vlfeat 直连；境内可挂代理）----
if [ "$ONLY" = "all" ] || [ "$ONLY" = "mat" ]; then
    MAT="$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat"
    echo "🚀 [18] 感知损失权重 imagenet-vgg-verydeep-19.mat (≈548 MB)"
    if [ -f "$MAT" ] && [ "$FORCE" != "1" ]; then
        echo "⏭️  已存在 $MAT"
    else
        URL="https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat"
        wget -c --tries=3 --timeout=60 -O "$MAT" "$URL" || {
            echo "⚠️  vlfeat 直连失败，试经代理 (需 proxy.env 已配 10808)…"
            source "$MEDIA_CODE_ROOT/proxy.env" 2>/dev/null || true
            wget -c --tries=3 --timeout=60 -e use_proxy=yes -e https_proxy="${https_proxy:-$HTTP_PROXY}" \
                -O "$MAT" "$URL" || exit 1
        }
    fi
    # scipy.io.loadmat 能读才算数（loss.py:119 用它）。校验 layer 结构存在。
    "$CONDA_PREFIX/bin/python" - "$MAT" <<'PY' || exit 1
import sys, scipy.io
d = scipy.io.loadmat(sys.argv[1])
assert "layers" in d, "缺 'layers' 键，可能下到了 HTML 错误页"
print(f"✅ .mat 校验通过：顶层键 {list(k for k in d if not k.startswith('__'))[:4]}…")
PY
fi

# build_train_config.py 由 22_train.sh 内部调用，无需手动跑；H100 后续步骤见
# canada_h100/README.md §6.7，本机训练入口是 bash 22_train.sh PHASE=stage2
echo "🎉 Done. 下一步: python 23_prepare_dl3dv.py --verify && python 23_prepare_dl3dv.py --workers 8"
echo "   （数据就绪后冒烟: canada_h100/17_finesplat_train.sh smoke；本机直训: bash 22_train.sh）"

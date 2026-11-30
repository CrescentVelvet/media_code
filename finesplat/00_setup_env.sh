#!/usr/bin/env bash
# 00_setup_env.sh — 服务器：clone 官方 FineSplat + 建独立 Python/CUDA 环境
#
# 严格按官方 README：Python 3.12 / torch 2.10.0+cu130 / gsplat 源码装 QitaoZhao fork。
# fork 必须带 --no-build-isolation，否则构建时看不到 torch 的 CUDA 头。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

INSTALL_DEPS="${INSTALL_DEPS:-1}"
FINESPLAT_REPO="${FINESPLAT_REPO:-$REPO_DIR/../FineSplat}"
export FINESPLAT_REPO
mkdir -p "$PRETRAINED_DIR"

echo "🚀 [00] FineSplat 服务器环境: $CONDA_ENV"
if [ ! -f "$FINESPLAT_REPO/src/model/stage1.py" ]; then
    mkdir -p "$(dirname "$FINESPLAT_REPO")"
    git clone https://github.com/hyebinny/FineSplat.git "$FINESPLAT_REPO" || exit 1
fi
if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    conda create -n "$CONDA_ENV" python=3.12 -y || exit 1
fi
conda activate "$CONDA_ENV" || exit 1

if [ "$INSTALL_DEPS" = "1" ]; then
    pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
        --index-url https://download.pytorch.org/whl/cu130 || exit 1
    pip install -r "$FINESPLAT_REPO/requirements.txt" || exit 1
    # requirements 漏项：pyyaml / plyfile / timm（ptv3.py:24 import DropPath）/ spconv
    pip install pyyaml plyfile timm || exit 1
    # requirements 漏了 spconv（ptv3.py:14 硬 import）；官方没发 cu130 轮子，用 cu126。
    python -c 'import spconv.pytorch' 2>/dev/null || pip install spconv-cu126 || exit 1
    # gsplat：官方指定 fork；--no-build-isolation 让构建期能链接到 torch 自带的 CUDA 头
    pip install "git+https://github.com/QitaoZhao/gsplat.git" --no-build-isolation || exit 1
fi

echo "🔍 验证官方包与 GPU"
python - <<PY
import platform, pathlib, sys, torch, gsplat
repo = pathlib.Path("$FINESPLAT_REPO")
sys.path.insert(0, str(repo))
from src.model import stage1, stage2
print("Python :", platform.python_version())
print("Torch  :", torch.__version__, "CUDA:", torch.version.cuda)
print("gsplat :", getattr(gsplat, "__version__", "?"))
print("GPU    :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
assert torch.cuda.is_available()
assert stage1.__file__.startswith(str(repo))
PY
if [ $? -ne 0 ]; then echo "❌ 环境自检失败" >&2; exit 1; fi
echo "🎉 Done. 下一步: bash finesplat/01_download_models.sh"

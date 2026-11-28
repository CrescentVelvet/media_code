#!/usr/bin/env bash
# 00a_setup_env.sh — WSL：克隆官方两分支 + 建独立 env（复用本机已验证的 torch 2.8/cu128 + gsplat 栈）
# 官方 wide 分支 pin 的是 torch 2.4.1+cu118 / xformers 0.0.28；本机改为 torch 2.8.0+cu128 +
# xformers 0.0.33（gsplat 1.5.3 已在该栈验证可 JIT 编译），版本差异写入 README_wsl.md，不当官方逐项复刻。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

BASE_ENV="${BASE_ENV:-zipsplat}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"
PYPI_INDEX="${PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

echo "🚀 [00a] iLRM WSL 环境: $CONDA_ENV (base=$BASE_ENV)"

if [ ! -f "$ILRM_REPO/README.md" ]; then
    echo "📦 clone main 分支"
    mkdir -p "$(dirname "$ILRM_REPO")"
    LD_LIBRARY_PATH= git clone --depth 1 -b main https://github.com/Gynjn/iLRM.git "$ILRM_REPO" || exit 1
fi
if [ ! -f "$ILRM_WIDE_REPO/README.md" ]; then
    echo "📦 clone wide 分支"
    LD_LIBRARY_PATH= git clone --depth 1 -b wide https://github.com/Gynjn/iLRM.git "$ILRM_WIDE_REPO" || exit 1
fi

if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    if [ "$CONDA_ENV" = "$BASE_ENV" ]; then echo "❌ 不允许原地修改 BASE_ENV" >&2; exit 1; fi
    if [ -d "$HOME/miniconda3/envs/$BASE_ENV" ]; then
        echo "📦 创建独立 env（clone $BASE_ENV，含 torch/gsplat/nvcc）"
        conda create -n "$CONDA_ENV" --clone "$BASE_ENV" -y || exit 1
    else
        echo "❌ 缺少 BASE_ENV=$BASE_ENV，请先确认 torch/gsplat 可用" >&2
        exit 1
    fi
fi
conda activate "$CONDA_ENV" || exit 1

if [ "$INSTALL_DEPS" = "1" ]; then
    echo "📦 补装 xformers（与 torch 2.8 对齐）+ 训练/评测依赖"
    # 坑：base env 带的 flash_attn 2.8.3.post2 超出 xformers 0.0.32 允许的 <=2.8.2，
    # xformers.ops.fmha.flash 会在 import 期 raise ImportError → 整个 xops 不可用。
    # 卸载后 xformers 用自带 bundled flash kernel（sm86 实测可用、32k 序列 0.05 s）。
    pip uninstall -y flash_attn flash-attn >/dev/null 2>&1 || true
    python -c 'import xformers' 2>/dev/null || \
        pip install --index-url "$PYPI_INDEX" --find-links "$WHEEL_DIR" --no-deps "xformers==0.0.32.post2" || exit 1
    pip install --index-url "$PYPI_INDEX" --find-links "$WHEEL_DIR" --timeout 600 \
        "numpy<2" pillow tqdm einops jaxtyping beartype dacite "easydict==1.13" \
        hydra-core "pytorch_lightning<2.5" torchmetrics colorama scikit-image scikit-learn \
        colorspacious matplotlib "moviepy==1.0.3" imageio imageio-ffmpeg timm \
        "transformers==4.30.2" "datasets==2.14.5" rich "lpips==0.1.4" e3nn plyfile \
        tabulate svg.py sk-video wandb opencv-python-headless || exit 1
fi

export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
echo "🔍 验证 torch / xformers / gsplat / GPU"
python - <<'PY'
import platform, torch, xformers, gsplat
print("Python:", platform.python_version())
print("Torch :", torch.__version__, "CUDA:", torch.version.cuda)
print("xformers:", xformers.__version__, "gsplat:", gsplat.__version__)
print("GPU   :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
assert torch.cuda.is_available(), "CUDA 不可用"
PY
if [ $? -ne 0 ]; then echo "❌ 环境自检失败" >&2; exit 1; fi
echo "🎉 Done. 下一步: bash ilrm/01_download_models.sh"

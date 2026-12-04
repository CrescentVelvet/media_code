#!/usr/bin/env bash
# 00_setup_env.sh — 服务器版：clone 官方 UMVP + 建 conda env + 装依赖 + 编译 CUDA 扩展
#
# 官方 README（2026-12-04 拉取）：
#   python 3.11 / requirements.txt 钉 torch==2.9.1 + torchvision==0.24.1+cu130
#   rendering_cuda (submodule, Gynjn/gsplat, 1.5.3+hb) 与 sh_cuda (mvp_cuda) 都要就地编译
#
# 本机 WSL 用 00a_setup_env.sh（源/路径不同）。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

INSTALL_DEPS="${INSTALL_DEPS:-1}"
BUILD_KERNELS="${BUILD_KERNELS:-1}"
PYPI_INDEX="${PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PYTORCH_INDEX="${PYTORCH_INDEX:-https://download.pytorch.org/whl/cu130}"

echo "🚀 [00] UMVP 环境: $CONDA_ENV"
echo "  📁 官方仓: $UMVP_REPO"

# ---- 1. clone 官方仓 + submodule ----
if [ ! -f "$UMVP_REPO/inference.py" ]; then
    mkdir -p "$(dirname "$UMVP_REPO")"
    echo "📦 clone UMVP（含 submodule: Gynjn/gsplat、glm）"
    git clone --recurse-submodules https://github.com/yang-gwon2/UMVP.git "$UMVP_REPO" || exit 1
else
    echo "⏭️  官方仓已存在"
    ( cd "$UMVP_REPO" && git submodule update --init --recursive ) || exit 1
fi
[ -f "$UMVP_REPO/rendering_cuda/setup.py" ] || { echo "❌ rendering_cuda submodule 未初始化" >&2; exit 1; }
[ -d "$UMVP_REPO/sh_cuda/csrc/third_party/glm" ] || { echo "❌ glm submodule 未初始化" >&2; exit 1; }

# ---- 2. conda env ----
if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    echo "📦 创建 env $CONDA_ENV（python 3.11）"
    conda create -n "$CONDA_ENV" python=3.11 -y || exit 1
fi
conda activate "$CONDA_ENV" || exit 1

# ---- 3. 依赖 ----
if [ "$INSTALL_DEPS" = "1" ]; then
    echo "📦 安装 torch 2.9.1+cu130"
    python -c 'import torch' 2>/dev/null || \
        pip install --index-url "$PYTORCH_INDEX" --extra-index-url "$PYPI_INDEX" --timeout 900 \
            "torch==2.9.1+cu130" "torchvision==0.24.1+cu130" || exit 1

    echo "📦 安装官方 requirements"
    pip install --index-url "$PYPI_INDEX" --find-links "${WHEEL_DIR:-$HOME/wheel}" --timeout 600 \
        -r "$UMVP_REPO/requirements.txt" || exit 1
fi

# ---- 4. 编译 CUDA 扩展 ----
if [ "$BUILD_KERNELS" = "1" ]; then
    # conda 装的 gcc_linux-64 / gxx_linux-64 只提供 x86_64-conda-linux-gnu-* 前缀名，
    # 但 torch cpp_extension 找的是裸 gcc/g++。activation 脚本会设置 CC/CXX，
    # 这里再显式导出一遍，避免某些 shell 下未生效。
    if [ -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" ]; then
        export CC="${CC:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc}"
        export CXX="${CXX:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++}"
        export LDSHARED="${LDSHARED:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc -shared}"
    fi
    export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
    export PATH="$CUDA_HOME/bin:$PATH"
    export MAX_JOBS="${MAX_JOBS:-8}"
    echo "🎮 CUDA_HOME=$CUDA_HOME"
    nvcc --version | tail -2

    echo "🔨 编译 rendering_cuda（gsplat 1.5.3+hb）"
    ( cd "$UMVP_REPO/rendering_cuda" && rm -rf build && pip install . --no-build-isolation ) || exit 1

    echo "🔨 编译 sh_cuda（mvp_cuda，球谐 opacity）"
    ( cd "$UMVP_REPO/sh_cuda" && rm -rf build && pip install . --no-build-isolation ) || exit 1
fi

# ---- 5. 自检 ----
echo "🔍 自检"
python "$SCRIPT_DIR/05_check_env.py" || exit 1
echo "🎉 Done. 下一步: bash umvp/01_download_models.sh"

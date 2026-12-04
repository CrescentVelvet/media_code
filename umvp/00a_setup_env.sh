#!/usr/bin/env bash
# 00a_setup_env.sh — WSL 本机版：clone 官方 UMVP + 建独立 env + 装依赖 + 编译 CUDA 扩展
#
# 与 00_setup_env.sh 的差异（都是本机实测约束，2026-12-04）：
#  1. 本机 WSL 没有系统级 gcc/g++/cmake/nvcc，全靠 conda env 内的工具链；
#     故 env 里要装 gcc_linux-64=12 / gxx_linux-64=12 / cuda-nvcc=13.0。
#  2. GitHub git 协议直连会超时（curl github.com -> 000），必须走 10808 代理。
#  3. download.pytorch.org 直连 1.7MB/s，比阿里云镜像（0.22MB/s）快 7 倍，torch 走官方源。
#  4. 从零建 env，不 clone mvp（torch 2.4.1 vs 2.9.1，CUDA 扩展 ABI 不兼容）。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

INSTALL_DEPS="${INSTALL_DEPS:-1}"
BUILD_KERNELS="${BUILD_KERNELS:-1}"
PYPI_INDEX="${PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PYTORCH_INDEX="${PYTORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
# GitHub 直连不通，必须经 v2rayN；国内源与 pytorch 官方源排除代理
_vpn_host="$(ip route show default 2>/dev/null | awk '{print $3}' | head -1)"
if [ -n "$_vpn_host" ] && curl -s -o /dev/null -m 5 "http://$_vpn_host:10808" 2>/dev/null; then
    export https_proxy="http://$_vpn_host:10808" http_proxy="http://$_vpn_host:10808"
fi
export no_proxy="localhost,127.0.0.1,download.pytorch.org,pypi.tuna.tsinghua.edu.cn,tsinghua.edu.cn,mirrors.aliyun.com,aliyun.com"

echo "🚀 [00a] UMVP WSL 环境: $CONDA_ENV"
echo "  📁 官方仓: $UMVP_REPO"
echo "  🌐 代理: ${https_proxy:-none}"

# ---- 1. clone 官方仓 + submodule ----
if [ ! -f "$UMVP_REPO/inference.py" ]; then
    mkdir -p "$(dirname "$UMVP_REPO")"
    echo "📦 clone UMVP（含 submodule）"
    git clone --recurse-submodules https://github.com/yang-gwon2/UMVP.git "$UMVP_REPO" || exit 1
else
    echo "⏭️  官方仓已存在"
    ( cd "$UMVP_REPO" && git submodule update --init --recursive ) || exit 1
fi
[ -f "$UMVP_REPO/rendering_cuda/setup.py" ] || { echo "❌ rendering_cuda submodule 未初始化" >&2; exit 1; }
[ -d "$UMVP_REPO/sh_cuda/csrc/third_party/glm" ] || { echo "❌ glm submodule 未初始化" >&2; exit 1; }

# ---- 2. conda env（工具链 + CUDA 13.0 一起装）----
if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    echo "📦 创建 env $CONDA_ENV（python 3.11 + gcc12 + CUDA 13.0 nvcc）"
    conda create -n "$CONDA_ENV" python=3.11 -y || exit 1
    conda install -n "$CONDA_ENV" -y -c conda-forge -c nvidia \
        gcc_linux-64=12 gxx_linux-64=12 cmake ninja \
        "cuda-version=13.0" cuda-nvcc cuda-cudart-dev cuda-cccl cuda-nvrtc-dev || exit 1
else
    echo "⏭️  env 已存在"
fi
conda activate "$CONDA_ENV" || exit 1

# ---- 3. 依赖 ----
if [ "$INSTALL_DEPS" = "1" ]; then
    echo "📦 安装 torch 2.9.1+cu130"
    python -c 'import torch' 2>/dev/null || \
        pip install --no-cache-dir --timeout 900 --retries 5 \
            --index-url "$PYTORCH_INDEX" --extra-index-url "$PYPI_INDEX" \
            --find-links "${WHEEL_DIR:-/mnt/d/wheel}" \
            "torch==2.9.1+cu130" "torchvision==0.24.1+cu130" || exit 1

    echo "📦 安装官方 requirements"
    pip install --no-cache-dir --timeout 600 --retries 5 \
        --index-url "$PYPI_INDEX" --find-links "${WHEEL_DIR:-/mnt/d/wheel}" \
        -r "$UMVP_REPO/requirements.txt" || exit 1
fi

# ---- 4. 编译 CUDA 扩展 ----
if [ "$BUILD_KERNELS" = "1" ]; then
    # conda 的 gcc_linux-64 只提供 x86_64-conda-linux-gnu-* 前缀名；torch cpp_extension
    # 找裸 gcc/g++，必须显式导出 CC/CXX。
    export CC="${CC:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc}"
    export CXX="${CXX:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++}"
    export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
    export PATH="$CUDA_HOME/bin:$PATH"
    export MAX_JOBS="${MAX_JOBS:-8}"
    echo "🎮 CUDA_HOME=$CUDA_HOME"
    nvcc --version | tail -2

    echo "🔨 编译 rendering_cuda（gsplat 1.5.3+hb）"
    ( cd "$UMVP_REPO/rendering_cuda" && rm -rf build && pip install . --no-build-isolation ) || exit 1

    echo "🔨 编译 sh_cuda（mvp_cuda）"
    ( cd "$UMVP_REPO/sh_cuda" && rm -rf build && pip install . --no-build-isolation ) || exit 1
fi

# ---- 5. 自检 ----
echo "🔍 自检"
python "$SCRIPT_DIR/05_check_env.py" || exit 1
echo "🎉 Done. 下一步: bash umvp/01_download_models.sh"

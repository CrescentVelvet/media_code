#!/usr/bin/env bash
# 02_build_kernels.sh — 编译两个 CUDA 扩展（rendering_cuda 的 gsplat + sh_cuda 的 mvp_cuda）
#
# 为什么要单独一步：编译常因工具链/ABI 问题失败，跟装依赖混在一起时很难判断是哪一环。
# 本脚本把工具链导出、编译、验证分开，失败点明确。
#
# 关键约束（2026-12-04 本机实测）：
#  - conda 的 gcc_linux-64 只提供 x86_64-conda-linux-gnu-gcc 前缀名，
#    torch.utils.cpp_extension 找裸 gcc/g++，必须导出 CC/CXX；
#  - nvcc 来自 conda env 的 cuda-nvcc 13.0（本机 WSL 无系统级 CUDA）；
#  - CUDA 扩展必须用 --no-build-isolation，否则 pip 会新建隔离环境、拿不到当前 torch。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

JOBS="${MAX_JOBS:-8}"
export MAX_JOBS="$JOBS"

echo "🚀 [02] 编译 CUDA 扩展"
echo "  📁 $UMVP_REPO"

# ---- 工具链 ----
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
export PATH="$CUDA_HOME/bin:$PATH"
echo "  🔧 CC  = $CC"
echo "  🔧 CXX = $CXX"
echo "  🔧 CUDA_HOME = $CUDA_HOME"
[ -x "$CC" ] || { echo "❌ 缺 gcc：conda install -n $CONDA_ENV -c conda-forge gcc_linux-64=12" >&2; exit 1; }
nvcc --version | tail -2

python - <<'PY'
import torch
print(f"  🎮 torch {torch.__version__} / cuda {torch.version.cuda} / arch {torch.cuda.get_arch_list()}")
PY

# ---- gsplat（rendering_cuda）----
echo "🔨 [1/2] rendering_cuda (gsplat 1.5.3+hb)"
( cd "$UMVP_REPO/rendering_cuda" && rm -rf build && \
  pip install . --no-build-isolation 2>&1 | tail -8 )
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "❌ gsplat 编译失败" >&2; exit 1; }

# ---- mvp_cuda（sh_cuda）----
echo "🔨 [2/2] sh_cuda (mvp_cuda)"
( cd "$UMVP_REPO/sh_cuda" && rm -rf build && \
  pip install . --no-build-isolation 2>&1 | tail -8 )
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "❌ mvp_cuda 编译失败" >&2; exit 1; }

# ---- 验证 ----
echo "🔍 验证扩展"
python "$SCRIPT_DIR/05_check_env.py" || exit 1
echo "🎉 Done."

#!/usr/bin/env bash
# 本机编译 MVP 两个 CUDA 扩展（wsl 内直接跑，避免 wsl -lc 的变量展开问题）
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp

ENVDIR=/home/velvet/miniconda3/envs/mvp
export CC="$ENVDIR/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$ENVDIR/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export CUDA_HOME="$ENVDIR"
export MAX_JOBS=6

echo "=== 工具链"
"$CC" --version | head -1
"$ENVDIR/bin/nvcc" --version | tail -2
echo "CC=$CC"
echo "CUDA_HOME=$CUDA_HOME"

echo ""
echo "=== [1/2] rendering_cuda (Gynjn/gsplat fork)"
cd /mnt/c/code/MVP/rendering_cuda || { echo "CD_FAIL"; exit 1; }
echo "commit: $(git rev-parse HEAD)"
pip install . --no-build-isolation --no-cache-dir 2>&1 | tail -30
RC1=${PIPESTATUS[0]}
echo "RENDERING_CUDA_EXIT=$RC1"

echo ""
echo "=== [2/2] sh_cuda (mvp_cuda)"
cd /mnt/c/code/MVP/sh_cuda || { echo "CD_FAIL"; exit 1; }
pip install . --no-build-isolation --no-cache-dir 2>&1 | tail -30
RC2=${PIPESTATUS[0]}
echo "SH_CUDA_EXIT=$RC2"

exit $(( RC1 + RC2 ))

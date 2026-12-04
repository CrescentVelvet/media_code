#!/usr/bin/env bash
# 04_link_cuda_headers.sh — 把 pip 装来的 CUDA 13 头文件接进 conda env 的 include/
#
# 问题（2026-12-04 实测）：
#   torch 2.9.1+cu130 的 ATen 头（CUDAContextLight.h:8）直接 #include <cusparse.h>，
#   而 conda 的 cuda-cusparse-dev 在 nvidia channel 上不存在（只有 libcusparse 运行时），
#   cuSPARSE/cuBLAS 的头文件实际由 pip 的 nvidia-*-cu13 wheel 提供，落在
#     <env>/lib/python3.11/site-packages/nvidia/cu13/include/
#   nvcc 默认只搜 <env>/include，于是编译 mvp_cuda 报 cusparse.h: No such file。
#
# 做法：把 cu13/include 下的内容软链到 <env>/include（不复制，不覆盖已有同名文件）。
# 幂等：重复跑只会补缺失的链接。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

ENV_ROOT="$HOME/miniconda3/envs/$CONDA_ENV"
CU13="$ENV_ROOT/lib/python3.11/site-packages/nvidia/cu13/include"
INC="$ENV_ROOT/include"

[ -d "$CU13" ] || { echo "❌ 找不到 $CU13（torch 的 cu13 wheel 没装？）" >&2; exit 1; }

echo "🔗 链接 CUDA 头: $CU13 -> $INC"
n_new=0
n_skip=0
for src in "$CU13"/*; do
    name="$(basename "$src")"
    dst="$INC/$name"
    if [ -e "$dst" ] || [ -L "$dst" ]; then
        n_skip=$((n_skip + 1))
        continue
    fi
    ln -s "$src" "$dst" && n_new=$((n_new + 1))
done

echo "  ✅ 新建 $n_new 个链接，跳过 $n_skip 个已存在"
for h in cusparse.h cublas_v2.h cublasLt.h; do
    if [ -e "$INC/$h" ]; then
        echo "  ✅ $h -> $(readlink -f "$INC/$h" 2>/dev/null || echo "$INC/$h")"
    else
        echo "  ❌ 仍缺 $h"
    fi
done
echo "🎉 Done. 现在可编译 mvp_cuda"

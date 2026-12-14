#!/usr/bin/env bash
# 51_run_flops.sh — 实测 patch/gpp 组合的 FLOPs（WSL 侧）。
#
# 环境（PLAYBOOK §2.11）：python=finesplat  CUDA_HOME=vggt_human  gcc=flashworld(12.4)
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E=$HOME/miniconda3/envs/finesplat
CU=$HOME/miniconda3/envs/vggt_human
GCC=$HOME/miniconda3/envs/flashworld/bin
export CUDA_HOME="$CU" PATH="$GCC:$CU/bin:$E/bin:/usr/bin:/bin" CC="$GCC/gcc" CXX="$GCC/g++"

if [ ! -f "$CUDA_HOME/include/cuda_runtime_api.h" ]; then
    echo "❌ CUDA_HOME=$CUDA_HOME 缺 include/cuda_runtime_api.h（PLAYBOOK §5.1）" >&2
    exit 1
fi

"$E/bin/python" "$SCRIPT_DIR/50_flops_patch_gpp.py" \
    --repo "${REPO:-/mnt/c/code/2Xplat}" \
    --out "${OUT:-/mnt/d/output/results/hisilicon_bench/flops_patch_gpp.json}"

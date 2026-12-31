#!/usr/bin/env bash
# 84_render_feedforward_videos.sh — 前馈式测试用例三臂视频渲染（WSL，finesplat env）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E=$HOME/miniconda3/envs/finesplat
CU=$HOME/miniconda3/envs/vggt_human
GCC=$HOME/miniconda3/envs/flashworld/bin
export CUDA_HOME="$CU"
export PATH="$GCC:$CU/bin:$E/bin:/usr/bin:/bin"
export CC="$GCC/gcc" CXX="$GCC/g++"
[ -f "$CUDA_HOME/include/cuda_runtime_api.h" ] || { echo "❌ CUDA_HOME 缺头文件" >&2; exit 1; }
"$E/bin/python" "$SCRIPT_DIR/84_render_feedforward_videos.py" "$@"
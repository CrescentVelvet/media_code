#!/usr/bin/env bash
# 点云 RGB 回投渲染（59 号）。用法：
#   bash 59_render_pointcloud_rgb.sh                 # 默认 rgb,capture,sfm × 视角 0,4,5
#   VIEWS=0,3,8 bash 59_render_pointcloud_rgb.sh     # 换渲染视角
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$HOME/miniconda3/envs/da3_human/bin/python}"
cd "$SCRIPT_DIR"
exec "$PY" 59_render_pointcloud_rgb.py "$@"

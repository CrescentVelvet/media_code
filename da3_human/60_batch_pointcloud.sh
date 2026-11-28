#!/usr/bin/env bash
# 60_batch_pointcloud.sh — 批量跑数据集里所有 case 的三模式点云 + 一致性 + 回投渲染。
# 用法：
#   bash 60_batch_pointcloud.sh                       # 全部案例，跳过已完成的
#   CASES=case3_nopose_recentered bash 60_batch_pointcloud.sh
#   DRY_RUN=1 bash 60_batch_pointcloud.sh             # 只打印计划
#   SKIP_DONE=0 bash 60_batch_pointcloud.sh           # 强制重跑
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_env.sh"
PY="${PY:-python}"
cd "$SCRIPT_DIR"
exec "$PY" 60_batch_pointcloud.py "$@"

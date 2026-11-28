#!/usr/bin/env bash
# 通用入口：对任一 nopose_recentered 样例跑 07 输入包 → 09 H+ 推理 → 10 融合与诊断。
#
# 用法（WSL）：
#   CASE_DIR=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case2_nopose_recentered \
#     bash 11_run_case.sh
#
# 可选：SKIP_INFER=1 复用已有 depth/（只重跑融合）；其余调参见 09/10 脚本头。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "${CASE_DIR:-}" ]; then
    echo "❌ ERROR: CASE_DIR is required (sample dir, WSL path)" >&2
    exit 1
fi
if [ ! -d "$CASE_DIR" ]; then
    echo "❌ ERROR: CASE_DIR not found: $CASE_DIR" >&2
    exit 1
fi
export CASE_DIR

echo "🎯 [11] case bundle: $CASE_DIR"

bash "$SCRIPT_DIR/07_prepare_case1.sh" || { echo "❌ FAILED at 07" >&2; exit 1; }
if [ "${SKIP_INFER:-0}" != "1" ]; then
    bash "$SCRIPT_DIR/09_run_case1_inference.sh" || { echo "❌ FAILED at 09" >&2; exit 1; }
fi
bash "$SCRIPT_DIR/10_run_case1_fusion.sh" || { echo "❌ FAILED at 10" >&2; exit 1; }

echo "🎉 Done: $CASE_DIR/depth_pro_2_pointcloud/depth_pro_2.ply"

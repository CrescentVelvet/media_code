#!/usr/bin/env bash
# 49_build_fiveway_ppt.sh — 五方对比 PPT 构建（本机 Windows 侧跑）。
#
# 依赖产物：
#   $B/fiveway.csv                       46 号
#   $B/fiveway_stats.json                46 号
#   $B/flops_patch_gpp.json             50/51 号（缺则跳过 FLOPs 页）
#   $B/figures_fiveway/fiveway_{avg,curve}.png   47 号
#   $B/fiveway_video/<case>/<arm>/{frames,walkthrough.mp4}   45 号
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="/d/output/results/hisilicon_bench"
OUT="${OUT:-/d/ppt/20261214-海思vsFineSplat五方对比.pptx}"

python "$SCRIPT_DIR/48_build_fiveway_ppt.py" \
    --csv      "$B/fiveway.csv" \
    --stats    "$B/fiveway_stats.json" \
    --flops    "$B/flops_patch_gpp.json" \
    --fig-dir  "$B/figures_fiveway" \
    --vid-root "$B/fiveway_video" \
    --out      "$OUT" \
    --work     "$SCRIPT_DIR/.work_fiveway" \
    --expect   34

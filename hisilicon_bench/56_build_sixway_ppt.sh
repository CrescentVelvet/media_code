#!/usr/bin/env bash
# 56_build_sixway_ppt.sh — 六方对比 PPT 构建（本机 Windows 侧跑）。
#
# 依赖产物：
#   $B/sixway.csv                        53 号
#   $B/sixway_stats.json                 53 号
#   $B/flops_patch_gpp.json              50/51 号（**必需**，结论页引用 depth3x 算力比）
#   $B/figures_sixway/sixway_{avg,curve}.png   54 号
#   $B/sixway_video/<case>/<arm>/{frames,walkthrough.mp4}   52 号
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="/d/output/results/hisilicon_bench"
OUT="${OUT:-/d/ppt/20261215-海思vsFineSplat六方对比.pptx}"

python "$SCRIPT_DIR/55_build_sixway_ppt.py" \
    --csv      "$B/sixway.csv" \
    --stats    "$B/sixway_stats.json" \
    --flops    "$B/flops_patch_gpp.json" \
    --fig-dir  "$B/figures_sixway" \
    --vid-root "$B/sixway_video" \
    --out      "$OUT" \
    --work     "$SCRIPT_DIR/.work_sixway" \
    --expect   34

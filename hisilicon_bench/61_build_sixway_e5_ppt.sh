#!/usr/bin/env bash
# 61_build_sixway_e5_ppt.sh — 六方对比 PPT 构建（E5 cascade 版，本机 Windows 侧跑）。
#
# 依赖产物：
#   $B/sixway_e5.csv                        57 号
#   $B/sixway_e5_stats.json                 57 号
#   $B/flops_patch_gpp.json                 50/51 号（**必需**，结论页引用 E5 算力比）
#   $B/figures_sixway_e5/sixway_e5_{avg,curve}.png   59 号
#   $B/sixway_e5_video/<case>/<arm>/{frames,walkthrough.mp4}   58 号
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="/d/output/results/hisilicon_bench"
OUT="${OUT:-/d/ppt/20261216-海思vsFineSplat六方对比E5.pptx}"

python "$SCRIPT_DIR/60_build_sixway_e5_ppt.py" \
    --csv      "$B/sixway_e5.csv" \
    --stats    "$B/sixway_e5_stats.json" \
    --flops    "$B/flops_patch_gpp.json" \
    --fig-dir  "$B/figures_sixway_e5" \
    --vid-root "$B/sixway_e5_video" \
    --out      "$OUT" \
    --work     "$SCRIPT_DIR/.work_sixway_e5" \
    --expect   34

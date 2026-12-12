#!/usr/bin/env bash
# 四方对比 PPT 构建（本机 Windows 侧跑，需要 python-pptx + node/slidep）
# 依赖产物：
#   /d/output/results/hisilicon_bench/fourway.csv
#   /d/output/results/hisilicon_bench/figures_fourway/fourway_{avg,curve}.png
#   /d/output/results/hisilicon_bench/figures_fourway/strips/strip_case*.png
#   /d/output/results/hisilicon_bench/fourway_video/<case>/<arm>/{frames,walkthrough.mp4}
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="/d/output/results/hisilicon_bench"
OUT="/d/ppt/20261212-海思vsFineSplat896四方对比.pptx"

python "$SCRIPT_DIR/40_build_fourway_ppt.py" \
    --csv       "$B/fourway.csv" \
    --fig-dir   "$B/figures_fourway" \
    --strip-dir "$B/figures_fourway/strips" \
    --vid-root  "$B/fourway_video" \
    --out       "$OUT" \
    --work      "$SCRIPT_DIR/.work_fourway" \
    --expect    34

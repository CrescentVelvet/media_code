#!/usr/bin/env bash
# 34 例 held-out target 评测：8 input + 2 target，两档 gs
# 每例用满 10 张图，target 与主榜的 8 视角子集互补
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

IN_VIEWS="${IN_VIEWS:-0,1,3,4,5,6,8,9}"
TARGET_VIEWS="${TARGET_VIEWS:-2,7}"

echo "🚀 [11c] held-out target：34 例 × gs{2,4}"
echo "  🎯 input [$IN_VIEWS] / target [$TARGET_VIEWS]"

for d in "$CASES_ROOT"/case*_nopose_recentered; do
    [ -d "$d" ] || continue
    NAME="$(basename "$d")"
    CAM="$MOCA_ROOT/cameras/${NAME}_cameras_mvp.json"
    [ -f "$CAM" ] || python "$SCRIPT_DIR/10_convert_hisilicon_cameras.py" \
        --case-dir "$d" --out "$CAM" >/dev/null 2>&1
    for GS in 2 4; do
        OUT="$MOCA_ROOT/mvp8t_gs${GS}/$NAME"
        [ -f "$OUT/psnr_target.json" ] && continue
        mkdir -p "$OUT"
        cp -f "$CAM" "$OUT/cameras_mvp.json"
        SRC_DIR="$d" OUT_DIR="$OUT" BG=1.0 MVP_GROUP_SIZE="$GS" \
            IN_VIEWS="$IN_VIEWS" TARGET_VIEWS="$TARGET_VIEWS" \
            python "$SCRIPT_DIR/11c_infer_heldout.py" 2>&1 | grep -E "🎉|❌" | sed "s/^/  [$NAME gs$GS] /"
    done
done
echo "🎉 held-out 结束"

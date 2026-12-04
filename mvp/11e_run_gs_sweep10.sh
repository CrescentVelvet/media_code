#!/usr/bin/env bash
# 10 视角（主榜口径）下的 group_size 扫描：gs ∈ {1,2,5,10}
#
# 为什么必须补这组：
#   主榜是 10 视角 + gs=2（官方 4 不能整除 10）。8 视角实验发现 gs 越大 PSNR 越低，
#   但那是在 8 视角下测的。要判断「主榜 25.394 是否因 gs=2 而偏高」，
#   必须在**主榜同一视角数**上扫 gs，才能直接读差值。
#
#   gs=1  : 10 组 × 1 视角，stage2 组内无跨视角（下界参考）
#   gs=2  : 5 组 × 2 视角（主榜现有）
#   gs=5  : 2 组 × 5 视角（10 视角下最大的合法中间档，最接近官方 4 的组规模）
#   gs=10 : 1 组 × 10 视角，stage2 全视角（上界参考）
#
#   官方 gs=4 在 10 视角下不合法（10%4≠0），由 gs=5 / gs=10 夹逼估计。
cd "$(dirname "$0")/.." 2>/dev/null || true
mvp_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$mvp_dir/_env.sh"

for GS in 1 5 10; do
    for d in "$CASES_ROOT"/case*_nopose_recentered; do
        [ -d "$d" ] || continue
        NAME="$(basename "$d")"
        OUT="$MOCA_ROOT/mvp10g_gs${GS}/$NAME"
        [ -f "$OUT/psnr.json" ] && continue
        CAM="$MOCA_ROOT/cameras/${NAME}_cameras_mvp.json"
        [ -f "$CAM" ] || python "$mvp_dir/10_convert_hisilicon_cameras.py" \
            --case-dir "$d" --out "$CAM" >/dev/null 2>&1
        mkdir -p "$OUT"
        cp -f "$CAM" "$OUT/cameras_mvp.json"
        SRC_DIR="$d" OUT_DIR="$OUT" BG=1.0 MVP_GROUP_SIZE="$GS" VIEW_SUBSET="" \
            python "$mvp_dir/11_infer_case.py" 2>&1 | grep -E "🎉|❌" \
            | sed "s/^/  [$NAME gs$GS] /"
    done
done
echo "🎉 10 视角 gs 扫描结束"

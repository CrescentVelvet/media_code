#!/usr/bin/env bash
# 18_export_s1_sfm_ply.sh — 只把 s1_sfm 的 point_cloud.ply 按固定命名补导出到 ply/
#
# 16_batch_quad_cases.sh 会连带重跑四模式推理 + 轨迹视频，代价太大；
# 这里只做「找文件 → 复制 → 报告」，用于在 17 跑完后补齐第三方位姿的点云。
#
# 命名与 16 一致：ply/<case>_s1_sfm.ply
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

CASES_ROOT="${CASES_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
[ -d "$CASES_ROOT" ] || { echo "❌ CASES_ROOT 不存在: $CASES_ROOT" >&2; exit 1; }

echo "🚀 [18] 补导出 s1_sfm PLY @ $CASES_ROOT"
OK=0; SKIP=0
while IFS= read -r CASE_DIR; do
    CASE_NAME="$(basename "$CASE_DIR")"
    SHORT="${CASE_NAME%%_*}"
    FS="$CASE_DIR/finesplat"
    SRC="$FS/s1_sfm/000001_$SHORT/point_cloud.ply"
    DST="$FS/ply/${CASE_NAME}_s1_sfm.ply"

    if [ ! -f "$SRC" ]; then
        echo "  ⏭  $CASE_NAME：无 s1_sfm 点云（SfM 缺位或未跑），跳过"
        SKIP=$((SKIP + 1))
        continue
    fi
    mkdir -p "$FS/ply"
    cp -f "$SRC" "$DST"
    SZ=$(du -h "$DST" | cut -f1)
    NG=$(python -c '
import sys
from plyfile import PlyData
print(PlyData.read(sys.argv[1])["vertex"].count)
' "$DST" 2>/dev/null || echo "?")
    echo "  💾 $CASE_NAME → ply/${CASE_NAME}_s1_sfm.ply  ($SZ, $NG 高斯)"
    OK=$((OK + 1))
done < <(find "$CASES_ROOT" -maxdepth 1 -type d -name 'case*_nopose_recentered' | sort -V)

echo
echo "════════ 完成：导出 $OK，跳过 $SKIP ════════"

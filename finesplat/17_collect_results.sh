#!/usr/bin/env bash
# 17_collect_results.sh — 把批量四模式的产物从样例目录汇总到 D:\output\results\finesplat_results
#
# 为什么要这个脚本：16 把产物留在各 case 自己的 finesplat/ 下（方便断点续跑），
# 但交付/存档要一个整齐的结果目录，且体积大头（中间 s*/ 渲染帧）不该进结果包。
#
# 搬运内容（每例一个子目录 <case>_nopose_recentered/）：
#   ply/         4 个 PLY（s1_np / s1_p / s2_np / s2_p）
#   orbit_*/     orbit.mp4 + cameras.json + 少量封面帧
#   logs/        *.log / *.sec
#   quad_summary.{csv,md}
#   <case>_cameras_finesplat.json
#   s*/          仅保留 metrics.json / summary.csv / average_metrics.txt / cameras.json
#
# 用法：
#   bash finesplat/17_collect_results.sh                 # 全量
#   ONLY=3,5,12 bash finesplat/17_collect_results.sh     # 只搬指定编号
#   DRY=1 bash finesplat/17_collect_results.sh           # 只打印，不写
#   FORCE=1                                              # 覆盖已有（默认跳过已存在）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

CASES_ROOT="${CASES_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
DST="${DST:-/mnt/d/output/results/finesplat_results}"
ONLY="${ONLY:-}"
DRY="${DRY:-0}"
FORCE="${FORCE:-0}"
FRAME_KEEP="${FRAME_KEEP:-3}"   # 每个 orbit 只留前 N 帧做缩略图，其余丢弃

[ -d "$CASES_ROOT" ] || { echo "❌ CASES_ROOT 不存在: $CASES_ROOT" >&2; exit 1; }

# 收集样例目录
mapfile -t CASES < <(find "$CASES_ROOT" -maxdepth 1 -type d -name 'case*_nopose_recentered' | sort -V)
[ ${#CASES[@]} -gt 0 ] || { echo "❌ 没找到样例目录" >&2; exit 1; }

if [ -n "$ONLY" ]; then
    IFS=',' read -r -a _want <<< "$ONLY"
    _picked=()
    for c in "${CASES[@]}"; do
        n="$(basename "$c" | sed 's/^case//; s/_nopose_recentered$//')"
        for w in "${_want[@]}"; do
            [ "$n" = "$w" ] && _picked+=("$c") && break
        done
    done
    CASES=("${_picked[@]}")
    [ ${#CASES[@]} -gt 0 ] || { echo "❌ ONLY=$ONLY 没匹配到样例" >&2; exit 1; }
fi

echo "🚀 [17] 汇总 ${#CASES[@]} 例：$CASES_ROOT → $DST"
[ "$DRY" = "1" ] && echo "   (DRY=1，不实际复制)"
[ "$DRY" = "1" ] || mkdir -p "$DST"

n_ok=0; n_skip=0; n_bad=0
for CASE_DIR in "${CASES[@]}"; do
    NAME="$(basename "$CASE_DIR")"
    SRC="$CASE_DIR/finesplat"
    OUT="$DST/$NAME"

    if [ ! -d "$SRC" ]; then
        echo "  ⚠️  跳过 $NAME：无 finesplat/ 产物"
        n_bad=$((n_bad + 1)); continue
    fi
    if [ -d "$OUT" ] && [ "$FORCE" != "1" ]; then
        echo "  ⏭  $NAME：已存在（FORCE=1 覆盖）"
        n_skip=$((n_skip + 1)); continue
    fi
    if [ "$DRY" = "1" ]; then
        echo "  📄 $NAME ← $(du -sh "$SRC" | cut -f1)"
        n_ok=$((n_ok + 1)); continue
    fi

    mkdir -p "$OUT"
    # 1) 汇总表 + 相机 JSON
    cp -f "$SRC"/quad_summary.csv "$OUT"/ 2>/dev/null
    cp -f "$SRC"/quad_summary.md  "$OUT"/ 2>/dev/null
    cp -f "$SRC"/*_cameras_finesplat.json "$OUT"/ 2>/dev/null

    # 2) PLY（4 个）
    if [ -d "$SRC/ply" ]; then
        mkdir -p "$OUT/ply"
        cp -f "$SRC"/ply/*.ply "$OUT/ply"/ 2>/dev/null
    fi

    # 3) 轨迹视频：mp4 + cameras.json + 前 N 帧缩略
    for od in "$SRC"/orbit_*; do
        [ -d "$od" ] || continue
        tag="$(basename "$od")"
        mkdir -p "$OUT/$tag"
        cp -f "$od"/orbit.mp4 "$OUT/$tag"/ 2>/dev/null
        cp -f "$od"/*.json    "$OUT/$tag"/ 2>/dev/null
        if [ -d "$od/frames" ]; then
            mkdir -p "$OUT/$tag/frames"
            find "$od/frames" -maxdepth 1 -type f -name '*.png' | sort | head -n "$FRAME_KEEP" \
                | while read -r f; do cp -f "$f" "$OUT/$tag/frames"/; done
        fi
    done

    # 4) 日志
    if [ -d "$SRC/logs" ]; then
        mkdir -p "$OUT/logs"
        cp -f "$SRC"/logs/*.log "$OUT/logs"/ 2>/dev/null
        cp -f "$SRC"/logs/*.sec "$OUT/logs"/ 2>/dev/null
        cp -f "$SRC"/logs/*.err "$OUT/logs"/ 2>/dev/null
    fi

    # 5) 各模式的轻量指标（渲染帧/点云本体不搬）
    for md in s1_np s1_p s2_np s2_p; do
        [ -d "$SRC/$md" ] || continue
        mkdir -p "$OUT/$md"
        cp -f "$SRC/$md"/summary.csv          "$OUT/$md"/ 2>/dev/null
        cp -f "$SRC/$md"/average_metrics.txt  "$OUT/$md"/ 2>/dev/null
        cp -f "$SRC/$md"/run_config.yaml      "$OUT/$md"/ 2>/dev/null
        find "$SRC/$md" -maxdepth 2 -name 'metrics.json' -o -maxdepth 2 -name 'cameras.json' \
            | while read -r f; do
                sub="$(basename "$(dirname "$f")")"
                mkdir -p "$OUT/$md/$sub"
                cp -f "$f" "$OUT/$md/$sub"/
            done
    done

    echo "  ✅ $NAME  $(du -sh "$OUT" | cut -f1)"
    n_ok=$((n_ok + 1))
done

echo "────────────────────────────────────"
echo "✅ 完成 $n_ok 例  ⏭ 跳过 $n_skip 例  ⚠️ 失败 $n_bad 例"
[ "$DRY" = "1" ] || echo "📦 结果目录：$DST  总计 $(du -sh "$DST" | cut -f1)"

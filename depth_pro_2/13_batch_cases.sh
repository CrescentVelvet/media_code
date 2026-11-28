#!/usr/bin/env bash
# 批量：CASE_ROOT 下每个 case*_nopose_recentered 依次跑 07→09→10（11 薄壳）+ 12 新机位，
# 全部结束后汇总成 batch_summary.{csv,json,png}。
#
# 用法（WSL）：
#   CASE_ROOT=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2 bash 13_batch_cases.sh
# 只跑部分：ONLY="case5_nopose_recentered case14_nopose_recentered"
# 重跑已完成：SKIP_DONE=0（默认 1 = 有 summary.json 就跳过）
# 跳过新机位：SKIP_NOVEL=1
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

if [ -z "${CASE_ROOT:-}" ]; then
    echo "❌ ERROR: CASE_ROOT is required (dir holding case*_nopose_recentered)" >&2
    exit 1
fi
export CASE_ROOT
export LOG_DIR="${LOG_DIR:-$CASE_ROOT/_logs/depth_pro_2_batch}"
export ONLY="${ONLY:-}"
export SKIP_DONE="${SKIP_DONE:-1}"
export SKIP_NOVEL="${SKIP_NOVEL:-0}"
# TSDF 已定性为不适配（30mm 截断 vs 5-10cm 帧间分歧），批量默认不跑；要对照设 SKIP_TSDF=0
export SKIP_TSDF="${SKIP_TSDF:-1}"
mkdir -p "$LOG_DIR"

echo "🚀 [13] batch DP2 fusion"
echo "  📁 root: $CASE_ROOT"
echo "  📝 logs: $LOG_DIR"
echo "  ⏭️  skip_done=$SKIP_DONE skip_tsdf=$SKIP_TSDF only='${ONLY}'"

total=0; ran=0; skipped=0; failed=0
failed_list=""
for d in "$CASE_ROOT"/case*_nopose_recentered; do
    [ -d "$d" ] || continue
    name="$(basename "$d")"
    if [ -n "$ONLY" ]; then
        case " $ONLY " in *" $name "*) ;; *) continue ;; esac
    fi
    total=$((total + 1))
    if [ "$SKIP_DONE" = "1" ] && [ -f "$d/depth_pro_2/summary.json" ]; then
        # 已有融合包：只补跑缺失的新机位渲染，不重算融合
        if [ "$SKIP_NOVEL" != "1" ] && [ ! -f "$d/depth_pro_2/novel_view/novel_view.json" ]; then
            echo "➕ $name (fusion done, adding novel view)"
            CASE_DIR="$d" bash "$SCRIPT_DIR/12_render_novel_view.sh" >> "$LOG_DIR/$name.log" 2>&1
            [ $? -ne 0 ] && echo "⚠️  $name novel-view failed"
        else
            echo "⏭️  skip $name (summary.json exists)"
        fi
        skipped=$((skipped + 1))
        continue
    fi
    echo "▶️  $name  $(date +%H:%M:%S)"
    CASE_DIR="$d" bash "$SCRIPT_DIR/11_run_case.sh" > "$LOG_DIR/$name.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "❌ $name failed (rc=$rc) -> $LOG_DIR/$name.log"
        failed=$((failed + 1)); failed_list="$failed_list $name"
        continue
    fi
    if [ "$SKIP_NOVEL" != "1" ]; then
        CASE_DIR="$d" bash "$SCRIPT_DIR/12_render_novel_view.sh" >> "$LOG_DIR/$name.log" 2>&1
        if [ $? -ne 0 ]; then
            echo "⚠️  $name novel-view failed (fusion kept)"
        fi
    fi
    echo "✅ $name  $(date +%H:%M:%S)"
    ran=$((ran + 1))
done

echo "🏁 ran=$ran skipped=$skipped failed=$failed  (total seen=$total)"
[ -n "$failed_list" ] && echo "❌ failed:$failed_list"

echo "📊 summarizing ..."
python "$SCRIPT_DIR/summarize_batch.py"
echo "🎉 batch done."

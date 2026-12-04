#!/usr/bin/env bash
# 11_run_inference.sh — 对海思 34 case 批量跑 MVP 推理 + 704 渲染 + PSNR
#
# 每例产出（落在 $MOCA_ROOT/mvp/<case>/，不污染数据集，只读）：
#   cameras_mvp.json      转换后的 MVP 相机（10_convert 产出，放 $MOCA_ROOT 下不写 D 盘数据集）
#   render/view_*.png     704² 渲染（白底 alpha 合成）
#   compare/cmp_*.png     渲染 | GT 并排
#   psnr.json             逐视角 + 均值
#
# 口径要点（与 hisilicon_bench 主榜一致）：
#   前向 544x960（MVP 原生，PROPE 网格硬约束）
#   渲染 704²（与海思 / FineSplat 主榜同分辨率）
#   group_size=2（官方 4，因 10 视角整除约束降级，PPT 必须标注）
#
# 用法：
#   bash mvp/11_run_inference.sh                 # 全部 case
#   ONLY=1,2,3 bash mvp/11_run_inference.sh      # 指定 case
#   FORCE=1 bash mvp/11_run_inference.sh         # 已有结果也重跑
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

FORCE="${FORCE:-0}"
BG="${BG:-1.0}"

[ -d "$CASES_ROOT" ] || { echo "❌ CASES_ROOT 不存在: $CASES_ROOT" >&2; exit 1; }
[ -f "$MVP_WEIGHT" ] || { echo "❌ 缺权重 $MVP_WEIGHT" >&2; exit 1; }
[ -d "$MVP_REPO" ] || { echo "❌ 缺官方仓 $MVP_REPO" >&2; exit 1; }

# 相机转换产物放在输出根，不写回 D 盘数据集（数据集保持只读）
CAMS_ROOT="$MOCA_ROOT/cameras"
mkdir -p "$MOCA_ROOT" "$CAMS_ROOT"

pick_cases() {
    local all=()
    while IFS= read -r d; do all+=("$d"); done < <(
        find "$CASES_ROOT" -maxdepth 1 -type d -name 'case*_nopose_recentered' | sort -V)
    if [ -z "${ONLY:-}" ]; then
        printf '%s\n' "${all[@]}"
        return
    fi
    local want n d
    IFS=',' read -ra want <<< "$ONLY"
    for n in "${want[@]}"; do
        d="$CASES_ROOT/case${n}_nopose_recentered"
        [ -d "$d" ] || { echo "⚠️  跳过 case$n（目录不存在）" >&2; continue; }
        printf '%s\n' "$d"
    done
}

mapfile -t CASES < <(pick_cases)
echo "🚀 [11] MVP 批量推理：${#CASES[@]} 例"
echo "  🖼  数据 : $CASES_ROOT"
echo "  📐 前向 : ${MVP_INPUT_W}x${MVP_INPUT_H} → 渲染 ${RENDER_SIZE}²  (group_size=${MVP_GROUP_SIZE:-2})"
echo "  💾 输出 : $MOCA_ROOT/mvp"

for idx in "${!CASES[@]}"; do
    CASE_DIR="${CASES[$idx]}"
    CASE_NAME="$(basename "$CASE_DIR")"
    OUT_DIR="$MOCA_ROOT/mvp/$CASE_NAME"
    echo
    echo "════════ [$((idx + 1))/${#CASES[@]}] $CASE_NAME ════════"

    if [ "$FORCE" != "1" ] && [ -f "$OUT_DIR/psnr.json" ]; then
        echo "  ⏭  已有 psnr.json，跳过（FORCE=1 可重跑）"
        continue
    fi

    # 相机转换：产物落在 CAMS_ROOT，然后软链进 case 目录旁边供 11 读
    CAM_OUT="$CAMS_ROOT/${CASE_NAME}_cameras_mvp.json"
    if [ ! -f "$CAM_OUT" ]; then
        python "$SCRIPT_DIR/10_convert_hisilicon_cameras.py" \
            --case-dir "$CASE_DIR" --out "$CAM_OUT" || { echo "  ❌ 相机转换失败" >&2; continue; }
    fi
    mkdir -p "$OUT_DIR"
    cp -f "$CAM_OUT" "$OUT_DIR/cameras_mvp.json"

    SRC_DIR="$CASE_DIR" OUT_DIR="$OUT_DIR" BG="$BG" \
        python "$SCRIPT_DIR/11_infer_case.py" 2>&1 | tail -20
    if [ ! -f "$OUT_DIR/psnr.json" ]; then
        echo "  ❌ 推理失败，看上面日志" >&2
        continue
    fi
done

echo
echo "🎉 批量结束，汇总中…"
python "$SCRIPT_DIR/12_summarize.py"

#!/usr/bin/env bash
# 11b_run_8view.sh — 8 视角输入 + group_size=4（官方配置）对照实验
#
# 为什么单开一个脚本：
#   主榜（11_run_inference.sh）是 10 视角 + group_size=2，因为 10 不能被 4 整除
#   （model/mvp.py:398 的 rearrange 约束）。本轮回答「按官方 gs=4 跑会不会出问题、
#   画质有没有肉眼差别」，所以从每例 10 视角里取 8 个，正好 8/4=2 分组。
#
# 同时跑两组以隔离变量：
#   gs4 : 8 视角 + group_size=4  ← 与官方一致
#   gs2 : 8 视角 + group_size=2  ← 对照，与主榜同 gs，只差视角数
#   两组输入视角完全相同（同一 VIEW_SUBSET），所以 gs4−gs2 的差可归因于分组方式。
#
# ⚠️ PSNR 不可与主榜横向比我：视角数不同（8 vs 10）、参与平均的帧也不同。
#    仅组内对比 + 看渲染图主观判断。
#
# 视角子集规则（确定性、写进 psnr.json）：
#   按 frames 顺序（= 拍摄扫掠顺序）等间隔保留 8 个，含首尾。
#   python 侧算：round(i*(n-1)/7) for i in 0..7；非 10 视角时按 n 自适应。
#
# 用法：
#   bash mvp/11b_run_8view.sh                # 全部 case，两组
#   ONLY=1,6 bash mvp/11b_run_8view.sh       # 指定 case
#   VARIANTS=gs4 bash mvp/11b_run_8view.sh     # 只跑一组
#   FORCE=1 bash mvp/11b_run_8view.sh
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

FORCE="${FORCE:-0}"
VARIANTS="${VARIANTS:-gs4,gs2}"
N_VIEW="${N_VIEW:-8}"

[ -d "$CASES_ROOT" ] || { echo "❌ CASES_ROOT 不存在: $CASES_ROOT" >&2; exit 1; }
[ -f "$MVP_WEIGHT" ] || { echo "❌ 缺权重 $MVP_WEIGHT" >&2; exit 1; }
[ -d "$MVP_REPO" ] || { echo "❌ 缺官方仓 $MVP_REPO" >&2; exit 1; }

CAMS_ROOT="$MOCA_ROOT/cameras"
mkdir -p "$MOCA_ROOT" "$CAMS_ROOT"

# 8 视角子集：等间隔保留，含首尾
pick_subset() {
    local n="$1" k="$2"
    python3 -c "
n, k = $n, $k
idx = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
assert len(idx) == k, idx
print(','.join(map(str, idx)))
"
}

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
echo "🚀 [11b] 8 视角对照：${#CASES[@]} 例 × 组 {${VARIANTS}}"
echo "  🖼  数据 : $CASES_ROOT"
echo "  📐 前向 : ${MVP_INPUT_W}x${MVP_INPUT_H} → 渲染 ${RENDER_SIZE}²"
echo "  💾 输出 : $MOCA_ROOT/mvp8v_{gs4,gs2}"

for idx in "${!CASES[@]}"; do
    CASE_DIR="${CASES[$idx]}"
    CASE_NAME="$(basename "$CASE_DIR")"
    echo
    echo "════════ [$((idx + 1))/${#CASES[@]}] $CASE_NAME ════════"

    CAM_OUT="$CAMS_ROOT/${CASE_NAME}_cameras_mvp.json"
    if [ ! -f "$CAM_OUT" ]; then
        python "$SCRIPT_DIR/10_convert_hisilicon_cameras.py" \
            --case-dir "$CASE_DIR" --out "$CAM_OUT" || { echo "  ❌ 相机转换失败" >&2; continue; }
    fi

    # 每例的实际视角数可能与默认不同，按 frames 长度自适应
    N_ACTUAL="$(python3 -c "
import json,sys
print(len(json.load(open(sys.argv[1], encoding='utf-8'))['frames']))
" "$CAM_OUT")"
    SUBSET="$(pick_subset "$N_ACTUAL" "$N_VIEW")" || {
        echo "  ⚠️  ${N_ACTUAL} 视角取不出 ${N_VIEW} 个，跳过" >&2; continue; }

    for GRP in ${VARIANTS//,/ }; do
        case "$GRP" in
            gs4) GS=4 ;;
            gs2) GS=2 ;;
            *) echo "  ❌ 未知组 $GRP" >&2; continue ;;
        esac
        OUT_DIR="$MOCA_ROOT/mvp8v_$GRP/$CASE_NAME"
        if [ "$FORCE" != "1" ] && [ -f "$OUT_DIR/psnr.json" ]; then
            echo "  ⏭  $GRP 已有结果，跳过"
            continue
        fi
        mkdir -p "$OUT_DIR"
        cp -f "$CAM_OUT" "$OUT_DIR/cameras_mvp.json"
        echo "  ▶ $GRP (group_size=$GS, views=[$SUBSET])"
        SRC_DIR="$CASE_DIR" OUT_DIR="$OUT_DIR" BG=1.0 \
            MVP_GROUP_SIZE="$GS" VIEW_SUBSET="$SUBSET" \
            python "$SCRIPT_DIR/11_infer_case.py" 2>&1 | tail -16
        [ -f "$OUT_DIR/psnr.json" ] || echo "  ❌ $GRP 推理失败" >&2
    done
done

echo
echo "🎉 8 视角对照结束"

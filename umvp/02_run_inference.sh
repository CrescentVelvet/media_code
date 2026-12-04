#!/usr/bin/env bash
# 02_run_inference.sh — 在海思 34 case 上批量跑 UMVP 推理
#
# 走本仓的 11_infer_case.py（固定帧、可留出、letterbox），而不是官方 inference.py：
# 官方 dataset 用 np.random 选帧范围，同一 case 每次结果不同，无法做留出比较。
# 详细理由见 11_infer_case.py 的 docstring 与 README「已知陷阱」。
#
# 用法：
#   bash umvp/02_run_inference.sh                    # 全部 case，自重建
#   HOLD=2 bash umvp/02_run_inference.sh             # 全部 case，留出 2 视角
#   ONLY=case10,case33 bash umvp/02_run_inference.sh
#   PREP=stretch bash umvp/02_run_inference.sh       # 用官方各向异性拉伸做对照
#   N_IN=32 bash umvp/02_run_inference.sh            # 改输入视角数（需 16 的倍数）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

ONLY="${ONLY:-}"
N_IN="${N_IN:-16}"
HOLD="${HOLD:-0}"
PREP="${PREP:-letterbox}"
FORCE="${FORCE:-0}"
PREP_DIR="${PREP_DIR:-$HOME/output/umvp_results/prepared}"
OUT_DIR="${OUT_DIR:-$HOME/output/umvp_results/infer_${PREP}_n${N_IN}_h${HOLD}}"
RESULTS_JSON="$OUT_DIR/results.jsonl"

echo "🚀 [02] UMVP 批量推理"
echo "  📁 官方仓: $UMVP_REPO"
echo "  📦 权重  : $UMVP_WEIGHT"
echo "  🗂️  数据  : $CASES_ROOT"
echo "  🎯 n_in=$N_IN  holdout=$HOLD  prep=$PREP"
echo "  💾 输出  : $OUT_DIR"

[ -f "$UMVP_WEIGHT" ] || { echo "❌ 缺权重 $UMVP_WEIGHT，先跑 01_download_models.sh" >&2; exit 1; }
[ -d "$CASES_ROOT" ] || { echo "❌ 缺数据 $CASES_ROOT" >&2; exit 1; }

mkdir -p "$PREP_DIR" "$OUT_DIR"
: > "$RESULTS_JSON"

shopt -s nullglob
count=0
for d in "$CASES_ROOT"/case*/; do
    name="$(basename "${d%/}")"
    if [ -n "$ONLY" ]; then
        case ",$ONLY," in *",$name,"*) ;; *) continue ;; esac
    fi

    fj="$PREP_DIR/$name.json"
    if [ "$FORCE" != "1" ] || [ ! -f "$fj" ]; then
        python "$SCRIPT_DIR/10_convert_hisilicon_cameras.py" \
            --case-dir "${d%/}" --out "$fj" --scene-name "$name" >/dev/null || {
                echo "  ❌ 转换失败: $name" >&2; continue; }
    fi

    echo "──────────────────────────────────────────"
    echo "▶️  $name"
    ( cd "$UMVP_REPO" && \
      PYTHONPATH="$UMVP_REPO" OUT_DIR="$OUT_DIR" \
      python "$SCRIPT_DIR/11_infer_case.py" \
          --case-dir "${d%/}" --frames-json "$fj" \
          --n-in "$N_IN" --holdout "$HOLD" --prep "$PREP" \
          --out-json "$OUT_DIR/$name.json" )
    if [ $? -ne 0 ]; then
        echo "  ❌ 推理失败: $name" >&2
        continue
    fi
    python - "$OUT_DIR/$name.json" >> "$RESULTS_JSON" <<'PY'
import json, sys
print(json.dumps(json.load(open(sys.argv[1], encoding="utf-8")), ensure_ascii=False))
PY
    count=$((count + 1))
done
shopt -u nullglob

echo "══════════════════════════════════════════"
echo "🎉 完成 $count 个 case → $OUT_DIR"
if [ "$count" -gt 0 ]; then
    python "$SCRIPT_DIR/12_summarize.py" --dir "$OUT_DIR" --csv "$OUT_DIR/summary.csv"
fi

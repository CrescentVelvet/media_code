#!/usr/bin/env bash
# 03_eval_prune.sh — 按贡献度剪枝后重渲染（官方 eval_prune）
#
# 官方预算 k=10368/视角（对齐 ZipSplat 62K@6v）。打分用一次 backward 拿
# d(sum(render))/d(color_i)，等价于跨视角 T_i·α_i 的均值（论文 B.2）。
# 注意：剪枝是评测时后处理，不影响训练；不跑本脚本拿到的是 12544/视角的未剪枝结果。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

OUT_DIR="${OUT_DIR:?❌ 指定 OUT_DIR=<02 的输出目录>}"
KEEP_PER_VIEW="${KEEP_PER_VIEW:-10368}"
CFG_OUT="${CFG_OUT:-$OUT_DIR/run_config.yaml}"

[ -f "$CFG_OUT" ] || { echo "❌ 缺配置 $CFG_OUT，先跑 02_run_inference.sh" >&2; exit 1; }
echo "🚀 [03] 贡献度剪枝重渲染：keep=${KEEP_PER_VIEW}/视角"
echo "  📄 配置: $CFG_OUT"
echo "  💾 输出: $OUT_DIR/prune"

cd "$FINESPLAT_REPO" || exit 1
PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}" python -m src.commands.eval_prune \
    "$CFG_OUT" "$OUT_DIR/prune" \
    "inference.prune_mode=contribution" \
    "inference.prune_keep_per_view=[$KEEP_PER_VIEW]"
RC=$?
if [ $RC -ne 0 ]; then echo "❌ 剪枝评测失败 exit=$RC" >&2; exit $RC; fi
echo "🎉 Done: $OUT_DIR/prune"

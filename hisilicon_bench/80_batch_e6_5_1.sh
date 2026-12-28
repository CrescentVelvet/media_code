#!/usr/bin/env bash
# 80_batch_e6_5_1.sh — E6-5-1 双前向几何/颜色交叉组合评测（海思 34 例，本地 WSL 批量入口）。
#
# 口径：768 输入 → self704 任务 704 输出全图 self；heldout82 任务 8 输入 / 2 留出。
# 六组：E8/E8、A1/A1、A2/A2、A1/E8、A2/E8、E8/A1；额外单模型参照默认加 B4_12K（本机下载档）。
# 权重默认用本机存档 _e6_2_ckpts/{B_start,A1_60000,A2_60000}.pt（= E8-1-A1 50K / A1 60K / A2 60K）。
# 34 例全量按约定为遗留实验；小规模验证用 CASES="1" 或 CASES="1,6"。
#
# 用法（WSL）：
#   bash hisilicon_bench/80_batch_e6_5_1.sh                       # 全量 34 例（预留）
#   CASES="1" OUT=/mnt/d/output/results/hisilicon_bench/e6_5_1_smoke_case1 bash 80_...
#   REFS="B4_12K=/mnt/d/.../ckpt_0000000000012000.pt B4_4K=/mnt/d/.../ckpt_0000000000004000.pt" ...
#   REFS=""                                                        # 关掉额外单模型参照
#   PLY_SCENES=1 PLY_COMBOS="E8/E8,A1/E8,ref:B4_12K" bash ...      # 少量代表场景导出 PLY
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"

E="$HOME/miniconda3/envs/finesplat"
CU="$HOME/miniconda3/envs/vggt_human"
GCC="$HOME/miniconda3/envs/flashworld/bin"
export CUDA_HOME="${CUDA_HOME:-$CU}"
export PATH="$GCC:$CU/bin:$E/bin:/usr/bin:/bin"
export CC="${CC:-$GCC/gcc}"
export CXX="${CXX:-$GCC/g++}"

# gsplat JIT 需要 cuda_runtime_api.h（见 43 号）
[ -f "$CUDA_HOME/include/cuda_runtime_api.h" ] || {
    echo "❌ CUDA_HOME=$CUDA_HOME 缺 include/cuda_runtime_api.h" >&2; exit 1; }

FS="$MC_DIR/finesplat"
REPO="${REPO:-/mnt/c/code/2Xplat}"
CFG="${CFG:-$FS/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
CK="${CK:-/mnt/d/output/results/hisilicon_bench/_e6_2_ckpts}"
W_E8="${W_E8:-$CK/B_start.pt}"
W_A1="${W_A1:-$CK/A1_60000.pt}"
W_A2="${W_A2:-$CK/A2_60000.pt}"
B4_CK_DIR="${B4_CK_DIR:-/mnt/d/dataset/模型结果/E6-2-B4-ABLATION_768_P8_GPP16}"
B4_12K="$B4_CK_DIR/ckpt_0000000000012000.pt"
B4_4K="$B4_CK_DIR/ckpt_0000000000004000.pt"
if [ -z "${REFS+x}" ]; then
    REFS=""
    [ -f "$B4_12K" ] && REFS="B4_12K=$B4_12K"
fi
DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT="${OUT:-/mnt/d/output/results/hisilicon_bench/e6_5_1_hisi_v1}"
PLY_SCENES="${PLY_SCENES:-0}"
PLY_COMBOS="${PLY_COMBOS:-all}"
HISI_TGT_RES="${HISI_TGT_RES:-704}"

for f in "$REPO" "$CFG" "$W_E8" "$W_A1" "$W_A2"; do
    [ -e "$f" ] || { echo "❌ 缺 $f" >&2; exit 1; }
done

# CASES：空=全量；支持 "1 2" / "1,2" / "case1,case2"
CASE_ARG=""
if [ -n "${CASES:-}" ]; then
    CASE_ARG=$(echo "$CASES" | tr ' ,' '\n' | sed '/^$/d; s/^case//' | paste -sd, -)
fi

ARGS=(
    --repo "$REPO" --cfg "$CFG"
    --weights "E8=$W_E8" --weights "A1=$W_A1" --weights "A2=$W_A2"
    --domains hisilicon
    --hisi-root "$DATA_ROOT"
    --hisi-tgt-res "$HISI_TGT_RES"
    --out "$OUT"
    --ply-scenes "$PLY_SCENES"
    --ply-combos "$PLY_COMBOS"
)
[ -n "$CASE_ARG" ] && ARGS+=(--hisi-cases "$CASE_ARG")
for r in $REFS; do
    ARGS+=(--extra-refs "$r")
done
# 其余附加参数原样透传（如 --hisi-limit / --fig-tile / --no-images / --skip-repeat-check）
ARGS+=("$@")

echo "🚀 [80] E6-5-1 海思双前向评测"
echo "  cases : ${CASES:-全部}"
echo "  out   : $OUT"
echo "  refs  : ${REFS:-（无）}"
mkdir -p "$OUT"
"$E/bin/python" "$FS/140_eval_dual_forward.py" "${ARGS[@]}"
rc=$?
echo "🎉 [80] 完成 rc=$rc（输出 $OUT）"
exit $rc

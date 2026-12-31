#!/usr/bin/env bash
# 82_batch_e6_5_3_hisilicon.sh — E6-5-3 §5.1 海思 34 例补测（本机 WSL 3090）。
#
# 同一批海思样例评测 A1、B4 8K、E6-5-2 8K、E6-5-3 选中档、E8；E6-5-3 用 153 三组 ColorBranch
# 增量加载、E6-5-2 用 141 ColorBranch，B4 明确使用完整 8K 权重而不是 12K。
# CASES 为空=34 例全量；CASES="1" 或 "1,6" 可先做单例/小规模回放。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
FS="$MC_DIR/finesplat"

PY="${PY:-$HOME/miniconda3/envs/finesplat/bin/python}"
CU="${CUDA_HOME:-$HOME/miniconda3/envs/vggt_human}"
GCC="${GCC:-$HOME/miniconda3/envs/flashworld/bin}"
export CUDA_HOME="$CU"
export PATH="$GCC:$CU/bin:$HOME/miniconda3/envs/finesplat/bin:/usr/bin:/bin"
export CC="${CC:-$GCC/gcc}"
export CXX="${CXX:-$GCC/g++}"
[ -x "$PY" ] || { echo "❌ 缺本地 Python: $PY" >&2; exit 1; }
[ -f "$CUDA_HOME/include/cuda_runtime_api.h" ] || {
    echo "❌ CUDA_HOME=$CUDA_HOME 缺 include/cuda_runtime_api.h" >&2; exit 1; }

REPO="${REPO:-/mnt/c/code/2Xplat}"
CFG="${CFG:-$FS/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
CK="${CK:-/mnt/d/output/results/hisilicon_bench/_e6_2_ckpts}"
W_A1="${W_A1:-/mnt/d/dataset/模型结果/E6-2-A1-ABLATION_768_P8_GPP16/ckpt_0000000000060000.pt}"
W_E8="${W_E8:-/mnt/d/dataset/模型结果/E8-1-A1-ABLATION_768_P8_GPP16/stage1_768b_p8g16_step_0050000.pt}"
DIAG_CK_DIR="${DIAG_CK_DIR:-/mnt/d/dataset/模型结果/E6-5-2-diagnostics}"
B4_8K_CKPT="${B4_8K_CKPT:-/mnt/d/dataset/模型结果/E6-2-B4-ABLATION_768_P8_GPP16/ckpt_0000000000008000.pt}"
C_8K="${C_8K:-$DIAG_CK_DIR/e6_5_2_8k_c.pt}"
C_53="${C_53:-/mnt/d/dataset/模型结果/E6-5-3-REFINENET1_768_P8_GPP16/ckpt_0000000000010000.pt}"
DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT="${OUT:-/mnt/d/output/results/hisilicon_bench/e6_5_3_hisi_$(date +%Y%m%d_%H%M%S)}"
CASES="${CASES:-}"

for f in "$REPO" "$CFG" "$W_A1" "$W_E8" "$B4_8K_CKPT" "$C_8K" "$C_53" "$DATA_ROOT"; do
    [ -e "$f" ] || { echo "❌ 缺 $f" >&2; exit 1; }
done
for f in 156_e6_5_3_hisilicon.py 153_train_e6_5_3.py 151_e6_5_2_diagnostics.py 143_eval_e6_5_2.py \
         141_train_dual_forward.py 140_eval_dual_forward.py \
         70_eval_abc_dl3dv.py 90_eval_depth_geometry.py 91_eval_depth_consistency.py \
         71_export_abc_ply.py 11_known_camera_two_expert.py 12_register_known_camera_model.py \
         12d_register_depth_supervision_model.py; do
    [ -s "$FS/$f" ] || { echo "❌ 缺 $FS/$f" >&2; exit 1; }
done
mkdir "$OUT" || { echo "❌ 输出目录已存在或无法创建: $OUT" >&2; exit 1; }
snap="$OUT/snapshot"
mkdir -p "$snap" || exit 1
cp "$SCRIPT_DIR/82_batch_e6_5_3_hisilicon.sh" "$snap/" || exit 1
bash -n "$snap/82_batch_e6_5_3_hisilicon.sh" || exit 1
cp "$FS"/{156_e6_5_3_hisilicon,153_train_e6_5_3,151_e6_5_2_diagnostics,143_eval_e6_5_2,141_train_dual_forward,140_eval_dual_forward,70_eval_abc_dl3dv,90_eval_depth_geometry,91_eval_depth_consistency,71_export_abc_ply,11_known_camera_two_expert,12_register_known_camera_model,12d_register_depth_supervision_model}.py "$snap/" || exit 1
cp "$CFG" "$snap/config.yaml" || exit 1
ver=$(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo na)
[ -n "$ver" ] || ver=na
if [ -n "$(git -C "$MC_DIR" status --porcelain 2>/dev/null)" ]; then ver="${ver}-dirty"; fi
echo "$ver" > "$snap/version" || exit 1

CASE_ARG=""
if [ -n "$CASES" ]; then
    CASE_ARG=$(echo "$CASES" | tr ' ,' '\n' | sed '/^$/d; s/^case//' | paste -sd, -)
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export E653_HISI_GIT_COMMIT="$ver"
echo "🚀 E6-5-3 §5.1 海思补测 cases=${CASES:-全部} out=$OUT"
ARGS=(--repo "$REPO" --cfg "$snap/config.yaml" --a1 "$W_A1" --b4-8k "$B4_8K_CKPT"
      --c52-8k "$C_8K" --c53 "$C_53" --e8 "$W_E8" --hisi-root "$DATA_ROOT" --out "$OUT"
      --git-commit "$E653_HISI_GIT_COMMIT" --cmd "hisilicon_bench/82_batch_e6_5_3_hisilicon.sh")
[ -n "$CASE_ARG" ] && ARGS+=(--hisi-cases "$CASE_ARG")
"$PY" "$snap/156_e6_5_3_hisilicon.py" "${ARGS[@]}"
rc=$?
echo "🎉 [82] 完成 rc=$rc（输出 $OUT）"
exit $rc
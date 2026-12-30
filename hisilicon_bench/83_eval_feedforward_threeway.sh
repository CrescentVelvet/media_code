#!/usr/bin/env bash
# 83_eval_feedforward_threeway.sh — B000 / B003 / B006 在前馈式物体+人像测试集上统一评测。
#
# 流程：
#   1) 83_prepare_feedforward_dataset.py：把 stage1_views.json 转成 43/72/82 可用目录
#      （修复该批数据 w2c 与 c2w 不互逆、K704 cy=0 两个导出问题）
#   2) 83_batch_b000_feedforward.py：调用海思竞品 portable Stage1，再以 common gsplat
#      白底 alpha 合成口径算 704² self PSNR
#   3) B003：直接复用 43_batch_b003.sh（448 输入 → 704 渲染）
#   4) B006：复用 151 独立副本 + 43_batch_b003.sh（768 输入 → 704 渲染；即 82 号同链路）
#   5) 83_summarize_feedforward_eval.py：汇总 CSV/JSON
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"

PY="${PY:-$HOME/miniconda3/envs/finesplat/bin/python}"
CU="${CUDA_HOME:-$HOME/miniconda3/envs/vggt_human}"
GCC="${GCC:-$HOME/miniconda3/envs/flashworld/bin}"
export CUDA_HOME="$CU"
export PATH="$GCC:$CU/bin:$HOME/miniconda3/envs/finesplat/bin:/usr/bin:/bin"
export CC="${CC:-$GCC/gcc}"
export CXX="${CXX:-$GCC/g++}"

OBJECT_SRC="${OBJECT_SRC:-/mnt/d/dataset/测试数据/前馈式测试物体用例数据}"
PORTRAIT_SRC="${PORTRAIT_SRC:-/mnt/d/dataset/测试数据/前馈式测试人像用例数据}"
WORK_ROOT="${WORK_ROOT:-/mnt/d/output/results/hisilicon_bench/feedforward_test_threeway}"
PREPARED="${PREPARED:-$WORK_ROOT/prepared}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/dataset/实验结果/前馈式测试用例-B000-B003-B006-三方评测}"
ARCHIVE_ROOT="${ARCHIVE_ROOT:-/mnt/d/dataset/实验结果}"
WORK_REPO="${WORK_REPO:-$WORK_ROOT/b006_repo_2x}"
LOG_DIR="${LOG_DIR:-$WORK_ROOT/logs}"

B000_REPO="${B000_REPO:-/mnt/d/dataset/模型结果/B000-海思竞品/hap_3dgs}"
B000_CKPT="${B000_CKPT:-/mnt/d/dataset/模型结果/B000-海思竞品/hap_3dgs_model/stage1_cuda_model.pt}"
BASE_REPO="${BASE_REPO:-/mnt/c/code/2Xplat}"
B003_CKPT="${B003_CKPT:-/mnt/d/dataset/模型结果/正式版本归档/twinsplatB003_448b_p8g64_80k.pt}"
B006_CKPT="${B006_CKPT:-/mnt/d/dataset/模型结果/正式版本归档/twinsplatB006_768b_p8g16_28k.pt}"
B003_CFG="${B003_CFG:-$MC_DIR/finesplat/configs/stage1/exp448_p8_gpp64_2xplat.yaml}"
B006_CFG="${B006_CFG:-$MC_DIR/finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
WORKERS="${WORKERS:-2}"
FORCE="${FORCE:-0}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
SKIP_B000_INFER="${SKIP_B000_INFER:-0}"

[ -x "$PY" ] || { echo "❌ 缺 Python: $PY" >&2; exit 1; }
[ -d "$OBJECT_SRC" ] || { echo "❌ 缺物体测试集: $OBJECT_SRC" >&2; exit 1; }
[ -d "$PORTRAIT_SRC" ] || { echo "❌ 缺人像测试集: $PORTRAIT_SRC" >&2; exit 1; }
[ -d "$B000_REPO" ] || { echo "❌ 缺 B000 repo: $B000_REPO" >&2; exit 1; }
[ -f "$B000_CKPT" ] || { echo "❌ 缺 B000 ckpt: $B000_CKPT" >&2; exit 1; }
[ -d "$BASE_REPO" ] || { echo "❌ 缺 2Xplat: $BASE_REPO" >&2; exit 1; }
[ -f "$B003_CKPT" ] || { echo "❌ 缺 B003 ckpt: $B003_CKPT" >&2; exit 1; }
[ -f "$B006_CKPT" ] || { echo "❌ 缺 B006 ckpt: $B006_CKPT" >&2; exit 1; }
[ -f "$B003_CFG" ] || { echo "❌ 缺 B003 yaml: $B003_CFG" >&2; exit 1; }
[ -f "$B006_CFG" ] || { echo "❌ 缺 B006 yaml: $B006_CFG" >&2; exit 1; }

mkdir -p "$WORK_ROOT" "$PREPARED" "$OUT_ROOT" "$LOG_DIR"
echo "🚀 [83] 三方评测"
echo "  物体: $OBJECT_SRC"
echo "  人像: $PORTRAIT_SRC"
echo "  产物: $OUT_ROOT"
echo "  workers: $WORKERS"

echo "🚀 [83.1] 数据转换与相机校验"
MANIFEST="$PREPARED/manifest.json"
if [ "$SKIP_PREPARE" = 1 ]; then
    [ -f "$MANIFEST" ] || { echo "❌ SKIP_PREPARE=1 但缺 $MANIFEST" >&2; exit 1; }
    echo "  ⏭️ 复用已有 prepared/manifest.json"
else
    "$PY" "$SCRIPT_DIR/83_prepare_feedforward_dataset.py" \
        --object-root "$OBJECT_SRC" --portrait-root "$PORTRAIT_SRC" --out-root "$PREPARED"
    rc=$?; [ $rc -eq 0 ] || { echo "❌ 数据转换失败 rc=$rc" >&2; exit $rc; }
fi

echo "🚀 [83.2] B000 海思竞品"
"$PY" "$SCRIPT_DIR/83_batch_b000_feedforward.py" \
    --manifest "$MANIFEST" --out-root "$OUT_ROOT" \
    --b000-repo "$B000_REPO" --ckpt "$B000_CKPT" --workers "$WORKERS" \
    $([ "$FORCE" = 1 ] && echo --force) \
    $([ "$SKIP_B000_INFER" = 1 ] && echo --skip-infer)
rc=$?; [ $rc -eq 0 ] || { echo "❌ B000 失败 rc=$rc" >&2; exit $rc; }

echo "🚀 [83.3] B003 复用 43 号链路"
"$PY" "$SCRIPT_DIR/83_run_2xplat_feedforward.py" \
    --manifest "$MANIFEST" --out-root "$OUT_ROOT" --model-subdir B003 \
    --repo "$BASE_REPO" --ckpt "$B003_CKPT" --config "$B003_CFG" \
    --label b003_448_704 --in-res 448 --workers "$WORKERS" \
    --batch-script "$SCRIPT_DIR/43_batch_b003.sh" \
    $([ "$FORCE" = 1 ] && echo --force)
rc=$?; [ $rc -eq 0 ] || { echo "❌ B003 失败 rc=$rc" >&2; exit $rc; }

echo "🚀 [83.4] 准备 B006 独立副本"
"$PY" "$MC_DIR/finesplat/151_prepare_twinsplat_b006_repo.py" \
    --src "$BASE_REPO" --dst "$WORK_REPO"
rc=$?; [ $rc -eq 0 ] || { echo "❌ 151 准备 B006 副本失败 rc=$rc" >&2; exit $rc; }

echo "🚀 [83.5] B006 复用 43 号链路（patched repo）"
"$PY" "$SCRIPT_DIR/83_run_2xplat_feedforward.py" \
    --manifest "$MANIFEST" --out-root "$OUT_ROOT" --model-subdir B006 \
    --repo "$WORK_REPO" --ckpt "$B006_CKPT" --config "$B006_CFG" \
    --label b006_768_704 --in-res 768 --workers "$WORKERS" \
    --batch-script "$SCRIPT_DIR/43_batch_b003.sh" \
    $([ "$FORCE" = 1 ] && echo --force)
rc=$?; [ $rc -eq 0 ] || { echo "❌ B006 失败 rc=$rc" >&2; exit $rc; }

echo "🚀 [83.6] 汇总"
"$PY" "$SCRIPT_DIR/83_summarize_feedforward_eval.py" \
    --manifest "$MANIFEST" --out-root "$OUT_ROOT"
rc=$?; [ $rc -eq 0 ] || { echo "❌ 汇总失败 rc=$rc" >&2; exit $rc; }

echo "🚀 [83.7] 按 D:\\dataset\\实验结果 既有命名整理 PLY 目录"
"$PY" "$SCRIPT_DIR/83_archive_feedforward_ply.py" \
    --out-root "$OUT_ROOT" --archive-root "$ARCHIVE_ROOT"
rc=$?; [ $rc -eq 0 ] || { echo "❌ PLY 归档失败 rc=$rc" >&2; exit $rc; }

echo "🎉 [83] 全部完成：$OUT_ROOT"

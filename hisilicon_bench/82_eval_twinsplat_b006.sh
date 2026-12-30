#!/usr/bin/env bash
# 82_eval_twinsplat_b006.sh — 归档权重 twinsplatB006_768b_p8g16_28k.pt 的海思端侧 v2 评测（本机 WSL 3090）。
#
# 背景（2026-12-30）：B006 是基于 E8-1-A1（= TwinSplat B005）代码 + gitcode TwinSplat commit 98a60ca2 的改动，
# 改动只在 decoder 后的高斯激活（rotation 固定单位四元数 / opacity÷Y00 去 bias / feature tanh*2）以及
# slim ckpt 缺 `_image_offset_version` 时的加载兼容。为不动我们自己的 2Xplat，本脚本先用 151 号准备独立副本
# `_twinsplat_b006/repo_2x`（只在副本的 src/model/model.py 打补丁），再走与 E6-2 系完全相同的评测口径：
#   ① 43_batch_b003.sh → 72_rebuild_views.py：34 例重建 self PSNR@704 + PLY（输入 768 → 渲染 704，10 输入视角）
#   ② 91 号跨视角一致性（海思 v2 只有 10 帧 → 8 输入 / 2 目标，res 768）
#   ③ 71 号高斯分布诊断（前 6 场景，in/tgt res 768）
#
# 用法（WSL 下，在 /mnt/c/code/media_code）：
#   bash hisilicon_bench/82_eval_twinsplat_b006.sh                  # 全量 34 例 + 91 + 71
#   CASES='case1' bash hisilicon_bench/82_eval_twinsplat_b006.sh    # 单例冒烟（不跑闸门）
#   GATES=0 bash hisilicon_bench/82_eval_twinsplat_b006.sh          # 只重建
#   FORCE=1 bash hisilicon_bench/82_eval_twinsplat_b006.sh          # 重跑已有重建结果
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
[ -f "$CUDA_HOME/include/cuda_runtime_api.h" ] || { echo "❌ CUDA_HOME=$CUDA_HOME 缺 include/cuda_runtime_api.h" >&2; exit 1; }

BASE_REPO="${BASE_REPO:-/mnt/c/code/2Xplat}"
WORK="${WORK:-/mnt/d/output/results/hisilicon_bench/_twinsplat_b006}"
REPO="${REPO:-$WORK/repo_2x}"
CKPT="${CKPT:-/mnt/d/dataset/模型结果/正式版本归档/twinsplatB006_768b_p8g16_28k.pt}"
CFG="${CFG:-$FS/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/twinsplat_b006_28k}"
LABEL="${LABEL:-twinsplat_b006_28k}"
GATE_LABEL="${GATE_LABEL:-B006_28000}"
G="${G:-/mnt/d/output/results/hisilicon_bench/gate1_v2}"
CK_DIR="${CK_DIR:-/mnt/d/output/results/hisilicon_bench/_e6_2_ckpts}"
SCENES_LIST="${SCENES_LIST:-/mnt/d/output/results/hisilicon_bench/v2_as_dl3dv/scene_list.txt}"
CASES="${CASES:-}"
GATES="${GATES:-$([ -z "$CASES" ] && echo 1 || echo 0)}"
FORCE="${FORCE:-0}"

for f in "$BASE_REPO" "$CKPT" "$CFG" "$DATA_ROOT" "$SCENES_LIST"; do
    [ -e "$f" ] || { echo "❌ 缺 $f" >&2; exit 1; }
done

echo "🚀 [82] twinsplatB006 海思 v2 评测"
echo "  ckpt : $CKPT"
echo "  cfg  : $CFG"
echo "  repo : $REPO（独立副本，151 号打补丁）"
echo "  out  : $OUT_ROOT    label=$LABEL    cases=${CASES:-ALL}  gates=$GATES"

# ① 独立副本 + B006 补丁（幂等；原 2Xplat 不被修改）
"$PY" "$FS/151_prepare_twinsplat_b006_repo.py" --src "$BASE_REPO" --dst "$REPO" || { echo "❌ 151 准备副本失败" >&2; exit 1; }

# ② 34 例重建（43 → 72）
REPO="$REPO" CKPT="$CKPT" CONFIG="$CFG" DATA_ROOT="$DATA_ROOT" \
IN_RES=768 TGT_RES=704 OUT_ROOT="$OUT_ROOT" LABEL="$LABEL" FORCE="$FORCE" CASES="$CASES" \
    bash "$SCRIPT_DIR/43_batch_b003.sh"
rc=$?
[ $rc -eq 0 ] || { echo "❌ 43 重建评测失败 rc=$rc" >&2; exit $rc; }

if [ "$GATES" = 1 ]; then
    mkdir -p "$G" "$CK_DIR" "$CK_DIR/d_${GATE_LABEL}"
    ln -sfn "$CKPT" "$CK_DIR/${GATE_LABEL}.pt"
    ln -sfn "$CK_DIR/${GATE_LABEL}.pt" "$CK_DIR/d_${GATE_LABEL}/${GATE_LABEL}.pt"

    echo "🚀 [82] 91 号跨视角一致性（8 输入 / 2 目标，res 768）→ $G/cons91_f.json"
    cd "$MC_DIR" || exit 1
    "$PY" finesplat/91_eval_depth_consistency.py --repo "$REPO" \
        --scenes-file "$SCENES_LIST" --cfg "$CFG" \
        --ckpt "${GATE_LABEL}=$CK_DIR/${GATE_LABEL}.pt" \
        --num-input 8 --num-target 2 --res 768 \
        --out "$G/cons91_f.json" > "$G/cons91_f.log" 2>&1
    rc91=$?
    tail -n 8 "$G/cons91_f.log"

    echo "🚀 [82] 71 号高斯分布诊断（前 6 场景，768/768）→ $G/diag_${GATE_LABEL}.json"
    "$PY" finesplat/71_diag_gaussian_health.py --repo "$REPO" \
        --ckpt-dir "$CK_DIR/d_${GATE_LABEL}" --config "$CFG" \
        --data-list "$SCENES_LIST" --scenes 6 --in-res 768 --tgt-res 768 \
        --out "$G/diag_${GATE_LABEL}.json" > "$G/diag_${GATE_LABEL}.log" 2>&1
    rc71=$?
    echo "  rc91=$rc91 rc71=$rc71"
fi

# ③ 结果摘要
"$PY" - <<EOF
import glob, os, re, statistics as st
root = "$OUT_ROOT"
vals = {}
for lg in glob.glob(os.path.join(root, "case*", "log.log")):
    m = re.search(r"self\s+PSNR = ([0-9.]+)", open(lg, encoding="utf-8", errors="replace").read())
    if m:
        vals[os.path.basename(os.path.dirname(lg))] = float(m.group(1))
if vals:
    xs = list(vals.values())
    print("📊 self PSNR@704: n=%d mean=%.4f min=%.2f max=%.2f" % (len(xs), st.mean(xs), min(xs), max(xs)))
else:
    print("📊 无 self PSNR 结果")
EOF
echo "🎉 [82] 完成。归档：Copy-Item -Recurse -Force D:\\output\\results\\hisilicon_bench\\$LABEL \"D:\\dataset\\实验结果\\TwinSplat-B006-ABLATION_768_P8_GPP16-28K-重建ply\""
echo "   登记：在 hisilicon_bench/75_build_eval_summary.py 的 MODELS 加 (\"TwinSplat B006 28K\", \"$LABEL\", \"28K\", 768, \"p8/gpp16\", \"…\")，91/71 列表加 $GATE_LABEL，然后重跑 75。"
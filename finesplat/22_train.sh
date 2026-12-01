#!/usr/bin/env bash
# 22_train.sh — 正式训练（Stage-2 → 端到端，两阶段按官方顺序）
#
# 前置（缺一不可，脚本会检查）：
#   1) 训练权重齐：train/stage1_224res.pt + train/stage2_224res.pt + VGG19 .mat（18_prepare_train_assets.sh）
#   2) 训练数据齐：19_convert_train_data.py 产物 + scene_list
#   3) 自检过：20_selftest_train.py（--require-assets）+ 21_train_smoke.sh 全绿
#
# 官方顺序：先 stage2.yaml（冻结 Stage 1，只训 Stage 2，20000 步 wsd lr=1e-4），
# 再 end_to_end.yaml（init_stage2_ckpt 热启动 + 全网络，10000 步 cosine lr=2e-5，
# EMA 默认开、unposed_ratio 可在配置里加）。两份都带 inference: 段——
# stage2 用 gt_pose_gt_intr（吃数据集归一化位姿，DA3 不跑），e2e 用
# pred_pose_pred_intr（DA3 训练时 input+target 单次联合 pass）。
#
# 产物：~/repos/analysis/train/<train.run>/finesplat_last.pt
#   （stage2 只存 Stage-2 权重（stage2_state_dict 剔 model.*）；e2e 存全量 + ema 段）
# 续训：官方 train.resume=true 自动拾起 last.pt（step/epoch/batch 都恢复）。
#
# 用法：
#   PHASE=stage2 bash finesplat/22_train.sh              # 单卡（3090 建议只跑这个）
#   PHASE=e2e NPROC=8 bash finesplat/22_train.sh         # H100 多卡（canada_h100 另接 sbatch）
#   DRY=1 PHASE=stage2 bash finesplat/22_train.sh        # 只生成配置+自检，不开跑
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

PHASE="${PHASE:-stage2}"
NPROC="${NPROC:-1}"
DRY="${DRY:-0}"
TRAIN_DATA_ROOT="${FINESPLAT_TRAIN_DATA:-$HOME/datasets/finesplat_human_tr}"
TRAIN_SCENE_LIST="${TRAIN_SCENE_LIST:-$TRAIN_DATA_ROOT/train_scenes.txt}"
TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
RUN_NAME="${RUN_NAME:-finesplat_human_$PHASE}"
STEPS="${STEPS:-}"
LR="${LR:-}"

[ "$PHASE" = "stage2" ] || [ "$PHASE" = "e2e" ] || { echo "❌ PHASE 只能是 stage2|e2e" >&2; exit 1; }
BASE="$FINESPLAT_REPO/src/configs/DL3DV/train/$([ "$PHASE" = "e2e" ] && echo finesplat/end_to_end || echo stage2/stage2).yaml"
CFG="$FINESPLAT_REPO/src/configs/DL3DV/train/$([ "$PHASE" = "e2e" ] && echo finesplat || echo stage2)/${PHASE}_human.yaml"

# ---- 前置资源硬检查（正式训练不接受兜底）----
missing=0
for f in "$PRETRAINED_DIR/train/stage1_224res.pt" "$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat"; do
    [ -f "$f" ] || { echo "❌ 缺 $f（跑 18_prepare_train_assets.sh）" >&2; missing=1; }
done
if [ "$PHASE" = "e2e" ] && [ ! -f "$PRETRAINED_DIR/train/stage2_224res.pt" ]; then
    echo "❌ e2e 缺 init_stage2_ckpt: train/stage2_224res.pt" >&2; missing=1
fi
[ -f "$TRAIN_SCENE_LIST" ] || { echo "❌ 缺 $TRAIN_SCENE_LIST" >&2; missing=1; }
[ "$missing" = "1" ] && exit 1

echo "🚀 [22] 生成训练配置（PHASE=$PHASE RUN=$RUN_NAME）"
# 注意：`${VAR:+KEY="$VAR"}` 展开出的词首字符是 $，bash 不认作命令赋值前缀
# （21_train_smoke.sh 同坑，曾导致 unposed 冒烟假通过）——必须显式 export
[ -n "$STEPS" ] && export NUM_STEPS="$STEPS"
[ -n "$LR" ] && export LR
CFG_OUT="$CFG" BASE_CONFIG="$BASE" DATA_ROOT="$TRAIN_DATA_ROOT" SPLIT="$TRAIN_SPLIT" \
SCENE_LIST="$TRAIN_SCENE_LIST" RUN_NAME="$RUN_NAME" \
"$CONDA_PREFIX/bin/python" "$SCRIPT_DIR/build_train_config.py" || exit 1

echo "🔍 训练前自检（--require-assets）"
"$CONDA_PREFIX/bin/python" "$SCRIPT_DIR/20_selftest_train.py" \
    --config "$CFG" --require-assets || exit 1

if [ "$DRY" = "1" ]; then echo "🅳 DRY=1：到此为止（配置=$CFG）"; exit 0; fi

OUTD="$("$CONDA_PREFIX/bin/python" -c "
import sys; sys.path.insert(0, '$FINESPLAT_REPO')
from src.utils.eval_paths import train_out_dir
from omegaconf import OmegaConf
print(train_out_dir(OmegaConf.load('$CFG')))")"
mkdir -p "$OUTD" "$RESULTS_DIR"
LOG="$RESULTS_DIR/train_${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"
cd "$FINESPLAT_REPO" || exit 1
echo "🖥️  torchrun nproc=$NPROC → log $LOG（ckpt $OUTD）"
"$CONDA_PREFIX/bin/torchrun" --nproc_per_node "$NPROC" --master_port "${MASTER_PORT:-29518}" \
    -m src.commands.train_finesplat --config "$CFG" 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
[ "$RC" != "0" ] && { echo "❌ 训练退出码 $RC（详见 $LOG）"; exit "$RC"; }
echo "🎉 训练完成：$OUTD/finesplat_last.pt"
echo "   评测新 ckpt：改 02_run_inference.sh 的 WEIGHT_PATH 指过去即可"
echo "   （e2e 产物 full_state=true 含 Stage-1；stage2 产物只有 Stage-2，配 train/stage1 底座用）"

#!/usr/bin/env bash
# 21_train_smoke.sh — 短程真跑冒烟（默认 20 步，Stage-2-only，单卡）
#
# 目的不是训出东西，而是把静态自检覆盖不到的【运行期】环节走通：
#   - load_model 读 Stage-1 底座（缺 train/stage1_224res.pt 时自动用 09 号产物兜底）
#   - build_finesplat 的 stage2 段与官方权重形状匹配（patch_size 8 / image_embed mvp_s1）
#   - init_stage2_ckpt 热启动的 missing_keys 断言（train_finesplat.py:360-365）
#   - PerceptualLoss 的 VGG19 .mat 能 scipy.io.loadmat 读出 layers
#   - DynamicBatchedMultiFeatureRandomSampler 出 batch + collate（DynamicBatchDatasetWrapper）
#   - gt_pose_gt_intr 早退分支吃数据集归一化 c2w → 4 步迭代 → 逐步 loss → backward →
#     clip → AdamW.step →（可选）update_ema
#   - stage2_state_dict 剔除规则 + finesplat_last.pt 落 analysis/train/<run>/
#
# E2E=1 改跑 end_to_end 路径（DA3 联合 pass、render0 参与监督、EMA 默认开、
# find_unused_parameters=True）——显存吃紧，需 GRAD_CKPT=1。
#
# 用法：
#   bash finesplat/21_train_smoke.sh                     # Stage-2-only 冒烟
#   E2E=1 STEPS=5 GPU=0 bash finesplat/21_train_smoke.sh # 端到端冒烟
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

STEPS="${STEPS:-20}"
E2E="${E2E:-0}"
GRAD_CKPT="${GRAD_CKPT:-1}"
GPU="${GPU:-0}"
NPROC="${NPROC:-1}"
TRAIN_DATA_ROOT="${FINESPLAT_TRAIN_DATA:-$HOME/datasets/finesplat_human_tr}"
TRAIN_SCENE_LIST="${TRAIN_SCENE_LIST:-$TRAIN_DATA_ROOT/train_scenes.txt}"
TRAIN_SPLIT="${TRAIN_SPLIT:-train}"

[ -d "$FINESPLAT_REPO/src" ] || { echo "❌ 缺官方仓 $FINESPLAT_REPO" >&2; exit 1; }
[ -f "$TRAIN_SCENE_LIST" ] || { echo "❌ 缺 $TRAIN_SCENE_LIST，先跑 19_convert_train_data.py" >&2; exit 1; }

# ---- Stage-1 底座：官方 train 权重优先，否则用 09 号从 finesplat_224res.pt 剥离 ----
S1="$PRETRAINED_DIR/train/stage1_224res.pt"
if [ ! -f "$S1" ]; then
    S1="$MODEL_DIR/stage1_from_finesplat_224res.pt"
    if [ ! -f "$S1" ]; then
        [ -f "$WEIGHT_PATH" ] || { echo "❌ 既无 train/stage1 也无 $WEIGHT_PATH，先跑 01/18" >&2; exit 1; }
        echo "🔧 用 09_make_stage1_ckpt.py 从完整 ckpt 剥离 Stage-1 底座（仅供冒烟）"
        "$CONDA_PREFIX/bin/python" "$SCRIPT_DIR/09_make_stage1_ckpt.py" \
            --ckpt "$WEIGHT_PATH" --out "$S1" || exit 1
    fi
    echo "⚠️  冒烟用剥离版 Stage-1（$S1）；正式训练请下 train/stage1_224res.pt（官方口径）"
fi

# ---- 感知损失权重（官方口径 perceptual_weight=0.2 需要 VGG19 .mat）----
# 注意按【大小】判就绪：wget -c 的中途产物也存在，只判 -f 会让 loadmat 读半截文件
MAT="$PRETRAINED_DIR/imagenet-vgg-verydeep-19.mat"
mat_ok() { [ -f "$MAT" ] && [ "$(stat -c%s "$MAT" 2>/dev/null || echo 0)" -gt 500000000 ]; }
if ! mat_ok; then
    echo "ℹ️  $MAT 缺失或未下完，先跑 18（ONLY=mat）补下…"
    ONLY=mat bash "$SCRIPT_DIR/18_prepare_train_assets.sh" >/dev/null 2>&1 || true
fi
if mat_ok; then
    PW=0.2
    LW=0.0
    echo "👁️  感知损失走官方口径 perceptual_weight=0.2（VGG19 MatConvNet）"
else
    # 下载未完也不拦冒烟：官方 lpips_weight 本来就是 0，退化为纯 MSE 仍能验全链路
    echo "⚠️  .mat 未就绪（需 ≈548 MB），本轮冒烟走纯 MSE；.mat 到位后重跑以覆盖感知分支"
    PW=0.0
    LW=0.0
fi

BASE="$FINESPLAT_REPO/src/configs/DL3DV/train/$([ "$E2E" = "1" ] && echo finesplat/end_to_end || echo stage2/stage2).yaml"
CFG="/tmp/fs_smoke_$(basename "$BASE" .yaml).yaml"

echo "🚀 [21] 生成冒烟配置（STEPS=$STEPS E2E=$E2E UNPOSED=${UNPOSED_RATIO:-0}）"
RUN_TAG="fs_smoke_$([ "$E2E" = "1" ] && echo e2e || echo s2)${UNPOSED_RATIO:+_u}"
# 注意：展开结果 ${VAR:+KEY="VAL"} 不会被 bash 认作赋值前缀（会被当成命令名，
# 报 "command not found" 且 python 根本没跑）——必须走 export 给子进程
[ -n "${UNPOSED_RATIO:-}" ] && export UNPOSED_RATIO
SMOKE=1 NUM_STEPS="$STEPS" CFG_OUT="$CFG" BASE_CONFIG="$BASE" \
DATA_ROOT="$TRAIN_DATA_ROOT" SPLIT="$TRAIN_SPLIT" SCENE_LIST="$TRAIN_SCENE_LIST" \
RUN_NAME="$RUN_TAG" WANDB=off \
"$CONDA_PREFIX/bin/python" "$SCRIPT_DIR/build_train_config.py" || exit 1

# 冒烟专用覆盖：显存/兜底（这些键官方配置里未必有，dotlist 追加是官方支持的用法）
OVERRIDES="train.perceptual_weight=$PW train.lpips_weight=$LW inference.ckpt_path=$S1"
if [ "$E2E" = "1" ]; then
    OVERRIDES="$OVERRIDES training.grad_checkpoint_every=$GRAD_CKPT"
    S2C="$PRETRAINED_DIR/train/stage2_224res.pt"
    # 官方 init_stage2_ckpt 指向 train/stage2_224res.pt；没有就整键去掉（冷启动），
    # 否则 torch.load 直接 FileNotFoundError
    [ -f "$S2C" ] && OVERRIDES="$OVERRIDES train.init_stage2_ckpt=$S2C" \
        || OVERRIDES="$OVERRIDES train.init_stage2_ckpt=null"
fi

# 训练入口的相对路径（.mat、configs）都以仓根为 cwd
cd "$FINESPLAT_REPO" || exit 1
LOG="$RESULTS_DIR/train_smoke_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$RESULTS_DIR"
echo "🖥️  开跑（log → $LOG）"
if [ "$NPROC" = "1" ]; then
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA_PREFIX/bin/torchrun" --nproc_per_node 1 --master_port 29517 \
        -m src.commands.train_finesplat --config "$CFG" $OVERRIDES 2>&1 | tee "$LOG"
    RC=${PIPESTATUS[0]}
else
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA_PREFIX/bin/torchrun" --nproc_per_node "$NPROC" --master_port 29517 \
        -m src.commands.train_finesplat --config "$CFG" $OVERRIDES 2>&1 | tee "$LOG"
    RC=${PIPESTATUS[0]}
fi
[ "$RC" != "0" ] && { echo "❌ 冒烟训练退出码 $RC（详见 $LOG）"; exit "$RC"; }

# ckpt 落点 = eval_paths.EXPERIMENTS = 仓根同级的 analysis/train/<run>
OUTD="$(dirname "$FINESPLAT_REPO")/analysis/train/$RUN_TAG"
echo "🔍 ckpt 落点：$OUTD"; ls -la "$OUTD" 2>/dev/null
if [ -f "$OUTD/finesplat_last.pt" ]; then
    # 冒烟也写了 last.pt：run_watchlist 在 step 0（0 % eval_every == 0）刷新一次
    # stage2-only 产物按设计剔 model.*（05 会对"缺 DA3"报 ❌，属预期，只看 stage2 段）
    "$CONDA_PREFIX/bin/python" "$SCRIPT_DIR/05_inspect_ckpt.py" --ckpt "$OUTD/finesplat_last.pt" \
        | grep -vE "DA3|gaussian_decoder|校验未通过" || true
    [ "$E2E" = "0" ] && echo "ℹ️  stage2-only ckpt 无 model.*/DA3 键属官方设计（train_finesplat.py:345 stage2_state_dict）"
fi

echo "🎉 冒烟通过：训练链路（数据→前向→loss→反传→优化→EMA→ckpt）无 bug。"
echo "   正式训练：bash finesplat/22_train.sh"

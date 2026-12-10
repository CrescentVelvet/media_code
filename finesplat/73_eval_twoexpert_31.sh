#!/usr/bin/env bash
# 73 号：TwoExpertModel 权重（1-c / 官方）剥离 → 本机 31 场景 strict 评测，一条命令。
#
# ## 为什么需要它
#
# 1-c ckpt 与官方 `train/stage1_224res.pt` 键结构完全同构（实测 2026-12-10）：
#   914 = 229 appearance + 685 pose_regressor.*
# 而 `evaluate_stage1_native.py` 的 `build_model` 构造 `mvp_offset.MVPModel`，
# 其 state_dict 正好是那 229 键，自一致门要求键集完全相等 → 整份灌不进去。
# 剥掉 pose_regressor 后即可通过（72 号已实测：229/229 逐键同形）。
#
# ⚠️ 40/41 号里「评测栈构造不出 TwoExpertModel → 1-c 不自动评测」的判断是错的：
#    它用 `grep TwoExpertModel 50_eval_context_fit.py` 当能力门，找错了地方。
#
# ## 口径（引用数字时必须一起写）
#
# 评的是 **appearance 分支 + 外部 GT 位姿**，不是端到端分数。
# 官方实际推理会用 DA3 预测位姿，故不可与 `13_case_quad.sh` 的 s1_p 比较。
#
# ## 用法
#
#   # 官方权重
#   bash 73_eval_twoexpert_31.sh \
#       SRC=/home/velvet/model/finesplat/train/stage1_224res.pt \
#       LABEL=official_224res_nopose
#
#   # 1-c 某一档（先从服务器拉到本机）
#   bash 73_eval_twoexpert_31.sh \
#       SRC=/mnt/d/output/model/finesplat/1c/ckpt_0000000000001000.pt \
#       LABEL=ckpt_1c_1000_nopose
#
#   # 已有剥离件，跳过剥离直接评
#   bash 73_eval_twoexpert_31.sh STRIPPED=/path/x_nopose_ema.pt LABEL=x
#
#   # 只做剥离不评测
#   bash 73_eval_twoexpert_31.sh SRC=... LABEL=... ONLY_STRIP=1
#
# 可选：STRIP_DIR（剥离件落点，默认与 SRC 同目录）、VIEWS（默认 6）、
#       SKIP_CTX=1（跳过 50 号 ctx 自拟合）
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code
FSDIR=$MC/finesplat

SRC="${SRC:-}"
STRIPPED="${STRIPPED:-}"
LABEL="${LABEL:?❌ 需要 LABEL=（评测产物目录名）}"
VIEWS="${VIEWS:-6}"
ONLY_STRIP="${ONLY_STRIP:-0}"
SKIP_CTX="${SKIP_CTX:-0}"
OUT_BASE="${OUT_BASE:-/home/velvet/output/stage1_eval_local_twoexpert}"
CTX_OUT="${CTX_OUT:-/home/velvet/output/ctx_fit_twoexpert_$LABEL}"
CFG="$FSDIR/configs/stage1/app_backbone_finetune.server.yaml"

# 1-c / 官方都是 mvp_offset.MVPModel（92 行头），**必须显式指定 config**：
# 55 号按头行数自动判只认 224/92，认得 92 → 会选对，但显式更保险，
# 且 45 号之外的剥离件不该依赖自动判（自动判读不到 ema 时返回空会直接退出）。
[ -f "$CFG" ] || { echo "❌ 配置不存在: $CFG"; exit 1; }

cd "$FSDIR" || exit 1

# ---- 1. 剥离 ----
if [ -n "$STRIPPED" ]; then
    echo "=== 跳过剥离，直接用: $STRIPPED"
    CKPT="$STRIPPED"
else
    [ -n "$SRC" ] || { echo "❌ 需要 SRC= 或 STRIPPED="; exit 1; }
    [ -f "$SRC" ] || { echo "❌ 源 ckpt 不存在: $SRC"; exit 1; }
    STRIP_DIR="${STRIP_DIR:-$(dirname "$SRC")}"
    CKPT="$STRIP_DIR/$(basename "${SRC%.pt}")_nopose_ema.pt"
    echo "🚀 [73] 剥离 pose_regressor"
    echo "  📁 源  : $SRC"
    echo "  💾 输出: $CKPT"
    "$PY" 72_strip_pose_ckpt.py --src "$SRC" --out "$CKPT" --overwrite
    RC=$?
    if [ "$RC" -ne 0 ]; then
        echo "❌ 剥离失败（rc=$RC），不评测" >&2
        exit "$RC"
    fi
fi

if [ "$ONLY_STRIP" = "1" ]; then
    echo "✅ ONLY_STRIP=1，仅剥离完成: $CKPT"
    exit 0
fi

[ -f "$CKPT" ] || { echo "❌ 剥离件不存在: $CKPT"; exit 1; }

# ---- 2. 主评测（strict 31 场景，唯一对外口径）----
echo
echo "🚀 [73] 主评测 strict 31 场景（config=$CFG）"
CKPT="$CKPT" LABEL="$LABEL" CONFIG="$CFG" OUT_BASE="$OUT_BASE" \
    bash "$FSDIR/55_eval_local_31.sh"
EVAL_RC=$?
if [ "$EVAL_RC" -ne 0 ]; then
    echo "❌ 主评测失败（rc=$EVAL_RC）" >&2
    exit "$EVAL_RC"
fi

# ---- 3. ctx 自拟合（诊断用：定位瓶颈在链路还是泛化）----
if [ "$SKIP_CTX" = "1" ]; then
    echo "ℹ️ SKIP_CTX=1，跳过 ctx 自拟合"
    exit 0
fi
echo
echo "🚀 [73] ctx 自拟合（50 号，诊断口径）"
"$PY" 50_eval_context_fit.py \
    --ckpt "$CKPT" \
    --data-root /home/velvet/datasets/dl3dv_480_fs \
    --out "$CTX_OUT" \
    --views "$VIEWS" \
    --config "$CFG" \
    --mvp-repo /mnt/c/code/MVP \
    --finesplat-repo /home/velvet/repos/FineSplat \
    --no-sheets 2>&1 | tail -16
CTX_RC=${PIPESTATUS[0]}
echo "CTX_EXIT=$CTX_RC"

# 主评测已成功，ctx 只作诊断：失败不回滚，但必须让调用方看见非 0
exit "$CTX_RC"

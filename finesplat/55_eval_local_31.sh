#!/usr/bin/env bash
# 本机完整 31 场景评测（strict，主评测口径）
#
# 用法：
#   bash 55_eval_local_31.sh                        # 评 5K、自动判 1-a/1-b
#   CKPT=/path/x.pt LABEL=ckpt_5000_ema bash 55_eval_local_31.sh
#   CONFIG=/path/app_backbone_finetune.server.yaml bash 55_eval_local_31.sh
#   OUT_BASE=~/output/stage1_eval_local_1b bash 55_eval_local_31.sh   # 1-b 单独落盘
#
# ⚠️ 1-a / 1-b 的模型类与高斯头维度不同（见下方 cfg_for_ckpt 注释），
# 用错配置一定在自一致门处 CKPT_MISMATCH，不会静默出数字。但每次都手工指定
# 容易忘，故默认按 ckpt 头行数自动判，CONFIG 仅作显式覆盖。
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code
FSDIR=$MC/finesplat
CKPT="${CKPT:-/mnt/d/output/model/finesplat/ckpt_0000000000005000_ema.pt}"
LABEL="${LABEL:-ckpt_5000_ema}"
OUT_BASE="${OUT_BASE:-/home/velvet/output/stage1_eval_local}"

CFG_1A="$FSDIR/configs/stage1/app_backbone_pretrain.server.yaml"
CFG_1B="$FSDIR/configs/stage1/app_backbone_finetune.server.yaml"

# 按 ckpt 里 gaussian_decoder.1.weight 的 0 维判阶段，与 51 号（服务器）同一套判据：
#   224 = 1-a（16 高斯/patch × 14 通道，SH0，model.mvp.MVPModel）
#    92 = 1-b（ 4 高斯/patch × 23 通道，SH1，model.mvp_offset.MVPModel）
# 读不到返回空 → 交给 CONFIG/native 报错，不猜。
cfg_for_ckpt() {
    "$PY" - "$1" <<'PYEOF' 2>/dev/null
import sys, torch
try:
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
except Exception:
    raise SystemExit(0)
sd = ck.get("ema") or ck.get("model") or {}
w = sd.get("gaussian_decoder.1.weight")
rows = int(w.shape[0]) if w is not None and hasattr(w, "shape") else -1
print({224: "1a", 92: "1b"}.get(rows, ""), end="")
PYEOF
}

CONFIG="${CONFIG:-}"
if [ -z "$CONFIG" ]; then
    STAGE=$(cfg_for_ckpt "$CKPT")
    case "$STAGE" in
        1a) CONFIG="$CFG_1A" ;;
        1b) CONFIG="$CFG_1B" ;;
        *)  echo "❌ 无法从 ckpt 判定阶段（既非 224 也非 92 行），请用 CONFIG= 显式指定"
            exit 1 ;;
    esac
    echo "=== 自动判阶段: $STAGE -> $(basename "$CONFIG")"
fi
[ -f "$CONFIG" ] || { echo "❌ 配置不存在: $CONFIG"; exit 1; }

cd "$FSDIR" || exit 1
echo "=== ckpt: $CKPT"
echo "=== label: $LABEL"
echo "=== config: $CONFIG"
echo "=== out-base: $OUT_BASE"
"$PY" evaluate_stage1_native.py \
  --repo /mnt/c/code/MVP \
  --fs-repo /home/velvet/repos/FineSplat \
  --config "$CONFIG" \
  --ckpt "$CKPT" \
  --data-root /home/velvet/datasets/dl3dv_480_fs \
  --scene-set monitor31 --views 6 --strict \
  --out-base "$OUT_BASE" \
  --label "$LABEL" 2>&1 | tail -45

# ⚠️ 必须把评测器的退出码传出去。原来只 echo "EVAL_EXIT=..."，
# 脚本自身始终 exit 0，导致 64 号里 `rc=$?` 永远是 0——评测失败也会继续
# 重画图表并报"校验通过"。2026-12-07 就因此把一份 corrupted 的 ckpt 当成功：
# report.json 里写着 status=failed、只有 1301 字节，页面却显示一切正常。
EVAL_RC=${PIPESTATUS[0]}
echo "EVAL_EXIT=$EVAL_RC"
exit "$EVAL_RC"

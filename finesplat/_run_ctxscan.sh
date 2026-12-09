#!/usr/bin/env bash
# ctx 数量扫描壳（58 号）。
#
# 用法: bash _run_ctxscan.sh <ckpt_filename> <label> [limit] [counts]
#
# ⚠️ 2026-12-09 修两处硬编码（此前只对 1-a 成立，1-b 会直接 CKPT_MISMATCH）：
#   1. --config 原来焊死 1-a 的 app_backbone_pretrain；1-b 的高斯头是 4 高斯/patch
#      SH1（gaussian_decoder.1.weight 92 行），用 1-a 配置建模必在自一致门失败。
#      改为按 ckpt 头行数自动判（与 55 号 cfg_for_ckpt 同一套判据）。
#   2. --out-base 原来焊死 /home/velvet/output/stage1_eval_local（1-a 目录），
#      1-b 的 summary 会写进 1-a 树里互相覆盖；改为跟随 OUT_BASE。
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code

CK="$1"
LB="$2"
LIM="${3:-0}"
COUNTS="${4:-2,4,6}"
CKPT_DIR="${CKPT_DIR:-/mnt/d/output/model/finesplat}"
OUT_BASE="${OUT_BASE:-/home/velvet/output/stage1_eval_local}"

CFG_1A="$MC/finesplat/configs/stage1/app_backbone_pretrain.server.yaml"
CFG_1B="$MC/finesplat/configs/stage1/app_backbone_finetune.server.yaml"

# 按 ckpt 里 gaussian_decoder.1.weight 的 0 维判阶段：
#   224 = 1-a（16 高斯/patch × 14 通道，SH0，model.mvp.MVPModel）
#    92 = 1-b（ 4 高斯/patch × 23 通道，SH1，model.mvp_offset.MVPModel）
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
    STAGE=$(cfg_for_ckpt "$CKPT_DIR/$CK")
    case "$STAGE" in
        1a) CONFIG="$CFG_1A" ;;
        1b) CONFIG="$CFG_1B" ;;
        *)  echo "❌ 无法从 ckpt 判定阶段（既非 224 也非 92 行），请用 CONFIG= 显式指定"
            exit 1 ;;
    esac
    echo "=== 自动判阶段: $STAGE -> $(basename "$CONFIG")"
fi
[ -f "$CONFIG" ] || { echo "❌ 配置不存在: $CONFIG"; exit 1; }

cd "$MC/finesplat" || exit 1
EXTRA=""
if [ "$LIM" -gt 0 ]; then EXTRA="--limit $LIM"; fi
echo "=== ckpt: $CKPT_DIR/$CK"
echo "=== out-base: $OUT_BASE"
"$PY" 58_ctx_scan.py \
  --repo /mnt/c/code/MVP \
  --fs-repo /home/velvet/repos/FineSplat \
  --config "$CONFIG" \
  --ckpt "$CKPT_DIR/$CK" \
  --data-root /home/velvet/datasets/dl3dv_480_fs \
  --scene-set monitor31 --ctx-counts "$COUNTS" $EXTRA \
  --out-base "$OUT_BASE" \
  --label "$LB" 2>&1 | grep -avE "Input image size|LPIPS|Loading model|Setting up"
echo "CTXSCAN_EXIT=${PIPESTATUS[0]}"

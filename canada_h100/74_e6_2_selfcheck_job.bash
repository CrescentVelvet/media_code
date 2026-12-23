#!/bin/bash
#SBATCH --job-name=e6_2_selfcheck
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/data/sata/00950754/stage1_e6_2_r0/logs/selfcheck_%j.out

# 74 号：E6-2 **开训前自检**（1 卡，<30 分钟）——数据转换期间就能跑，不依赖训练清单。
#   ① 60 号：2Xplat 补丁幂等复核（含 random-view）+ VGG19 + env import
#   ② 12d 自检（r0 配置）：静态等价 / ray 数学 / GT→cell 降采样 / NaN 掩码
#   ③ A2 护栏：DEPTH_ONLY=1 + depth_mode=off 必须被拒绝；DEPTH_ONLY=1 + 原配置必须通过
#   ④ 起点 ckpt 基线诊断（可选，给了 E6_2_E3_CKPT 就跑）：71 号 dist / opacity 直方图，A2 的 step-0 参照
# 全部用默认 r0 路径，可用环境变量覆盖。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC="$(dirname "$SCRIPT_DIR")"
FS="$MC/finesplat"
BASE="${E6_2_BASE:-/data/sata/00950754/stage1_e6_2_r0}"
REPO_2X="${E6_2_REPO_2X:-/data/00950754/repos/2Xplat_e8}"
PY2X="${E6_2_PY:-/data/00950754/envs/twoxplat/bin/python}"
CFG_SRC="${E6_2_CFG_SRC:-$FS/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
DATA_LIST="${E6_2_DATA_LIST:-/data/sata/00950754/dl3dv/dl3dv_2k_fs_768/dl3dv_train.txt}"
RES="${E6_2_RES:-768}"
mkdir -p "$BASE/logs" "$BASE/selfcheck"
ok() { echo "  ✅ $*"; }
die() { echo "❌ SELFCHECK_FAIL: $*"; exit 1; }
echo "🚀 [74] E6-2 开训前自检 $(date -Is)  job=${SLURM_JOB_ID:-manual}"
echo "  HEAD   : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  CFG    : $CFG_SRC"; echo "  REPO   : $REPO_2X"
[ -f "$CFG_SRC" ] || die "缺 $CFG_SRC"
cd "$REPO_2X" || die "cd 仓根失败"

# ① 60 号（补丁 / VGG / env）
E8_REPO_2X="$REPO_2X" E8_PY="$PY2X" bash "$SCRIPT_DIR/60_e8_prepare.sh" || die "60 号未过"
grep -qF "[exp448-random-view]" "$REPO_2X/src/datasets/dynamic_dataset.py" || die "缺 random-view 补丁"
ok "random-view 补丁在位"

# ② 12d 自检（正常模式）
echo "## ② 12d 自检（正常模式）"
"$PY2X" "$FS/12d_register_depth_supervision_model.py" --repo "$REPO_2X" --cfg "$CFG_SRC" || die "12d 自检未过"

# ③ A2 护栏
echo "## ③ A2 护栏"
BAD="$BASE/selfcheck/cfg_depth_off.yaml"
sed 's/^\(\s*\)depth_mode: "on"/\1depth_mode: "off"/' "$CFG_SRC" > "$BAD"
grep -q 'depth_mode: "off"' "$BAD" || die "无法生成 depth_mode=off 的测试配置"
if HISI_B200_DEPTH_ONLY=1 "$PY2X" "$FS/12d_register_depth_supervision_model.py" --repo "$REPO_2X" --cfg "$BAD"; then
    die "护栏失效：depth_mode=off + DEPTH_ONLY=1 竟然通过了"
fi
ok "depth_mode=off + DEPTH_ONLY=1 被拒绝（符合预期）"
HISI_B200_DEPTH_ONLY=1 "$PY2X" "$FS/12d_register_depth_supervision_model.py" --repo "$REPO_2X" --cfg "$CFG_SRC" \
    || die "DEPTH_ONLY=1 下 12d 自检未过"
ok "DEPTH_ONLY=1 + r0 配置通过"

# ④ 起点 ckpt 基线诊断（可选）
if [ -n "${E6_2_E3_CKPT:-}" ] && [ -f "$E6_2_E3_CKPT" ] && [ -f "$DATA_LIST" ]; then
    echo "## ④ 起点 ckpt 基线诊断（KC 前向，$RES²）"
    REF="$BASE/selfcheck/init_ckpt"; mkdir -p "$REF"
    [ -e "$REF/$(basename "$E6_2_E3_CKPT")" ] || ln -s "$E6_2_E3_CKPT" "$REF/"
    "$PY2X" "$FS/71_diag_gaussian_health.py" \
        --repo "$REPO_2X" --ckpt-dir "$REF" --config "$CFG_SRC" --data-list "$DATA_LIST" \
        --scenes 4 --in-res "$RES" --tgt-res "$RES" --out "$BASE/selfcheck/init_diag.json" \
        || die "基线诊断失败"
    ok "基线诊断 → $BASE/selfcheck/init_diag.json（A2 的 step-0 dist / opacity 参照）"
else
    echo "⏭️  ④ 跳过（未给 E6_2_E3_CKPT 或 DL3DV 清单不存在）"
fi
echo "🎉 E6_2_SELFCHECK_DONE"

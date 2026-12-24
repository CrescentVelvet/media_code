#!/bin/bash
#SBATCH --job-name=e6_2_selfcheck
#SBATCH --partition=uae-dubai-0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out

# 03 号：E6-2 **开训前自检**（1 卡，<30 分钟）。原 canada_h100/75_e6_2_selfcheck_job.bash。
#   ① 01 号：2Xplat 补丁幂等复核（含 random-view）+ VGG19 + env import
#   ② 12d 自检（r0 配置）：静态等价 / ray 数学 / GT→cell 降采样 / NaN 掩码
#   ③ A2 护栏：DEPTH_ONLY=1 + depth_mode=off 必须被拒绝；DEPTH_ONLY=1 + 原配置必须通过
#   ④ 起点 ckpt 基线诊断（给了 E6_2_E3_CKPT 且清单存在就跑）：71 号 dist / opacity 直方图，A2 的 step-0 参照
# 提交（在 $E6_2_BASE/logs 下，输出落在那里）：
#   cd "$E6_2_BASE/logs" && sbatch --export=ALL "$REPO_DIR/dubai_h100/03_e6_2_selfcheck_job.bash"
set -o pipefail
# sbatch 执行的是 spool 目录里的副本，按脚本自身位置找不到 _env.sh；提交方（07 号）导出 DUBAI_DIR 指回本目录
SCRIPT_DIR="${DUBAI_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[ -f "$SCRIPT_DIR/_env.sh" ] || { echo "❌ 找不到 _env.sh（SCRIPT_DIR=$SCRIPT_DIR）；请经 07 号提交，或导出 DUBAI_DIR=<仓>/dubai_h100" >&2; exit 1; }
REPO_DIR="${DUBAI_MC:-$(dirname "$SCRIPT_DIR")}"
source "$SCRIPT_DIR/_env.sh"
FS="$REPO_DIR/finesplat"
BASE="$E6_2_BASE"
REPO_2X="$E6_2_REPO_2X"
PY2X="$E6_2_PY"
CFG_SRC="$E6_2_CFG_SRC"
DATA_LIST="${E6_2_DATA_LIST:-$DL3DV_768_TRAIN}"
RES="$E6_2_RES"
mkdir -p "$BASE/logs" "$BASE/selfcheck"
echo "🚀 [03] E6-2 开训前自检 $(date -Is)  job=${SLURM_JOB_ID:-manual}"
echo "  HEAD   : $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  CFG    : $CFG_SRC"; echo "  REPO   : $REPO_2X"
[ -f "$CFG_SRC" ] || die "缺 $CFG_SRC"
cd "$REPO_2X" || die "cd 仓根失败"

# ① 01 号（补丁 / VGG / env）
bash "$SCRIPT_DIR/01_prepare_2xplat.sh" || die "01 号未过"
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
if [ -f "$E6_2_E3_CKPT" ] && [ -f "$DATA_LIST" ]; then
    echo "## ④ 起点 ckpt 基线诊断（KC 前向，$RES²）"
    REF="$BASE/selfcheck/init_ckpt"; mkdir -p "$REF"
    [ -e "$REF/$(basename "$E6_2_E3_CKPT")" ] || ln -s "$E6_2_E3_CKPT" "$REF/"
    "$PY2X" "$FS/71_diag_gaussian_health.py" \
        --repo "$REPO_2X" --ckpt-dir "$REF" --config "$CFG_SRC" --data-list "$DATA_LIST" \
        --scenes 4 --in-res "$RES" --tgt-res "$RES" --out "$BASE/selfcheck/init_diag.json" \
        || die "基线诊断失败"
    ok "基线诊断 → $BASE/selfcheck/init_diag.json（A2 的 step-0 dist / opacity 参照）"
else
    echo "⏭️  ④ 跳过（E6_2_E3_CKPT 或 DL3DV 清单不存在）"
fi
echo "🎉 E6_2_SELFCHECK_DONE"

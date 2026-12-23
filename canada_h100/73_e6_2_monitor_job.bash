#!/bin/bash
#SBATCH --job-name=e6_2_monitor
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/data/sata/00950754/stage1_e6_2/logs/monitor_%j.out

# 73 号：E6-2 **几何监控**（1 卡）——方案 §5 两道闸门共用的「71 号 dist 直方图」。
# 对某段的若干档 ckpt，在 DL3DV test 上做前向诊断（finesplat/71_diag_gaussian_health.py）：
# 输入视角高斯的 dist 分布（分位 / 变异系数）、xyz / scale / opacity 分布、alpha 覆盖率。
#   闸门 1（A-60K）：与 E3 C80K 的报告对照，几何是否学进去
#   闸门 2（B20/40/60K）：分布是否停留在 A-60K 附近、不向 E3 的坍缩分布退
#
# 必填：E6_2_STAGE=A|B。可选：E6_2_CKPTS=20000,40000,60000（默认全部档）、
#       E6_2_DATA_LIST（默认 DL3DV 960P test 清单）、E6_2_SCENES（默认 4）。
# 参照：E6_2_REF_CKPT_DIR=<含 E3 C80K 单档的目录> 时，同口径再跑一遍作对照（输出 diag_ref_*.json）。
#
# ⚠️ 诊断用 KnownCameraTwoExpert 前向（70_eval_abc_dl3dv.build_model 只注册 KC / cascade）：深度子类只改
#    loss 路径，predict_gaussians 与权重同构；E3 C80K 当初也是 KC 类诊断，口径一致。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC="$(dirname "$SCRIPT_DIR")"
FS="$MC/finesplat"
BASE="${E6_2_BASE:-/data/sata/00950754/stage1_e6_2}"
REPO_2X="${E6_2_REPO_2X:-/data/00950754/repos/2Xplat_e8}"
PY2X="${E6_2_PY:-/data/00950754/envs/twoxplat/bin/python}"
DATA_LIST="${E6_2_DATA_LIST:-/data/sata/00950754/dl3dv/dl3dv_960_fs/dl3dv_test.txt}"
SCENES="${E6_2_SCENES:-4}"
RES="${E6_2_RES:-448}"    # r0 从 E8-1（768²）续训时设 768
: "${E6_2_STAGE:?❌ 请设置 E6_2_STAGE=A|B}"

ok()   { echo "  ✅ $*"; }
die()  { echo "❌ MONITOR_FAIL: $*"; exit 1; }

OUT=$(ls -1d "$BASE"/formal_${E6_2_STAGE}_8gpu_b* 2>/dev/null | tail -1)
[ -n "$OUT" ] || die "未见 formal_${E6_2_STAGE}_8gpu_b* —— 该段还没开训"
CFG=$(ls -1 "$OUT"/e6_2_formal_${E6_2_STAGE}.yaml 2>/dev/null | head -1)
[ -f "$CFG" ] || die "缺段 yaml $OUT/e6_2_formal_${E6_2_STAGE}.yaml"
[ -f "$DATA_LIST" ] || die "缺清单 $DATA_LIST（用 E6_2_DATA_LIST 指定 DL3DV test 清单）"
CK="$OUT/ckpt_formal"
NCK=$(ls -1 "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
[ "$NCK" -gt 0 ] || die "$CK 无 ckpt"
DIAG="$OUT/diag_71"
mkdir -p "$DIAG" "$BASE/logs"

echo "🚀 [73] E6-2 几何监控 段=$E6_2_STAGE $(date -Is)  job=${SLURM_JOB_ID:-manual}"
echo "  HEAD    : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  ckpt    : $CK（$NCK 档）  档位: ${E6_2_CKPTS:-全部}"
echo "  list    : $DATA_LIST（$SCENES 场景）"
echo "  cfg     : $CFG"

cd "$REPO_2X" || die "cd 仓根失败"
export WANDB_MODE=offline WANDB_SILENT=true PYTHONUNBUFFERED=1
unset HISI_B200_ENTRY    # 诊断走 KC 前向（见头注释）

run() {  # run <ckpt_dir> <tag>
    local dir="$1" tag="$2"
    local steps="${E6_2_CKPTS:-}"
    local json="$DIAG/diag_${tag}_$(date +%Y%m%d_%H%M%S).json"
    "$PY2X" "$FS/71_diag_gaussian_health.py" \
        --repo "$REPO_2X" --ckpt-dir "$dir" --config "$CFG" --data-list "$DATA_LIST" \
 --ckpts "$steps" --scenes "$SCENES" --in-res "$RES" --tgt-res "$RES" --out "$json" \
        || die "71 号诊断失败（$tag）"
    ok "$tag → $json"
}

run "$CK" "${E6_2_STAGE}"
if [ -n "${E6_2_REF_CKPT_DIR:-}" ]; then
    [ -d "$E6_2_REF_CKPT_DIR" ] || die "E6_2_REF_CKPT_DIR 不存在: $E6_2_REF_CKPT_DIR"
    run "$E6_2_REF_CKPT_DIR" "ref"
fi

echo
echo "📋 判读（方案 §5）：把 $DIAG 下各 json 的 dist 分位 / cv 并排——"
echo "   闸门 1：A 段 vs ref（E3 C80K）输入 dist 分布应明显不同、cv 不再接近坍缩"
echo "   闸门 2：B20/40/60K 的分布应停留在 A-60K 附近；向 E3 的坍缩分布退 = 几何回塌，提前收手"
echo "   辅助（不作判据）：同一次前向的 opacity 分布（σ<0.1 占比 / 中位数）可作交叉参考；E3 的 94% 高斯关着是"
echo "   槽位结构造成的，先在 E6-1 ckpt 上验证它与几何改善是否同向（E6-2 §7.11）"
echo "🎉 E6_2_MONITOR_DONE 段 $E6_2_STAGE"

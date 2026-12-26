#!/bin/bash
#SBATCH --job-name=e6_2_monitor
#SBATCH --partition=uae-dubai-0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out

# 06 号：E6-2 **几何监控**（1 卡）。原 canada_h100/73_e6_2_monitor_job.bash。
# 对某段的若干档 ckpt，在 DL3DV test 上做前向诊断（finesplat/71_diag_gaussian_health.py）：
# 输入视角高斯的 dist 分布（分位 / 变异系数）、xyz / scale / opacity 分布、alpha 覆盖率。
#   闸门 1（A-60K）：与起点的报告对照，几何是否学进去
#   闸门 2（B20/40/60K）：分布是否停留在 A-60K 附近、不向起点的坍缩分布退
#
# 必填：E6_2_STAGE=A1|A2|A3|B。可选：E6_2_CKPTS=20000,40000,60000（默认全部档）、
#       E6_2_DATA_LIST（默认 DL3DV 960P test 清单）、E6_2_SCENES（默认 4）、E6_2_RES（默认取 _env.sh，r0=768）。
# 参照：E6_2_REF_CKPT_DIR=<含起点单档的目录> 时，同口径再跑一遍作对照（输出 diag_ref_*.json）。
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
DATA_LIST="${E6_2_DATA_LIST:-$DL3DV_960_TEST}"
SCENES="${E6_2_SCENES:-4}"
RES="$E6_2_RES"
: "${E6_2_STAGE:?❌ 请设置 E6_2_STAGE=A1|A2|A3|B}"
TAG="$E6_2_STAGE"; [ "$E6_2_STAGE" = "B" ] && { : "${E6_2_B_FROM:?❌ B 段监控必须给 E6_2_B_FROM=A1|A2}"; TAG="B_${E6_2_B_FROM}"; }

OUT=$(ls -1d "$BASE"/formal_${TAG}_8gpu_b* 2>/dev/null | tail -1)
[ -n "$OUT" ] || die "未见 formal_${TAG}_8gpu_b* —— 该段还没开训"
CFG=$(ls -1 "$OUT"/e6_2_formal_${TAG}.yaml 2>/dev/null | head -1)
[ -f "$CFG" ] || die "缺段 yaml $OUT/e6_2_formal_${TAG}.yaml"
[ -f "$DATA_LIST" ] || die "缺清单 $DATA_LIST（用 E6_2_DATA_LIST 指定 DL3DV test 清单）"
CK="$OUT/ckpt_formal"
NCK=$(ls -1 "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
[ "$NCK" -gt 0 ] || die "$CK 无 ckpt"
DIAG="$OUT/diag_71"
mkdir -p "$DIAG" "$BASE/logs"

echo "🚀 [06] E6-2 几何监控 段=$E6_2_STAGE $(date -Is)  job=${SLURM_JOB_ID:-manual}"
echo "  HEAD    : $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  ckpt    : $CK（$NCK 档）  档位: ${E6_2_CKPTS:-全部}"
echo "  list    : $DATA_LIST（$SCENES 场景，${RES}²）"
echo "  cfg     : $CFG"

cd "$REPO_2X" || die "cd 仓根失败"
export WANDB_MODE=offline WANDB_SILENT=true PYTHONUNBUFFERED=1
unset HISI_B200_ENTRY    # 诊断走 KC 前向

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
echo "   闸门 1：A 段 vs ref（起点）输入 dist 分布应明显不同、cv 不再接近坍缩"
echo "   闸门 2：B20/40/60K 的分布应停留在 A-60K 附近；向起点的坍缩分布退 = 几何回塌，提前收手"
echo "🎉 E6_2_MONITOR_DONE 段 $E6_2_STAGE"

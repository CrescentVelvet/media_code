#!/usr/bin/env bash
# 26 号：E6-5-2 §4.5 免训练诊断（H100 单卡；不训练）。
#
# 默认 full：test 36 + dev 8 + train_fit 各域 8；同进程 A1/B4 8K 重算、
# A/B/C/D 交叉消融、coverage alpha 分区、指定样例裁图。
# E6_5_2_DIAG_MODE=smoke 只跑 test 的 DL3DV 第 1 场景（032dee…，含指定裁图）。
# 输出必须使用全新目录；不修改 e6_5_2_eval_20261228_172127 等旧结果。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "$E652_DIAG_OUT" || exit 1
    echo "🚀 E6-5-2 §4.5 诊断 job=$SLURM_JOB_ID mode=$E6_5_2_DIAG_MODE $(date -Is) version=$(cat snapshot/version 2>/dev/null || echo na)"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export E65_GIT_COMMIT="$(cat snapshot/version 2>/dev/null || echo na)"
    : "${E652_DIAG_OUT:?缺 E652_DIAG_OUT}" "${E652_DIAG_TRAIN_DIR:?缺 E652_DIAG_TRAIN_DIR}"
    : "${E652_DIAG_REF_DIR:?缺 E652_DIAG_REF_DIR}" "${E652_DIAG_PREV_EVAL_DIR:?缺 E652_DIAG_PREV_EVAL_DIR}"
    : "${E652_DIAG_PAIRED_B4:?缺 E652_DIAG_PAIRED_B4}" "${E652_REPO_2X:?缺 E652_REPO_2X}" "${E6_2_PY:?缺 E6_2_PY}"
    ARGS=(
        --repo "$E652_REPO_2X"
        --train-dir "$E652_DIAG_TRAIN_DIR"
        --cfg "$E652_DIAG_OUT/snapshot/config.yaml"
        --train-list "$E652_DIAG_OUT/snapshot/train.txt"
        --val-list "$E652_DIAG_OUT/snapshot/val.txt"
        --paired-b4 "$E652_DIAG_PAIRED_B4"
        --ref-dir "$E652_DIAG_REF_DIR"
        --prev-eval-dir "$E652_DIAG_PREV_EVAL_DIR"
        --domains "$E652_DIAG_DOMAINS"
        --in-res "${E6_2_RES:-768}"
        --out "$E652_DIAG_OUT"
        --git-commit "$E65_GIT_COMMIT"
        --cmd "dubai_h100/26_e6_5_2_diagnostics.sh job=$SLURM_JOB_ID mode=$E6_5_2_DIAG_MODE"
    )
    if [ "$E6_5_2_DIAG_MODE" = "smoke" ]; then
        ARGS+=(--limit-dl 1 --skip-dev --skip-train-fit)
    fi
    exec "$E6_2_PY" "$E652_DIAG_OUT/snapshot/151_e6_5_2_diagnostics.py" "${ARGS[@]}"
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"
export E652_REPO_2X="$E6_2_REPO_2X"
export E652_DIAG_TRAIN_DIR="${E652_DIAG_TRAIN_DIR:-$E6_2_BASE/e6_5_2_formal_20261228_125854}"
export E652_DIAG_REF_DIR="${E652_DIAG_REF_DIR:-$E6_2_BASE/e6_5_1_dual_forward_20261228_082827}"
export E652_DIAG_PREV_EVAL_DIR="${E652_DIAG_PREV_EVAL_DIR:-$E6_2_BASE/e6_5_2_eval_20261228_172127}"
export E652_DIAG_PAIRED_B4="${E652_DIAG_PAIRED_B4:-$E6_2_BASE/formal_B4_color_20261228_022640/paired.json}"
export E6_5_2_DIAG_MODE="${E6_5_2_DIAG_MODE:-full}"
if [ "$E6_5_2_DIAG_MODE" = "smoke" ]; then
    export E652_DIAG_DOMAINS="${E6_5_2_DIAG_DOMAINS:-dl3dv}"
else
    export E652_DIAG_DOMAINS="${E6_5_2_DIAG_DOMAINS:-dl3dv,hypersim}"
fi
case "$E6_5_2_DIAG_MODE" in
    full|smoke) ;;
    *) die "E6_5_2_DIAG_MODE 只能是 full 或 smoke（当前 $E6_5_2_DIAG_MODE）" ;;
esac
export E652_DIAG_OUT="${E6_5_2_DIAG_OUT:-$E6_2_BASE/e6_5_2_diag_${E6_5_2_DIAG_MODE}_$(date +%Y%m%d_%H%M%S)}"

[ -x "$E6_2_PY" ] || die "缺评测环境 $E6_2_PY"
for f in "$E652_DIAG_TRAIN_DIR" "$E652_DIAG_REF_DIR" "$E652_DIAG_PREV_EVAL_DIR" "$E652_DIAG_PAIRED_B4" "$E6_2_REPO_2X"; do
    [ -e "$f" ] || die "缺 $f"
done
for f in "$E652_DIAG_TRAIN_DIR/run_config.json" "$E652_DIAG_TRAIN_DIR/validation.jsonl" \
         "$E652_DIAG_TRAIN_DIR/snapshot/config.yaml" "$E652_DIAG_TRAIN_DIR/snapshot/train.txt" \
         "$E652_DIAG_TRAIN_DIR/snapshot/val.txt" "$E652_DIAG_TRAIN_DIR/ckpt_0000000000008000.pt"; do
    [ -s "$f" ] || die "缺 $f"
done
for f in 151_e6_5_2_diagnostics.py 143_eval_e6_5_2.py 141_train_dual_forward.py \
         142_eval_dual_forward_ckpt.py 140_eval_dual_forward.py 70_eval_abc_dl3dv.py \
         90_eval_depth_geometry.py 91_eval_depth_consistency.py 71_export_abc_ply.py \
         11_known_camera_two_expert.py 12_register_known_camera_model.py \
         12d_register_depth_supervision_model.py; do
    [ -s "$FS/$f" ] || die "缺 $FS/$f"
done
[ "${E652_DIAG_OUT:0:1}" = "/" ] || die "输出目录须为共享盘绝对路径"
mkdir "$E652_DIAG_OUT" || die "请使用新的输出目录（$E652_DIAG_OUT 已存在？）"

snap="$E652_DIAG_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/26_e6_5_2_diagnostics.sh" || die "快照失败"
cp "$FS"/{151_e6_5_2_diagnostics,143_eval_e6_5_2,141_train_dual_forward,142_eval_dual_forward_ckpt,140_eval_dual_forward,70_eval_abc_dl3dv,90_eval_depth_geometry,91_eval_depth_consistency,71_export_abc_ply,11_known_camera_two_expert,12_register_known_camera_model,12d_register_depth_supervision_model}.py "$snap/" \
    || die "Python 快照失败"
cp "$E652_DIAG_TRAIN_DIR/snapshot/config.yaml" "$snap/config.yaml" || die "config 快照失败"
cp "$E652_DIAG_TRAIN_DIR/snapshot/train.txt" "$snap/train.txt" || die "train 清单快照失败"
cp "$E652_DIAG_TRAIN_DIR/snapshot/val.txt" "$snap/val.txt" || die "val 清单快照失败"
ver=$(git -C "$REPO_DIR" rev-parse HEAD) || die "版本读取失败"
if [ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]; then
    ver="${ver}-dirty"
fi
echo "$ver" > "$snap/version" || die "version 写入失败"

echo "🚀 E6-5-2 §4.5 诊断提交 mode=$E6_5_2_DIAG_MODE"
echo "  train : $E652_DIAG_TRAIN_DIR"
echo "  ref   : $E652_DIAG_REF_DIR"
echo "  prev  : $E652_DIAG_PREV_EVAL_DIR"
echo "  out   : $E652_DIAG_OUT"
job_time="04:00:00"
[ "$E6_5_2_DIAG_MODE" = "smoke" ] && job_time="01:00:00"
job=$(sbatch --parsable --job-name="e6_5_2_diag_${E6_5_2_DIAG_MODE}" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:h100:1 \
    --mem=80G --time="$job_time" --export=ALL \
    --output="$E652_DIAG_OUT/diag_%j.log" "$snap/26_e6_5_2_diagnostics.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 诊断作业 $job"
echo "   日志: $E652_DIAG_OUT/diag_${job}.log"
echo "   完成标记: E6_5_2_DIAG_DONE"
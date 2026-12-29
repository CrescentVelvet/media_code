#!/usr/bin/env bash
# 30 号：E6-5-3 正式选档、36 场景配对评测与 §5.1 新增报告项（蓝区 H100 单卡）。
#
# 输入：
#   - E6-5-3 正式 12K 训练输出（必须用 E653_EVAL_TRAIN_DIR 指定）
#   - E6-5-2 正式 12K 输出（8K/12K 增量 EMA 对照）
#   - B4 paired.json（固定窗口 + 参照权重）
# 流程：155 号自动选档（step 0 + 已导出 ckpt），评测 A1/B4_8K/E6-5-2 8K·12K/E6-5-3 选中·12K/E8，
#       并输出 §5.1 的 self−heldout 增益、分区稳健性（LOO / ai_015_010）。
# 完成标记：E6_5_3_EVAL_DONE
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "$E653_EVAL_OUT" || exit 1
    echo "🚀 E6-5-3 正式评测 job=$SLURM_JOB_ID $(date -Is) version=$(cat snapshot/version 2>/dev/null || echo na)"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export E653_GIT_COMMIT="$(cat snapshot/version 2>/dev/null || echo na)"
    : "${E653_EVAL_OUT:?缺 E653_EVAL_OUT}" "${E653_EVAL_TRAIN_DIR:?缺 E653_EVAL_TRAIN_DIR}"
    : "${E653_EVAL_E652_TRAIN_DIR:?缺 E653_EVAL_E652_TRAIN_DIR}" "${E653_EVAL_PAIRED_B4:?缺 E653_EVAL_PAIRED_B4}"
    : "${E653_REPO_2X:?缺 E653_REPO_2X}" "${E6_2_PY:?缺 E6_2_PY}"
    exec "$E6_2_PY" "$E653_EVAL_OUT/snapshot/155_eval_e6_5_3.py" \
        --repo "$E653_REPO_2X" \
        --train-dir "$E653_EVAL_TRAIN_DIR" \
        --cfg "$E653_EVAL_OUT/snapshot/config.yaml" \
        --train-list "$E653_EVAL_OUT/snapshot/train.txt" \
        --val-list "$E653_EVAL_OUT/snapshot/val.txt" \
        --paired-b4 "$E653_EVAL_PAIRED_B4" \
        --e652-train-dir "$E653_EVAL_E652_TRAIN_DIR" \
        --domains "$E653_EVAL_DOMAINS" \
        --in-res "${E6_2_RES:-768}" \
        --out "$E653_EVAL_OUT" \
        --git-commit "$E653_GIT_COMMIT" \
        --cmd "dubai_h100/30_e6_5_3_eval.sh job=$SLURM_JOB_ID"
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"

export E653_REPO_2X="$E6_2_REPO_2X"
export E653_EVAL_TRAIN_DIR="${E653_EVAL_TRAIN_DIR:-$E6_2_BASE/e6_5_3_formal}"
export E653_EVAL_E652_TRAIN_DIR="${E653_EVAL_E652_TRAIN_DIR:-$E6_2_BASE/e6_5_2_formal_20261228_125854}"
export E653_EVAL_PAIRED_B4="${E653_EVAL_PAIRED_B4:-$E6_2_BASE/formal_B4_color_20261228_022640/paired.json}"
export E653_EVAL_DOMAINS="${E6_5_3_EVAL_DOMAINS:-dl3dv,hypersim}"
export E653_EVAL_OUT="${E6_5_3_EVAL_OUT:-$E6_2_BASE/e6_5_3_eval_$(date +%Y%m%d_%H%M%S)}"

[ -x "$E6_2_PY" ] || die "缺评测环境 $E6_2_PY（见 dubai_h100/README.md）"
for f in "$E653_EVAL_TRAIN_DIR" "$E653_EVAL_E652_TRAIN_DIR" "$E653_EVAL_PAIRED_B4" "$E6_2_REPO_2X"; do
    [ -e "$f" ] || die "缺 $f"
done
for f in "$E653_EVAL_TRAIN_DIR/run_config.json" "$E653_EVAL_TRAIN_DIR/reload_report.json" \
         "$E653_EVAL_TRAIN_DIR/validation.jsonl" "$E653_EVAL_TRAIN_DIR/snapshot/config.yaml" \
         "$E653_EVAL_TRAIN_DIR/snapshot/train.txt" "$E653_EVAL_TRAIN_DIR/snapshot/val.txt" \
         "$E653_EVAL_E652_TRAIN_DIR/ckpt_0000000000008000.pt" \
         "$E653_EVAL_E652_TRAIN_DIR/ckpt_0000000000012000.pt"; do
    [ -s "$f" ] || die "缺 $f"
done
for f in 155_eval_e6_5_3.py 153_train_e6_5_3.py 154_eval_e6_5_3_ckpt.py 141_train_dual_forward.py \
         143_eval_e6_5_2.py 151_e6_5_2_diagnostics.py 140_eval_dual_forward.py \
         70_eval_abc_dl3dv.py 90_eval_depth_geometry.py 91_eval_depth_consistency.py \
         71_export_abc_ply.py 11_known_camera_two_expert.py 12_register_known_camera_model.py \
         12d_register_depth_supervision_model.py; do
    [ -s "$FS/$f" ] || die "缺 $FS/$f"
done

n_ckpt=$(find "$E653_EVAL_TRAIN_DIR" -maxdepth 1 -type f -name 'ckpt_*.pt' 2>/dev/null | wc -l)
[ "$n_ckpt" -ge 8 ] || die "E6-5-3 checkpoint 数不足（期望 >=8，实得 $n_ckpt）"
[ "${E653_EVAL_OUT:0:1}" = "/" ] || die "输出目录须为共享盘绝对路径"
mkdir "$E653_EVAL_OUT" || die "请使用新的输出目录（$E653_EVAL_OUT 已存在？）"

snap="$E653_EVAL_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/30_e6_5_3_eval.sh" || die "快照失败"
cp "$FS"/{155_eval_e6_5_3,153_train_e6_5_3,154_eval_e6_5_3_ckpt,141_train_dual_forward,143_eval_e6_5_2,151_e6_5_2_diagnostics,140_eval_dual_forward,70_eval_abc_dl3dv,90_eval_depth_geometry,91_eval_depth_consistency,71_export_abc_ply,11_known_camera_two_expert,12_register_known_camera_model,12d_register_depth_supervision_model}.py "$snap/" \
    || die "Python 快照失败"
cp "$E653_EVAL_TRAIN_DIR/snapshot/config.yaml" "$snap/config.yaml" || die "配置快照失败"
cp "$E653_EVAL_TRAIN_DIR/snapshot/train.txt" "$snap/train.txt" || die "训练清单快照失败"
cp "$E653_EVAL_TRAIN_DIR/snapshot/val.txt" "$snap/val.txt" || die "验证清单快照失败"
ver=$(git -C "$REPO_DIR" rev-parse HEAD) || die "版本读取失败"
if [ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]; then
    ver="${ver}-dirty"
fi
echo "$ver" > "$snap/version" || die "版本写入失败"

echo "🚀 E6-5-3 正式选档评测提交"
echo "  训练目录: $E653_EVAL_TRAIN_DIR"
echo "  E6-5-2  : $E653_EVAL_E652_TRAIN_DIR"
echo "  paired  : $E653_EVAL_PAIRED_B4"
echo "  domains : $E653_EVAL_DOMAINS"
echo "  输出    : $E653_EVAL_OUT"

job=$(sbatch --parsable --job-name="e6_5_3_eval" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:h100:1 \
    --mem=80G --time=04:00:00 --requeue --open-mode=append --export=ALL \
    --output="$E653_EVAL_OUT/eval_%j.log" "$snap/30_e6_5_3_eval.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 评测作业 $job"
echo "   日志: $E653_EVAL_OUT/eval_${job}.log"
echo "   完成标记: E6_5_3_EVAL_DONE"
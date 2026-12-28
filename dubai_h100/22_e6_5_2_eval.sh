#!/usr/bin/env bash
# 22 号：E6-5-2 正式选档与 36 场景配对评测（蓝区 H100 单卡）。
#
# 输入：
#   - 正式 12K 训练输出（默认 e6_5_2_formal_20261228_125854）
#   - E6-5-1 的 36 场景 per_scene 参照（默认 e6_5_1_dual_forward_20261228_082827）
#   - B4 paired.json（固定窗口 + 历史指标对拍）
# 流程：143 号自动从 validation.jsonl 选档（step 0 + 已导出 ckpt），只评测
#       选中档与 12K 末档；几何/A1 基线哈希/窗口/参考指标均硬验收。
# 完成标记：E6_5_2_EVAL_DONE
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "$E652_EVAL_OUT" || exit 1
    echo "🚀 E6-5-2 正式评测 job=$SLURM_JOB_ID $(date -Is) version=$(cat snapshot/version 2>/dev/null || echo na)"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export E65_GIT_COMMIT="$(cat snapshot/version 2>/dev/null || echo na)"
    : "${E652_EVAL_OUT:?缺 E652_EVAL_OUT}" "${E652_EVAL_TRAIN_DIR:?缺 E652_EVAL_TRAIN_DIR}"
    : "${E652_EVAL_REF_DIR:?缺 E652_EVAL_REF_DIR}" "${E652_EVAL_PAIRED_B4:?缺 E652_EVAL_PAIRED_B4}"
    : "${E652_REPO_2X:?缺 E652_REPO_2X}" "${E6_2_PY:?缺 E6_2_PY}"
    exec "$E6_2_PY" "$E652_EVAL_OUT/snapshot/143_eval_e6_5_2.py" \
        --repo "$E652_REPO_2X" \
        --train-dir "$E652_EVAL_TRAIN_DIR" \
        --cfg "$E652_EVAL_OUT/snapshot/config.yaml" \
        --train-list "$E652_EVAL_OUT/snapshot/train.txt" \
        --val-list "$E652_EVAL_OUT/snapshot/val.txt" \
        --paired-b4 "$E652_EVAL_PAIRED_B4" \
        --ref-dir "$E652_EVAL_REF_DIR" \
        --domains "$E652_EVAL_DOMAINS" \
        --in-res "${E6_2_RES:-768}" \
        --out "$E652_EVAL_OUT" \
        --git-commit "$E65_GIT_COMMIT" \
        --cmd "dubai_h100/22_e6_5_2_eval.sh job=$SLURM_JOB_ID"
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"

export E652_REPO_2X="$E6_2_REPO_2X"
export E652_EVAL_TRAIN_DIR="${E652_EVAL_TRAIN_DIR:-$E6_2_BASE/e6_5_2_formal_20261228_125854}"
export E652_EVAL_REF_DIR="${E652_EVAL_REF_DIR:-$E6_2_BASE/e6_5_1_dual_forward_20261228_082827}"
export E652_EVAL_PAIRED_B4="${E652_EVAL_PAIRED_B4:-$E6_2_BASE/formal_B4_color_20261228_022640/paired.json}"
export E652_EVAL_DOMAINS="${E6_5_2_EVAL_DOMAINS:-dl3dv,hypersim}"
export E652_EVAL_OUT="${E6_5_2_EVAL_OUT:-$E6_2_BASE/e6_5_2_eval_$(date +%Y%m%d_%H%M%S)}"

[ -x "$E6_2_PY" ] || die "缺评测环境 $E6_2_PY（见 dubai_h100/README.md）"
for f in "$E652_EVAL_TRAIN_DIR" "$E652_EVAL_REF_DIR" "$E652_EVAL_PAIRED_B4" "$E6_2_REPO_2X"; do
    [ -e "$f" ] || die "缺 $f"
done
for f in "$E652_EVAL_TRAIN_DIR/run_config.json" "$E652_EVAL_TRAIN_DIR/reload_report.json" \
         "$E652_EVAL_TRAIN_DIR/validation.jsonl" "$E652_EVAL_TRAIN_DIR/snapshot/config.yaml" \
         "$E652_EVAL_TRAIN_DIR/snapshot/train.txt" "$E652_EVAL_TRAIN_DIR/snapshot/val.txt" \
         "$E652_EVAL_REF_DIR/acceptance/geometry_freeze.json"; do
    [ -s "$f" ] || die "缺 $f"
done
for f in 143_eval_e6_5_2.py 141_train_dual_forward.py 142_eval_dual_forward_ckpt.py \
         140_eval_dual_forward.py 70_eval_abc_dl3dv.py 90_eval_depth_geometry.py \
         91_eval_depth_consistency.py 71_export_abc_ply.py 11_known_camera_two_expert.py \
         12_register_known_camera_model.py 12d_register_depth_supervision_model.py; do
    [ -s "$FS/$f" ] || die "缺 $FS/$f"
done

n_ref=$(find "$E652_EVAL_REF_DIR/per_scene" -type f -name 'main__*.json' 2>/dev/null | wc -l)
[ "$n_ref" -ge 288 ] || die "E6-5-1 per_scene 文件数不足（期望 >=288，实得 $n_ref）"
n_ckpt=$(find "$E652_EVAL_TRAIN_DIR" -maxdepth 1 -type f -name 'ckpt_*.pt' 2>/dev/null | wc -l)
[ "$n_ckpt" -ge 8 ] || die "E6-5-2 checkpoint 数不足（期望 >=8，实得 $n_ckpt）"
[ "${E652_EVAL_OUT:0:1}" = "/" ] || die "输出目录须为共享盘绝对路径"
mkdir "$E652_EVAL_OUT" || die "请使用新的输出目录（$E652_EVAL_OUT 已存在？）"

snap="$E652_EVAL_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/22_e6_5_2_eval.sh" || die "快照失败"
cp "$FS"/{143_eval_e6_5_2,141_train_dual_forward,142_eval_dual_forward_ckpt,140_eval_dual_forward,70_eval_abc_dl3dv,90_eval_depth_geometry,91_eval_depth_consistency,71_export_abc_ply,11_known_camera_two_expert,12_register_known_camera_model,12d_register_depth_supervision_model}.py "$snap/" \
    || die "Python 快照失败"
cp "$E652_EVAL_TRAIN_DIR/snapshot/config.yaml" "$snap/config.yaml" || die "配置快照失败"
cp "$E652_EVAL_TRAIN_DIR/snapshot/train.txt" "$snap/train.txt" || die "训练清单快照失败"
cp "$E652_EVAL_TRAIN_DIR/snapshot/val.txt" "$snap/val.txt" || die "验证清单快照失败"
ver=$(git -C "$REPO_DIR" rev-parse HEAD) || die "版本读取失败"
if [ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]; then
    ver="${ver}-dirty"
fi
echo "$ver" > "$snap/version" || die "版本写入失败"

echo "🚀 E6-5-2 正式选档评测提交"
echo "  训练目录: $E652_EVAL_TRAIN_DIR"
echo "  参照目录: $E652_EVAL_REF_DIR"
echo "  paired  : $E652_EVAL_PAIRED_B4"
echo "  domains : $E652_EVAL_DOMAINS"
echo "  输出    : $E652_EVAL_OUT"

job=$(sbatch --parsable --job-name="e6_5_2_eval" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:h100:1 \
    --mem=80G --time=03:00:00 --requeue --open-mode=append --export=ALL \
    --output="$E652_EVAL_OUT/eval_%j.log" "$snap/22_e6_5_2_eval.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 评测作业 $job"
echo "   日志: $E652_EVAL_OUT/eval_${job}.log"
echo "   完成标记: E6_5_2_EVAL_DONE"
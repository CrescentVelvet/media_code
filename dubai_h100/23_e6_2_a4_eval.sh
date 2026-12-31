#!/usr/bin/env bash
# 23 号：E6-2-A4 开发/最终评测入口（1 卡；UE 人脸几何与 F、Hypersim、WildRGB-D、DL3DV 遗忘）。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "$A4_EVAL_OUT" || exit 1
    echo "🚀 E6-2-A4 eval worker job=${SLURM_JOB_ID:-local} split=$A4_EVAL_SPLIT $(date -Is)"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    : "${A4_EVAL_OUT:?缺 A4_EVAL_OUT}" "${A4_EVAL_REPO:?缺 A4_EVAL_REPO}" "${A4_EVAL_CONFIG:?缺 A4_EVAL_CONFIG}" \
      "${A4_EVAL_MANIFEST:?缺 A4_EVAL_MANIFEST}" "${A4_EVAL_CKPTS:?缺 A4_EVAL_CKPTS}" "${E6_2_PY:?缺 E6_2_PY}"
    IFS=';' read -r -a _ckpts <<< "$A4_EVAL_CKPTS"
    args=()
    for _c in "${_ckpts[@]}"; do [ -n "$_c" ] && args+=(--ckpt "$_c"); done
    [ "${#args[@]}" -gt 0 ] || { echo "❌ A4_EVAL_CKPTS 为空"; exit 1; }
    extra=(--repo "$A4_EVAL_REPO" --cfg "$A4_EVAL_CONFIG" --manifest "$A4_EVAL_MANIFEST" \
           --out "$A4_EVAL_OUT" --split "$A4_EVAL_SPLIT" --domains "$A4_EVAL_DOMAINS" "${args[@]}")
    [ -n "${A4_EVAL_PAIR_REF:-}" ] && extra+=(--pair-ref "$A4_EVAL_PAIR_REF")
    [ -n "${A4_EVAL_FEATURE_REF:-}" ] && extra+=(--feature-ref "$A4_EVAL_FEATURE_REF")
    [ -n "${A4_EVAL_SWAP_MODEL:-}" ] && extra+=(--swap-model "$A4_EVAL_SWAP_MODEL")
    [ -n "${A4_EVAL_SWAP_REF:-}" ] && extra+=(--swap-ref "$A4_EVAL_SWAP_REF")
    [ "${A4_EVAL_SAVE_VISUALS:-0}" = "1" ] && extra+=(--save-visuals)
    [ "${A4_EVAL_STRICT:-0}" = "1" ] && extra+=(--strict)
    [ -n "${A4_EVAL_LIMIT:-}" ] && extra+=(--limit "$A4_EVAL_LIMIT")
    "$E6_2_PY" "$A4_EVAL_OUT/snapshot/145_eval_a4.py" "${extra[@]}" || exit 1
    echo "🎉 E6_2_A4_EVAL_DONE split=$A4_EVAL_SPLIT $(date -Is)"
    exit 0
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"
export A4_EVAL_REPO="${A4_EVAL_REPO:-$E6_2_REPO_2X}"
export A4_EVAL_CONFIG="${A4_EVAL_CONFIG:-$FS/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
export A4_EVAL_MANIFEST="${A4_EVAL_MANIFEST:-$E6_2_BASE/a4_data/a4_manifest.json}"
export A4_EVAL_SPLIT="${A4_EVAL_SPLIT:-dev}"
export A4_EVAL_DOMAINS="${A4_EVAL_DOMAINS:-ue,hypersim,wildrgbd,dl3dv}"
export A4_EVAL_CKPTS="${A4_EVAL_CKPTS:-}"
[ -n "$A4_EVAL_CKPTS" ] || die "必须显式设置 A4_EVAL_CKPTS='E8_50K=/path;A1_60K=/path;A2_60K=/path;...'"
if [ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]; then
    die "服务器 media_code 工作区不干净；请用户推送并 git pull --ff-only 后再提交"
fi
"$E6_2_PY" "$FS/146_prepare_a4_data.py" --verify-manifest "$A4_EVAL_MANIFEST" --strict || die "manifest 门禁未通过"
export A4_EVAL_OUT="${A4_EVAL_OUT:-$E6_2_BASE/e6_2_a4_eval_${A4_EVAL_SPLIT}_$(date +%Y%m%d_%H%M%S)}"
mkdir "$A4_EVAL_OUT" || die "输出目录已存在"
snap="$A4_EVAL_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/23_e6_2_a4_eval.sh" || die "脚本快照失败"
cp "$FS"/{a6_step_sampler,143_a4_geometry_core,144_train_a4,145_eval_a4,146_prepare_a4_data,11_known_camera_two_expert,12_register_known_camera_model}.py "$snap/" || die "Python 快照失败"
cp "$FS"/{91b_eval_color_only,91_eval_depth_consistency,90_eval_depth_geometry,70_eval_abc_dl3dv,12d_register_depth_supervision_model}.py "$snap/" || die "91b 抽窗依赖快照失败"
git -C "$REPO_DIR" rev-parse HEAD > "$snap/version" || die "版本写入失败"
cp "$A4_EVAL_CONFIG" "$snap/config.yaml" || die "配置快照失败"
cp "$A4_EVAL_MANIFEST" "$snap/a4_manifest.json" || die "manifest 快照失败"
export A4_EVAL_CONFIG="$snap/config.yaml"
export A4_EVAL_MANIFEST="$snap/a4_manifest.json"
job=$(sbatch --parsable --job-name="e6_2_a4_eval_${A4_EVAL_SPLIT}" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks-per-node=1 --cpus-per-task=12 --gres=gpu:h100:1 \
    --mem="${A4_EVAL_MEM:-128G}" --time="${A4_EVAL_TIME:-24:00:00}" --requeue --open-mode=append --export=ALL \
    --output="$A4_EVAL_OUT/eval_%j.log" "$snap/23_e6_2_a4_eval.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ A4 评测作业 $job"
echo "   日志: $A4_EVAL_OUT/eval_${job}.log"
echo "   完成标记: E6_2_A4_EVAL_DONE"

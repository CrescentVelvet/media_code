#!/usr/bin/env bash
# A7 单节点。每段独立快照及输出，只有显式 resume 延续状态。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    : "${A7_OUT:?}" "${A7_MODE:?}" "${E6_2_PY:?}" "${E6_2_REPO_2X:?}" "${A7_NPROC:?}"
    cd "$A7_OUT" || exit 1
    repo="$A7_OUT/repo"
    snap="$A7_OUT/snapshot"
    export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 TORCH_CUDA_ARCH_LIST=9.0
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    export PYTHONPATH="$snap:$repo" WANDB_MODE=offline
    "$E6_2_PY" "$snap/158_patch_a6_repo.py" --prepare-copy "$E6_2_REPO_2X" "$repo" --require-vgg || exit 1
    "$E6_2_PY" "$snap/158_patch_a6_repo.py" --repo "$repo" || exit 1
    common=(--repo "$repo" --manifest "$snap/manifest.json")
    if [ "$A7_MODE" = eval ] || [ "$A7_MODE" = eval-dev ]; then
        ref="A5=${A7_A5:-}"
        [ -z "${A7_BEST_SH0:-}" ] || ref="SH0=$A7_BEST_SH0"
        eval_args=(--ckpt "$ref" --ckpt "A7=$A7_RESUME" --strict --save-visuals
                   --hs-mask-index "$A7_HS_INDEX" --ue-windows "$A7_UE_WINDOWS"
                   --out "$A7_OUT/eval")
        [ ! -f "$snap/hs-policy.json" ] || eval_args+=(--hs-policy "$snap/hs-policy.json")
        [ "$A7_MODE" = eval-dev ] || eval_args+=(--hisi-root "$A7_HISI" --roi-json "$A7_ROI")
        exec "$E6_2_PY" "$snap/165_eval_a7.py" "${common[@]}" "${eval_args[@]}"
    fi
    common+=(--out "$A7_OUT" --list "$snap/train.txt")
    case "$A7_MODE" in
        parity|preflight|protect) common+=(--init "$A7_INIT") ;;
        unlock) common+=(--decision "$A7_DECISION" --limits "$snap/limits.json") ;;
    esac
    if [ -n "${A7_RESUME:-}" ]; then common+=(--resume "$A7_RESUME"); fi
    if [ -n "${A7_CALIB:-}" ]; then common+=(--calibration "$snap/calibration.json"); fi
    if [ "$A7_MODE" = protect ]; then common+=(--preflight-dir "$A7_PREFLIGHT"); fi
    launch=("$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node="$A7_NPROC")
    "${launch[@]}" "$snap/163_train_a7.py" "$A7_MODE" "${common[@]}" || exit 1
    if [ "$A7_MODE" = calib ]; then
        test -s "$A7_OUT/rank0/calibration.json" || exit 1
    elif [ "$A7_MODE" != parity ]; then
        for ((r=0; r<A7_NPROC; r++)); do test -s "$A7_OUT/rank$r/done.json" || exit 1; done
        end=$("$E6_2_PY" -c 'import json; print(json.load(open("rank0/done.json"))["step"])') || exit 1
        test -s "$A7_OUT/$(printf 'ckpt_%016d.pt' "$end")" || exit 1
    fi
    echo "✅ A7 $A7_MODE 结束 $(date -Is)"
    exit 0
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
fs="$REPO_DIR/finesplat"
export A7_MODE="${1:?data|parity|preflight|protect|calib|sh0|sh0-long|unlock|sh1|eval|eval-dev}"
export A7_INIT="${A7_INIT:-$E6_2_BASE/formal_A2_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt}"
export A7_OUT="${A7_OUT:-$E6_2_BASE/a7_${A7_MODE}_$(date +%Y%m%d_%H%M%S)}"
case "$A7_MODE" in
    data|parity|calib|eval|eval-dev) export A7_NPROC=1 ;;
    preflight|protect|sh0|sh0-long|unlock|sh1) export A7_NPROC=8 ;;
    *) die "未知模式 $A7_MODE" ;;
esac
[ "${A7_OUT:0:1}" = / ] || die "A7_OUT 必须为绝对路径"
mkdir "$A7_OUT" || die "目录已存在或无法创建 $A7_OUT"
snap="$A7_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/32_e6_2_a7.sh" || die "快照失败"
git -C "$REPO_DIR" rev-parse HEAD > "$snap/revision.txt" || die "缺版本"
mkdir -p "$snap/configs/stage1" || exit 1
cfg=exp768_p8_gpp16_e6_2_a7.yaml
if [ "$A7_MODE" = sh0-long ]; then
    : "${A7_LONG_BASE:?指定正式 5K snapshot，保留原始 YAML 及共享依赖}"
fi
if [ -n "${A7_LONG_BASE:-}" ]; then
    case "$A7_MODE" in sh0-long|eval|eval-dev) ;; *) die "A7_LONG_BASE 仅用于长周期及同窗评测" ;; esac
    fs="$A7_LONG_BASE"
    [ -z "${A7_CFG:-}" ] && grep -qx '559137fb4386e0215a8fa78e67c56528d57b50a0' "$fs/revision.txt" || die "必须使用原 5K 快照"
    cp "$fs/revision.txt" "$snap/base_revision.txt" || exit 1
fi
cp "${A7_CFG:-$fs/configs/stage1/$cfg}" "$snap/configs/stage1/$cfg" || exit 1
files=(11_known_camera_two_expert 12_register_known_camera_model 12d_register_depth_supervision_model
       13_exp448_train 13b_build_run_yaml 23g_prepare_blendedmvs 23j_prepare_wildrgbd
       70_eval_abc_dl3dv 71_export_abc_ply 90_eval_depth_geometry 91_eval_depth_consistency
       140_eval_dual_forward 143_a4_geometry_core 144_train_a4 145_eval_a4
       146_prepare_a4_data 147_register_a5_model 156_register_a6_model 157_prepare_a6_data
       158_patch_a6_repo 159_check_a6 160_eval_a6 161_calibrate_a6 162_prepare_a6_hs_masks
       23_prepare_dl3dv a7_switch a7_evidence a7_audit
       a6_runtime a6_data a6_step_sampler a7_model a7_state a7_probe a7_calibration
       163_train_a7 164_prepare_a7_data 165_eval_a7 166_decide_a7 170_expand_a7_wild)
for f in "${files[@]}"; do
    src="$fs"
    case "$f" in 163_train_a7|a7_state) src="$REPO_DIR/finesplat" ;; esac
    cp "$src/$f.py" "$snap/" || die "缺快照依赖 $f"
done
if [ "$A7_MODE" = data ]; then
    case "${A7_AVAILABLE_DATA:-1}" in
        1) policy=() ;;
        0) policy=(--historical-911) ;;
        *) die "A7_AVAILABLE_DATA 仅允许 0 或 1" ;;
    esac
    if [ "${A7_DRY_RUN:-0}" = 1 ]; then echo "✅ $snap (dry run)"; exit 0; fi
    "$E6_2_PY" "$snap/158_patch_a6_repo.py" --prepare-copy "$E6_2_REPO_2X" "$A7_OUT/repo" --require-vgg || exit 1
    "$E6_2_PY" "$snap/158_patch_a6_repo.py" --repo "$A7_OUT/repo" || exit 1
    exec "$E6_2_PY" "$snap/164_prepare_a7_data.py" "${policy[@]}" --out-dir "$A7_OUT/data" \
        --dl-zip-root "${A7_DL_ZIP_ROOT:-$SHARE_ROOT/dl3dv/DL3DV-ALL-2K}" --loader-repo "$A7_OUT/repo" \
        --a4-manifest "${A7_A4_MANIFEST:-$E6_2_BASE/a4_data/a4_manifest.json}" \
        --a2-list "${A7_A2_LIST:-$E6_2_BASE/lists/train_mix_e6_2A.txt}" \
        --wild-raw-root "${A7_WILD_ROOT:-$SHARE_ROOT/datasets/wildrgbd/data}" \
        --scan-root "${A7_SCAN_ROOT:-$SHARE_ROOT/datasets/scannetpp_fs}"
fi
: "${A7_DATA:?缺 A7_DATA}"
cp "$A7_DATA/a7_manifest.json" "$snap/manifest.json" && cp "$A7_DATA/lists/train_a7.txt" "$snap/train.txt" || die "缺清单"
case "$A7_MODE" in
    parity|preflight|protect) [ -s "$A7_INIT" ] || die "缺 A2" ;;
    *) [ -s "${A7_RESUME:-}" ] || die "缺 A7_RESUME" ;;
esac
case "$A7_MODE" in
    protect) [ -s "${A7_PREFLIGHT:?}/rank0/done.json" ] || die "缺独立 200 步预检" ;;
    preflight) [ -z "${A7_RESUME:-}" ] || die "预检必须完整重跑" ;;
    unlock) cp "${A7_LIMITS:?}" "$snap/limits.json" || exit 1
        [ -s "${A7_DECISION:?}" ] || die "缺 166 决策" ;;
    eval|eval-dev)
        if [ -n "${A7_HS_POLICY:-}" ]; then cp "$A7_HS_POLICY" "$snap/hs-policy.json" || exit 1; fi
        : "${A7_HS_INDEX:?}" "${A7_UE_WINDOWS:?}"
        [ -s "${A7_BEST_SH0:-$A7_A5}" ] || die "缺 A7_A5 或 A7_BEST_SH0"
        if [ "$A7_MODE" = eval ]; then : "${A7_HISI:?}" "${A7_ROI:?}"; fi ;;
esac
if [ -n "${A7_CALIB:-}" ]; then cp "$A7_CALIB" "$snap/calibration.json" || exit 1; fi
if [ "${A7_DRY_RUN:-0}" = 1 ]; then echo "✅ $snap (dry run)"; exit 0; fi
PYTHONPATH="$snap" "$E6_2_PY" - "$snap" <<'PY' || exit 1
import importlib,json,sys
from pathlib import Path
s=Path(sys.argv[1])
import os
prep = importlib.import_module("164_prepare_a7_data")
manifest = json.loads((s/"manifest.json").read_text())
prep.verify(manifest,(s/"train.txt").read_text().splitlines())
if os.environ["A7_MODE"].startswith("eval") and not prep.available_policy(manifest) and not (s/"hs-policy.json").is_file():
    sys.exit("历史 911 对照需要 A7_HS_POLICY")
PY
sbatch --parsable --job-name="e6_2_a7_$A7_MODE" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks-per-node="$A7_NPROC" --cpus-per-task=12 --gres="gpu:h100:$A7_NPROC" \
    --mem="$((A7_NPROC * 70))G" --time="${A7_TIME:-08:00:00}" --export=ALL --no-requeue \
    --output="$A7_OUT/job_%j.log" "$snap/32_e6_2_a7.sh" worker || die "提交失败"

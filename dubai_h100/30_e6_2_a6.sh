#!/usr/bin/env bash
# 30 号：E6-2-A6 10 context + 5 novel 联合精修入口。
# 模式：parity / calib / preflight(200) / chamfer / short(5K) / formal(20K) / resume
# 正式训练必须显式给 A6_INIT（A5 30K/40K/50K/60K 中选定 EMA），不写死 60K。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "$A6_OUT" || exit 1
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    : "${A6_OUT:?缺 A6_OUT}" "${A6_OUT_MODE:?缺 A6_OUT_MODE}" "${A6_SRC_REPO:?缺 A6_SRC_REPO}" \
      "${A6_INIT:?缺 A6_INIT}" "${E6_2_PY:?缺 E6_2_PY}" "${A6_MANIFEST:?缺 A6_MANIFEST}" \
      "${A6_DATA_LIST:?缺 A6_DATA_LIST}" "${A6_CKPT_DIR:?缺 A6_CKPT_DIR}" \
      "${A6_STOP_STEPS:?缺 A6_STOP_STEPS}" "${A6_BATCH_PER_GPU:?缺 A6_BATCH_PER_GPU}" \
      "${A6_NPROC_JOB:?缺 A6_NPROC_JOB}"
    SNAP="$A6_OUT/snapshot"
    REPO="$A6_OUT/repo_2x"
    echo "🚀 E6-2-A6 worker job=${SLURM_JOB_ID:-local} mode=$A6_OUT_MODE steps=$A6_STOP_STEPS $(date -Is)"
    if [ ! -f "$REPO/src/model/model.py" ]; then
        mkdir -p "$REPO"
        cp -a --no-preserve=mode,ownership "$A6_SRC_REPO/." "$REPO/" || true
    fi
    [ -f "$REPO/src/model/model.py" ] || { echo "❌ 运行仓复制不完整: $REPO"; exit 1; }
    "$E6_2_PY" "$SNAP/158_patch_a6_repo.py" --repo "$REPO" --sampler-src "$SNAP/a6_step_sampler.py" || exit 1
    export HISI_B200_EXP448_REPO="$REPO" HISI_B200_ENTRY=a6
    export WANDB_MODE=offline WANDB_SILENT=true
    mkdir -p "$A6_CKPT_DIR"
    RESUME=0
    [ "$A6_OUT_MODE" = resume ] && RESUME=1
    [ "$A6_OUT_MODE" = parity ] && RESUME=0
    [ "$A6_OUT_MODE" = chamfer ] && RESUME=0
    [ "$A6_OUT_MODE" = calib ] && RESUME=0
    FINAL_YAML="$A6_OUT/a6_run.yaml"
    A6_ARGS=(--src "$SNAP/a6_base.yaml" --dst "$FINAL_YAML"
             --data-list "$A6_DATA_LIST" --init-ckpt "$A6_INIT" --ckpt-dir "$A6_CKPT_DIR"
             --api-keys "$REPO/src/configs/api_keys.yaml" --stop-steps "$A6_STOP_STEPS"
             --ckpt-every 2000 --batch "$A6_BATCH_PER_GPU" --resume "$RESUME"
             --lr 1.5e-6 --warmup 500 --train-steps 20000
             --class-name src.commands.exp448_entry.A6TwoExpert
             --expect-opacity-bias -2.0 --expect-scale-bias -6.9
             --a6-manifest "$A6_MANIFEST"
             --a6-input-distance-w "$A6_INPUT_W" --a6-target-depth-w "$A6_TARGET_DEPTH_W"
             --a6-coverage-w "$A6_COVERAGE_W" --a6-chamfer-w "$A6_CHAMFER_W" --skip-01g)
    (cd "$REPO" && "$E6_2_PY" "$SNAP/13b_build_run_yaml.py" "${A6_ARGS[@]}") || exit 1

    if [ "$A6_OUT_MODE" = calib ]; then
        echo "🧪 [A6] 单卡梯度标定 batches=$A6_CAL_BATCHES"
        CUDA_VISIBLE_DEVICES=0 "$E6_2_PY" "$SNAP/161_calibrate_a6.py" \
            --repo "$REPO" --cfg "$FINAL_YAML" --init "$A6_INIT" --manifest "$A6_MANIFEST" \
            --out "$A6_OUT/a6_calibration.json" --batches "$A6_CAL_BATCHES" || exit 1
        date -Is > "$A6_OUT/A6_CALIB_DONE"
        echo "🎉 E6-2-A6 calib 完成 $(date -Is)"
        exit 0
    fi
    if [ "$A6_OUT_MODE" = parity ] || [ "$A6_OUT_MODE" = chamfer ]; then
        echo "🧪 [A6] GPU preflight mode=$A6_OUT_MODE"
        (cd "$REPO" && "$E6_2_PY" "$SNAP/159_check_a6.py" --suite gpu-preflight \
            --repo "$REPO" --cfg "$FINAL_YAML" --init "$A6_INIT" --manifest "$A6_MANIFEST" \
            --mode "$A6_OUT_MODE" --out "$A6_OUT/preflight.json" --cuda-gsplat) || exit 1
        date -Is > "$A6_OUT/A6_PREFLIGHT_DONE"
        echo "🎉 E6-2-A6 preflight 完成 $(date -Is)"
        exit 0
    fi
    if [ "$A6_OUT_MODE" = preflight ]; then
        echo "🧪 [A6] 200 步前先跑 GPU 数学/3K Chamfer 预检"
        (cd "$REPO" && "$E6_2_PY" "$SNAP/159_check_a6.py" --suite gpu-preflight \
            --repo "$REPO" --cfg "$FINAL_YAML" --init "$A6_INIT" --manifest "$A6_MANIFEST" \
            --mode all --out "$A6_OUT/preflight_math.json" --cuda-gsplat) || exit 1
    fi
    LOG="$A6_OUT/train.log"
    echo "🏋️ [A6] torchrun mode=$A6_OUT_MODE stop=$A6_STOP_STEPS nproc=$A6_NPROC_JOB resume=$RESUME $(date -Is)"
    "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node="$A6_NPROC_JOB" \
        "$SNAP/13_exp448_train.py" --repo "$REPO" --config "$FINAL_YAML" > "$LOG" 2>&1
    rc=$?
    echo "train rc=$rc $(date -Is)"
    [ "$rc" -eq 0 ] || { tail -100 "$LOG"; exit "$rc"; }
    date -Is > "$A6_OUT/A6_DONE"
    echo "🎉 E6-2-A6 完成 mode=$A6_OUT_MODE step=$A6_STOP_STEPS $(date -Is)"
    exit 0
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"
export A6_MODE="${A6_MODE:-${1:-preflight}}"
case "$A6_MODE" in
  parity|calib|chamfer) A6_STOP_STEPS=1; A6_NPROC_JOB=1; A6_BATCH_PER_GPU=1; JOB_TIME="${A6_TIME:-00:30:00}" ;;
  preflight) A6_STOP_STEPS=200; A6_NPROC_JOB=8; A6_BATCH_PER_GPU=1; JOB_TIME="${A6_TIME:-04:00:00}" ;;
  short) A6_STOP_STEPS=5000; A6_NPROC_JOB=8; A6_BATCH_PER_GPU=1; JOB_TIME="${A6_TIME:-08:00:00}" ;;
  formal|resume) A6_STOP_STEPS=20000; A6_NPROC_JOB=8; A6_BATCH_PER_GPU=1; JOB_TIME="${A6_TIME:-48:00:00}" ;;
  *) die "A6_MODE 只能是 parity / calib / preflight / chamfer / short / formal / resume" ;;
esac
[ -n "${A6_INIT:-}" ] || die "必须显式设置 A6_INIT（选定的 A5 EMA，支持 30K/40K/50K/60K，不写死 60K）"
[ -f "$A6_INIT" ] || die "缺 A6 起点 EMA: $A6_INIT"
[ -x "$E6_2_PY" ] || die "缺训练环境: $E6_2_PY"
[ -d "${A6_SRC_REPO:-$E6_2_REPO_2X}" ] || die "缺 2Xplat 源仓"
export A6_SRC_REPO="${A6_SRC_REPO:-$E6_2_REPO_2X}"
export A6_INIT
export A6_OUT_MODE="$A6_MODE"
export A6_STOP_STEPS A6_NPROC_JOB A6_BATCH_PER_GPU
export A6_CAL_BATCHES="${A6_CAL_BATCHES:-16}"
export A6_AUDIT_FRAMES="${A6_AUDIT_FRAMES:-3}"
export A6_EXPECT_WILD_CATEGORIES="${A6_EXPECT_WILD_CATEGORIES:-46}"
export A6_INPUT_W="${A6_INPUT_W:-1000.0}"
export A6_TARGET_DEPTH_W="${A6_TARGET_DEPTH_W:-358.85989}"
export A6_COVERAGE_W="${A6_COVERAGE_W:-0.83713135}"
export A6_CHAMFER_W="${A6_CHAMFER_W:-177.83908}"
for f in 156_register_a6_model.py 157_prepare_a6_data.py 158_patch_a6_repo.py \
         159_check_a6.py 160_eval_a6.py 161_calibrate_a6.py a6_step_sampler.py \
         13_exp448_train.py 13b_build_run_yaml.py 143_a4_geometry_core.py \
         147_register_a5_model.py 11_known_camera_two_expert.py 12_register_known_camera_model.py; do
    [ -s "$FS/$f" ] || die "缺 $FS/$f"
done
A6_OUT="${A6_OUT:-$E6_2_BASE/e6_2_a6_${A6_MODE}_$(date +%Y%m%d_%H%M%S)}"
[ "${A6_OUT:0:1}" = "/" ] || die "A6_OUT 须为绝对路径"
mkdir "$A6_OUT" || die "输出目录已存在: $A6_OUT"
SNAP="$A6_OUT/snapshot"
snapshot_scripts "$SNAP" "$SCRIPT_DIR/30_e6_2_a6.sh" || die "脚本快照失败"
cp "$FS"/{156_register_a6_model,157_prepare_a6_data,158_patch_a6_repo,159_check_a6,160_eval_a6,161_calibrate_a6,a6_step_sampler,13_exp448_train,13b_build_run_yaml,143_a4_geometry_core,147_register_a5_model,11_known_camera_two_expert,12_register_known_camera_model}.py "$SNAP/" || die "Python 快照失败"
cp "$FS/configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml" "$SNAP/a6_base.yaml" || die "配置快照失败"

A6_A2_LIST="${A6_A2_LIST:-$E6_2_BASE/lists/train_mix_e6_2A.txt}"
A6_UE_LIST="${A6_UE_LIST:-$SHARE_ROOT/datasets/ue_417_fs/lists/train.txt}"
A6_WILD_TRAIN="${A6_WILD_TRAIN:-$SHARE_ROOT/datasets/wildrgbd_fs/lists/train.txt}"
A6_WILD_VAL_EXPANDED="${A6_WILD_VAL_EXPANDED:-$SHARE_ROOT/datasets/wildrgbd_fs/lists/val.txt}"
A6_WILD_VAL_ORIGINAL="${A6_WILD_VAL_ORIGINAL:-}"
A6_A4_MANIFEST="${A6_A4_MANIFEST:-$E6_2_BASE/a4_manifest.json}"
A6_WILD_RAW_ROOT="${A6_WILD_RAW_ROOT:-$SHARE_ROOT/datasets/wildrgbd/data}"
A6_WILD_PREP_DONE="${A6_WILD_PREP_DONE:-$SHARE_ROOT/datasets/wildrgbd_fs/_PREP_DONE}"
[ -f "$A6_A2_LIST" ] || die "缺 A2 六源基础清单: $A6_A2_LIST"
[ -f "$A6_UE_LIST" ] || die "缺 UE 清单: $A6_UE_LIST"
[ -f "$A6_WILD_TRAIN" ] || die "缺 WildRGB-D train 清单: $A6_WILD_TRAIN"
[ -f "$A6_WILD_VAL_EXPANDED" ] || die "缺 WildRGB-D 扩展 val 清单: $A6_WILD_VAL_EXPANDED"
[ -f "$A6_A4_MANIFEST" ] || die "缺 A4/A5 评测 manifest（原始 30 场景 val 与 HS/DL/UE val 来源）: $A6_A4_MANIFEST"
DATA_ARGS=(--a2-list "$A6_A2_LIST" --ue-list "$A6_UE_LIST" --wild-train-list "$A6_WILD_TRAIN"
           --out-dir "$A6_OUT/data" --wild-val-expanded "$A6_WILD_VAL_EXPANDED"
           --a4-manifest "$A6_A4_MANIFEST" --old-root "${A6_OLD_ROOT:-}" --new-root "${A6_NEW_ROOT:-}"
           --expect-wild-categories "$A6_EXPECT_WILD_CATEGORIES" --audit-frames "$A6_AUDIT_FRAMES"
           --require-val --require-official-split --wild-raw-root "$A6_WILD_RAW_ROOT"
           --wild-prep-done "$A6_WILD_PREP_DONE")
[ -n "$A6_WILD_VAL_ORIGINAL" ] && DATA_ARGS+=(--wild-val-original "$A6_WILD_VAL_ORIGINAL")
[ -n "${A6_HYPERSIM_VAL:-}" ] && DATA_ARGS+=(--hypersim-val "$A6_HYPERSIM_VAL")
[ -n "${A6_DL3DV_DEV:-}" ] && DATA_ARGS+=(--dl3dv-dev "$A6_DL3DV_DEV")
[ -n "${A6_UE_DEV:-}" ] && DATA_ARGS+=(--ue-dev "$A6_UE_DEV")
[ -n "${A6_UE_TEST:-}" ] && DATA_ARGS+=(--ue-test "$A6_UE_TEST")
echo "🔍 [A6] 数据审计与全量动态池准备"
"$E6_2_PY" "$SNAP/157_prepare_a6_data.py" "${DATA_ARGS[@]}" || die "A6 数据审计失败（禁止缺源回退）"
A6_MANIFEST="$A6_OUT/data/a6_manifest.json"
A6_DATA_LIST="$A6_OUT/data/lists/train_a6.txt"
cp "$A6_MANIFEST" "$SNAP/a6_manifest.json" || die "manifest 快照失败"
cp "$A6_DATA_LIST" "$SNAP/a6_train_list.txt" || die "清单快照失败"
export A6_MANIFEST="$SNAP/a6_manifest.json" A6_DATA_LIST="$SNAP/a6_train_list.txt"
echo "🎯 [A6] manifest=$A6_MANIFEST rows=$(wc -l < "$A6_DATA_LIST") wild_categories=$(grep -o '"wildrgbd_actual_categories": [0-9]*' "$A6_MANIFEST" | head -1)"

if [ -n "${A6_CALIB_JSON:-}" ] && [ -f "$A6_CALIB_JSON" ]; then
    read -r A6_TARGET_DEPTH_W A6_COVERAGE_W A6_CHAMFER_W <<< "$("$E6_2_PY" - "$A6_CALIB_JSON" <<'PY'
import json,sys
x=json.load(open(sys.argv[1],encoding='utf-8')).get('suggested_weights',{})
v=[x.get('target_depth'),x.get('target_coverage'),x.get('chamfer')]
assert all(z is not None and z>0 for z in v), v
print(' '.join(f'{z:.8g}' for z in v))
PY
)" || die "A6_CALIB_JSON 缺可用建议系数: $A6_CALIB_JSON"
    export A6_TARGET_DEPTH_W A6_COVERAGE_W A6_CHAMFER_W
    echo "🎯 [A6] locked calibration weights depth=$A6_TARGET_DEPTH_W coverage=$A6_COVERAGE_W chamfer=$A6_CHAMFER_W"
elif [ "$A6_MODE" = formal ] || [ "$A6_MODE" = resume ]; then
    [ "${A6_ALLOW_DEFAULT_WEIGHTS:-0}" = "1" ] || die "正式训练需先跑 A6_MODE=calib 并传 A6_CALIB_JSON（或显式 A6_ALLOW_DEFAULT_WEIGHTS=1 使用文档初值）"
fi
export A6_INPUT_W A6_TARGET_DEPTH_W A6_COVERAGE_W A6_CHAMFER_W

A6_CKPT_DIR="${A6_CKPT_DIR:-$A6_OUT/ckpt_${A6_MODE}}"
[ "${A6_CKPT_DIR:0:1}" = "/" ] || die "A6_CKPT_DIR 须为绝对路径"
if [ "$A6_MODE" = resume ]; then
    [ -n "$(find "$A6_CKPT_DIR" -maxdepth 1 -name '*.pt' -print -quit 2>/dev/null)" ] || die "resume 模式缺 checkpoint: $A6_CKPT_DIR"
fi
export A6_CKPT_DIR
if [ "$A6_MODE" = formal ] || [ "$A6_MODE" = short ] || [ "$A6_MODE" = preflight ]; then
    [ -z "$(find "$A6_CKPT_DIR" -maxdepth 1 -name '*.pt' -print -quit 2>/dev/null)" ] || die "首次启动但 $A6_CKPT_DIR 已有 .pt；续训请用 A6_MODE=resume"
fi
echo "🚀 [A6] 提交 mode=$A6_MODE steps=$A6_STOP_STEPS nproc=$A6_NPROC_JOB init=$A6_INIT data=$A6_DATA_LIST"
job=$(sbatch --parsable --job-name="e6_2_a6_${A6_MODE}" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks-per-node="$A6_NPROC_JOB" --cpus-per-task=12 \
    --gres="gpu:h100:$A6_NPROC_JOB" --mem="$((A6_NPROC_JOB * ${A6_MEM_PER_GPU:-70}))G" \
    --time="$JOB_TIME" --requeue --open-mode=append --export=ALL \
    --output="$A6_OUT/train_%j.log" "$SNAP/30_e6_2_a6.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 作业 $job  output=$A6_OUT  log=$A6_OUT/train_${job}.log"
echo "   评测入口: A6_MODE=${A6_MODE} 完成后再用 160_eval_a6.py。"
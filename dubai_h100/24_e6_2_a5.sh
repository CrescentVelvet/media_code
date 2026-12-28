#!/usr/bin/env bash
# 24 号：E6-2-A5 六源联合精修（smoke 200 / short 5K / formal 60K）。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "$A5_OUT" || exit 1
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    : "${A5_OUT:?缺 A5_OUT}" "${A5_SRC_REPO:?缺 A5_SRC_REPO}" "${A5_INIT:?缺 A5_INIT}" "${E6_2_PY:?缺 E6_2_PY}"
    SNAP="$A5_OUT/snapshot"
    REPO="$A5_OUT/repo_2x"
    echo "🚀 E6-2-A5 worker job=${SLURM_JOB_ID:-local} mode=$E6_2_A5_MODE steps=$A5_STOP_STEPS $(date -Is)"
    if [ ! -f "$REPO/src/model/model.py" ]; then
        # NFS 不支持 cp -a 修改属主；复制内容即可，运行仓只读原共享仓。
        mkdir -p "$REPO"
        cp -a --no-preserve=mode,ownership "$A5_SRC_REPO/." "$REPO/" || true
    fi
    [ -f "$REPO/src/model/model.py" ] || { echo "❌ 运行仓复制不完整: $REPO"; exit 1; }
    if ! grep -qF "[exp448-a5-target-depth]" "$REPO/src/datasets/dynamic_dataset.py" \
       || ! grep -qF "[exp448-a5-target-depth]" "$REPO/src/commands/train.py" \
       || ! grep -qF "[exp448-a5-step-hook]" "$REPO/src/commands/train.py"; then
        "$E6_2_PY" "$SNAP/150_patch_a5_repo.py" --repo "$REPO" || exit 1
    fi
    grep -qF "[exp448-a5-target-depth]" "$REPO/src/datasets/dynamic_dataset.py" || exit 1
    grep -qF "[exp448-a5-target-depth]" "$REPO/src/commands/train.py" || exit 1
    grep -qF "[exp448-a5-step-hook]" "$REPO/src/commands/train.py" || exit 1
    export HISI_B200_EXP448_REPO="$REPO" HISI_B200_ENTRY=a5
    export WANDB_MODE=offline WANDB_SILENT=true
    echo "🧪 [A5] 注册器 / CPU 数学自检"
    (cd "$REPO" && "$E6_2_PY" "$SNAP/147_register_a5_model.py" --repo "$REPO" --cfg "$SNAP/a5_base.yaml") || exit 1
    # 单卡用固定窗口标定，把结果传给 13b 生成最终 YAML。
    CALIB_CFG="$SNAP/a5_calib.yaml"
    CALIB_JSON="$A5_OUT/calibration.json"
    echo "🧪 [A5] 单卡梯度标定 batches=$A5_CAL_BATCHES"
    CUDA_VISIBLE_DEVICES=0 "$E6_2_PY" "$SNAP/148_calibrate_a5.py" \
        --repo "$REPO" --cfg "$CALIB_CFG" --init "$A5_INIT" \
        --out "$CALIB_JSON" --batches "$A5_CAL_BATCHES" || exit 1
    read -r TD_W COV_W CH_W <<< "$("$E6_2_PY" - "$CALIB_JSON" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))["suggested_weights"]
v=[x.get("target_depth"),x.get("target_coverage"),x.get("chamfer")]
assert all(z is not None and z > 0 for z in v), v
print(" ".join(f"{z:.8g}" for z in v))
PY
)"
    [ -n "$TD_W" ] || exit 1
    echo "  🎯 calibrated target_depth=$TD_W coverage=$COV_W chamfer=$CH_W"
    CK="$A5_OUT/ckpt_formal"
    mkdir -p "$CK"
    RESUME=0
    [ -n "$(find "$CK" -maxdepth 1 -name '*.pt' -print -quit)" ] && RESUME=1
    FINAL_YAML="$A5_OUT/a5_run.yaml"
    (cd "$REPO" && "$E6_2_PY" "$SNAP/13b_build_run_yaml.py" \
        --src "$SNAP/a5_base.yaml" --dst "$FINAL_YAML" \
        --data-list "$A5_DATA_LIST" --init-ckpt "$A5_INIT" --ckpt-dir "$CK" \
        --api-keys "$REPO/src/configs/api_keys.yaml" --stop-steps "$A5_STOP_STEPS" \
        --ckpt-every 2000 --batch 1 --resume "$RESUME" --lr 3e-6 --warmup 1000 \
        --train-steps 60000 --class-name src.commands.exp448_entry.A5TwoExpert \
        --expect-opacity-bias -2.0 --expect-scale-bias -6.9 \
        --a5-target-depth-w "$TD_W" --a5-coverage-w "$COV_W" --a5-chamfer-w "$CH_W") || exit 1
    cd "$REPO" || exit 1
    LOG="$A5_OUT/train.log"
    echo "🏋️ [A5] torchrun stop=$A5_STOP_STEPS schedule=60000 resume=$RESUME $(date -Is)"
    "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node="$A5_NPROC" \
        "$SNAP/13_exp448_train.py" --repo "$REPO" --config "$FINAL_YAML" > "$LOG" 2>&1
    rc=$?
    echo "train rc=$rc $(date -Is)"
    [ "$rc" -eq 0 ] || { tail -80 "$LOG"; exit "$rc"; }
    date -Is > "$A5_OUT/E6_2_A5_DONE"
    echo "🎉 E6-2-A5 完成 mode=$E6_2_A5_MODE step=$A5_STOP_STEPS $(date -Is)"
    exit 0
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"
export E6_2_A5_MODE="${E6_2_A5_MODE:-${1:-short}}"
export A5_INIT="${A5_INIT:-$SHARE_ROOT/stage1_e6_2_r0/formal_A2_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt}"
export A5_DATA_LIST="${A5_DATA_LIST:-$E6_2_BASE/lists/train_mix_e6_2_a5_six.txt}"
export A5_SRC_REPO="${A5_SRC_REPO:-$E6_2_REPO_2X}"
export A5_NPROC="${A5_NPROC:-8}"
export A5_MEM_PER_GPU="${A5_MEM_PER_GPU:-70}"
case "$E6_2_A5_MODE" in
  smoke) export A5_STOP_STEPS=200; JOB_TIME="${E6_2_A5_TIME:-04:00:00}"; export A5_CAL_BATCHES="${A5_CAL_BATCHES:-4}" ;;
  short) export A5_STOP_STEPS=5000; JOB_TIME="${E6_2_A5_TIME:-08:00:00}"; export A5_CAL_BATCHES="${A5_CAL_BATCHES:-16}" ;;
  formal) export A5_STOP_STEPS=60000; JOB_TIME="${E6_2_A5_TIME:-120:00:00}"; export A5_CAL_BATCHES="${A5_CAL_BATCHES:-16}" ;;
  *) die "E6_2_A5_MODE 只能是 smoke / short / formal" ;;
esac
[ -f "$A5_INIT" ] || die "缺 A2 60K checkpoint: $A5_INIT"
[ -x "$E6_2_PY" ] || die "缺训练环境: $E6_2_PY"
[ -d "$A5_SRC_REPO" ] || die "缺 2Xplat 源仓: $A5_SRC_REPO"
for f in 147_register_a5_model.py 148_calibrate_a5.py 149_prepare_a5_data.py 150_patch_a5_repo.py \
         13_exp448_train.py 13b_build_run_yaml.py 01g_check_exp448_2xplat_config.py \
         11_known_camera_two_expert.py 12_register_known_camera_model.py; do
    [ -s "$FS/$f" ] || die "缺 $FS/$f"
done
if [ "${A5_SKIP_GIT_GATE:-0}" != "1" ] && [ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]; then
    die "media_code 工作区不干净；先提交并由用户推送"
fi
WILD_LIST="${WILD_LIST:-$SHARE_ROOT/datasets/wildrgbd_fs/lists/train.txt}"
[ -f "$WILD_LIST" ] || die "缺 WildRGB-D 转换清单 $WILD_LIST；先完成 18 号转换，禁止缺源提交"
if [ "$E6_2_A5_MODE" = formal ]; then WILD_MIN_CATS=3; else WILD_MIN_CATS="${A5_WILD_MIN_CATS:-1}"; fi
"$E6_2_PY" "$FS/149_prepare_a5_data.py" \
    --a2-list "$E6_2_BASE/lists/train_mix_e6_2A.txt" \
    --ue-list "$SHARE_ROOT/datasets/ue_417_fs/lists/train.txt" \
    --wild-list "$WILD_LIST" --out-list "$A5_DATA_LIST" --min-wild-categories "$WILD_MIN_CATS" \
    || die "A5 六源清单生成失败"
export A5_OUT="${A5_OUT:-$E6_2_BASE/e6_2_a5_${E6_2_A5_MODE}_$(date +%Y%m%d_%H%M%S)}"
[ "${A5_OUT:0:1}" = "/" ] || die "A5_OUT 须为绝对路径"
mkdir "$A5_OUT" || die "输出目录已存在: $A5_OUT"
SNAP="$A5_OUT/snapshot"
snapshot_scripts "$SNAP" "$SCRIPT_DIR/24_e6_2_a5.sh" || die "脚本快照失败"
cp "$FS"/{147_register_a5_model,148_calibrate_a5,149_prepare_a5_data,150_patch_a5_repo,143_a4_geometry_core,13_exp448_train,13b_build_run_yaml,01g_check_exp448_2xplat_config,11_known_camera_two_expert,12_register_known_camera_model}.py "$SNAP/" || die "Python 快照失败"
cp "$FS/configs/stage1/exp768_p8_gpp16_e6_2_a5.yaml" "$SNAP/a5_base.yaml" || die "配置快照失败"
cp "$FS/patches/2xplat_exp448_a5_target_depth.patch" "$SNAP/" || die "补丁快照失败"
cp "$A5_DATA_LIST" "$SNAP/a5_train_list.txt" || die "清单快照失败"
export A5_DATA_LIST="$SNAP/a5_train_list.txt"
"$E6_2_PY" "$FS/13b_build_run_yaml.py" --src "$SNAP/a5_base.yaml" --dst "$SNAP/a5_calib.yaml" \
    --data-list "$A5_DATA_LIST" --init-ckpt "$A5_INIT" --ckpt-dir "$A5_OUT/ckpt_calib_never" \
    --api-keys "$A5_SRC_REPO/src/configs/api_keys.yaml" --stop-steps "$A5_STOP_STEPS" \
    --ckpt-every 2000 --batch 1 --resume 0 --lr 3e-6 --warmup 1000 --train-steps 60000 \
    --class-name src.commands.exp448_entry.A5TwoExpert --expect-opacity-bias -2.0 --expect-scale-bias -6.9 \
    --skip-01g || die "calib yaml 生成失败"
echo "🚀 E6-2-A5 提交 mode=$E6_2_A5_MODE steps=$A5_STOP_STEPS"
job=$(sbatch --parsable --job-name="e6_2_a5_${E6_2_A5_MODE}" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks-per-node="$A5_NPROC" --cpus-per-task=12 --gres="gpu:h100:$A5_NPROC" --mem="$((A5_NPROC * A5_MEM_PER_GPU))G" \
    --time="$JOB_TIME" --requeue --open-mode=append --export=ALL \
    --output="$A5_OUT/train_%j.log" "$SNAP/24_e6_2_a5.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 作业 $job  output=$A5_OUT  log=$A5_OUT/train_${job}.log"

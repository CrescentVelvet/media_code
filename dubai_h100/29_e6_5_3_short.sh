#!/usr/bin/env bash
# 29 号：E6-5-3 双前向颜色适配（C 侧 refinenet1 + 末卷积 + SH 行）200 步短测（默认）/ 正式 12K 入口。
# 方案：finesplat/E6_5_3_REFINENET1.md 第 3/4/5/6 节。
# 短测严禁把调度总长度改成 200：E653_SCHEDULE_STEPS 固定 12000，只设 E653_STOP_STEPS=200。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "$E653_OUT" || exit 1
    echo "🚀 E6-5-3 worker job=$SLURM_JOB_ID mode=$E6_5_3_MODE $(date -Is) version=$(cat snapshot/version 2>/dev/null || echo na)"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export E653_GIT_COMMIT="$(cat snapshot/version 2>/dev/null || echo na)"
    : "${E653_OUT:?缺 E653_OUT}" "${E653_CONFIG:?缺 E653_CONFIG}" "${E653_TRAIN:?缺 E653_TRAIN}" "${E653_VAL:?缺 E653_VAL}" "${E653_INIT:?缺 E653_INIT}"
    : "${E6_2_PY:?缺 E6_2_PY}" "${E653_VERIFY_STEP:?缺 E653_VERIFY_STEP}"

    "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8         "$E653_OUT/snapshot/153_train_e6_5_3.py" preflight || exit 1
    "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8         "$E653_OUT/snapshot/153_train_e6_5_3.py" train || exit 1
    "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8         "$E653_OUT/snapshot/154_eval_e6_5_3_ckpt.py" --verify-step "$E653_VERIFY_STEP" || exit 1
    echo "🎉 E6_5_3_DONE mode=$E6_5_3_MODE step=$E653_STOP_STEPS $(date -Is)"
    exit 0
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"

export E653_REPO="${E653_REPO:-$E6_2_REPO_2X}"
export E653_INIT="${E653_INIT:-$E6_2_BASE/formal_A1_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt}"
export E653_B4_SNAPSHOT="${E653_B4_SNAPSHOT:-$E6_2_BASE/formal_B4_color_20261228_022640/snapshot}"
export E653_CONFIG="${E653_CONFIG:-$E653_B4_SNAPSHOT/config.yaml}"
export E653_TRAIN="${E653_TRAIN:-$E653_B4_SNAPSHOT/train.txt}"
export E653_VAL="${E653_VAL:-$E653_B4_SNAPSHOT/val.txt}"
export E6_5_3_MODE="${E6_5_3_MODE:-short}"
export E653_SCHEDULE_STEPS=12000
export E653_LR_FUSION="${E653_LR_FUSION:-2e-6}"
export E653_LR_CONV="${E653_LR_CONV:-5e-6}"
export E653_LR_RGB="${E653_LR_RGB:-1e-4}"
export E653_EMA="${E653_EMA:-0.99}"
export E653_RESUME_EVERY="${E653_RESUME_EVERY:-500}"
export E653_EXPORT_STEPS="${E653_EXPORT_STEPS:-200,1000,2000,4000,6000,8000,10000,12000}"

case "$E6_5_3_MODE" in
    short)
        export E653_STOP_STEPS="${E653_STOP_STEPS:-200}"
        [ "$E653_STOP_STEPS" = "200" ] || die "short 模式只允许 E653_STOP_STEPS=200（当前 $E653_STOP_STEPS）"
        export E653_VERIFY_STEP="${E653_VERIFY_STEP:-$E653_STOP_STEPS}"
        JOB_TIME="${E6_5_3_TIME:-02:00:00}"
        ;;
    formal)
        export E653_STOP_STEPS="${E653_STOP_STEPS:-12000}"
        [ "$E653_STOP_STEPS" = "12000" ] || die "formal 模式要求 E653_STOP_STEPS=12000（当前 $E653_STOP_STEPS）"
        export E653_VERIFY_STEP="${E653_VERIFY_STEP:-$E653_STOP_STEPS}"
        JOB_TIME="${E6_5_3_TIME:-96:00:00}"
        ;;
    *)
        die "E6_5_3_MODE 只能是 short 或 formal（当前 $E6_5_3_MODE）"
        ;;
esac

export E653_OUT="${E653_OUT:-$E6_2_BASE/e6_5_3_${E6_5_3_MODE}_$(date +%Y%m%d_%H%M%S)}"

[ -x "$E6_2_PY" ] || die "缺训练环境 $E6_2_PY"
for f in "$E653_INIT" "$E653_CONFIG" "$E653_TRAIN" "$E653_VAL" "$E6_2_CFG_SRC" "$E653_REPO"; do
    [ -e "$f" ] || die "缺 $f"
done
for f in 153_train_e6_5_3.py 154_eval_e6_5_3_ckpt.py          11_known_camera_two_expert.py 12_register_known_camera_model.py          12d_register_depth_supervision_model.py 70_eval_abc_dl3dv.py          90_eval_depth_geometry.py; do
    [ -s "$FS/$f" ] || die "缺 $FS/$f"
done
awk '/\/dl3dv_2k_fs_768\// {d++} /\/hypersim_fs\// {h++} END {exit !(NR==11240 && d==10340 && h==900)}' "$E653_TRAIN"     || die "训练清单行数已变（期望 11240 = 10340 DL3DV + 900 Hypersim）"
[ "${E653_OUT:0:1}" = "/" ] || die "E653_OUT 须为共享盘绝对路径"
mkdir "$E653_OUT" || die "请使用新的输出目录（$E653_OUT 已存在？）"

snap="$E653_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/29_e6_5_3_short.sh" || die "脚本快照失败"
cp "$FS"/{153_train_e6_5_3,154_eval_e6_5_3_ckpt,141_train_dual_forward,11_known_camera_two_expert,12_register_known_camera_model,12d_register_depth_supervision_model,70_eval_abc_dl3dv,90_eval_depth_geometry}.py "$snap/"     || die "Python 快照失败"
cp "$E653_CONFIG" "$snap/config.yaml" || die "配置快照失败"
cp "$E653_TRAIN" "$snap/train.txt" || die "训练清单快照失败"
cp "$E653_VAL" "$snap/val.txt" || die "验证清单快照失败"
ver="$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo na)"
if [ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]; then
    ver="${ver}-dirty"
fi
echo "$ver" > "$snap/version" || die "版本写入失败"

export E653_CONFIG="$snap/config.yaml"
export E653_TRAIN="$snap/train.txt"
export E653_VAL="$snap/val.txt"
export E653_INIT_SHA256=${E653_INIT_SHA256:-}

echo "🚀 E6-5-3 提交 mode=$E6_5_3_MODE stop=$E653_STOP_STEPS schedule=$E653_SCHEDULE_STEPS verify=$E653_VERIFY_STEP"
echo "  A1       : $E653_INIT (sha256 computed on compute node)"
echo "  config   : $E653_CONFIG"
echo "  train    : $E653_TRAIN"
echo "  val      : $E653_VAL"
echo "  output   : $E653_OUT"
echo "  version  : $ver"

job=$(sbatch --parsable --job-name="e6_5_3_${E6_5_3_MODE}" --partition="$SLURM_PARTITION"     --nodes=1 --ntasks-per-node=8 --cpus-per-task=12 --gres=gpu:h100:8     --mem=600G --time="$JOB_TIME" --requeue --open-mode=append     --export=ALL --output="$E653_OUT/train_%j.log" "$snap/29_e6_5_3_short.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 作业 $job"
echo "   日志: $E653_OUT/train_${job}.log"
echo "   完成标记: E6_5_3_DONE"

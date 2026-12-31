#!/usr/bin/env bash
# 35 号 · E6-5-5 短测及独立梯度诊断。只开放短测和只读诊断两个入口。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    : "${E655_OUT:?缺输出路径}" "${E655_KIND:?缺任务类型}" "${E6_2_PY:?缺 Python}"
    snap="$E655_OUT/snapshot"
    # 被抢占时另建目录重新短测，保留前一个尝试的全部结果。
    if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
        export E655_OUT="$E655_OUT/restart_$SLURM_RESTART_COUNT"
        mkdir "$E655_OUT" || exit 1
    fi
    cd "$E655_OUT" || exit 1
    echo "🚀 E6-5-5 $E655_KIND job=$SLURM_JOB_ID $(date -Is) version=$(cat "$snap/version") out=$E655_OUT"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    if [ "$E655_KIND" = diagnostic ]; then
        "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
            "$snap/172_diagnose_e6_5_5.py" || exit 1
        test -s "$E655_OUT/conflicts.json" || exit 1
        echo "🎉 E6_5_5_DIAGNOSTIC_DONE $(date -Is)"
        exit 0
    fi
    [ "$E655_KIND" = short ] || exit 1
    for phase in preflight train verify; do
        echo "🔍 $phase $(date -Is)"
        "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
            "$snap/171_train_e6_5_5.py" "$phase" || exit 1
    done
    test -s "$E655_OUT/reload_report.json" || exit 1
    echo "🎉 E6_5_5_SHORT_DONE stop=200 schedule=12000 $(date -Is)"
    exit 0
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"
export E655_KIND="${1:-short}"
case "$E655_KIND" in
    short) gpus=8; ram=600G ;;
    diagnostic) gpus=1; ram=96G ;;
    *) die "参数只允许 short 或 diagnostic" ;;
esac
export E655_REPO="${E655_REPO:-$E6_2_REPO_2X}"
export E655_INIT="${E655_INIT:-$E6_2_BASE/formal_A1_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt}"
b4="${E655_B4_SNAPSHOT:-$E6_2_BASE/formal_B4_color_20261228_022640/snapshot}"
export E655_OUT="${E655_OUT:-$E6_2_BASE/e6_5_5_${E655_KIND}_$(date +%Y%m%d_%H%M%S)}"
export E655_STOP_STEPS="${E655_STOP_STEPS:-200}" E655_SCHEDULE_STEPS="${E655_SCHEDULE_STEPS:-12000}"
[ "$E655_STOP_STEPS/$E655_SCHEDULE_STEPS" = 200/12000 ] || die "仅允许 200/12000"
[ -x "$E6_2_PY" ] || die "缺训练环境 $E6_2_PY"
[ "${E655_OUT:0:1}" = / ] || die "输出须为共享盘绝对路径"
scripts=(170_e6_5_5_branch 171_train_e6_5_5 172_diagnose_e6_5_5 153_train_e6_5_3
         11_known_camera_two_expert 12_register_known_camera_model 12d_register_depth_supervision_model
         70_eval_abc_dl3dv 90_eval_depth_geometry)
for file in "$E655_INIT" "$b4"/{train.txt,val.txt,config.yaml} "$E655_REPO/src/model/model.py" \
            "$E655_REPO/pretrained_weights/imagenet-vgg-verydeep-19.mat"; do
    [ -s "$file" ] || die "缺 $file"
done
for name in "${scripts[@]}"; do
    [ -s "$FS/$name.py" ] || die "缺 $name.py"
done
mkdir "$E655_OUT" || die "请使用独立的新目录 $E655_OUT"
snap="$E655_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/35_e6_5_5_short.sh" || die "快照失败"
for name in "${scripts[@]}"; do
    cp "$FS/$name.py" "$snap/" || die "快照失败 $name"
done
cp "$b4"/{config.yaml,train.txt,val.txt} "$snap/" || die "B4 数据快照失败"
git -C "$REPO_DIR" rev-parse HEAD > "$snap/version" || die "无法记录代码版本"
export E655_CONFIG="$snap/config.yaml" E655_TRAIN="$snap/train.txt" E655_VAL="$snap/val.txt"
echo "📦 $(cat "$snap/version") A1=$E655_INIT B4=$b4 output=$E655_OUT"
job=$(sbatch --parsable --job-name="e6_5_5_$E655_KIND" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks-per-node="$gpus" --cpus-per-task=12 --gres="gpu:h100:$gpus" \
    --mem="$ram" --time=02:00:00 --requeue --open-mode=append --export=ALL \
    --output="$E655_OUT/$E655_KIND-%j.log" "$snap/35_e6_5_5_short.sh" worker) || die "提交失败"
echo "✅ 作业 ${job%%;*} 日志 $E655_OUT/$E655_KIND-${job%%;*}.log"

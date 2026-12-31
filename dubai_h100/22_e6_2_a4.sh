#!/usr/bin/env bash
# 22 号：A4 short / recheck（只读旧断点）/ formal（须通过分层验收）。
# 方案：finesplat/E6_2_A4_FACE_GEOMETRY.md §3.1–3.3、§9。
# 200 步短测只设 stop=200，schedule 固定 60000；正式训练从原 E8 50K EMA 在独立空目录启动。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "$A4_OUT" || exit 1
    echo "🚀 E6-2-A4 worker job=${SLURM_JOB_ID:-local} mode=$E6_2_A4_MODE step=$A4_STOP_STEPS $(date -Is) version=$(cat snapshot/version 2>/dev/null || echo na)"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export A4_GIT_COMMIT="$(cat snapshot/version 2>/dev/null || echo na)"
    : "${A4_OUT:?缺 A4_OUT}" "${A4_REPO:?缺 A4_REPO}" "${A4_INIT:?缺 A4_INIT}" \
      "${A4_CONFIG:?缺 A4_CONFIG}" "${A4_MANIFEST:?缺 A4_MANIFEST}" "${E6_2_PY:?缺 E6_2_PY}"
    export A4_SCHEDULE_STEPS=60000
    export A4_WORKERS="${A4_WORKERS:-4}"
    export A4_INIT_SHA256="${A4_INIT_SHA256:-}"
    if [ "$E6_2_A4_MODE" = recheck ]; then
        export A4_RECHECK_OUT="$A4_OUT"
        export A4_OUT="$A4_RECHECK_SOURCE"
        "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
            "$A4_RECHECK_OUT/snapshot/144_train_a4.py" verify --step 200 || exit 1
        "$E6_2_PY" "$A4_RECHECK_OUT/snapshot/a4_restart.py" seal "$A4_RECHECK_OUT" \
            "$A4_RECHECK_OUT/snapshot" "$A4_INIT" "$A4_CONFIG" "$A4_MANIFEST" "$A4_OUT" || exit 1
        echo "🎉 E6_2_A4_DONE mode=recheck step=201 $(date -Is)"
        exit 0
    fi
    if [ "$E6_2_A4_MODE" = formal ]; then
        : "${A4_CALIBRATION:?formal 模式必须显式传 A4_CALIBRATION（短测锁定系数）}"
    fi
    "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
        "$A4_OUT/snapshot/144_train_a4.py" preflight || exit 1
    "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
        "$A4_OUT/snapshot/144_train_a4.py" train || exit 1
    "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
        "$A4_OUT/snapshot/144_train_a4.py" verify --step "$A4_STOP_STEPS" || exit 1
    if [ "$E6_2_A4_MODE" = short ]; then
        "$E6_2_PY" "$A4_OUT/snapshot/a4_restart.py" seal "$A4_OUT" "$A4_OUT/snapshot" \
            "$A4_INIT" "$A4_CONFIG" "$A4_MANIFEST" "$A4_OUT" || exit 1
    fi
    echo "🎉 E6_2_A4_DONE mode=$E6_2_A4_MODE step=$A4_STOP_STEPS $(date -Is)"
    exit 0
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"
export E6_2_A4_MODE="${E6_2_A4_MODE:-short}"
export A4_REPO="${A4_REPO:-$E6_2_REPO_2X}"
export A4_INIT="${A4_INIT:-$E6_2_E3_CKPT}"
export A4_CONFIG="${A4_CONFIG:-$FS/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
export A4_MANIFEST="${A4_MANIFEST:-$E6_2_BASE/a4_data/a4_manifest.json}"

case "$E6_2_A4_MODE" in
    recheck)
        export A4_STOP_STEPS=200
        JOB_TIME="${E6_2_A4_TIME:-00:45:00}"
        : "${A4_RECHECK_SOURCE:?请指定原始 200 步短测目录}"
        A4_RECHECK_SOURCE="$(realpath -e "$A4_RECHECK_SOURCE")" || die "短测目录无效"
        export A4_RECHECK_SOURCE
        export A4_CONFIG="$A4_RECHECK_SOURCE/snapshot/config.yaml"
        export A4_MANIFEST="$A4_RECHECK_SOURCE/snapshot/a4_manifest.json"
        ;;
    short)
        export A4_STOP_STEPS=200
        JOB_TIME="${E6_2_A4_TIME:-04:00:00}"
        ;;
    formal)
        export A4_STOP_STEPS=60000
        JOB_TIME="${E6_2_A4_TIME:-120:00:00}"
        ;;
    *)
        die "E6_2_A4_MODE 只能是 short、recheck 或 formal（当前 $E6_2_A4_MODE）"
        ;;
esac

case "$A4_INIT" in
    *e8_1_a1_50k*stage1_768b_p8g16_step_0050000.pt) ;;
    *) die "A4_INIT 必须是 E8-1-A1 50K EMA（$E6_2_E3_CKPT），当前 $A4_INIT";;
esac
[ -x "$E6_2_PY" ] || die "缺训练环境 $E6_2_PY"
for f in "$A4_INIT" "$A4_CONFIG" "$A4_MANIFEST" "$A4_REPO"; do
    [ -e "$f" ] || die "缺 $f"
done
for f in a4_restart.py a6_step_sampler.py 143_a4_geometry_core.py 144_train_a4.py 145_eval_a4.py 146_prepare_a4_data.py \
         11_known_camera_two_expert.py 12_register_known_camera_model.py; do
    [ -s "$FS/$f" ] || die "缺 $FS/$f"
done
if [ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]; then
    die "服务器 media_code 工作区不干净；请用户推送并 git pull --ff-only 后再提交"
fi
ver="$(git -C "$REPO_DIR" rev-parse HEAD)"
"$E6_2_PY" "$FS/146_prepare_a4_data.py" --verify-manifest "$A4_MANIFEST" --strict || \
    die "A4 数据 manifest 门禁未通过；不得以缺源或 DL3DV 补位提交"
if [ "$E6_2_A4_MODE" = formal ]; then
    : "${A4_SHORT_RUN_DIR:?formal 必须指定已通过分层验收的目录}"
    A4_CALIBRATION=$("$E6_2_PY" "$FS/a4_restart.py" formal "$A4_SHORT_RUN_DIR" "$FS" \
        "$A4_INIT" "$A4_CONFIG" "$A4_MANIFEST") || die "分层恢复验收或训练身份检查失败"
    [ -s "$A4_CALIBRATION" ] || die "缺少锁定的标定文件"
    export A4_CALIBRATION
else
    export A4_CALIBRATION=""
fi
export A4_OUT="${A4_OUT:-$E6_2_BASE/e6_2_a4_${E6_2_A4_MODE}_$(date +%Y%m%d_%H%M%S)}"
[ "${A4_OUT:0:1}" = "/" ] || die "A4_OUT 须为共享盘绝对路径"
if [ "$E6_2_A4_MODE" = recheck ]; then
    new_path="$(realpath -m "$A4_OUT")" || die "输出路径无效"
    [[ "$new_path/" != "$A4_RECHECK_SOURCE/"* ]] || die "禁止写入原短测目录"
    "$E6_2_PY" "$FS/a4_restart.py" inspect "$A4_RECHECK_SOURCE" || die "原短测证据不全"
fi
mkdir "$A4_OUT" || die "请使用新的输出目录（$A4_OUT 已存在？）"

snap="$A4_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/22_e6_2_a4.sh" || die "脚本快照失败"
cp "$FS"/{a4_restart,a6_step_sampler,143_a4_geometry_core,144_train_a4,145_eval_a4,146_prepare_a4_data,11_known_camera_two_expert,12_register_known_camera_model}.py "$snap/" || die "Python 快照失败"
cp "$A4_CONFIG" "$snap/config.yaml" || die "配置快照失败"
cp "$A4_MANIFEST" "$snap/a4_manifest.json" || die "manifest 快照失败"
if [ "$E6_2_A4_MODE" = formal ]; then
    cp "$A4_CALIBRATION" "$snap/calibration.json" || die "标定快照失败"
    export A4_CALIBRATION="$snap/calibration.json"
fi
if [ "$E6_2_A4_MODE" != recheck ]; then
    export A4_CONFIG="$snap/config.yaml"
    export A4_MANIFEST="$snap/a4_manifest.json"
fi
echo "$ver" > "$snap/version" || die "版本写入失败"
echo "🚀 E6-2-A4 提交 mode=$E6_2_A4_MODE stop=$A4_STOP_STEPS schedule=60000 init=$(basename "$A4_INIT")"
echo "  repo     : $A4_REPO"
echo "  init     : $A4_INIT"
echo "  config   : $A4_CONFIG"
echo "  manifest : $A4_MANIFEST"
echo "  output   : $A4_OUT"
echo "  version  : $ver"
job=$(sbatch --parsable --job-name="e6_2_a4_${E6_2_A4_MODE}" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks-per-node=8 --cpus-per-task=12 --gres=gpu:h100:8 \
    --mem=600G --time="$JOB_TIME" --requeue --open-mode=append --export=ALL \
    --output="$A4_OUT/train_%j.log" "$snap/22_e6_2_a4.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 作业 $job"
echo "   日志: $A4_OUT/train_${job}.log"
echo "   完成标记: E6_2_A4_DONE"

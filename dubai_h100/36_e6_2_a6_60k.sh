#!/usr/bin/env bash
# Independent 0 → 60K run. prepare never submits. Only the frozen worker calls torchrun.
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail_long() { echo "❌ A6 60K: $*" >&2; exit 1; }
MODE="${1:-}"
OUT="${A6_LONG_OUT:-}"
[[ "$OUT" = /* ]] || fail_long "显式设置 A6_LONG_OUT 绝对路径"
LAUNCH="$OUT/launcher"
PY="$LAUNCH/173_a6_60k.py"
SH="$LAUNCH/36_e6_2_a6_60k.sh"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH HISI_B200_A6_CALIBRATE HISI_B200_A6_PARITY
export HISI_B200_EXP448_REPO="$OUT/repo_2x" HISI_B200_ENTRY=a6
export HISI_B200_EXP448_API_KEYS="$OUT/repo_2x/src/configs/api_keys.yaml"
export WANDB_MODE=offline WANDB_SILENT=true
export OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8

if [ "$MODE" = worker ]; then
    cd "$OUT" || exit 1
    [ -s ready.json ] && [ -x "$E6_2_PY" ] && [ -n "$SLURM_JOB_ID" ] || fail_long "未完成预检或缺少作业环境"
    (cd launcher && sha256sum -c SHA256SUMS) || fail_long "启动快照已变化"
    shift
    if [ "$1" = eval ]; then
        exec "$E6_2_PY" "$PY" "$@" --out "$OUT"
    fi
    [[ "$1" = start || "$1" = resume ]] || fail_long "未知 worker 参数"
    exec 9>"$OUT/train.lock" || exit 1
    flock -n 9 || fail_long "该目录有活动训练"
    [ ! -e A6_LONG_DONE ] || fail_long "已完成 60K"
    action="$1"
    if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ "$action" = start ]; then
        action=requeue
    fi
    exec "$E6_2_PY" "$PY" "$action" --out "$OUT"
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
[ -x "$E6_2_PY" ] || fail_long "训练环境不存在"
if [ "$MODE" = prepare ]; then
    [[ "$A6_INIT" = /* && "$A6_LONG_SOURCE" = /* && "$A6_LONG_UE" = /* ]] ||
        fail_long "A6_INIT、A6_LONG_SOURCE、A6_LONG_UE 需显式指定绝对路径"
    mkdir "$OUT" || fail_long "须使用全新输出目录"
    snapshot_scripts "$LAUNCH" "$SCRIPT_DIR/36_e6_2_a6_60k.sh" || exit 1
    cp "$REPO_DIR/finesplat/173_a6_60k.py" "$PY" || exit 1
    (cd "$LAUNCH" && sha256sum 173_a6_60k.py 36_e6_2_a6_60k.sh > SHA256SUMS) || exit 1
    cd "$OUT" || exit 1
    export CUDA_VISIBLE_DEVICES=""
    exec "$E6_2_PY" "$PY" prepare --source "$A6_LONG_SOURCE" --ue "$A6_LONG_UE" --init "$A6_INIT" --out "$OUT"
fi

[ -s "$OUT/ready.json" ] && [ -s "$OUT/prepare/check.json" ] || fail_long "请先 prepare"
(cd "$LAUNCH" && sha256sum -c SHA256SUMS) || exit 1
cmp -s "$SCRIPT_DIR/36_e6_2_a6_60k.sh" "$SH" || fail_long "提交入口与准备时快照不一致"
ARGS=("$MODE")
N=8
LIMIT=48:00:00
NAME="a6_long_$MODE"
case "$MODE" in
    start|resume)
        [ ! -e "$OUT/A6_LONG_DONE" ] || fail_long "已完成 60K"
        shopt -s nullglob
        files=("$OUT"/ckpt_60k/*.pt)
        if [ "$MODE" = start ]; then
            [ "${#files[@]}" = 0 ] || fail_long "新训练禁止旧断点"
        else
            [ "${#files[@]}" -gt 0 ] || fail_long "无 60K 实验断点"
        fi
        ;;
    eval)
        case "$2" in 5000|10000|20000|30000|40000|50000|60000) ;; *) fail_long "非评测步数" ;; esac
        case "$3" in hs|scan|misc) ;; *) fail_long "评测组须为 hs / scan / misc" ;; esac
        [ -s "$OUT/ckpt_60k/$(printf 'ckpt_%016d.pt' "$2")" ] || fail_long "缺评测断点"
        N=1
        LIMIT=08:00:00
        NAME="a6_long_${2}_$3"
        ARGS+=(--step "$2" --group "$3" --e8 "$E6_2_E3_CKPT" --a2 "${A6_LONG_A2:?需指定 A2 60K}")
        ;;
    *) fail_long "用法 prepare | start | resume | eval STEP hs/scan/misc" ;;
esac
export A6_LONG_OUT E6_2_PY
job=$(sbatch --parsable --job-name="$NAME" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks-per-node="$N" --cpus-per-task=12 --gres="gpu:h100:$N" --mem="$((N * 70))G" \
    --time="$LIMIT" --requeue --open-mode=append --export=ALL --chdir="$OUT" \
    --output="$OUT/$NAME-%j.log" "$SH" worker "${ARGS[@]}") || fail_long "提交失败"
echo "✅ $NAME job=$job out=$OUT"

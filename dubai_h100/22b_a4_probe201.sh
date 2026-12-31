#!/usr/bin/env bash
# 只读原短测快照与 step 200，不训练、不写 short_acceptance.json。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "${A4_PROBE_OUT:?缺少诊断输出目录}" || exit 1
    echo "🚀 A4 201 probe job=$SLURM_JOB_ID code=$(cat snapshot/version) source=$A4_PROBE_SOURCE"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
    export TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    exec "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
        "$A4_PROBE_OUT/snapshot/144b_probe_a4_201.py"
fi

source "$SCRIPT_DIR/_env.sh" || exit 1
repo="$(dirname "$SCRIPT_DIR")"
export A4_REPO="${A4_REPO:-$E6_2_REPO_2X}"
export A4_PROBE_KERNELS="${A4_PROBE_KERNELS:-1}"
[[ "$A4_PROBE_KERNELS" = 0 || "$A4_PROBE_KERNELS" = 1 ]] || die "A4_PROBE_KERNELS 取 0 或 1"
export A4_PROBE_SOURCE="${A4_PROBE_SOURCE:?请指定已有 A4 短测目录}"
export A4_PROBE_OUT="${A4_PROBE_OUT:-$E6_2_BASE/a4_probe201_$(date +%Y%m%d_%H%M%S)}"
[[ "$A4_PROBE_SOURCE" = /* && "$A4_PROBE_OUT" = /* ]] || die "请使用共享盘绝对路径"
[ -x "$E6_2_PY" ] && [ -d "$A4_REPO" ] || die "缺少训练环境或 2Xplat"
for f in snapshot/{version,144_train_a4.py,143_a4_geometry_core.py,config.yaml,a4_manifest.json} \
         resume.pt run_config.json calibration.json continuation_expectation.json; do
    [ -s "$A4_PROBE_SOURCE/$f" ] || die "短测缺少 $f"
done
src="$(realpath -e "$A4_PROBE_SOURCE")" || die "无法解析原目录"
out="$(realpath -m "$A4_PROBE_OUT")" || die "无法解析输出目录"
[[ "$out/" != "$src/"* ]] || die "输出不能位于原短测目录"
ver="$(git -C "$repo" rev-parse HEAD)" || die "无法读取版本"
[ -z "$(git -C "$repo" status --porcelain -- dubai_h100/22b_a4_probe201.sh finesplat/144b_probe_a4_201.py finesplat/144c_probe_a4_kernels.py)" ] || die "诊断代码未提交"
mkdir "$A4_PROBE_OUT" || die "需要新输出目录"
snap="$A4_PROBE_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/22b_a4_probe201.sh" || die "快照失败"
cp "$repo/finesplat"/{144b_probe_a4_201,144c_probe_a4_kernels}.py "$snap/" || die "Python 快照失败"
echo "$ver" > "$snap/version" || die "版本写入失败"
job=$(sbatch --parsable --job-name=a4_probe201 --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks-per-node=8 --cpus-per-task=12 --gres=gpu:h100:8 \
    --mem=600G --time=00:30:00 --export=ALL --output="$A4_PROBE_OUT/probe_%j.log" \
    "$snap/22b_a4_probe201.sh" worker) || die "提交失败"
echo "✅ 诊断作业 ${job%%;*} 版本 $ver 输出 $A4_PROBE_OUT"

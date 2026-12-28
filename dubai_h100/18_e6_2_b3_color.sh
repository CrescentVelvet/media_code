#!/usr/bin/env bash
# 18 号：提交单节点严格冻结颜色训练（B3 = 从 A2 起；B4 = 从 A1 起，配方相同），只读起点与参照权重，快照后在新目录训练。
# 用法：B3_TAG=B4 B3_INIT=<A1 60K ckpt> bash 18_e6_2_b3_color.sh（默认 B3_TAG=B3、起点 A2 60K，行为与原先一致）。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$1" = worker ] || [ "$1" = evaluate ]; then
    cd "$B3_OUT" || exit 1
    echo "🚀 B3 job=$SLURM_JOB_ID $(date -Is) 版本=$(cat snapshot/version)"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export B3_CONFIG="$B3_OUT/snapshot/config.yaml"
    if [ "$1" = evaluate ]; then
        exec "$E6_2_PY" "$B3_OUT/snapshot/91b_eval_color_only.py" \
            --repo "$B3_REPO" --cfg "$B3_CONFIG" --out "$B3_OUT" --init "$B3_INIT" \
            --dl "$B3_VAL" --hs "$B3_OUT/snapshot/hypersim.txt" \
            --ref "E8_50K=$E6_2_E3_CKPT" \
            --ref "A1=$E6_2_BASE/formal_A1_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt" \
            --ref "B2_4K=$E6_2_BASE/formal_B_A2_8gpu_b1/ckpt_formal/ckpt_0000000000004000.pt" \
            --ref "B2_60K=$E6_2_BASE/formal_B_A2_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt" \
            ${B3_REF_EXTRA:+--ref "$B3_REF_EXTRA"}
    fi
    exec "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node=8 "$B3_OUT/snapshot/13c_train_color_only.py"
fi
REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"
export B3_REPO="$E6_2_REPO_2X"
export B3_TAG="${B3_TAG:-B3}"
export B3_INIT="${B3_INIT:-$E6_2_BASE/formal_A2_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt}"
export B3_LIST="$E6_2_BASE/lists/train_mix_e6_2B.txt"
export B3_VAL="$DL3DV_960_TEST"
export B3_STEPS="${B3_STEPS:-12000}" B3_LR="${B3_LR:-0.0001}"
export B3_OUT="${B3_OUT:-$E6_2_BASE/formal_${B3_TAG}_color_$(date +%Y%m%d_%H%M%S)}"
[ -x "$E6_2_PY" ] || die "缺训练环境"
for f in "$B3_INIT" "$B3_LIST" "$B3_VAL" "$B3_REPO/pretrained_weights/imagenet-vgg-verydeep-19.mat" "$E6_2_CFG_SRC"; do
    [ -s "$f" ] || die "缺 $f"
done
awk '/\/dl3dv_2k_fs_768\// {d++} /\/hypersim_fs\// {h++} END {exit !(NR==11240 && d==10340 && h==900)}' "$B3_LIST" || die "清单已变，B3 需本轮 B2 的 10340 + 900 行"
[ "${B3_OUT:0:1}" = / ] || die "B3_OUT 须为共享盘绝对路径"
mkdir "$B3_OUT" || die "请使用新的输出目录，避免覆盖实验"
snap="$B3_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/18_e6_2_b3_color.sh" || die "快照失败"
cp "$FS"/{13c_train_color_only,11_known_camera_two_expert,90_eval_depth_geometry,70_eval_abc_dl3dv,12d_register_depth_supervision_model,12_register_known_camera_model,91_eval_depth_consistency,91b_eval_color_only}.py "$snap/" || die "Python 快照失败"
cp "$E6_2_CFG_SRC" "$snap/config.yaml" || die "配置快照失败"
git -C "$REPO_DIR" rev-parse HEAD > "$snap/version" || die "版本读取失败"
cp "$B3_LIST" "$snap/train.txt" && cp "$B3_VAL" "$snap/val.txt" || die "清单快照失败"
export B3_LIST="$snap/train.txt" B3_VAL="$snap/val.txt"
if [ "${B3_EVAL:-1}" = 1 ]; then
    for part in "$DATASETS_DIR"/hypersim_fs/part{0,1,2,3}; do
        sed "s#^\\.\\./#$part/#" "$part/lists/test.txt" >> "$snap/hypersim.txt" || die "缺 Hypersim test 清单"
    done
    for f in "$E6_2_E3_CKPT" "$E6_2_BASE/formal_A1_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt" \
            "$E6_2_BASE"/formal_B_A2_8gpu_b1/ckpt_formal/ckpt_00000000000{04000,60000}.pt; do
        [ -s "$f" ] || die "缺评测参照 $f"
    done
fi
echo "🚀 $B3_TAG $B3_INIT → 仅颜色，steps=$B3_STEPS lr=$B3_LR"
echo "💾 $B3_OUT"
cd "$B3_OUT" || exit 1
job=$(sbatch --parsable --job-name="e6_2_${B3_TAG}_color" --partition="$SLURM_PARTITION" --nodes=1 --ntasks-per-node=8 \
    --cpus-per-task=12 --gres=gpu:h100:8 --mem=600G --time=08:00:00 --requeue --open-mode=append \
    --export=ALL --output="$B3_OUT/train_%j.log" "$snap/18_e6_2_b3_color.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 训练作业 $job"
if [ "${B3_EVAL:-1}" = 1 ]; then
    sbatch --dependency="afterok:$job" --kill-on-invalid-dep=yes --job-name="e6_2_${B3_TAG}_eval" \
        --partition="$SLURM_PARTITION" --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:h100:1 \
        --mem=80G --time=03:00:00 --export=ALL --output="$B3_OUT/eval_%j.log" \
        "$snap/18_e6_2_b3_color.sh" evaluate || die "训练已提交，后续评测提交失败，勿重复提训练"
fi

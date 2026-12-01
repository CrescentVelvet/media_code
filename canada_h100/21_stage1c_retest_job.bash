#!/bin/bash
#SBATCH -J fs_s1c_retest
#SBATCH -p h100a011
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH -o /data/00950754/output/stage1_speedtest/logs/sbatch_%j.out

# 21_stage1c_retest_job.bash —— 1-c 真实 DA3 初始化重测（2026-12-02 复审后续）。
# 与 18 号测速的差异（旧口径作废，不复用其 1-c 结果）：
#   1) twoxplat env（QitaoZhao/gsplat intrinsic-gradient fork，官方 README 要求）；
#   2) da_model_weights_path = 真实 DA3 Giant 权重（非随机初始化）；
#   3) 按用户授权去掉 24v/32v 桶：full = 官方 batch [4,2]（6v/12v），
#      另单测 b6/b12 每桶显存；去桶属配方偏差，正式预算按此口径披露。
# 口径不变项：grad_accum=1（Iter Time 即更新步速）、单卡 ≈ 8 卡 DDP 每步墙钟、
#   训练语义参数（LR/步数 horizon/batch 配比）一字不动，只改 checkpoint_dir/train_steps。
# 首轮重测（201392777）full/b6/b12 均 OOM：static（fp32 params 6.2G+EMA 6.2G+grads
#   5.6G+Adam 11.2G≈29G）+ DA3 fp32 激活在 80G 卡上贴边，reserved-unallocated 4.85G
#   碎片化成为压垮项 → 按 PyTorch 提示启用 expandable_segments（分配器设置，
#   不改训练语义/batch/LR；twoxplat env 新设，须写进冻结 manifest）。
set -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

BASE=/data/00950754/output/stage1_retest_1c
mkdir -p "$BASE/logs" "$BASE/dmon" "$BASE/yaml"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"

YAML_SRC=/data/00950754/code/media_code/finesplat/configs/stage1
SMOKE=/data/00950754/output/mvp_smoke
DA3=/data/00950754/weights/da3_giant.safetensors

python3 - "$YAML_SRC" "$SMOKE" "$DA3" "$BASE" <<'EOF'
import re, sys, pathlib

SRC, SMOKE, DA3, BASE = map(pathlib.Path, sys.argv[1:5])
y1c = (SRC / "stage1.server.yaml").read_text(encoding="utf-8")

def patch(txt, ckpt_dir, steps, repl=None):
    txt = re.sub(r"(?m)^(\s*checkpoint_dir:).*", rf"\g<1> {ckpt_dir}", txt)
    txt = re.sub(r"(?m)^(\s*train_steps:)\s*\d+", rf"\g<1> {steps}", txt)
    for key, val in (repl or {}).items():
        txt = re.sub(rf"(?m)^(\s*{key}:).*", rf"\g<1> {val}", txt)
    return txt

def bucket(txt, views, targets, batch):
    n = len([x for x in views.split(",") if x.strip()])  # res_dict 必须每桶一条
    txt = re.sub(r"(?m)^(\s*num_views:\s*)\[.*\]", rf"\g<1>[{views}]", txt)
    txt = re.sub(r"(?m)^(\s*target_views:\s*)\[.*\]", rf"\g<1>[{targets}]", txt)
    txt = re.sub(r"(?m)^(\s*batch_size_per_gpu:\s*)\[.*\]", rf"\g<1>[{batch}]", txt)
    txt = re.sub(r"(?m)^(\s*res_dict:\n)(?:\s*- .*\n)+",
                 lambda m: m.group(1) + "    - [224, 224]\n" * n, txt)
    return txt

INIT = {"da_model_weights_path": f"'{DA3}'",
        "mvp_weights_path": f'"{SMOKE}/appearance_backbone_finetune/ckpt_0000000000000003.pt"'}

# 授权去 24v/32v 后的 full：官方 batch [4,2]
y_full = bucket(y1c, "6, 12", "6, 6", "4, 2")
(BASE / "yaml/1c_kept_full.yaml").write_text(
    patch(y_full, BASE / "ckpt_full", 120, INIT), encoding="utf-8")
# 单桶显存/速度
for v, t, b in [(6, 6, 4), (12, 6, 2)]:
    y = bucket(y1c, v, t, b)
    (BASE / f"yaml/1c_kept_b{v}.yaml").write_text(
        patch(y, BASE / f"ckpt_b{v}", 30, INIT), encoding="utf-8")
print("yaml generated:", sorted(p.name for p in (BASE / "yaml").glob("*.yaml")))
EOF

source /data/conda/etc/profile.d/conda.sh

launch_and_watch() {  # $1=log $2=cap秒 $3=终步打印号 $4=命令...
    local log=$1 cap=$2 fstep=$3; shift 3
    timeout --signal=TERM "$cap" "$@" > "$log" 2>&1 &
    local pid=$! ok=0
    while kill -0 "$pid" 2>/dev/null; do
        if grep -qE "Forward step: +${fstep} \(Param" "$log" 2>/dev/null; then ok=1; break; fi
        sleep 10
    done
    if [ "$ok" = 1 ]; then
        sleep 20
        kill -TERM "$pid" 2>/dev/null || true
    fi
    wait "$pid"; echo "TORCHRUN_EXIT=$?" >> "$log"
}

run_2xp() {  # $1=tag $2=yaml $3=cap $4=终步
    local tag=$1 yaml=$2 cap=$3 fstep=$4
    echo "===== RUN $tag $(date -Is) ====="
    conda activate /data/00950754/envs/twoxplat
    nvidia-smi dmon -s um -d 1 -f "$BASE/dmon/$tag.csv" &
    local dmon=$!
    cd /data/00950754/repos/2Xplat
    launch_and_watch "$BASE/logs/$tag.log" "$cap" "$fstep" \
        env WANDB_MODE=offline OMP_NUM_THREADS=8 \
        /data/00950754/envs/twoxplat/bin/torchrun --nproc_per_node 1 \
        --master_port $((29000 + RANDOM % 1000)) \
        -m src.commands.train --config "$yaml"
    kill "$dmon" 2>/dev/null || true
    conda deactivate
    grep -c "CUDA out of memory" "$BASE/logs/$tag.log" | sed "s/^/oom_lines=/" || true
}

run_2xp 1c_kept_full "$BASE/yaml/1c_kept_full.yaml" 3600 120
run_2xp 1c_kept_b6   "$BASE/yaml/1c_kept_b6.yaml"   1200 30
run_2xp 1c_kept_b12  "$BASE/yaml/1c_kept_b12.yaml"  1200 30

echo "ALL_DONE $(date -Is)"

#!/bin/bash
#SBATCH -J fs_s1_speed
#SBATCH -p h100a011
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH -o /data/00950754/output/stage1_speedtest/logs/sbatch_%j.out

# FineSplat Stage-1 测速作业（预算关）：1-a/1-b/1-c 官方配置逐段实测稳态 s/step 与显存。
#
# 背景与口径（见 finesplat/STAGE1_REPRO_AUDIT.md 预算关）：
#   - 官方 per-GPU batch：1-a/1-b = [32,16,8,8]（桶 6v/12v/24v/32v），1-c = [4,2,1,1]；
#     grad_accum_steps 三段均为 1，故 Iter Time 即参数更新步速。
#   - 数据并行不改每步墙钟（每卡每步算 bs[bucket] 个场景），故单卡实测 ≈ 8 卡 DDP 步速
#     （差 NCCL allreduce 小量，正式 8 卡作业再复核）；官方 train_steps 上限由测速 yaml
#     改小（120000→180 等）使 trainer 干净退出，训练语义参数一字不动。
#   - 1-c 官方权重未下载：da3_giant.safetensors 置空 = 随机初始化（FLOPs/显存与真值
#     同构，只影响数值不影响测速）；mvp_weights 接 1-b 冒烟 ckpt。
#   - 每轮并行采 nvidia-smi dmon 显存曲线；OOM 不中断驱动，后续桶照跑。
#
# 产物：/data/00950754/output/stage1_speedtest/{logs,dmon,yaml,ckpt_*}
# 注意：不用 set -u —— mvp env 的 conda activate 脚本引用未定义变量（NVCC_PREPEND_FLAGS）
set -o pipefail

BASE=/data/00950754/output/stage1_speedtest
mkdir -p "$BASE/logs" "$BASE/dmon" "$BASE/yaml"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"

YAML_SRC=/data/00950754/code/media_code/finesplat/configs/stage1
SMOKE=/data/00950754/output/mvp_smoke

# ---- 生成测速 yaml（从服务器副本改运行字段；语义参数不动）----
python3 - <<'EOF'
import re, pathlib

BASE = pathlib.Path("/data/00950754/output/stage1_speedtest/yaml")
SRC = pathlib.Path("/data/00950754/code/media_code/finesplat/configs/stage1")
SMOKE = pathlib.Path("/data/00950754/output/mvp_smoke")
OUT = pathlib.Path("/data/00950754/output/stage1_speedtest")

def load(name):
    return (SRC / name).read_text(encoding="utf-8")

def patch(txt, ckpt_dir, steps, repl=None):
    txt = re.sub(r"(?m)^(\s*checkpoint_dir:).*", rf"\g<1> {ckpt_dir}", txt)
    txt = re.sub(r"(?m)^(\s*train_steps:)\s*\d+", rf"\g<1> {steps}", txt)
    for key, val in (repl or {}).items():
        txt = re.sub(rf"(?m)^(\s*{key}:).*", rf"\g<1> {val}", txt)
    return txt

def bucket(txt, views, targets, batch):
    txt = re.sub(r"(?m)^(\s*num_views:\s*)\[.*\]", rf"\g<1>[{views}]", txt)
    txt = re.sub(r"(?m)^(\s*target_views:\s*)\[.*\]", rf"\g<1>[{targets}]", txt)
    txt = re.sub(r"(?m)^(\s*batch_size_per_gpu:\s*)\[.*\]", rf"\g<1>[{batch}]", txt)
    txt = re.sub(r"(?m)^(\s*res_dict:\n)(?:\s*- .*\n)+",
                 lambda m: m.group(1) + "    - [224, 224]\n", txt)
    return txt

y1a = load("app_backbone_pretrain.server.yaml")
y1b = load("app_backbone_finetune.server.yaml")
y1c = load("stage1.server.yaml")

(BASE / "1a_full.yaml").write_text(patch(y1a, OUT / "ckpt_1a", 180), encoding="utf-8")
for v, t, b in [(6, 6, 32), (12, 6, 16), (24, 8, 8), (32, 4, 8)]:
    y = bucket(y1a, v, t, b)
    y = patch(y, OUT / f"ckpt_1a_b{v}", 40)
    (BASE / f"1a_b{v}.yaml").write_text(y, encoding="utf-8")

(BASE / "1b_full.yaml").write_text(patch(
    y1b, OUT / "ckpt_1b", 140,
    {"resume_ckpt": f'"{SMOKE}/appearance_backbone_pretrain/ckpt_0000000000000004.pt"'}),
    encoding="utf-8")

(BASE / "1c_full.yaml").write_text(patch(
    y1c, OUT / "ckpt_1c", 120,
    {"da_model_weights_path": "''",
     "mvp_weights_path": f'"{SMOKE}/appearance_backbone_finetune/ckpt_0000000000000003.pt"'}),
    encoding="utf-8")
for v, t, b in [(6, 6, 4), (12, 6, 2), (24, 6, 1), (32, 1, 1)]:
    y = bucket(y1c, v, t, b)
    y = patch(y, OUT / f"ckpt_1c_b{v}", 30,
              {"da_model_weights_path": "''",
               "mvp_weights_path": f'"{SMOKE}/appearance_backbone_finetune/ckpt_0000000000000003.pt"'})
    (BASE / f"1c_b{v}.yaml").write_text(y, encoding="utf-8")
print("yaml generated:", sorted(p.name for p in BASE.glob("*.yaml")))
EOF

source /data/conda/etc/profile.d/conda.sh

# 后台启动 + 轮询终步行（print_every=20：步>100 后只每 20 步打印），
# 匹配到即 TERM——MVP 训练完成后会挂 DataLoader 排干（已知无害），不能干等 timeout。
launch_and_watch() {  # $1=log $2=cap秒 $3=终步打印号 $4=Forwad/Forward $5..=命令
    local log=$1 cap=$2 fstep=$3 word=$4; shift 4
    timeout --signal=TERM "$cap" "$@" > "$log" 2>&1 &
    local pid=$! ok=0
    while kill -0 "$pid" 2>/dev/null; do
        if grep -qE "${word} step: +${fstep} \(Param" "$log" 2>/dev/null; then ok=1; break; fi
        sleep 10
    done
    if [ "$ok" = 1 ]; then
        sleep 20
        kill -TERM "$pid" 2>/dev/null || true
    fi
    wait "$pid"; echo "TORCHRUN_EXIT=$?" >> "$log"
}

run_mvp() {  # $1=tag $2=yaml $3=cap $4=终步打印号
    local tag=$1 yaml=$2 cap=$3 fstep=$4
    echo "===== RUN $tag $(date -Is) ====="
    conda activate /data/00950754/envs/mvp
    nvidia-smi dmon -s um -d 1 -f "$BASE/dmon/$tag.csv" &
    local dmon=$!
    cd /data/00950754/repos/MVP
    launch_and_watch "$BASE/logs/$tag.log" "$cap" "$fstep" Forwad \
        env WANDB_MODE=offline OMP_NUM_THREADS=8 \
        /data/00950754/envs/mvp/bin/torchrun --nproc_per_node 1 \
        --master_port $((29000 + RANDOM % 1000)) \
        train_stage3.py --config "$yaml"
    kill "$dmon" 2>/dev/null || true
    conda deactivate
    grep -c "CUDA out of memory" "$BASE/logs/$tag.log" | sed "s/^/oom_lines=/" || true
}

run_2xp() {  # $1=tag $2=yaml $3=cap $4=终步打印号
    local tag=$1 yaml=$2 cap=$3 fstep=$4
    echo "===== RUN $tag $(date -Is) ====="
    conda activate /data/00950754/envs/finesplat
    nvidia-smi dmon -s um -d 1 -f "$BASE/dmon/$tag.csv" &
    local dmon=$!
    cd /data/00950754/repos/2Xplat
    launch_and_watch "$BASE/logs/$tag.log" "$cap" "$fstep" Forward \
        env WANDB_MODE=offline OMP_NUM_THREADS=8 \
        /data/00950754/envs/finesplat/bin/torchrun --nproc_per_node 1 \
        --master_port $((29000 + RANDOM % 1000)) \
        -m src.commands.train --config "$yaml"
    kill "$dmon" 2>/dev/null || true
    conda deactivate
    grep -c "CUDA out of memory" "$BASE/logs/$tag.log" | sed "s/^/oom_lines=/" || true
}

run_mvp 1a_full "$BASE/yaml/1a_full.yaml" 1800 180
run_mvp 1a_b6   "$BASE/yaml/1a_b6.yaml"   900  40
run_mvp 1a_b12  "$BASE/yaml/1a_b12.yaml"  900  40
run_mvp 1a_b24  "$BASE/yaml/1a_b24.yaml"  900  40
run_mvp 1a_b32  "$BASE/yaml/1a_b32.yaml"  900  40
run_mvp 1b_full "$BASE/yaml/1b_full.yaml" 1800 140
run_2xp 1c_full "$BASE/yaml/1c_full.yaml" 3600 120
run_2xp 1c_b6   "$BASE/yaml/1c_b6.yaml"   1200 30
run_2xp 1c_b12  "$BASE/yaml/1c_b12.yaml"  1200 30
run_2xp 1c_b24  "$BASE/yaml/1c_b24.yaml"  1200 30
run_2xp 1c_b32  "$BASE/yaml/1c_b32.yaml"  1200 30

echo "ALL_DONE $(date -Is)"

#!/bin/bash
#SBATCH --job-name=stage1_8card
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=03:00:00
#SBATCH --output=/data/00950754/output/stage1_8card/logs/sbatch_%j.out

# 24 号：8 卡短跑验收（执行计划「8 卡与各桶」关）
# 三段各 200 步，正式初始化口径：
#   1-a 随机初始化（即官方口径）、1-b 接真实 1-a ckpt（reset_training_state=true）、
#   1-c 接真实 1-b ckpt + DA3 Giant + 保留桶（授权去 24v/32v）+ grad_checkpoint_every=1。
# 检查：8 rank 全部起步/到 200 步、loss 有限、零 OOM、ckpt_200 落盘（8 卡保存验证）、
# 各段 8 卡稳态 s/step（复核预算表）、dmon 8 卡显存峰值。
set -o pipefail
BASE=/data/00950754/output/stage1_8card
LOGS=$BASE/logs
mkdir -p "$LOGS" "$BASE/yaml" "$BASE/dmon" "$BASE/ckpt_1a" "$BASE/ckpt_1b" "$BASE/ckpt_1c"
PYGEN=/data/00950754/envs/finesplat/bin/python

# ---------- 生成三份 8 卡短跑 yaml（源 = 已验收的测速 yaml，只改步数/保存/目录/1-b 衔接） ----------
"$PYGEN" - <<'PYEOF'
import re, pathlib

def patch(src, dst, steps, ckdir, extra=None):
    txt = pathlib.Path(src).read_text(encoding="utf-8")
    txt = re.sub(r"(?m)^(\s*train_steps:\s*)\d+", rf"\g<1>{steps}", txt)
    txt = re.sub(r"(?m)^(\s*checkpoint_every:\s*)\d+", rf"\g<1>{steps}", txt)
    txt = re.sub(r"(?m)^(\s*checkpoint_dir:\s*).+$", rf"\g<1>{ckdir}", txt)
    if extra:
        txt = extra(txt)
    pathlib.Path(dst).write_text(txt, encoding="utf-8")
    print("yaml ->", dst)

BASE = "/data/00950754/output/stage1_8card"
patch("/data/00950754/output/stage1_speedtest/yaml/1a_full.yaml",
      f"{BASE}/yaml/1a.yaml", 200, f"{BASE}/ckpt_1a")
def b_extra(txt):
    return re.sub(
        r"(?m)^(\s*resume_ckpt:\s*).+$",
        r'\g<1>"/data/00950754/output/stage1_speedtest/ckpt_1a/ckpt_0000000000000180.pt"',
        txt)
patch("/data/00950754/output/stage1_speedtest/yaml/1b_full.yaml",
      f"{BASE}/yaml/1b.yaml", 200, f"{BASE}/ckpt_1b", b_extra)
patch("/data/00950754/output/stage1_retest_1c/yaml/1c_kept_full.yaml",
      f"{BASE}/yaml/1c.yaml", 200, f"{BASE}/ckpt_1c")
PYEOF

# ---------- 公共启动/监视 ----------
# 再审 P1-4（v2）：两段 trainer 到步均自然退出（MVP training_done 补丁 / 2Xplat
# training_loop return），旧版「见终步即 kill + return 0」掩盖了真实退出码——
# 现改为只等进程自然退出并传播 wait 的真实 rc；超时 kill 判失败（rc=124）。
# 每段另做 ckpt 可读性核验（torch.load + model 键），rc 与终步写入 run_status.txt。
source /data/conda/etc/profile.d/conda.sh

FAILS=0
: > "$BASE/run_status.txt"

launch_and_watch() {  # $1=log $2=cap秒 $3..=命令
    local log=$1 cap=$2
    shift 2
    : > "$log"
    "$@" >> "$log" 2>&1 &
    local pid=$!
    local t0=$SECONDS
    while kill -0 "$pid" 2>/dev/null; do
        if (( SECONDS - t0 > cap )); then
            echo "watchdog: 超时 ${cap}s，kill -KILL —— 本段判失败（非正常完成）"
            kill -KILL "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
            return 124
        fi
        sleep 15
    done
    wait "$pid"
    local rc=$?
    echo "watchdog: 进程自然退出 rc=$rc"
    return $rc
}

check_log() {  # $1=log $2=tag $3=ckdir
    local log=$1 tag=$2 ck=$3
    local oom nan steps ckpts
    oom=$(grep -cE "CUDA out of memory" "$log" || true)
    nan=$(grep -cE "(loss|Loss|total).{0,24}(nan|NaN|inf|Inf)" "$log" || true)
    steps=$(grep -oE "step: +[0-9]+ \(Param" "$log" | grep -oE "[0-9]+" | sort -n | tail -1)
    ckpts=$(ls "$ck"/ckpt_*.pt 2>/dev/null | wc -l)
    echo "== $tag: 终步=${steps:-0} oom=$oom nan_inf=$nan ckpt文件=$ckpts"
    echo "${steps:-0}"
}

ck_read_check() {  # $1=ckdir $2=python -> 0/1（最新 ckpt 可读且含 model 键）
    local f
    f=$(ls "$1"/ckpt_*.pt 2>/dev/null | sort | tail -1)
    if [ -z "$f" ]; then echo "ck_read: 无 ckpt 文件"; return 1; fi
    "$2" - "$f" <<'PYEOF'
import sys, torch
d = torch.load(sys.argv[1], map_location="cpu")
assert "model" in d, f"缺 model 键: {sorted(d.keys())}"
n = sum(v.numel() for v in d["model"].values() if torch.is_tensor(v))
print(f"ck_read ok: {sys.argv[1].split('/')[-1]} model张量={n} 参数量={n:,}")
PYEOF
}

run_mvp() {  # $1=tag $2=yaml $3=cap $4=ckdir
    local tag=$1 yaml=$2 cap=$3 ck=$4
    echo "===== RUN $tag (8卡) $(date -Is) ====="
    conda activate /data/00950754/envs/mvp
    nvidia-smi dmon -s um -d 1 -f "$BASE/dmon/$tag.csv" &
    local dmon=$!
    cd /data/00950754/repos/MVP
    launch_and_watch "$LOGS/$tag.log" "$cap" \
        env WANDB_MODE=offline OMP_NUM_THREADS=12 \
        /data/00950754/envs/mvp/bin/torchrun --nproc_per_node 8 \
        --master_port $((29000 + RANDOM % 1000)) \
        train_stage3.py --config "$yaml"
    local rc=$?
    kill "$dmon" 2>/dev/null || true
    conda deactivate
    local steps; steps=$(check_log "$LOGS/$tag.log" "$tag" "$ck" | tail -1)
    local ckok=0
    if [ "$rc" = "0" ]; then ck_read_check "$ck" /data/00950754/envs/mvp/bin/python || ckok=1; else ckok=1; fi
    echo "$tag rc=$rc steps=$steps ck_read=$ckok" >> "$BASE/run_status.txt"
    if [ "$rc" != "0" ] || [ "$ckok" != "0" ]; then
        echo "RUN $tag FAILED (rc=$rc ck_read=$ckok)"; FAILS=$((FAILS + 1))
    fi
}

run_2xp() {  # $1=tag $2=yaml $3=cap $4=ckdir
    local tag=$1 yaml=$2 cap=$3 ck=$4
    echo "===== RUN $tag (8卡) $(date -Is) ====="
    conda activate /data/00950754/envs/twoxplat
    nvidia-smi dmon -s um -d 1 -f "$BASE/dmon/$tag.csv" &
    local dmon=$!
    cd /data/00950754/repos/2Xplat
    launch_and_watch "$LOGS/$tag.log" "$cap" \
        env WANDB_MODE=offline OMP_NUM_THREADS=12 \
        /data/00950754/envs/twoxplat/bin/torchrun --nproc_per_node 8 \
        --master_port $((29000 + RANDOM % 1000)) \
        -m src.commands.train --config "$yaml"
    local rc=$?
    kill "$dmon" 2>/dev/null || true
    conda deactivate
    local steps; steps=$(check_log "$LOGS/$tag.log" "$tag" "$ck" | tail -1)
    local ckok=0
    if [ "$rc" = "0" ]; then ck_read_check "$ck" /data/00950754/envs/twoxplat/bin/python || ckok=1; else ckok=1; fi
    echo "$tag rc=$rc steps=$steps ck_read=$ckok" >> "$BASE/run_status.txt"
    if [ "$rc" != "0" ] || [ "$ckok" != "0" ]; then
        echo "RUN $tag FAILED (rc=$rc ck_read=$ckok)"; FAILS=$((FAILS + 1))
    fi
}

run_mvp 1a "$BASE/yaml/1a.yaml" 3600 "$BASE/ckpt_1a"
run_mvp 1b "$BASE/yaml/1b.yaml" 3600 "$BASE/ckpt_1b"
run_2xp 1c "$BASE/yaml/1c.yaml" 5400 "$BASE/ckpt_1c"

cat "$BASE/run_status.txt"
if [ "$FAILS" != "0" ]; then
    echo "SMOKE_DONE_WITH_FAILURES failed=$FAILS"
    exit 1
fi
echo "ALL_DONE $(date -Is)"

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

# ---------- 清空本轮产物目录 ----------
# 再审教训（2026-12-02 实测踩到）：MVP auto_resume_job 对 **目录** 会取其中最新
# ckpt 恢复，且 1-a 配置的 checkpoint_dir 就是 ckpt_1a。上一轮残留的 ckpt_200
# 让 1-a 一启动就判断"已达步数"→ 立即退出 rc=0、dmon 全零、看似成功实则没训练。
# 因此每轮开跑前必须清掉自产 ckpt（只删本脚本自己产出的目录，不碰其它路径）。
for d in ckpt_1a ckpt_1b ckpt_1c; do
    n=$(ls "$BASE/$d"/ckpt_*.pt 2>/dev/null | wc -l)
    if [ "$n" != "0" ]; then
        echo "清理旧产物: $BASE/$d 中 $n 个 ckpt（防 1-a 误恢复）"
        rm -f "$BASE/$d"/ckpt_*.pt
    fi
done

# ---------- 生成三份 8 卡短跑 yaml ----------
# 再审 W4/W5 两条硬约束：
#   ① 源必须是**官方官方配置**（train_steps=120000/120000/5000、warmup=3000/3000/0），
#      不能拿测速 yaml 当源——那几份 train_steps 已被改成 180/140/120，horizon 是压缩的。
#   ② 短跑用 stop_steps 提前停，**不改 train_steps**，所以 LR 轨迹与正式长训一致。
# 衔接用本轮 a→b→c（不再接测速/冒烟旧 ckpt），1-b/1-c 都是 reset_training_state=true
# （官方语义：只取上游权重，训练状态清零）。
"$PYGEN" - <<'PYEOF'
import re, pathlib

BASE = "/data/00950754/output/stage1_8card"
CFG = "/data/00950754/code/media_code/finesplat/configs/stage1"
STOP = 200

def setk(txt, key, val, count=1):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).+$", lambda m: m.group(1) + str(val), txt)
    assert n == count, f"{key} 期望 {count} 处，实际 {n}"
    return new

def patch(src, dst, ckdir, extra=None):
    txt = pathlib.Path(src).read_text(encoding="utf-8")
    # 保留 train_steps（LR horizon）不动，只加 stop_steps 提前停
    if not re.search(r"(?m)^\s*stop_steps:", txt):
        # 注意 train_steps 行可能带行尾注释（1-c: "train_steps: 5000 # 8 GPUs"）
        txt, n = re.subn(r"(?m)^(\s*train_steps:[^\n]*)$",
                         lambda m: m.group(1) + f"\n  stop_steps: {STOP}", txt, count=1)
        assert n == 1, f"{src}: 未找到 train_steps 行，无法插入 stop_steps"
    txt = setk(txt, "stop_steps", STOP)
    # checkpoint_every 保留官方值（5000/5000/1000）：200 步内不会命中周期保存，
    # 因而 ckpt_200 只能由 patch_stop_cap 的「末步强制保存」产生——顺带验证
    # 该机制在 8 卡 DDP 下真生效（若未生效则本段判失败，正是要发现的问题）。
    txt = setk(txt, "checkpoint_dir", ckdir)
    if extra:
        txt = extra(txt)
    pathlib.Path(dst).write_text(txt, encoding="utf-8")
    print("yaml ->", dst)

patch(f"{CFG}/app_backbone_pretrain.server.yaml",
      f"{BASE}/yaml/1a.yaml", f"{BASE}/ckpt_1a")

# 1-b 接**本轮** 1-a 终步（fresh 初始化：只取权重，状态清零）
def b_extra(txt):
    txt = setk(txt, "resume_ckpt", f'"{BASE}/ckpt_1a/ckpt_{STOP:016d}.pt"')
    return setk(txt, "reset_training_state", "true")
patch(f"{CFG}/app_backbone_finetune.server.yaml",
      f"{BASE}/yaml/1b.yaml", f"{BASE}/ckpt_1b", b_extra)

# 1-c 接**本轮** 1-b 终步，且桶按授权范围裁掉 24v/32v（用户已授权的 OOM 例外）
def c_extra(txt):
    txt = setk(txt, "mvp_weights_path", f'"{BASE}/ckpt_1b/ckpt_{STOP:016d}.pt"')
    # 保留桶：num_views/target_views/batch_size_per_gpu/res_dict 四者必须同长同序
    txt = setk(txt, "num_views", "[6, 12]")
    txt = setk(txt, "target_views", "[6, 6]")
    txt = setk(txt, "batch_size_per_gpu", "[4, 2]")
    txt = re.subn(r"(?ms)^(\s*res_dict:\n)(?:\s*- \[[^\]]*\]\n)+",
                  r"\1    - [224, 224]\n    - [224, 224]\n", txt)
    assert txt[1] == 1, f"res_dict 替换 {txt[1]} 处"
    return txt[0]
patch(f"{CFG}/stage1.server.yaml",
      f"{BASE}/yaml/1c.yaml", f"{BASE}/ckpt_1c", c_extra)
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
    # 步数来源按可信度取三种（2026-12-02 实测：MVP **不打印逐步步数**，只有
    # "Saved checkpoint at step N" 和 ckpt 文件名，旧版只 grep "step: N (Param"
    # 在 MVP 上永远为空 → 1-a 明明存了 ckpt_200 却被判"终步=0"假失败）：
    #   ① MVP Saved checkpoint 行  ② 2Xplat "Forward step: N"  ③ ckpt 文件名
    local s1 s2 s3
    s1=$(grep -oE "Saved checkpoint at step [0-9]+" "$log" 2>/dev/null | grep -oE "[0-9]+" | sort -n | tail -1)
    # 注意 MVP 真实日志是 "Forwad step:"（作者拼写错误，非 Forward），
    # 2Xplat 是 "Forward step:"。用 "For[a-z]*d step" 覆盖两种拼写，
    # 避免只认一种导致解析恒空（曾因此把已存 ckpt_200 的段判成终步=0 假失败）
    s2=$(grep -oE "For[a-z]*d step: +[0-9]+|step: +[0-9]+ \(Param" "$log" 2>/dev/null | grep -oE "[0-9]+" | sort -n | tail -1)
    s3=$(ls "$ck"/ckpt_*.pt 2>/dev/null | grep -oE "ckpt_0*([0-9]+)\.pt" | grep -oE "[0-9]+" | sort -n | tail -1)
    steps=$(printf '%s\n%s\n%s\n' "${s1:-0}" "${s2:-0}" "${s3:-0}" | sort -n | tail -1)
    ckpts=$(ls "$ck"/ckpt_*.pt 2>/dev/null | wc -l)
    echo "== $tag: 终步=${steps:-0} (log_saved=${s1:-none} log_step=${s2:-none} ckptname=${s3:-none}) oom=$oom nan_inf=$nan ckpt文件=$ckpts"
    echo "${steps:-0}"
}

ck_read_check() {  # $1=ckdir $2=python $3=期望终步 -> 0/1（本轮 ckpt 存在且可读）
    local f exp="${3:-}"
    # 再审 W4：必须断言**本轮期望终步**的文件存在，而不是"最新一个可读"——
    # 旧版取 sort|tail -1，陈旧 ckpt（如上一轮 step180）也能通过。
    if [ -n "$exp" ]; then
        f="$1/ckpt_$(printf '%016d' "$exp").pt"
        if [ ! -f "$f" ]; then
            echo "ck_read: 期望终步 ckpt 不存在: $f（疑步数未到或落盘失败）"
            return 1
        fi
    else
        f=$(ls "$1"/ckpt_*.pt 2>/dev/null | sort | tail -1)
        if [ -z "$f" ]; then echo "ck_read: 无 ckpt 文件"; return 1; fi
    fi
    "$2" - "$f" <<'PYEOF'
import sys, torch
d = torch.load(sys.argv[1], map_location="cpu")
assert "model" in d, f"缺 model 键: {sorted(d.keys())}"
n = sum(v.numel() for v in d["model"].values() if torch.is_tensor(v))
step = d.get("fwdbwd_pass_step", d.get("param_update_step", "?"))
print(f"ck_read ok: {sys.argv[1].split('/')[-1]} step={step} model张量={n} 参数量={n:,}")
PYEOF
}

run_mvp() {  # $1=tag $2=yaml $3=cap $4=ckdir $5=期望终步 $6=是否应随机初始化(1a=1)
    local tag=$1 yaml=$2 cap=$3 ck=$4 want=$5 fresh_only="${6:-0}"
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
    local step_ok=0
    # 再审 W4：终步必须是期望值，不能只判"有步数"
    if [ "$steps" = "$want" ]; then step_ok=1; else
        echo "终步断言失败: 实际=${steps:-0} 期望=$want"; fi
    # 1-a 必须随机初始化：日志出现 "Loaded model from" 说明误恢复了旧 ckpt
    # （2026-12-02 实测：旧 ckpt 残留使 1-a 一启动即退出、rc=0、伪成功）
    local fresh_ok=1
    if [ "$fresh_only" = "1" ] && grep -q "Loaded model from" "$LOGS/$tag.log" 2>/dev/null; then
        echo "初始化断言失败: $tag 应为随机初始化，日志却有 'Loaded model from'（误恢复旧 ckpt）"
        fresh_ok=0
    fi
    if [ "$rc" = "0" ]; then ck_read_check "$ck" /data/00950754/envs/mvp/bin/python "$want" || ckok=1; else ckok=1; fi
    echo "$tag rc=$rc steps=$steps want=$want step_ok=$step_ok fresh_ok=$fresh_ok ck_read=$ckok" >> "$BASE/run_status.txt"
    if [ "$rc" != "0" ] || [ "$ckok" != "0" ] || [ "$step_ok" != "1" ] || [ "$fresh_ok" != "1" ]; then
        echo "RUN $tag FAILED (rc=$rc step_ok=$step_ok fresh_ok=$fresh_ok ck_read=$ckok)"; FAILS=$((FAILS + 1))
    fi
}

run_2xp() {  # $1=tag $2=yaml $3=cap $4=ckdir $5=期望终步
    local tag=$1 yaml=$2 cap=$3 ck=$4 want=$5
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
    local step_ok=0
    if [ "$steps" = "$want" ]; then step_ok=1; else
        echo "终步断言失败: 实际=${steps:-0} 期望=$want"; fi
    if [ "$rc" = "0" ]; then ck_read_check "$ck" /data/00950754/envs/twoxplat/bin/python "$want" || ckok=1; else ckok=1; fi
    echo "$tag rc=$rc steps=$steps want=$want step_ok=$step_ok ck_read=$ckok" >> "$BASE/run_status.txt"
    if [ "$rc" != "0" ] || [ "$ckok" != "0" ] || [ "$step_ok" != "1" ]; then
        echo "RUN $tag FAILED (rc=$rc step_ok=$step_ok ck_read=$ckok)"; FAILS=$((FAILS + 1))
    fi
}

run_mvp 1a "$BASE/yaml/1a.yaml" 3600 "$BASE/ckpt_1a" 200 1
run_mvp 1b "$BASE/yaml/1b.yaml" 3600 "$BASE/ckpt_1b" 200
run_2xp 1c "$BASE/yaml/1c.yaml" 5400 "$BASE/ckpt_1c" 200

cat "$BASE/run_status.txt"
if [ "$FAILS" != "0" ]; then
    echo "SMOKE_DONE_WITH_FAILURES failed=$FAILS"
    exit 1
fi
echo "ALL_DONE $(date -Is)"

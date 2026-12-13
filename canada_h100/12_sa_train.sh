#!/bin/bash
# 12_sa_train.sh —— SplatAnything 训练的提交 / 查看 / 停止（登录节点跑）
#
#   ./12_sa_train.sh start                 8 卡 / 168h / 全参 / 25 万步
#   ./12_sa_train.sh start 4 168h          4 卡 / 168h
#   ./12_sa_train.sh start 8 168h gshead   8 卡 / 只训解码头（冒烟）
#   ./12_sa_train.sh scene <场景目录>      指定单场景（默认轮转 examples/ 下 6 个）
#   ./12_sa_train.sh ls                    我的训练任务
#   ./12_sa_train.sh tail [JOBID]          跟日志
#   ./12_sa_train.sh metrics [RUNDIR]      汇总各 rank 指标
#   ./12_sa_train.sh stop [JOBID]          停止（不给 ID 就停全部）
#
# 作业形态：单节点 8 卡，torchrun 起 8 个进程，NCCL 数据并行。各 rank 读不同的
# 真实场景（examples/ 下 6 个按 rank 轮转），梯度 all-reduce 平均，rank0 落盘。
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGD=/data/00950754/logs
RUNS=/data/00950754/runs/sa_train

need_login_node() {
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        echo "⚠️ 当前在作业里（SLURM_JOB_ID=$SLURM_JOB_ID），请回登录节点执行"
        exit 1
    fi
}

# Slurm 是否可用。控制器挂掉时 sinfo/squeue/sbatch 都会返回非 0
# （实测报 "Could not establish a configuration source"，DNS SRV 解析失败）。
# 2026-12-13 实测：Slurm 停用期间 start 直接失败，ls/stop/tail 也全部失效。
slurm_ok() {
    timeout 15 sinfo >/dev/null 2>&1
}

# 无 Slurm 时用 12a 入口起的那批进程（torchrun 起的 8 个 rank + 启动器）。
# 末尾补 `|| true`：无匹配时 grep 返回 1，在 set -e 下会直接终止整个脚本
# （实测 ls/stop 变成 rc=1 且无输出）。
local_procs() {
    { ps -eo pid,etime,args 2>/dev/null \
        | grep "10_sa_train.py" | grep -v grep; } || true
}

# CUDA 是否可用且卡数够。成功打印 "OK <卡数>"，否则 "BAD <卡数> <avail>"。
# 与 12a 的预检同一判据，但用环境脚本激活后再测，避免误判。
cuda_ok() {
    local need="${1:-8}" out
    out="$(source /data/00950754/envs/activate_splatanything.sh >/dev/null 2>&1 && \
        python3 -c '
import sys, torch
n = torch.cuda.device_count()
ok = torch.cuda.is_available() and n >= int(sys.argv[1])
print("OK %d" % n if ok else "BAD %d %s" % (n, torch.cuda.is_available()))
' "$need" 2>/dev/null | tail -1)"
    printf '%s\n' "${out:-BAD 0 False}"
}

my_jobs() {
    slurm_ok || return 0
    squeue -a -u "$(whoami)" -h -o '%i|%P|%j|%T|%M|%D|%R|%b' 2>/dev/null \
        | awk -F'|' '$3=="sa_train"'
}

cmd_start() {
    local gpus="${1:-8}" hours="${2:-168h}" scope="${3:-all}"
    local t
    case "$hours" in
        *h) t=$(printf "%02d:00:00" "${hours%h}") ;;
        *:*) t="$hours" ;;
        *)  t=$(printf "%02d:00:00" "$hours") ;;
    esac
    need_login_node

    # Slurm 停用 → 自动降级到无 Slurm 入口，不再让 sbatch 直接失败。
    if ! slurm_ok; then
        echo "⚠️ Slurm 不可用（sinfo 无响应），降级为直接 torchrun 启动"
        echo "   时限参数 $hours 在此模式下不生效——由 --iters 控制收尾。"
        local nproc
        nproc="$(local_procs | wc -l)"
        if [ "$nproc" -gt 0 ]; then
            echo "已有 $nproc 个训练进程在跑，先停掉：$0 stop"
            exit 1
        fi

        # NVML 间歇性失效：torch.cuda.is_available() 返回 False，12a 的预检会
        # 直接退出（这正是 2026-12-13 08:32 峰哥那次失败的形态）。
        # 实测同一节点 3 分钟后即自愈，故这里等而不是让它失败。
        # SA_WAIT_MIN=0 可关掉等待。
        local wait_min="${SA_WAIT_MIN:-20}"
        if [ "$wait_min" -gt 0 ]; then
            local deadline=$(( $(date +%s) + wait_min * 60 )) try=0
            while :; do
                try=$((try + 1))
                local avail
                avail="$(cuda_ok "$gpus")"
                case "$avail" in
                    OK*) echo "✅ CUDA 可用（$avail），第 $try 次探测通过"; break ;;
                esac
                if [ "$(date +%s)" -ge "$deadline" ]; then
                    echo "❌ 等了 $wait_min 分钟 CUDA 仍不可用（$avail）" >&2
                    echo "   节点侧 NVML/驱动问题，脚本无能为力。" >&2
                    echo "   排查：nvidia-smi（失效时报 'Failed to initialize NVML: Unknown Error'）" >&2
                    exit 98
                fi
                echo "⏳ CUDA 不可用（$avail），第 $try 次探测；继续等（最多 $wait_min 分钟）…"
                sleep 30
            done
        fi

        local gpu_list
        gpu_list="$(seq -s, 0 $((gpus - 1)))"
        echo "直接启动: gpus=$gpu_list scope=$scope iters=${SA_ITERS:-250000}"
        # setsid：SSH 断开时的 SIGHUP 不会带走训练
        # （2026-12-11 那次 25 万步跑到 57931 步就被信号杀掉）。
        local stamp log rundir
        stamp="$(date +%Y%m%d_%H%M%S)"
        log="/tmp/sa_train_${stamp}.log"
        rundir="${SA_RUNDIR:-/data/00950754/runs/sa_train/run_${stamp}}"
        SA_SCRIPT_DIR="$SCRIPT_DIR" SA_SCOPE="$scope" \
        setsid nohup "$SCRIPT_DIR/12a_sa_train_noslurm.sh" \
            --gpus "$gpu_list" --iters "${SA_ITERS:-250000}" \
            --train-scope "$scope" --rundir "$rundir" \
            > "$log" 2>&1 < /dev/null &
        # 20 秒只够看到进程起来；预检失败时 12a 会在几秒内退出，
        # 所以再探一次才能区分「真启动」和「预检拦下」。
        sleep 20
        nproc="$(local_procs | wc -l)"
        if [ "$nproc" -gt 0 ]; then
            echo "✅ 已启动 $nproc 个进程（脱离 SSH 会话）"
            echo "  💾 rundir: $rundir"
            echo "  📄 日志  : $log"
            echo "  📊 进度  : grep 'step ' $log | tail -8"
        else
            echo "❌ 20 秒内没看到训练进程，启动日志："
            tail -20 "$log" 2>&1
            exit 1
        fi
        return 0
    fi

    if [ -n "$(my_jobs)" ]; then
        echo "已有训练任务，先停掉再提交："
        my_jobs | awk -F'|' '{printf "  job %s  %s  %s\n", $1, $4, $5}'
        echo "  → $0 stop"
        exit 1
    fi

    echo "提交: gpus=$gpus time=$t scope=$scope iters=${SA_ITERS:-250000} scene=${SA_SCENE:-<examples 轮转>}"
    echo "      rundir=${SA_RUNDIR:-<按作业号新建>} resume=${SA_RESUME:-0}"
    SA_SCRIPT_DIR="$SCRIPT_DIR" \
    SA_SCENE="${SA_SCENE:-}" \
    SA_SCOPE="$scope" \
    SA_ITERS="${SA_ITERS:-250000}" \
    SA_SEED="${SA_SEED:-1234}" \
    SA_ROTATE="${SA_ROTATE:-500}" \
    SA_CKPT_EVERY="${SA_CKPT_EVERY:-20000}" \
    SA_RUNDIR="${SA_RUNDIR:-}" \
    SA_RESUME="${SA_RESUME:-0}" \
    sbatch --gres="gpu:${gpus}" --time="$t" \
        --job-name=sa_train "$SCRIPT_DIR/10_sa_train_job.bash"
}

cmd_scene() {
    local scene="${1:-}"
    if [ -z "$scene" ]; then
        echo "用法: $0 scene <场景目录>      # 目录下要有图片"
        echo "例:   $0 scene /data/00950754/repos/SplatAnything/examples/object/images"
        exit 1
    fi
    if [ ! -d "$scene" ]; then
        echo "❌ 目录不存在: $scene"
        exit 1
    fi
    local n
    n=$(find "$scene" -maxdepth 1 -type f \( -name '*.png' -o -name '*.jpg' \
        -o -name '*.jpeg' -o -name '*.webp' \) 2>/dev/null | wc -l)
    if [ "$n" -eq 0 ]; then
        echo "❌ 目录里没有图片: $scene"
        exit 1
    fi
    echo "场景: $scene（$n 张图）"
    SA_SCENE="$scene" cmd_start "${2:-8}" "${3:-168h}" "${4:-all}"
}

cmd_ls() {
    if ! slurm_ok; then
        echo "⚠️ Slurm 不可用，只显示直接启动的进程"
        local out
        out="$(local_procs)"
        if [ -z "$out" ]; then
            echo "没有训练进程。"
            return 0
        fi
        printf '%-9s %-10s %s\n' PID RUNTIME CMD
        echo "$out" | awk '{printf "%-9s %-10s %s\n", $1, $2, "10_sa_train.py …"}'
        return 0
    fi
    local out
    out="$(my_jobs)"
    if [ -z "$out" ]; then
        echo "没有训练任务。"
        echo "（裸 squeue 看不到你的任务——分区被路由到隐藏分区，本脚本已用 squeue -a）"
        return 0
    fi
    printf '%-10s %-12s %-10s %-9s %s\n' JOBID PARTITION STATE RUNTIME NODELIST
    echo "$out" | awk -F'|' '{printf "%-10s %-12s %-10s %-9s %s\n", $1, $2, $4, $5, $7}'
}

cmd_stop() {
    local job="${1:-}"
    need_login_node
    if ! slurm_ok; then
        local pids
        pids="$(local_procs | awk '{print $1}')"
        if [ -z "$pids" ]; then echo "没有可停的训练进程。"; return 0; fi
        echo "停止（直接启动的进程）: $(echo $pids | tr '\n' ' ')"
        # SIGTERM 让 rank 有机会落盘；torchrun 收到后会带走子进程
        kill $pids 2>/dev/null
        sleep 5
        local left
        left="$(local_procs | wc -l)"
        if [ "$left" -gt 0 ]; then
            echo "⚠️ 还有 $left 个进程没退，强制结束"
            local_procs | awk '{print $1}' | xargs -r kill -9 2>/dev/null
            sleep 3
        fi
        echo "剩余进程: $(local_procs | wc -l)（应为 0）"
        echo "说明：只结束 10_sa_train.py 进程，不碰其它任何进程。"
        return 0
    fi
    if [ -z "$job" ]; then
        local ids
        ids="$(my_jobs | awk -F'|' '{print $1}' | tr '\n' ' ')"
        if [ -z "$ids" ]; then echo "没有可停的训练任务。"; return 0; fi
        echo "停止: $ids"
        scancel $ids
    else
        scancel "$job" && echo "已取消 $job"
    fi
    echo "说明：只取消作业，不碰任何其它进程。"
}

cmd_tail() {
    local job="${1:-}"
    if ! slurm_ok; then
        # 直接启动时没有 jobid，日志在 /tmp/sa_train_<时间戳>.log
        local f
        f="$(ls -t /tmp/sa_train_*.log 2>/dev/null | head -1)"
        [ -n "$f" ] || { echo "没有找到直接启动的日志（/tmp/sa_train_*.log）"; exit 1; }
        echo "=== tail -f $f （Ctrl-C 退出，不会杀掉训练）==="
        tail -f "$f"
        return 0
    fi
    if [ -z "$job" ]; then
        job="$(my_jobs | awk -F'|' '{print $1}' | head -1)"
    fi
    if [ -z "$job" ]; then echo "没有训练任务。"; exit 1; fi
    local f="$LOGD/sa_train_${job}.out"
    [ -f "$f" ] || { echo "日志不存在: $f"; exit 1; }
    echo "=== tail -f $f （Ctrl-C 退出，不会杀掉任务）==="
    tail -f "$f"
}

cmd_stat() {
    echo "=== 我的训练任务 ==="
    cmd_ls
    echo ""
    echo "=== 显卡实时状态 ==="
    python3 "$SCRIPT_DIR/11_gpu_monitor.py" --once
}

# 汇总各 rank 指标（直接读 JSONL，不用进计算节点）
cmd_metrics() {
    local d="${1:-}"
    if [ -z "$d" ]; then
        # Slurm 作业是 job_*，直接启动是 run_*，两种都要能默认找到最新的
        d="$(ls -dt "$RUNS"/job_* "$RUNS"/run_* 2>/dev/null | head -1)"
    fi
    [ -n "$d" ] && [ -d "$d" ] || { echo "没有 run 目录（$RUNS）"; exit 1; }
    echo "=== $d ==="
    python3 - "$d" <<'PY'
import glob
import json
import os
import sys

d = sys.argv[1]
files = sorted(glob.glob(os.path.join(d, "metrics_rank*.jsonl")))
if not files:
    print("尚无指标（还没到第一个 log-every）")
    raise SystemExit(0)
for f in files:
    with open(f, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    tr = [r for r in rows if "loss" in r]
    if not tr:
        print("%-22s 无训练行" % os.path.basename(f))
        continue
    a, b = tr[0], tr[-1]
    us = [r["util"] for r in tr[-10:] if isinstance(r.get("util"), int)]
    pw = [r["power_w"] for r in tr[-10:] if isinstance(r.get("power_w"), (int, float))]
    u_txt = ("  util %3.0f%%" % (sum(us) / len(us))) if us else "  util   - "
    p_txt = ("  %4.0fW" % (sum(pw) / len(pw))) if pw else ""
    print("%-22s step %5d→%-5d  loss %.6f→%.6f  %.0f ms/step  %.2f it/s"
          "  显存 %.1f/%.1f GiB%s%s"
          % (os.path.basename(f), a["step"], b["step"], a["loss"], b["loss"],
             b.get("step_s", 0) * 1000, b.get("it_s", 0),
             b.get("mem_alloc_GB", 0), b.get("mem_reserved_GB", 0), u_txt, p_txt))
PY
}

case "${1:-help}" in
    start|s)   shift; cmd_start "$@" ;;
    scene|real|r) shift; cmd_scene "$@" ;;
    ls|list|q) cmd_ls ;;
    stat|st)   cmd_stat ;;
    metrics|m) shift; cmd_metrics "$@" ;;
    stop|c|kill) shift; cmd_stop "$@" ;;
    tail|log|l) shift; cmd_tail "$@" ;;
    *)
        sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
        ;;
esac

#!/usr/bin/env bash
# 17_finesplat_train.sh — FineSplat 训练的登录节点入口（start / smoke / ls / tail / stop）
#
#   ./17_finesplat_train.sh smoke            2 卡 / 1h / SMOKE 配置（~500 步）
#   ./17_finesplat_train.sh start            8 卡 / 168h / Stage-2 正式（20000 步）
#   ./17_finesplat_train.sh start e2e        8 卡 / 168h / 端到端（10000 步）
#   ./17_finesplat_train.sh start stage2 12h 8 卡 / 12h（快速试跑）
#   FS_STEPS=300 ./17_finesplat_train.sh start stage2 1h 4   正式桶跑300步测s/step（估墙钟用）
#   ./17_finesplat_train.sh ls | tail [ID] | stop [ID] | stat
#
#   ⚠️ smoke 是降级配置（单桶6v/bs1），其 s/step 不能折算正式桶墙钟；
#      正式口径 stage2 = 4卡 bs[4,2,1,1] 四桶混采，用上面 FS_STEPS=300 方式实测。
#
# 前置（顺序执行，全部在登录节点 tmux 里）：
#   1) bash 16_setup_finesplat_env.sh                 # 建 env + clone 官方仓
#   2) source /data/00950754/envs/activate_finesplat.sh
#      cd /data/00950754/code/media_code/finesplat
#      bash 18_prepare_train_assets.sh                # train 权重 + VGG .mat（迪拜直连）
#   3) python 23_prepare_dl3dv.py --verify            # 数据转换脚本对拍自测
#      python 23_prepare_dl3dv.py --workers 8         # 2916 场景全量转换（放 tmux）
#   4) 回本目录 ./17_finesplat_train.sh smoke → 绿了再 start
#
# ⚠️ 数据转换别在登录节点开高并发（README 坑：登录节点禁重 CPU）；
#    跑完用 du 对账：约 2916 × ~110MB ≈ 320GB，落 /data/sata。
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MY_ROOT=/data/00950754
LOGD=$MY_ROOT/logs
# ⚠️ 本集群 sbatch 要求命令行显式 --partition（file 内 #SBATCH -p 不被接受，
#    报 "Choose exactly one server partition with --partition=<server>"）；
#    分区名可用 FS_PARTITION 覆盖（sinfo 可查）
PART="${FS_PARTITION:-h100a011}"

need_login_node() {
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        echo "⚠️ 当前在作业里（SLURM_JOB_ID=$SLURM_JOB_ID），请回登录节点执行"; exit 1
    fi
}
my_jobs() { squeue -a -u "$(whoami)" -h -o '%i|%P|%j|%T|%M|%D|%R|%b' 2>/dev/null | awk -F'|' '$3 ~ /^fs_/'; }

cmd_start() {
    local phase="${1:-stage2}" hours="${2:-168h}" gpus="${3:-8}"
    local t; case "$hours" in
        *h) t=$(printf "%02d:00:00" "${hours%h}") ;;
        *:*) t="$hours" ;;
        *) t=$(printf "%02d:00:00" "$hours") ;;
    esac
    need_login_node
    [ "$phase" = stage2 ] || [ "$phase" = e2e ] || { echo "❌ phase 只能是 stage2|e2e"; exit 1; }
    if [ -n "$(my_jobs)" ]; then
        echo "已有 fs_* 作业，先 ./17_finesplat_train.sh stop 或 scancel："; my_jobs; exit 1
    fi
    [ -f "$MY_ROOT/envs/activate_finesplat.sh" ] || { echo "❌ 先跑 16_setup_finesplat_env.sh"; exit 1; }
    local data="/data/sata/00950754/dl3dv/dl3dv_480_fs/train_scenes.txt"
    [ -f "$data" ] || { echo "❌ 缺 $data —— 先跑 finesplat/23_prepare_dl3dv.py 全量转换"; exit 1; }
    # 测速/试跑（FS_STEPS）若不给独立 FS_RUN，会与正式 20K 共用 ckpt 目录：
    # 官方 train.resume=true 自动拾 last.pt → 正式跑会从测速步数热续跑，S6 对拍起点被污染。
    if [ -n "${FS_STEPS:-}" ] && [ -z "${FS_RUN:-}" ]; then
        echo "⚠️ 设了 FS_STEPS=$FS_STEPS 但没设 FS_RUN → 与正式 run=finesplat_dl3dv_${phase} 共用 ckpt/resume 链。"
        echo "   测速请带独立落点：FS_RUN=fs_speed${FS_STEPS}_${phase} FS_STEPS=$FS_STEPS ./17_finesplat_train.sh start $phase $hours $gpus"
    fi
    echo "提交: phase=$phase gpus=$gpus time=$t run=fs_${phase}_$RANDOM"
    # ⚠️ -o/-e 显式给：#SBATCH 里的 -o 在秒级失败时产物可能不落盘，stderr 单独落
    #    .err 才能追到失败原因（2026-12-01 冒烟 FAILED 无日志的教训）
    # ⚠️ --cpus-per-task/--mem 必须命令行显式给：本集群忽略 file 内 #SBATCH -c/--mem
    #    （682 实测只分到 1 CPU，4 个 DataLoader worker 饿死、20 分钟走不到第一个 step）
    FS_PHASE="$phase" FS_NPROC="$gpus" FS_SMOKE=0 \
    sbatch --partition="$PART" -o "$LOGD/fs_${phase}_%j.out" -e "$LOGD/fs_${phase}_%j.err" \
        --job-name="fs_${phase}" --gres="gpu:${gpus}" --time="$t" \
        --cpus-per-task="${FS_CPUS:-32}" --mem="${FS_MEM:-200G}" \
        "$SCRIPT_DIR/17_finesplat_job.bash"
}

cmd_smoke() {
    need_login_node
    [ -f "$MY_ROOT/envs/activate_finesplat.sh" ] || { echo "❌ 先跑 16_setup_finesplat_env.sh"; exit 1; }
    # 与 cmd_start 同款守卫：冒烟/正式/测速并发跑，torchrun 多 rank 会并发踩
    # 同一个 gsplat JIT build 目录互删（2026-12-01 冒烟 FAILED 根因之一）
    if [ -n "$(my_jobs)" ]; then
        echo "已有 fs_* 作业，先 ./17_finesplat_train.sh stop 或 scancel："; my_jobs; exit 1
    fi
    echo "提交冒烟: 2 卡 / 2h / SMOKE(单桶 bs1) / ~500 步（含 gsplat 首编 ~15 分钟）"
    FS_PHASE="${FS_PHASE:-stage2}" FS_NPROC=2 FS_SMOKE=1 FS_STEPS=500 \
    sbatch --partition="$PART" -o "$LOGD/fs_smoke_%j.out" -e "$LOGD/fs_smoke_%j.err" \
        --job-name=fs_smoke --gres=gpu:2 --time=02:00:00 \
        --cpus-per-task="${FS_CPUS:-32}" --mem="${FS_MEM:-200G}" \
        "$SCRIPT_DIR/17_finesplat_job.bash"
}

case "${1:-}" in
    start) shift; cmd_start "$@" ;;
    smoke) shift; cmd_smoke ;;
    ls)    my_jobs | awk -F'|' '{printf "  job %s  %s  %s  %s  %s  nodes=%s\n",$1,$3,$4,$5,$7,$6}' ;;
    stat)  squeue -a -u "$(whoami)" ; ;;
    tail)  if [ -n "${2:-}" ]; then f=$(ls -t "$LOGD"/fs_*_"$2".out "$LOGD"/fs_*_"$2".err /data/sata/00950754/finesplat/analysis/logs/fs_"$2"_*.log 2>/dev/null | head -1); else f=$(ls -t "$LOGD"/fs_*.out "$LOGD"/fs_*.err /data/sata/00950754/finesplat/analysis/logs/fs_*.log 2>/dev/null | head -1); fi
           [ -n "$f" ] && { echo "# $f"; tail -f "$f"; } || echo "无 fs_* 日志";;
    stop)  ids=$(my_jobs | awk -F'|' '{print $1}'); if [ -n "${2:-}" ]; then ids="$2"; fi
           [ -n "$ids" ] && { echo "scancel: $ids"; scancel $ids; } || echo "无在跑作业";;
    *) grep -E "^#   " "$0" | sed 's/^#   //' ;;
esac

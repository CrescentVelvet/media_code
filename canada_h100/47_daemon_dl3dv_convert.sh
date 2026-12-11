#!/usr/bin/env bash
# 守护 960P 转换任务：进程死了自动重启，断点续跑不会重复转换。
#
# 为什么需要：转换要跑 17 小时，进程若因 OOM / 网络文件系统抖动 / 人为误杀退出，
# 没人盯着就会整夜停摆。23 号有断点续跑（json 存在 + 帧数一致 + png 齐全即 skip），
# 所以重启是安全且幂等的。
#
# 不自造 watchdog 循环时踩过的坑：`pkill -f <name>` 会连自己一起杀掉，
# 因为守护脚本的 cmdline 也含同名子串。这里用 PID 文件，不用 pkill。
set -o pipefail

CODE_DIR="/data/00950754/code/media_code"
PY="/data/00950754/envs/mvp/bin/python"
SCENES="/tmp/sp/train.txt"
LOG="/data/00950754/tmp/logs/conv_daemon.log"
PIDF="/tmp/conv_daemon.pid"
DATA="/data/sata/00950754/dl3dv/dl3dv_960_fs/train"
WORKERS=2

echo $$ > "$PIDF"

stamp() { date '+%m-%d %H:%M:%S'; }

log() { echo "[$(stamp)] $*" >> "$LOG"; }

# 只认「命令行里同时含 23b_prepare_dl3dv_960.py」的 python 进程，避免误伤
find_worker() {
    ps -eo pid,args 2>/dev/null \
      | awk '/23b_prepare_dl3dv_960\.py/ && !/awk/ {print $1}' \
      | head -1
}

log "守护启动 pid=$$ workers=$WORKERS"

while true; do
    n=$(ls -1 "$DATA" 2>/dev/null | wc -l)
    if [ "$n" -ge 10347 ]; then
        log "全部完成：$n 个场景，守护退出"
        break
    fi

    pid=$(find_worker)
    if [ -z "$pid" ]; then
        log "未发现转换进程（当前 $n 场景），重启"
        cd "$CODE_DIR" || exit 1
        setsid nohup "$PY" finesplat/23b_prepare_dl3dv_960.py \
            --subset train --scenes-file "$SCENES" --workers "$WORKERS" \
            >> /data/00950754/tmp/logs/conv_final_w2.log 2>&1 < /dev/null &
        sleep 20
        newpid=$(find_worker)
        if [ -n "$newpid" ]; then
            log "重启成功 pid=$newpid"
        else
            log "⚠️ 重启失败，10 分钟后重试"
            sleep 600
        fi
    else
        log "运行中 pid=$pid，已转 $n 场景"
    fi
    sleep 300
done

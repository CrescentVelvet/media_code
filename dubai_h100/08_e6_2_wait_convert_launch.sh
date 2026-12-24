#!/usr/bin/env bash
# 08 号：等 G-Objaverse 转换完成 → 核对产物 → 自动调 07 号一键开训。原 canada_h100/77_e6_2_wait_convert_launch.sh。
#
# 只有在「转换进程全部退出 且 各份日志都有 [23h] Done. 且 产物数 = ok+warn、fail=0」同时成立时才开训；
# 转换被杀或半途而废时只写状态、不开训。
#
# 状态文件：$E6_2_BASE/logs/watcher_status.txt（每行 = 时间 + 状态，最后一行是当前状态）
#   WAITING → CONVERT_DONE → LAUNCHING → LAUNCHED / LAUNCH_FAILED，或 CONVERT_INCOMPLETE / CONVERT_FAILED / TIMEOUT
#
# 用法（登录节点，后台；先启动转换 23h 再启动本脚本）：
#   nohup bash dubai_h100/08_e6_2_wait_convert_launch.sh > /dev/null 2>&1 &
#   E6_2_LAUNCH_DRY=1 nohup bash ... &      # 只等 + 核对 + 跑 07 的前三步（不开训）
#   可选：N_GROUP=8（转换分组数，默认 8）POLL=300（秒）MAX_WAIT_H=24（超时小时）
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${DUBAI_MC:-$(dirname "$SCRIPT_DIR")}"
source "$SCRIPT_DIR/_env.sh"
DS="$DATASETS_DIR"
OUT="$DS/gobjaverse_fs"; TMP="$DS/_convert_tmp"
N_GROUP="${N_GROUP:-8}"
POLL="${POLL:-300}"; MAX_WAIT_H="${MAX_WAIT_H:-24}"
mkdir -p "$E6_2_BASE/logs"
STATUS="$E6_2_BASE/logs/watcher_status.txt"
LOG="$E6_2_BASE/logs/watcher_$(date +%Y%m%d_%H%M%S).log"

st() { echo "$(date '+%F %T') $*" | tee -a "$STATUS" >> "$LOG"; }
count_objects() { ls -d "$OUT"/group*/*/ 2>/dev/null | wc -l; }

st "WATCHER_START pid=$$ poll=${POLL}s max_wait=${MAX_WAIT_H}h groups=$N_GROUP HEAD=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo na)"
T0=$(date +%s)
while :; do
  N=$(count_objects); RUN=$(pgrep -fc 23h_prepare_gobjaverse || true)
  if [ "${RUN:-0}" = "0" ]; then
    DONE=$(grep -l '\[23h\] Done\.' "$TMP"/23h_group*.log 2>/dev/null | wc -l)
    FAILS=$(grep -c '❌ \[23h\]' "$TMP"/23h_group*.log 2>/dev/null | awk -F: '{s+=$2} END{print s+0}')
    if [ "$DONE" = "$N_GROUP" ] && [ "$FAILS" = "0" ]; then
      OKW=$(cat "$OUT"/group*/split_report.csv 2>/dev/null | grep -cE ',(ok|warn),' || true)
      FL=$(cat "$OUT"/group*/split_report.csv 2>/dev/null | grep -c ',fail,' || true)
      st "CONVERT_DONE objects=$N ok+warn=$OKW fail=$FL"
      if [ "$N" != "$OKW" ] || [ "$FL" != "0" ]; then
        st "CONVERT_INCOMPLETE 产物数与报告不一致或存在 fail，不开训（看 $TMP/23h_group*.log）"; exit 2
      fi
      break
    fi
    st "CONVERT_FAILED 进程已退出但 Done=$DONE/$N_GROUP fails=$FAILS，不开训（看 $TMP/23h_group*.log）"; exit 2
  fi
  H=$(( ($(date +%s) - T0) / 3600 ))
  if [ "$H" -ge "$MAX_WAIT_H" ]; then st "TIMEOUT 等待超过 ${MAX_WAIT_H}h，退出（转换仍在跑：objects=$N）"; exit 3; fi
  st "WAITING objects=$N running=$RUN elapsed=${H}h"
  sleep "$POLL"
done

if [ "${E6_2_LAUNCH_DRY:-0}" = "1" ]; then
  st "LAUNCHING(dry) 调 07 号前三步"; bash "$SCRIPT_DIR/07_e6_2_launch.sh" >> "$LOG" 2>&1; RC=$?
  st "DRY_DONE rc=$RC"; exit $RC
fi
st "LAUNCHING 调 07 号（117 补键 → 92 清单 → 02 门 → 05 A2）"
bash "$SCRIPT_DIR/07_e6_2_launch.sh" >> "$LOG" 2>&1; RC=$?
if [ "$RC" = "0" ]; then
  st "LAUNCHED 05 号 A2 已由 07 号启动；看 $E6_2_BASE/formal_A2_8gpu_b1/formal_*.log；闸门 1 用 06 号 E6_2_STAGE=A2"
else
  st "LAUNCH_FAILED rc=$RC，看 $LOG 与 $E6_2_BASE/logs/"
fi
exit $RC

#!/usr/bin/env bash
# 77 号：等 G-Objaverse 转换完成 → 核对产物 → 自动调 76 号一键开训（117 补键 → 92 清单 → 70 门 → 72 A2）。
#
# 为什么需要它：G-Objaverse 全量转换要跑数小时，人不必守着。本脚本在登录节点后台轮询，
# 只有在「8 个转换进程全部退出 **且** 8 份日志都有 [23h] Done. **且** 产物数 = ok+warn、fail=0」
# 三个条件同时成立时才开训；转换被杀或半途而废时只写状态、不开训。
#
# 状态文件（另一个窗口只需 cat 它）：
#   /data/sata/00950754/stage1_e6_2_r0/logs/watcher_status.txt   每行 = 时间 + 状态，最后一行是当前状态
#   状态：WAITING（转换中，附进度）→ CONVERT_DONE → LAUNCHING → LAUNCHED / LAUNCH_FAILED
#        或 CONVERT_INCOMPLETE / CONVERT_FAILED（不开训，需人工看 23h_group*.log）
#
# 用法（H100 登录节点，后台）：
#   nohup bash canada_h100/77_e6_2_wait_convert_launch.sh > /dev/null 2>&1 &
#   E6_2_LAUNCH_DRY=1 nohup bash ... &     # 只等 + 核对 + 跑 76 的前三步（不开训）
#   可选：POLL=300（轮询秒）MAX_WAIT_H=24（超时小时，超时写 TIMEOUT 退出）
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC="$(dirname "$SCRIPT_DIR")"
export E6_2_BASE="${E6_2_BASE:-/data/sata/00950754/stage1_e6_2_r0}"
DS=/data/sata/00950754/datasets
OUT="$DS/gobjaverse_fs"; TMP="$DS/_convert_tmp"
POLL="${POLL:-300}"; MAX_WAIT_H="${MAX_WAIT_H:-24}"
mkdir -p "$E6_2_BASE/logs"
STATUS="$E6_2_BASE/logs/watcher_status.txt"
LOG="$E6_2_BASE/logs/watcher_$(date +%Y%m%d_%H%M%S).log"

st() { echo "$(date '+%F %T') $*" | tee -a "$STATUS" >> "$LOG"; }
count_objects() { ls -d "$OUT"/group*/*/ 2>/dev/null | wc -l; }

st "WATCHER_START pid=$$ poll=${POLL}s max_wait=${MAX_WAIT_H}h HEAD=$(git -C "$MC" rev-parse --short HEAD 2>/dev/null || echo na)"
T0=$(date +%s)
while :; do
  N=$(count_objects); RUN=$(pgrep -fc 23h_prepare_gobjaverse || true)
  if [ "${RUN:-0}" = "0" ]; then
    DONE=$(grep -l '\[23h\] Done\.' "$TMP"/23h_group*.log 2>/dev/null | wc -l)
    FAILS=$(grep -c '❌ \[23h\]' "$TMP"/23h_group*.log 2>/dev/null | awk -F: '{s+=$2} END{print s+0}')
    if [ "$DONE" = "8" ] && [ "$FAILS" = "0" ]; then
      # 产物核对：ok+warn 行数 == 物体目录数，fail 行数 = 0
      OKW=$(cat "$OUT"/group*/split_report.csv 2>/dev/null | grep -cE ',(ok|warn),' || true)
      FL=$(cat "$OUT"/group*/split_report.csv 2>/dev/null | grep -c ',fail,' || true)
      st "CONVERT_DONE objects=$N ok+warn=$OKW fail=$FL"
      if [ "$N" != "$OKW" ] || [ "$FL" != "0" ]; then
        st "CONVERT_INCOMPLETE 产物数与报告不一致或存在 fail，不开训（看 $TMP/23h_group*.log）"; exit 2
      fi
      break
    fi
    st "CONVERT_FAILED 进程已退出但 Done=$DONE/8 fails=$FAILS，不开训（看 $TMP/23h_group*.log）"; exit 2
  fi
  H=$(( ($(date +%s) - T0) / 3600 ))
  if [ "$H" -ge "$MAX_WAIT_H" ]; then st "TIMEOUT 等待超过 ${MAX_WAIT_H}h，退出（转换仍在跑：objects=$N）"; exit 3; fi
  st "WAITING objects=$N/10324 running=$RUN elapsed=${H}h"
  sleep "$POLL"
done

if [ "${E6_2_LAUNCH_DRY:-0}" = "1" ]; then
  st "LAUNCHING(dry) 调 76 号前三步"; bash "$SCRIPT_DIR/76_e6_2_r0_launch.sh" >> "$LOG" 2>&1; RC=$?
  st "DRY_DONE rc=$RC"; exit $RC
fi
st "LAUNCHING 调 76 号（117 补键 → 92 清单 → 70 门 → 72 A2 直跑）"
bash "$SCRIPT_DIR/76_e6_2_r0_launch.sh" >> "$LOG" 2>&1; RC=$?
if [ "$RC" = "0" ]; then
  st "LAUNCHED 72 号 A2 已由 76 号拉起；看 $E6_2_BASE/formal_A2_8gpu_b1/formal_*.log；闸门 1 用 73 号 E6_2_STAGE=A2"
else
  st "LAUNCH_FAILED rc=$RC，看 $LOG 与 $E6_2_BASE/logs/"
fi
exit $RC

#!/bin/bash
# 36 号：一眼看 1-a 训练进度（只读，不占 GPU，随时可跑）
#
#   bash 36_stage1_1a_report.sh                 # 自动挑最近写入的 1a 日志
#   RUN_TAG=1a_r2 bash 36_stage1_1a_report.sh   # 指定轮次
#   LOG=/path/to/x.log bash 36_stage1_1a_report.sh
#   VERBOSE=1 bash 36_stage1_1a_report.sh       # 追加 ckpt 清单 / 分段曲线 / 评测全表
#
# 默认只打 6 行：step / 耗时 / ckpt / loss / 评测 psnr / 健康。
# 想看细节再加 VERBOSE=1，别把重点淹掉。
set -u
BASE=/data/sata/00950754/stage1_formal
LOGS=$BASE/logs
CK=$BASE/ckpt_1a
YAML=$BASE/yaml
EVAL_OUT=/data/sata/00950754/ctx_fit_all
PY=/data/00950754/envs/finesplat/bin/python
MC=/data/00950754/code/media_code
TARGET=120000

# ── 选日志：LOG 显式 > RUN_TAG > 目录内最新的 1a*.log ────────────
if [ -n "${LOG:-}" ]; then
  RUN_TAG="${RUN_TAG:-$(basename "$LOG" .log)}"
elif [ -n "${RUN_TAG:-}" ]; then
  LOG=$LOGS/$RUN_TAG.log
else
  # 不能 ls -t 直接取第一个：sbatch_*.out 也在同目录
  LOG=$(ls -1t "$LOGS"/1a*.log 2>/dev/null | head -1)
  RUN_TAG=$(basename "${LOG:-unknown}" .log)
fi

if [ -z "${LOG:-}" ] || [ ! -f "$LOG" ]; then
  echo "❌ 没有日志 ${LOG:-（空）}"
  echo "   可用："
  ls -1t "$LOGS"/1a*.log 2>/dev/null | sed 's/^/     /'
  exit 1
fi

# ── 作业：只取墙钟与时限给 python 算 ETA，状态另起一行短标签 ────
JID=$(cat "$BASE/last_job" 2>/dev/null | tr -d '[:space:]')
EL_SEC=0
TL_SEC=0
STATE=""
if [ -n "$JID" ]; then
  STATE=$(squeue -j "$JID" -h -o "%T" 2>/dev/null | head -1)
  # %M 形如 [d-][h:]m:s；**不足 1 小时时只有两段**（"5:35" = 5 分 35 秒）。
  # 按字段个数判断；一律当 h:m:s 会把 5m35s 算成 5h35m，ETA 从 100h 膨胀到 280 天。
  to_sec() {
    local v="$1" d=0
    case "$v" in
      *-*) d=${v%%-*}; v=${v#*-} ;;
    esac
    local n
    n=$(awk -F: '{print NF}' <<< "$v")
    case "$n" in
      3) IFS=':' read -r h m s <<< "$v" ;;
      2) IFS=':' read -r m s <<< "$v"; h=0 ;;
      1) h=0; m=0; s="$v" ;;
      *) echo 0; return ;;
    esac
    echo $(( 10#${d:-0}*86400 + 10#${h:-0}*3600 + 10#${m:-0}*60 + 10#${s:-0} ))
  }
  if [ -n "$STATE" ]; then
    EL_SEC=$(to_sec "$(squeue -j "$JID" -h -o '%M' 2>/dev/null | head -1)")
    TL_SEC=$(to_sec "$(squeue -j "$JID" -h -o '%l' 2>/dev/null | head -1)")
  fi
fi

# ── 头一行：轮次 + 作业标签 ────────────────────────────────────
# 颜色只在 tty 下加，重定向到文件/管道时保持纯文本（否则日志里全是转义码）
# 颜色：auto=只在 tty 上色；always=强制；never=不用
case "${COLOR:-auto}" in
  always) WANT_COLOR=1 ;;
  never)  WANT_COLOR=0 ;;
  *)      { [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; } && WANT_COLOR=1 || WANT_COLOR=0 ;;
esac
if [ "$WANT_COLOR" = "1" ]; then
  CB="\033[1m"; CG="\033[32m"; CY="\033[33m"; CGY="\033[90m"; CR="\033[0m"
else
  CB=""; CG=""; CY=""; CGY=""; CR=""
fi
case "${STATE:-X}" in
  RUNNING)   ICON="${CG}✅ running${CR}" ;;
  PENDING)   ICON="${CY}⏳ pending${CR}" ;;
  COMPLETED) ICON="${CG}🏁 completed${CR}" ;;
  "")        ICON="⛔ 不在队列(已结束)" ;;
  *)         ICON="⛔ $STATE" ;;
esac
echo ""
printf '%b\n' "${CB}🌿 FineSplat 1-a${CR}  ${CB}$RUN_TAG${CR}  ·  $ICON${JID:+ (job $JID)}  ·  $(date '+%m-%d %H:%M')"
printf '%b\n' "${CGY}   $LOG${CR}"
# last_job 是「最后提交的作业」，跨轮次查看时墙钟会串。日志首步 >1 表示续训轮次。
FIRST=$(grep -a -oE "For[a-z]*d step: +[0-9]+" "$LOG" 2>/dev/null |
        grep -oE "[0-9]+" | sort -n | head -1)
if [ -n "${FIRST:-}" ] && [ "${FIRST:-0}" -gt 1 ]; then
  printf '%b\n' "${CGY}   ⚠️ 本轮从 $FIRST 步续训；墙钟取自已提交作业，可能与日志轮次不符${CR}"
fi

# ── 核心状态（进度/耗时/存档/loss/评测/健康） ──────────────────
# 颜色默认 auto：tty 下上色，重定向到文件自动降级为纯文本。
# 想强制关掉：NO_COLOR=1 或 COLOR=never
"$PY" "$MC/finesplat/stage1_quick_status.py" \
  --log "$LOG" \
  --curve "$EVAL_OUT/curve.json" \
  --ckpt-dir "$CK" \
  --ckpt-every 5000 \
  --target "$TARGET" \
  --elapsed-sec "$EL_SEC" \
  --time-limit-sec "$TL_SEC" \
  --color "${COLOR:-auto}"

# ── 明细（按需） ───────────────────────────────────────────────
if [ "${VERBOSE:-0}" != "0" ]; then
  echo ""
  echo "── 明细 ──────────────────────────────────────────"
  echo "ckpt:"
  ls -lh --time-style=+%m-%d_%H:%M "$CK"/ckpt_*.pt 2>/dev/null |
    sed "s#$CK/##" | awk '{printf "  %-30s %6s  %s\n", $NF, $5, $6}'
  echo ""
  echo "训练曲线（每 5K 步均值）:"
  "$PY" "$MC/finesplat/stage1_curve.py" "$LOG" --csv "$BASE/curve_${RUN_TAG}.csv" \
    --step-window 5000 2>/dev/null | sed -n '/步区间/,$p'
  echo ""
  echo "评测全表:"
  "$PY" "$MC/finesplat/stage1_eval_summary.py" "$EVAL_OUT/curve.json" 2>/dev/null
fi
echo ""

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
  # %M 形如 1-02:03:04 或 03:04:05；%l 同格式。换算成秒。
  to_sec() {
    local v="$1" d=0 h=0 m=0 s=0
    case "$v" in
      *-*) d=${v%%-*}; v=${v#*-} ;;
    esac
    IFS=':' read -r h m s <<< "$v"
    echo $(( 10#${d:-0}*86400 + 10#${h:-0}*3600 + 10#${m:-0}*60 + 10#${s:-0} ))
  }
  if [ -n "$STATE" ]; then
    EL_SEC=$(to_sec "$(squeue -j "$JID" -h -o '%M' 2>/dev/null | head -1)")
    TL_SEC=$(to_sec "$(squeue -j "$JID" -h -o '%l' 2>/dev/null | head -1)")
  fi
fi

# ── 头一行：轮次 + 作业标签 ────────────────────────────────────
case "${STATE:-X}" in
  RUNNING)   ICON="✅ running" ;;
  PENDING)   ICON="⏳ pending" ;;
  COMPLETED) ICON="🏁 completed" ;;
  "")        ICON="⛔ 不在队列(已结束)" ;;
  *)         ICON="⛔ $STATE" ;;
esac
echo ""
echo "🌿 1-a  $RUN_TAG  ·  $ICON${JID:+ (job $JID)}  ·  $(date '+%m-%d %H:%M')"
echo "   $LOG"
# last_job 是「最后提交的作业」，跨轮次查看时墙钟会串。日志首步 >1 表示续训轮次。
FIRST=$(grep -a -oE "For[a-z]*d step: +[0-9]+" "$LOG" 2>/dev/null |
        grep -oE "[0-9]+" | sort -n | head -1)
if [ -n "${FIRST:-}" ] && [ "${FIRST:-0}" -gt 1 ]; then
  echo "   ⚠️ 本轮从 $FIRST 步续训；墙钟取自已提交作业，可能与日志轮次不符"
fi
echo ""

# ── 核心 6 行 ──────────────────────────────────────────────────
"$PY" "$MC/finesplat/stage1_quick_status.py" \
  --log "$LOG" \
  --curve "$EVAL_OUT/curve.json" \
  --ckpt-dir "$CK" \
  --target "$TARGET" \
  --elapsed-sec "$EL_SEC" \
  --time-limit-sec "$TL_SEC"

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

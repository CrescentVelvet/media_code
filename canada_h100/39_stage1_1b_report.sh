#!/bin/bash
# 39 号：一眼看 1-b 训练进度（只读，不占 GPU，随时可跑）
#
#   bash 39_stage1_1b_report.sh                 # 自动挑最近的 1b 日志
#   RUN_TAG=1b_formal bash 39_stage1_1b_report.sh
#   LOG=/path/to/x.log bash 39_stage1_1b_report.sh
#   VERBOSE=1 bash 39_stage1_1b_report.sh       # 追加 ckpt 清单 / 分段曲线 / 评测全表
#
# 与 36 号（1-a）的差别：
#   - 目标步数 85000（1-c 衔接点），不是 120000；cosine horizon 仍是 120000，
#     所以还要报「距 85K 衔接点还剩多少」与「85K ckpt 是否已落盘」。
#   - ckpt 目录 / 评测输出目录 / last_job 文件都换成 1-b 的（不能混用 1-a 的，
#     否则会把 1-a 的 25 个 ckpt 当成 1-b 的进度，或把 1-a 的曲线当 1-b 的曲线）。
#   - 额外断言 1-b 特有语义：起点必须是 1-a 120K（不是从零）、resume 日志里
#     **不应**出现 optimizer 恢复（跨阶段 reset）。
set -u
BASE=/data/sata/00950754/stage1_formal
LOGS=$BASE/logs
CK=$BASE/ckpt_1b
EVAL_OUT=/data/sata/00950754/ctx_fit_1b
PY=/data/00950754/envs/finesplat/bin/python
MC=/data/00950754/code/media_code
TARGET=85000          # 1-c 衔接点；不是训练 horizon
HORIZON=120000

if [ -n "${LOG:-}" ]; then
  RUN_TAG="${RUN_TAG:-$(basename "$LOG" .log)}"
elif [ -n "${RUN_TAG:-}" ]; then
  LOG=$LOGS/$RUN_TAG.log
else
  # ⚠️ slurm 停用后 1-b 在裸跑，日志落在 direct-<jobid>/train.log，
  #    不在 1b*.log 的 glob 里。只扫 1b*.log 会永远选中那个已经死掉的
  #    1b_formal.log（mtime 冻结在作业被杀的 22:03），进度条因此纹丝不动。
  #    两处都要扫，按 mtime 取最新。
  LOG=$(ls -1t "$LOGS"/1b*.log "$LOGS"/direct-*/train.log 2>/dev/null | head -1)
  case "$(basename "$(dirname "${LOG:-}")")" in
    direct-*) RUN_TAG=$(basename "$(dirname "$LOG")") ;;
    *)        RUN_TAG=$(basename "${LOG:-unknown}" .log) ;;
  esac
fi

if [ -z "${LOG:-}" ] || [ ! -f "$LOG" ]; then
  echo "❌ 没有 1-b 日志 ${LOG:-（空）}"
  echo "   可用："
  ls -1t "$LOGS"/1b*.log "$LOGS"/direct-*/train.log 2>/dev/null | sed 's/^/     /'
  exit 1
fi

# 日志新鲜度：一眼判断是"训练在写"还是"读到死文件"
LOG_AGE=$(( $(date +%s) - $(stat -c %Y "$LOG" 2>/dev/null || echo 0) ))

JID=$(cat "$BASE/last_job_1b" 2>/dev/null | tr -d '[:space:]')
EL_SEC=0; TL_SEC=0; STATE=""; SLURM_DOWN=0
# slurm 停了 squeue 必然失败（resolve_ctls_from_dns_srv）。先探一次，
# 免得把"查不到"当成"作业已死"，也免得每行都刷一堆 slurm 报错。
if ! squeue --version >/dev/null 2>&1; then
  SLURM_DOWN=1
fi
if [ -n "$JID" ] && [ "$SLURM_DOWN" = "0" ]; then
  STATE=$(squeue -j "$JID" -h -o "%T" 2>/dev/null | head -1)
  to_sec() {
    # squeue %M 的格式是 [days-][hours:]minutes:seconds —— **不足 1 小时时只有两段**
    # （如 "5:35" = 5 分 35 秒）。按字段个数判断，不能一律当 h:m:s。
    # 早前一律当 h:m:s，把 5 分 35 秒算成 5 小时 35 分，ETA 从 100h 膨胀到 280 天。
    local v="$1" d=0
    case "$v" in *-*) d=${v%%-*}; v=${v#*-} ;; esac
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

# slurm 停用时 squeue 必然返回空，不能据此判"作业已死"。
# 改判真实训练进程（裸跑时进程才是唯一真相），并用日志新鲜度兜底。
if [ "$SLURM_DOWN" = "1" ]; then
  NPROC=$(pgrep -u "$(id -u)" -fc "train_stage3.py --config .*1b" 2>/dev/null || echo 0)
  if [ "${NPROC:-0}" -ge 1 ] && [ "$LOG_AGE" -lt 900 ]; then
    STATE="RUNNING"
    # ⚠️ 不要用日志 mtime 当"已跑时长"——mtime 是"最后一次写入"，几乎等于 now，
    #    传进去会让 eff=墙钟/步数≈0，ETA 直接算出"0m"。裸跑拿不到作业真实
    #    起始时刻，索性留 0，让 quick_status 回退到 Iter Time 中位步速估 ETA。
    EL_SEC=0
  else
    STATE="DONE"
  fi
fi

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
  RUNNING)   if [ "$SLURM_DOWN" = "1" ]; then
               ICON="${CG}✅ running${CR}(裸跑/无队列)"
             else
               ICON="${CG}✅ running${CR}"
             fi ;;
  PENDING)   ICON="${CY}⏳ pending${CR}" ;;
  COMPLETED) ICON="${CG}🏁 completed${CR}" ;;
  DONE)      ICON="⛔ 进程已退出" ;;
  "")        ICON="⛔ 不在队列(已结束)" ;;
  *)         ICON="⛔ $STATE" ;;
esac

# 日志新鲜度：>15 分钟没写 = 训练可能已停，别对着死文件读进度
if [ "$LOG_AGE" -lt 300 ]; then
  FRESH="${CG}日志 ${LOG_AGE}s 前写入${CR}"
elif [ "$LOG_AGE" -lt 900 ]; then
  FRESH="${CY}⚠️ 日志 ${LOG_AGE}s 未更新${CR}"
else
  FRESH="${CY}⚠️ 日志已 ${LOG_AGE}s（$(( LOG_AGE / 60 ))min）未更新，训练可能已停${CR}"
fi

echo ""
printf '%b\n' "${CB}🌿 FineSplat 1-b${CR}  ${CB}$RUN_TAG${CR}  ·  $ICON  ·  $(date '+%m-%d %H:%M')"
printf '%b\n' "${CGY}   $LOG${CR}"
printf '%b\n' "   $FRESH"
printf '%b\n' "${CGY}   目标 ${TARGET} 步（1-c 衔接点）· cosine horizon ${HORIZON}${CR}"

# ── 1-b 特有断言：起点与 reset 语义 ──────────────────────────
FIRST=$(grep -a -oE "For[a-z]*d step: +[0-9]+" "$LOG" 2>/dev/null |
        grep -oE "[0-9]+" | sort -n | head -1)
CONV=$(grep -a -c "Converted pretrained gaussian_decoder.1.weight" "$LOG" 2>/dev/null || echo 0)
RESUME_OPT=$(grep -a -c "Resumed optimizer and lr_scheduler from" "$LOG" 2>/dev/null || echo 0)
# 8 卡 DDP 下每个 rank 都会打日志，grep -c 可能返回多行（每 rank 一行），
# 取首个即可；否则 `[ "$X" -eq 0 ]` 会报 "integer expression expected"。
CONV=${CONV%%$'\n'*}
RESUME_OPT=${RESUME_OPT%%$'\n'*}
CONV=${CONV:-0}
RESUME_OPT=${RESUME_OPT:-0}
# 首步 > 1 = 这份日志是「本阶段中途续训」（如从 1-b 自己的 55K 接着跑），
# 不是 1-a→1-b 的跨阶段起步。此时「头转换未触发 + optimizer 被恢复」
# 都是**正常且必须的**，不能报警。只有首步≈1（真·跨阶段起步）才该查。
MID_RESUME=0
if [ -n "${FIRST:-}" ] && [ "${FIRST:-0}" -gt 1 ]; then
  MID_RESUME=1
fi
echo ""
echo "── 1-b 语义自检 ────────────────────────────────────"
if [ "$MID_RESUME" = "1" ]; then
  printf '  %b\n' "${CGY}ℹ️ 本阶段中途续训${CR}（首步 $FIRST）——跨阶段断言不适用"
  printf '    头转换=%s · optimizer 恢复=%s（续训时均应如此，非异常）\n' \
    "$([ "$CONV" -ge 1 ] && echo 已触发 || echo 未触发)" \
    "$([ "$RESUME_OPT" -ge 1 ] && echo 有 || echo 无)"
else
  if [ "${CONV:-0}" -ge 1 ]; then
    printf '  %b\n' "${CG}✅ 头转换已触发${CR}（1-a 224 行 → 1-b 92 行，SH0→SH1）"
  else
    printf '  %b\n' "${CY}⚠️ 未见到头转换日志${CR}——跨阶段起步应有，需检查"
  fi
  if [ "${RESUME_OPT:-0}" -eq 0 ]; then
    printf '  %b\n' "${CG}✅ 无 optimizer 恢复${CR}（跨阶段 reset_training_state=true，只取权重）"
  else
    printf '  %b\n' "${CY}⚠️ 出现 optimizer 恢复日志 ${RESUME_OPT} 次${CR}——跨阶段不应继承 1-a 训练状态，需核查"
  fi
  if [ -n "${FIRST:-}" ]; then
    echo "  首步 = $FIRST（应从 1 起步；若 ≈120001 说明误接了 1-a 的步数）"
  fi
fi

# ── 主状态（复用 36 号同一套渲染，保证两份报告口径一致）────────
"$PY" "$MC/finesplat/stage1_quick_status.py" \
  --log "$LOG" \
  --curve "$EVAL_OUT/curve.json" \
  --ckpt-dir "$CK" \
  --ckpt-every 5000 \
  --target "$TARGET" \
  --elapsed-sec "$EL_SEC" \
  --time-limit-sec "$TL_SEC" \
  --color "${COLOR:-auto}"

# ── 85K 衔接点专项 ───────────────────────────────────────────
echo ""
echo "── 1-c 衔接点（85K）────────────────────────────────"
if [ -f "$CK/ckpt_0000000000085000.pt" ]; then
  SZ=$(du -h "$CK/ckpt_0000000000085000.pt" | cut -f1)
  printf '  %b\n' "${CG}✅ ckpt_0000000000085000.pt 已落盘${CR}（$SZ）"
else
  printf '  %b\n' "${CY}⏳ 85K ckpt 尚未生成${CR}"
fi
if [ -f "$BASE/run_status_1b.txt" ]; then
  echo "  上次收尾: $(cat "$BASE/run_status_1b.txt")"
fi

# ── 明细 ─────────────────────────────────────────────────────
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
  echo "评测全表（ctx_fit_1b）:"
  "$PY" "$MC/finesplat/stage1_eval_summary.py" "$EVAL_OUT/curve.json" 2>/dev/null
  echo ""
  echo "watchdog 最近输出:"
  tail -12 "$LOGS/eval_watch_1b.log" 2>/dev/null | sed 's/^/  /'
fi
echo ""

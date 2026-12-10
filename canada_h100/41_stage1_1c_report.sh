#!/bin/bash
# 41 号：一眼看 1-c 训练进度（只读，不占 GPU，随时可跑）
#
#   bash 41_stage1_1c_report.sh                 # 自动挑最新的 1c 日志
#   RUN_TAG=direct-xxxxx bash 41_stage1_1c_report.sh
#   LOG=/path/to/x.log bash 41_stage1_1c_report.sh
#   VERBOSE=1 bash 41_stage1_1c_report.sh       # 追加 ckpt 清单 / 分段曲线
#   WATCH=1   bash 41_stage1_1c_report.sh       # 每 60s 刷新（roughly看门狗）
#
# 与 39 号（1-b）的差别 —— 这几处不处理就会读出错误数字：
#
#   ① 日志格式不同（不是同一套 trainer）
#      1-b: MVP 仓 train_stage3.py → "Forwad step: 1234"（官方拼写错误）
#                                   + "Iter Time: 2.34s"（大写 T，同行）
#      1-c: 2Xplat 仓 src.commands.train → "Forward step:   1234"（拼写正确）
#                                   + "Iter time: " 在**行尾换行**，秒数在**下一行**
#      所以直接喂 quick_status 会「步数读得到、步速读不到」，
#      而步速一缺，ETA 就退化。本脚本先把日志规范化到临时文件再解析。
#
#   ② 阶段语义完全不同（不能套 1-b 的断言）
#      1-b: 从 1-a 120K 续训、cosine horizon 120000、stop_steps=85000
#      1-c: **跑满 5000 就结束**（官方 train_steps=5000，没有 stop_steps），
#           lr=2e-5（1-a/1-b 是 2e-4），每 1000 步存一次（共 5 份）。
#      起点断言也不同：应是「清了 optimizer 的跨阶段起步」（reset_training_state=true），
#      并且要能看到 DA3 + 1-b 外观权重双加载。
#
#   ③ ckpt 巨大：**每份 23.5GB**（1-b 才 4.97GB）。单次落盘会明显卡住训练，
#      所以 ETA 不能只看 Iter time，必须用「进程真实墙钟 / 已推进步数」校准。
#      1-c 只有 5 份 ckpt，用 ckpt 落盘时刻反推步速最准。
#
#   ④ 评测链路不存在（重要）
#      50/51 号评测栈是 **MVP 专用**，构造不出 1-c 的 TwoExpertModel，
#      所以 1-c **没有 curve.json**。report 里不能像 39 号那样读 ctx_fit_1c，
#      否则永远显示「还没有评测」，让人误以为评测挂了。
set -u

BASE=/data/sata/00950754/stage1_formal
LOGS=$BASE/logs
CK=$BASE/ckpt_1c
EVAL_OUT=/data/sata/00950754/ctx_fit_1c
PY=/data/00950754/envs/finesplat/bin/python
MC=/data/00950754/code/media_code
TARGET=5000            # 1-c 官方全部步数，跑满即结束（不是衔接点）
CKPT_EVERY=1000        # 每 1000 步存一次，共 5 份
CKPT_GB=23.5           # 每份约 23.5GB，用于磁盘占用提示

# ── 定位日志：1c 可能在 logs/1c*.log，也可能是裸跑的 direct-*/train.log ──
if [ -n "${LOG:-}" ]; then
  RUN_TAG="${RUN_TAG:-$(basename "$LOG" .log)}"
elif [ -n "${RUN_TAG:-}" ]; then
  LOG=$LOGS/$RUN_TAG.log
else
  # ⚠️ 只扫 1c*.log 会漏掉裸跑/别的落点；两处都扫，按 mtime 取最新。
  #    1-b 时就因为只扫 1b*.log，一直读着已死作业的旧日志，进度条纹丝不动。
  LOG=$(ls -1t "$LOGS"/1c*.log "$LOGS"/direct-*/train.log 2>/dev/null | head -1)
  case "$(basename "$(dirname "${LOG:-}")")" in
    direct-*) RUN_TAG=$(basename "$(dirname "$LOG")") ;;
    *)        RUN_TAG=$(basename "${LOG:-unknown}" .log) ;;
  esac
fi

if [ -z "${LOG:-}" ] || [ ! -f "$LOG" ]; then
  echo "❌ 没有 1-c 日志 ${LOG:-（空）}"
  echo "   可用："
  ls -1t "$LOGS"/1c*.log "$LOGS"/direct-*/train.log 2>/dev/null | sed 's/^/     /'
  exit 1
fi

LOG_AGE=$(( $(date +%s) - $(stat -c %Y "$LOG" 2>/dev/null || echo 0) ))

# ── 进程存活：slurm 停用，进程是唯一真相（不查 squeue） ──
# 1-c 是 2Xplat 的 `-m src.commands.train`，与 1-a/1-b 的 train_stage3.py 不同，
# 判活必须用 1-c 自己的特征串，否则恒为 0 会误判「已退出」。
NPROC=$(pgrep -u "$(id -u)" -fc "src\.commands\.train" 2>/dev/null || echo 0)
NPROC=${NPROC:-0}

# 裸跑/直接启动拿不到作业起始时刻，改用**训练主进程的 etime**（最权威的墙钟基准）。
# ⚠️ 但 etime 把「启动开销」也算进去了：权重断言、DA3 5.4GB safetensors 读盘、
#    NCCL 初始化、data worker 起泡，实测约 3.5–4 分钟才出第 1 步。
#    若直接拿 etime/步数 当有效步速，100 步时会把 5.23s 高估到 6.5s 以上，
#    ETA 虚长近 1 小时。所以先扣掉「首步之前」的那段，再算有效步速。
ETIME_SEC=0
if [ "$NPROC" -ge 1 ]; then
  # ⚠️ 必须 ps -ww：默认 cmd 会按终端宽度截断，截断后 grep 看不到
  #    "torch.distributed.run"，于是取到外层 wrapper 的 etime（比训练进程大 59s），
  #    步速与 ETA 一起偏掉。1-c 实测 wrapper 672s / worker 613s。
  RAW=$(ps -u "$(id -u)" -ww -o etimes=,cmd= 2>/dev/null |
        grep "src\.commands\.train" | grep -v "torch\.distributed\.run" |
        sort -n | tail -1 | awk '{print $1}')
  [ -n "${RAW:-}" ] && ETIME_SEC=${RAW:-0}
fi
# WARMUP_SEC：第 1 步之前的固定开销（权重断言 / DA3 5.4GB 读盘 / NCCL / dataloader 起泡）。
# 实测标定：24 号冒烟 200 步墙钟 1128s，扣 200×5.23=1046s → 余 **82s**；
#           本次 100 步墙钟 613s，扣 100×5.23=523s → 余 **90s**。
# 取 90s。若按 210s 猜，净时长会被多减 120s，100 步时步速算成 4.03s，
# 剩余 4900 步的 ETA 从 7.1h 虚报成 6.3h（乐观近 1 小时）。
WARMUP_SEC="${WARMUP_SEC:-90}"

STATE="DONE"
if [ "$NPROC" -ge 1 ] && [ "$LOG_AGE" -lt 900 ]; then
  STATE="RUNNING"
elif [ "$NPROC" -ge 1 ]; then
  STATE="STALL"      # 进程在但日志不写了 → 卡住（存盘 / NCCL hang / OOM 重试）
fi

# ⚠️ 交叉校验：进程存活是「全局 uid」口径，而日志是「你指定的那份」。
#    指定一个旧日志/空文件时，上面的判断会给出 ✅ running —— 假的，会让人以为
#    训练正常。所以再核一次：若这份日志**根本没解析出 step**，直接判死，
#    不要拿别的运行（或空文件）冒充这份日志的进度。
FIRST_STEP_CHK=$(grep -a -oE "For[a-z]*d step: +[0-9]+" "$LOG" 2>/dev/null |
                 grep -oE "[0-9]+" | sort -n | head -1)
if [ -z "${FIRST_STEP_CHK:-}" ]; then
  STATE="NOSTEP"
fi

# ── 收尾标记（40 号会写 run_status_1c.txt + FORMAL_1C_DONE/FAILED） ──
STATUS_TXT=$(cat "$BASE/run_status_1c.txt" 2>/dev/null | tr -d '\r')
if grep -aq "FORMAL_1C_DONE" "$LOG" 2>/dev/null; then
  STATE="COMPLETED"
elif grep -aq "FORMAL_1C_FAILED" "$LOG" 2>/dev/null; then
  STATE="FAILED"
fi

# ── 颜色 ──
case "${COLOR:-auto}" in
  always) WANT_COLOR=1 ;;
  never)  WANT_COLOR=0 ;;
  *)      { [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; } && WANT_COLOR=1 || WANT_COLOR=0 ;;
esac
if [ "$WANT_COLOR" = "1" ]; then
  CB="\033[1m"; CG="\033[32m"; CY="\033[33m"; CGY="\033[90m"; CR="\033[0m"; CRD="\033[31m"
else
  CB=""; CG=""; CY=""; CGY=""; CR=""; CRD=""
fi
case "$STATE" in
  RUNNING)   ICON="${CG}✅ running${CR}(无队列/裸跑)" ;;
  STALL)     ICON="${CRD}🔴 进程在但日志停写${CR}" ;;
  COMPLETED) ICON="${CG}🏁 completed${CR}" ;;
  FAILED)    ICON="${CRD}❌ failed${CR}" ;;
  NOSTEP)    ICON="${CRD}❌ 这份日志没有 step 记录${CR}" ;;
  *)         ICON="⛔ 进程已退出" ;;
esac

if [ "$LOG_AGE" -lt 300 ]; then
  FRESH="${CG}日志 ${LOG_AGE}s 前写入${CR}"
elif [ "$LOG_AGE" -lt 900 ]; then
  FRESH="${CY}⚠️ 日志 ${LOG_AGE}s 未更新${CR}"
else
  FRESH="${CY}⚠️ 日志已 ${LOG_AGE}s（$(( LOG_AGE / 60 ))min）未更新${CR}"
fi

echo ""
printf '%b\n' "${CB}🌿 FineSplat 1-c${CR}  ${CB}$RUN_TAG${CR}  ·  $ICON  ·  $(date '+%m-%d %H:%M')"
printf '%b\n' "${CGY}   $LOG${CR}"
printf '%b\n' "   $FRESH"
printf '%b\n' "${CGY}   目标 ${TARGET} 步（跑满即结束，不是衔接点）· 每 ${CKPT_EVERY} 步存 ckpt（共 $(( TARGET / CKPT_EVERY )) 份 × ~${CKPT_GB}GB）${CR}"

# ── 日志规范化：把 1-c 的「行尾换行 + 小写 t」修成 quick_status 能读的形状 ──
# 只做定向替换，不改语义：
#   "Iter time: " 在行尾 → 拼上下一行的 "5.24s"（1-c 特有的折行）
#   "Iter time:"        → "Iter Time:"               （大小写归一）
# 写进临时文件而不是原地改日志（报告脚本必须只读）。
NORM=$(mktemp /tmp/1c_norm.XXXXXX.log)
trap 'rm -f "$NORM"' EXIT
sed -e 's/Iter time: *$/Iter time: __JOIN__/' "$LOG" \
  | sed -e '/__JOIN__$/{N;s/__JOIN__\n */__JOIN__/;}' \
        -e 's/__JOIN__//' \
        -e 's/Iter time:/Iter Time:/g' > "$NORM" 2>/dev/null
[ -s "$NORM" ] || cp "$LOG" "$NORM"

# ── 1-c 语义自检 ─────────────────────────────────────
DA3=$(grep -ac "Loaded DA3 pose regressor" "$LOG" 2>/dev/null | head -1)
APP=$(grep -ac "Loaded MVP appearance weights" "$LOG" 2>/dev/null | head -1)
RESUME_OPT=$(grep -ac "Resumed optimizer and lr_scheduler from" "$LOG" 2>/dev/null | head -1)
# 8 卡 DDP 每 rank 各打一次，grep -c 可能多行，取首行防 integer expression expected
DA3=${DA3%%$'\n'*}; DA3=${DA3:-0}
APP=${APP%%$'\n'*}; APP=${APP:-0}
RESUME_OPT=${RESUME_OPT%%$'\n'*}; RESUME_OPT=${RESUME_OPT:-0}

echo ""
echo "── 1-c 语义自检 ────────────────────────────────────"
if [ "${DA3:-0}" -ge 1 ] && [ "${APP:-0}" -ge 1 ]; then
  printf '  %b\n' "${CG}✅ 双专家权重均已加载${CR}（DA3-Giant 几何 + 1-b 85K 外观）"
elif [ "${DA3:-0}" -ge 1 ]; then
  printf '  %b\n' "${CY}⚠️ 只见 DA3 加载，未见 1-b 外观权重${CR}——检查 mvp_weights_path"
elif [ "${APP:-0}" -ge 1 ]; then
  printf '  %b\n' "${CY}⚠️ 只见外观权重，未见 DA3${CR}——检查 da_model_weights_path"
else
  printf '  %b\n' "${CY}⚠️ 未见任何专家权重加载日志${CR}——可能还停在启动阶段"
fi
if [ "${RESUME_OPT:-0}" -eq 0 ]; then
  printf '  %b\n' "${CG}✅ 无 optimizer 恢复${CR}（跨阶段 reset_training_state=true，只取 1-b 权重）"
else
  printf '  %b\n' "${CRD}🔴 出现 optimizer 恢复日志 ${RESUME_OPT} 次${CR}——1-b 是 MVP 格式，键集合不兼容，需核查"
fi

# ── 主状态（复用 36/39 号同一套渲染，保证口径一致）─────────────
# 注意：1-c **没有 curve.json**（评测栈不支持 TwoExpertModel），故传 --no-eval，
# 让 quick_status 整段跳过评测，而不是每期都刷「还没有 curve.json」。
# --elapsed-sec 的口径选择（1-c 特有，与 1-a/1-b 不同）：
# quick_status 用 eff = 墙钟/步数 算 ETA，这对跑满几万步的 1-a/1-b 没问题
# （启动开销被摊薄到可忽略）；但 1-c **只有 5000 步**，启动开销（~90s）在前
# 1000 步内占比可观，且随步数增长持续漂移：
#     120 步时 eff=5.53s（warmup=90），2500 步时会自动收敛到 ~5.27s。
# 于是早期 ETA 会在 7.1h↔7.5h 之间摆动，看的人以为是训练变慢。
# 结论：1-c 早期**只信 iter 中位步速 5.23s**（实测 105 点，跨两次独立运行一致），
# 不让 1-c 传 --elapsed-sec 去扰动 ETA；"已跑时长"单独打印，不参与 ETA。
# 需要看有效步速时用 NEFF=1 打开。
if [ "${NEFF:-0}" != "0" ]; then
  NET_SEC=$ETIME_SEC
  if [ "$NET_SEC" -gt "$WARMUP_SEC" ]; then
    NET_SEC=$(( NET_SEC - WARMUP_SEC ))
  elif [ "$NET_SEC" -gt 0 ]; then
    NET_SEC=0
  fi
else
  NET_SEC=0
fi
if [ "$ETIME_SEC" -gt 0 ]; then
  printf '%b\n' "${CGY}   进程已运行 $(( ETIME_SEC / 60 ))m（不参与 ETA：1-c 仅 5K 步，启动开销占比大，早期一律用 iter 中位步速）${CR}"
fi

"$PY" "$MC/finesplat/stage1_quick_status.py" \
  --log "$NORM" \
  --no-eval \
  --ckpt-dir "$CK" \
  --ckpt-every "$CKPT_EVERY" \
  --target "$TARGET" \
  --elapsed-sec "$NET_SEC" \
  --trend-width 200 \
  --color "${COLOR:-auto}"

# ── 5K 收尾专项 ──────────────────────────────────────────────
echo ""
echo "── 1-c 收尾（5K）──────────────────────────────────"
FIN=$CK/ckpt_0000000000005000.pt
if [ -f "$FIN" ]; then
  SZ=$(du -h "$FIN" | cut -f1)
  printf '  %b\n' "${CG}✅ ckpt_0000000000005000.pt 已落盘${CR}（$SZ）——1-c 跑满"
else
  printf '  %b\n' "${CY}⏳ 5K ckpt 尚未生成${CR}（1-c 未跑完）"
fi
NCK=$(ls "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
printf '  ckpt 已落盘 %s / %s 份\n' "$NCK" "$(( TARGET / CKPT_EVERY ))"
if [ -n "${STATUS_TXT:-}" ]; then
  echo "  上次收尾: $STATUS_TXT"
fi
# 评测能力：明确告知"没有评测"是能力缺失，不是还没跑到
if grep -aq "TwoExpertModel" "$MC/finesplat/50_eval_context_fit.py" 2>/dev/null; then
  printf '  %b\n' "${CG}评测栈支持 TwoExpertModel${CR}"
else
  printf '  %b\n' "${CGY}ℹ️ 无自动评测（预期）${CR}：50/51 号是 MVP 专用栈，评测 1-c 需用 2Xplat 官方入口人工跑"
fi

# ── 明细 ─────────────────────────────────────────────────────
if [ "${VERBOSE:-0}" != "0" ]; then
  echo ""
  echo "── 明细 ──────────────────────────────────────────"
  echo "ckpt（每份 ~${CKPT_GB}GB）:"
  ls -lh --time-style=+%m-%d_%H:%M "$CK"/ckpt_*.pt 2>/dev/null |
    sed "s#$CK/##" | awk '{printf "  %-30s %6s  %s\n", $NF, $5, $6}'
  [ "$NCK" = "0" ] && echo "  （还没有，首个 ckpt 在 ${CKPT_EVERY} 步）"
  echo ""
  echo "训练曲线（每 500 步均值）:"
  "$PY" "$MC/finesplat/stage1_curve.py" "$NORM" --csv "$BASE/curve_1c_${RUN_TAG}.csv" \
    --step-window 500 2>/dev/null | sed -n '/步区间/,$p'
  echo ""
  echo "GPU:"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total \
    --format=csv,noheader | sed 's/^/  /'
  echo ""
  echo "launcher 最近输出（40 号前检/收尾）:"
  tail -8 "$LOGS/40_launcher.out" 2>/dev/null | sed 's/^/  /'
fi

# ── 看门狗模式 ───────────────────────────────────────────────
if [ "${WATCH:-0}" != "0" ]; then
  echo ""
  printf '%b\n' "${CGY}WATCH=1：每 ${WATCH_INTERVAL:-60}s 刷新，Ctrl-C 退出${CR}"
  sleep "${WATCH_INTERVAL:-60}"
  # ⚠️ `exec "$0"` 会丢掉所有环境变量：WATCH 变回默认 0，刷新一次就退，
  #    看起来像"看门狗自己停了"。必须把关键变量显式带回去。
  WATCH="$WATCH" WATCH_INTERVAL="${WATCH_INTERVAL:-60}" NEFF="${NEFF:-0}" \
  COLOR="${COLOR:-auto}" VERBOSE="${VERBOSE:-0}" LOG="$LOG" RUN_TAG="$RUN_TAG" \
    exec "$0"
fi

echo ""

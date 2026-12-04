#!/bin/bash
# 36 号：一键看 1-a 训练效果（只读，不占 GPU，可随时跑）
#
#   bash 36_stage1_1a_report.sh                 # 自动挑最近写入的 1a 日志
#   RUN_TAG=1a_r2 bash 36_stage1_1a_report.sh   # 指定轮次
#   LOG=/path/to/x.log bash 36_stage1_1a_report.sh
#
# 输出：作业状态 / 进度 / 步速 / ckpt 清单 / 训练曲线 / 评测曲线 / 判读，
#       并判断「健康在跑 / 自然结束 / 被时限杀掉」。
# 为什么带 emoji：终端里扫一眼用，✅/⚠️/❌ 先看颜色再看数字；纯 UTF-8，重定向无害。
#
# 【2026-12-04 修复】此前本脚本硬编码 LOG=logs/1a_formal.log，R2 跑着时仍报 R1 的
# 25,660 步，晨报串段。现改为按 RUN_TAG 或日志 mtime 自动选段，并在标题里显式打印
# 选中的日志，避免再误读。另修：NaN 正则误命中 info/inference、curve.csv 固定名
# 被多轮互相覆盖、判读文案硬编码 stop_steps=12000、曲线按「记录数」而不是「步数」分箱。
set -u
BASE=/data/sata/00950754/stage1_formal
LOGS=$BASE/logs
CK=$BASE/ckpt_1a
YAML=$BASE/yaml
EVAL_OUT=/data/sata/00950754/ctx_fit_all
PY=/data/00950754/envs/finesplat/bin/python
MC=/data/00950754/code/media_code
BAR="━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── 选日志：LOG 显式指定 > RUN_TAG > 目录内最新的 1a*.log ────────────
if [ -n "${LOG:-}" ]; then
  RUN_TAG="${RUN_TAG:-$(basename "$LOG" .log)}"
elif [ -n "${RUN_TAG:-}" ]; then
  LOG=$LOGS/$RUN_TAG.log
else
  # 不能直接 ls -t 取第一个：sbatch_*.out 也在同目录
  LOG=$(ls -1t "$LOGS"/1a*.log 2>/dev/null | head -1)
  RUN_TAG=$(basename "${LOG:-unknown}" .log)
fi

echo ""
echo "🚀 $BAR"
echo "🏋️  1-a 训练状态  ·  $(date '+%Y-%m-%d %H:%M:%S')"
echo "📄 轮次: $RUN_TAG"
echo "📄 日志: ${LOG:-（未找到）}"
echo "🚀 $BAR"

if [ -z "${LOG:-}" ] || [ ! -f "$LOG" ]; then
  echo "   ❌ 没有日志 ${LOG:-（空）}"
  echo "      可用的 1a 日志："
  ls -1t "$LOGS"/1a*.log 2>/dev/null | sed 's/^/        /'
  exit 1
fi

# ── 作业状态 ────────────────────────────────────────────────
echo ""
echo "🎯 作业"
# 两个坑：① 默认 NAME 列截断成 10 字符；② `squeue -u <user>` 在非 tty（ssh
# 非交互）下可能只回表头、丢掉运行行——必须用 `-j <jobid>` 精确查（曾据此误报
# "作业已结束"）。jobid 从 last_job 取（提交脚本写入）。
JID=$(cat "$BASE/last_job" 2>/dev/null | tr -d '[:space:]')
if [ -n "$JID" ]; then
  ST=$(squeue -j "$JID" -h -o "%T" 2>/dev/null | head -1)
  case "${ST:-X}" in
    RUNNING)   ICON="✅" ;;
    PENDING)   ICON="⏳" ;;
    COMPLETED) ICON="🏁" ;;
    *)         ICON="⛔" ;;
  esac
  echo "   $ICON job $JID 状态=${ST:-（不在队列，已结束）}"
  if [ -n "${ST:-}" ]; then
    # 时限与剩余：96h 自设保险，撞时限被杀是最贵的静默失败之一
    TL=$(squeue -j "$JID" -h -o "%l" 2>/dev/null | head -1)
    EL=$(squeue -j "$JID" -h -o "%M" 2>/dev/null | head -1)
    ET=$(squeue -j "$JID" -h -o "%e" 2>/dev/null | head -1)
    echo "   ⏱️  已跑 ${EL:-?} / 时限 ${TL:-?}   预计结束 ${ET:-?}"
  fi
else
  echo "   ⚠️  未记录 jobid（$BASE/last_job），跳过；看下面进度即可"
fi
echo "   ⚠️  last_job 是「最后提交的作业」，不保证就是本日志对应的那一轮；"
echo "      若 JID 与日志轮次不符，以日志步数为准。"
if [ -f "$BASE/run_status.txt" ]; then
  echo "   📋 run_status:"
  sed 's/^/      /' "$BASE/run_status.txt"
else
  echo "   📋 run_status.txt 尚不存在（作业未走到收尾核验段，属正常运行中）"
fi

# ── 进度与健康 ──────────────────────────────────────────────
echo ""
echo "📈 进度与健康"
# Forwad 是官方作者的拼写错误，别"修正"，否则匹配不到
LAST=$(grep -a -oE "For[a-z]*d step: +[0-9]+" "$LOG" | grep -oE "[0-9]+" | sort -n | tail -1)
SAVED=$(grep -a -oE "Saved checkpoint at step [0-9]+" "$LOG" | grep -oE "[0-9]+" | sort -n | tail -1)
OOM=$(grep -acE 'CUDA out of memory' "$LOG")
# 只认「独立单词」的 nan/inf，避免 info / inference / infinite 误命中；
# 再补一条 trainer 的跳步分支（该分支会把 loss 静默置零，不查就会漏报）
NAN=$(grep -acE '(loss|Loss|total)[^a-zA-Z]{0,24}[^a-zA-Z](nan|NaN|inf|Inf)([^a-zA-Z]|$)' "$LOG")
SKIP=$(grep -ac 'NaN or Inf loss detected' "$LOG")

echo "   🔢 当前步 = ${LAST:-？}     💾 最近保存 = ${SAVED:-none}"
if [ "$OOM" -gt 0 ]; then
  echo "   ❌ OOM = $OOM 行  ← 本轮不可用，先修显存再谈续跑"
else
  echo "   ✅ OOM = 0"
fi
if [ "$NAN" -gt 0 ]; then
  echo "   ❌ NaN/Inf = $NAN 行  ← 本轮不可用，先修再做效果对比"
else
  echo "   ✅ NaN/Inf = 0"
fi
if [ "$SKIP" -gt 0 ]; then
  echo "   ⚠️  trainer 的「NaN or Inf loss detected」跳步 $SKIP 次"
  echo "       该分支把 loss 静默置零继续训，损失不可用；需查对应步"
else
  echo "   ✅ NaN 跳步分支 0 次"
fi
RS=$(grep -ac 'Resumed optimizer and lr_scheduler from' "$LOG")
echo "   🔁 resume 次数 = $RS（0 = 从零起，1 = 一次干净恢复）"

# ── ckpt 清单 ──────────────────────────────────────────────
echo ""
echo "💾 ckpt 清单"
# 只显示 basename：全路径 55 字符会把体积列挤到行尾，终端里对不齐
# --time-style 含空格，awk 列会错位，故用 sed 抹掉路径后按固定列取
if ls "$CK"/ckpt_*.pt >/dev/null 2>&1; then
  ls -lh --time-style=+%m-%d_%H:%M "$CK"/ckpt_*.pt |
    sed "s#$CK/##" |
    awk '{printf "   📦 %-30s %6s  %s\n", $NF, $5, $6}'
  echo "   ── 共 $(ls "$CK"/ckpt_*.pt | wc -l) 份"
else
  echo "   ⏳ 暂无（首份在 5000 步）"
fi

# ── 训练曲线 ────────────────────────────────────────────────
echo ""
echo "📉 训练曲线（按真实步数分箱，看 trend 而非逐点）"
# 必须用 --step-window：--window N 切的是 N 条日志记录，而日志 print_every=20、
# 头 100 步还是逐步打印，记录数≠步数，分段均值会被头段低分拉偏（已踩）。
CURVE_CSV="$BASE/curve_${RUN_TAG}.csv"
"$PY" "$MC/finesplat/stage1_curve.py" "$LOG" --csv "$CURVE_CSV" --step-window 5000

# ── 步速 ────────────────────────────────────────────────────
echo ""
echo "⏱️  步速与预算"
"$PY" - "$LOG" <<'PYEOF'
import re, sys
txt = open(sys.argv[1], errors="ignore").read()
it = [float(x) for x in re.findall(r"Iter Time:\s*([0-9.]+)s", txt)]
if it:
    s = sorted(it)
    print("   📐 Iter Time 中位 %.3fs  mean %.3fs  p90 %.3fs  (n=%d)"
          % (s[len(s) // 2], sum(s) / len(s), s[int(len(s) * 0.9)], len(s)))
    print("      标称 2.4s/step；120K 步 ≈ 80h。有效步速还要加存盘与评测抢占。")
else:
    print("   ⚠️  日志里没有 Iter Time，无法算步速")
PYEOF

# ── 评测曲线 ────────────────────────────────────────────────
echo ""
echo "🎯 评测曲线（monitor31 / 6v，EMA 权重）"
if [ -f "$EVAL_OUT/curve.json" ]; then
  "$PY" "$MC/finesplat/stage1_eval_summary.py" "$EVAL_OUT/curve.json"
  echo "   📁 明细: $EVAL_OUT/curve.json"
else
  echo "   ⏳ 还没有 $EVAL_OUT/curve.json（watchdog 首个 5K ckpt 才会产）"
fi

# ── watchdog ────────────────────────────────────────────────
echo ""
echo "🐕 watchdog 评测链"
WLOG=$LOGS/eval_watch.log
if [ -f "$WLOG" ]; then
  WOK=$(grep -ac 'EXIT_AGG=0' "$WLOG")
  WFAIL=$(grep -acE 'Traceback|ERROR|CUDA out of memory|EXIT_AGG=[1-9]' "$WLOG")
  WMT=$(date -r "$WLOG" '+%m-%d %H:%M' 2>/dev/null || echo '?')
  echo "   ✅ 成功轮次 EXIT_AGG=0: $WOK    最后写入 $WMT"
  if [ "$WFAIL" -gt 0 ]; then
    echo "   ❌ 失败/异常行: $WFAIL  ← 看 $WLOG"
  else
    echo "   ✅ 失败行 0"
  fi
else
  echo "   ⏳ 暂无 eval_watch.log"
fi

# ── 判读 ────────────────────────────────────────────────────
echo ""
echo "🧭 $BAR"
echo "🧭 判读指引"
echo "🧭 $BAR"
# 从 yaml 读真实 stop_steps / train_steps，别再写死
YS=$(grep -hoE "^\s*stop_steps:\s*[0-9]+" "$YAML"/*.yaml 2>/dev/null |
     grep -oE "[0-9]+" | sort -n | tail -1)
YT=$(grep -hoE "^\s*train_steps:\s*[0-9]+" "$YAML"/*.yaml 2>/dev/null |
     grep -oE "[0-9]+" | sort -n | tail -1)
echo ""
echo "  👀 看四件事，别只看最后一个 loss："
echo "     1️⃣  psnr / ctx 增益是否还在涨 —— 涨即「在学」；"
echo "     2️⃣  ctx 与 tgt 是否重合（|差| < 0.5dB）—— 脱钩说明拟合转移出问题了；"
echo "     3️⃣  末点相对峰值掉没掉 —— 掉 >0.5dB 要查，别当噪声；"
echo "     4️⃣  有无 OOM / NaN 行 —— 有则本轮不可用，必须先修。"
echo ""
echo "  📐 配置口径（来自 $YAML，仅供参考，可能是多轮混合）："
echo "     train_steps=${YT:-?}   stop_steps=${YS:-?}"
echo "     ⚠️ stop_steps 只控何时退出，不改 LR horizon（cosine 仍按 train_steps）。"
echo ""
echo "  ⚠️  【边界】本轮跑的是 1-a。官方全链是 210K（1-a 120K + 1-b 85K + 1-c 5K），"
echo "      1-a 只占 120/210 ≈ 57%，之后还有 1-b（gpp4/depth+offset/SH1）和 1-c。"
echo "      **1-a 步满 ≠ FineSplat 训练完成，权重不可当成品汇报。**"
echo ""
echo "  📌  ctx PSNR 是固定 31 场景 / 6 视角的拟合分，不是留出集泛化，"
echo "      不构成模型选型依据。"
echo ""

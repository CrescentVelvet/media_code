#!/bin/bash
# 36 号：明早一键看 1-a 训练效果（只读，不占 GPU，可随时跑）
#
#   bash 36_stage1_1a_report.sh
#
# 输出：进度/步速/曲线分段均值/ckpt 清单/是否踩到 OOM-NaN，并给出"该不该续跑"的判断依据。
#
# 为什么带 emoji：这份报告是在终端里扫一眼用的，✅/⚠️/❌ 让人先看颜色再看数字，
# 不用逐行读文本。emoji 对重定向到文件也没副作用（纯 UTF-8 字符）。
set -u
BASE=/data/sata/00950754/stage1_formal
LOG=$BASE/logs/1a_formal.log
PY=/data/00950754/envs/finesplat/bin/python
MC=/data/00950754/code/media_code

BAR="━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "🚀 $BAR"
echo "🏋️  1-a 正式长训状态  ·  $(date '+%Y-%m-%d %H:%M:%S')"
echo "🚀 $BAR"

# ── 作业状态 ────────────────────────────────────────────────
echo ""
echo "🎯 作业"
# 两个坑：① 默认 NAME 列截断成 10 字符；② `squeue -u <user>` 在非 tty（ssh
# 非交互）下可能只回表头、丢掉运行行——必须用 `-j <jobid>` 精确查（曾据此误报
# "作业已结束"）。这里从 run_status/last_job 取 jobid，取不到就直接说清楚。
JID=$(cat "$BASE/last_job" 2>/dev/null || true)
if [ -n "$JID" ]; then
  ST=$(squeue -j "$JID" -h -o "%T" 2>/dev/null | head -1)
  case "${ST:-X}" in
    RUNNING)   ICON="✅" ;;
    PENDING)   ICON="⏳" ;;
    COMPLETED) ICON="🏁" ;;
    *)         ICON="⛔" ;;
  esac
  echo "   $ICON job $JID 状态=${ST:-（不在队列，已结束）}"
else
  echo "   ⚠️  未记录 jobid，跳过；看下面进度即可"
fi
if [ -f "$BASE/run_status.txt" ]; then
  echo "   📋 run_status:"
  sed 's/^/      /' "$BASE/run_status.txt"
fi

# ── 进度与健康 ──────────────────────────────────────────────
echo ""
echo "📈 进度与健康"
if [ ! -f "$LOG" ]; then
  echo "   ❌ 没有日志 $LOG"
  exit 1
fi
LAST=$(grep -a -oE "For[a-z]*d step: +[0-9]+" "$LOG" | grep -oE "[0-9]+" | sort -n | tail -1)
SAVED=$(grep -a -oE "Saved checkpoint at step [0-9]+" "$LOG" | grep -oE "[0-9]+" | sort -n | tail -1)
OOM=$(grep -acE 'CUDA out of memory' "$LOG")
NAN=$(grep -acE '(loss|Loss|total).{0,24}(nan|NaN|inf|Inf)' "$LOG")

echo "   🔢 当前步 = ${LAST:-？}     💾 最近保存 = ${SAVED:-none}（官方每 5000 步）"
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

# ── ckpt 清单 ──────────────────────────────────────────────
echo ""
echo "💾 ckpt 清单（每份约 4.7GB）"
# 只显示 basename：全路径 55 字符会把体积列挤到行尾，终端里对不齐
if ls "$BASE"/ckpt_1a/ckpt_*.pt >/dev/null 2>&1; then
  ls -lh "$BASE"/ckpt_1a/ckpt_*.pt | awk '{printf "   📦 %-22s %s\n", $NF, $5}' |
    sed "s#$BASE/ckpt_1a/##"
  echo "   ── 共 $(ls "$BASE"/ckpt_1a/ckpt_*.pt | wc -l) 份"
else
  echo "   ⏳ 暂无（首份在 5000 步）"
fi

# ── 曲线 ────────────────────────────────────────────────────
echo ""
echo "📉 曲线（分段均值，看 trend 而非逐点）"
"$PY" "$MC/finesplat/stage1_curve.py" "$LOG" --csv "$BASE/curve.csv" --window 500

# ── 步速 ────────────────────────────────────────────────────
echo ""
echo "⏱️  步速与预算"
echo "   📐 2Xplat/1-a 实测 median 约 2.4s/step；官方 120K 步需约 80h"

# ── 判读 ────────────────────────────────────────────────────
echo ""
echo "🧭 $BAR"
echo "🧭 判读指引"
echo "🧭 $BAR"
cat <<'EOF'

  👀 看三件事，别只看最后一个 loss：

  1️⃣  loss 是否单调下降且 psnr 上升 —— 上升即「在学」；
  2️⃣  分段均值后段是否还在降 —— 若已平台，说明这步数下饱和，续跑收益看目标；
  3️⃣  有无 OOM / NaN 行 —— 有则本轮不可用，必须先修。

  ⚠️  注意：本轮 stop_steps=12000 是**墙钟截断**，不是训练配方缩水
      （train_steps=120000 / warmup=3000 / lr=2e-4 / 四桶 [6,12,24,32] 全为官方值）。

  📌  故 12000 步的权重**不等于**官方 1-a 成品，只能作为「在学且有产出」的证据；
      要做正式效果对比，需继续跑到 120K（约 80h）再进 1-b。

EOF

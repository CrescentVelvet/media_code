#!/bin/bash
# 36 号：明早一键看 1-a 训练效果（只读，不占 GPU，可随时跑）
#
#   bash 36_stage1_1a_report.sh
#
# 输出：进度/步速/曲线分段均值/ckpt 清单/是否踩到 OOM-NaN，并给出"该不该续跑"的判断依据。
set -u
BASE=/data/sata/00950754/stage1_formal
LOG=$BASE/logs/1a_formal.log
PY=/data/00950754/envs/finesplat/bin/python
MC=/data/00950754/code/media_code

echo "==================== 1-a 正式长训状态 $(date -Is) ===================="
echo "--- job ---"
# 两个坑：① 默认 NAME 列截断成 10 字符；② `squeue -u <user>` 在非 tty（ssh
# 非交互）下可能只回表头、丢掉运行行——必须用 `-j <jobid>` 精确查（曾据此误报
# "作业已结束"）。这里从 run_status/last_job 取 jobid，取不到就直接说清楚。
JID=$(cat "$BASE/last_job" 2>/dev/null || true)
if [ -n "$JID" ]; then
  ST=$(squeue -j "$JID" -h -o "%T" 2>/dev/null | head -1)
  echo "job $JID 状态=${ST:-（不在队列，已结束）}"
else
  echo "（未记录 jobid，跳过；看下面进度即可）"
fi
[ -f "$BASE/run_status.txt" ] && { echo "--- run_status ---"; cat "$BASE/run_status.txt"; }

echo ""
echo "--- 进度 ---"
if [ ! -f "$LOG" ]; then echo "❌ 没有日志 $LOG"; exit 1; fi
LAST=$(grep -a -oE "For[a-z]*d step: +[0-9]+" "$LOG" | grep -oE "[0-9]+" | sort -n | tail -1)
SAVED=$(grep -a -oE "Saved checkpoint at step [0-9]+" "$LOG" | grep -oE "[0-9]+" | sort -n | tail -1)
echo "当前/终步 = ${LAST:-？}   最近保存 = ${SAVED:-none}（官方每 5000 步）"
echo "OOM = $(grep -acE 'CUDA out of memory' "$LOG")   NaN/Inf 行 = $(grep -acE '(loss|Loss|total).{0,24}(nan|NaN|inf|Inf)' "$LOG")"

echo ""
echo "--- ckpt 清单（每份约 4.7GB）---"
ls -lh "$BASE"/ckpt_1a/ckpt_*.pt 2>/dev/null | awk '{print "  ", $9, $5}' || echo "  （暂无）"

echo ""
echo "--- 曲线（分段均值，看 trend 而非逐点）---"
"$PY" "$MC/finesplat/stage1_curve.py" "$LOG" --csv "$BASE/curve.csv" --window 500

echo ""
echo "--- 步速与预算 ---"
echo "（2Xplat/1-a 实测 median 约 2.4s/step；官方 120K 步需约 80h）"

echo ""
echo "==================== 判读指引 ===================="
cat <<'EOF'
看三件事，别只看最后一个 loss：
1) loss 是否单调下降且 psnr 上升 —— 上升即"在学"；
2) 分段均值后段是否还在降 —— 若已平台，说明这步数下饱和，续跑收益看目标；
3) 有无 OOM / NaN 行 —— 有则本轮不可用，必须先修。

注意：本轮 stop_steps=12000 是**墙钟截断**，不是训练配方缩水
（train_steps=120000 / warmup=3000 / lr=2e-4 / 四桶 [6,12,24,32] 全为官方值）。
故 12000 步的权重**不等于**官方 1-a 成品，只能作为"在学且有产出"的证据；
要做正式效果对比，需继续跑到 120K（约 80h）再进 1-b。
EOF

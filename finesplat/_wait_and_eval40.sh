#!/usr/bin/env bash
# 等 40K 精简 ckpt 落盘完成 → 校验大小 → 6v 全量评测 → ctx 扫描
# 幂等：已完成的步骤自动跳过，可重复执行。
set -o pipefail
MC=/mnt/c/code/media_code
CKPT_DIR=/home/velvet/ckpt/stage1_1a_ema
OB=/home/velvet/output/stage1_eval_local
S=40000
NAME=$(printf "ckpt_%016d_ema.pt" "$S")
F="$CKPT_DIR/$NAME"
EXPECT=1531859806

# 1) 等下载完成：文件存在且大小精确等于预期
for i in $(seq 1 240); do
  if [ -f "$F" ] && [ "$(stat -c%s "$F" 2>/dev/null)" = "$EXPECT" ]; then
    echo "[$(date +%H:%M:%S)] 40K 已就位 ($(stat -c%s "$F") bytes)"
    break
  fi
  sleep 30
done

if [ ! -f "$F" ] || [ "$(stat -c%s "$F" 2>/dev/null)" != "$EXPECT" ]; then
  echo "❌ 40K 未在等待窗口内完成，当前分区："
  du -sh "$CKPT_DIR/.part_$NAME" 2>/dev/null
  exit 1
fi

# 2) 6v 全量评测
if ls "$OB/6v/ckpt_${S}_ema"/run_*/report.json >/dev/null 2>&1; then
  echo "SKIP 6v 已有报告"
else
  echo "===== 6v eval $S ====="
  CKPT="$F" LABEL="ckpt_${S}_ema" bash "$MC/finesplat/55_eval_local_31.sh" > "/tmp/e6v_$S.log" 2>&1
  echo "  EXIT=$?"
  grep -aE "PSNR   mean|flat baseline|near-flat" "/tmp/e6v_$S.log" | tail -3
fi

# 3) ctx 扫描
if [ -f "$OB/ctxscan/ckpt_${S}_ema/summary.json" ]; then
  echo "SKIP ctx 已有 summary"
else
  echo "===== ctx scan $S ====="
  bash "$MC/finesplat/_run_ctxscan.sh" "$NAME" "ckpt_${S}_ema" 0 "2,4,6" > "/tmp/ectx_$S.log" 2>&1
  echo "  EXIT=$?"
  grep -aE "PSNR mean|ctx[0-9] .* dB" "/tmp/ectx_$S.log" | tail -5
fi

echo ALL_DONE_40K

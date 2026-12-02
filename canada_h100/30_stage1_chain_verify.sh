#!/bin/bash
# 30 号：Stage-1 三段串联核验（24 号作业产物）
#   核对：yaml 步数/衔接口径、日志加载记录、ckpt 时间戳顺序、ckpt 参数与步号、失败痕迹。
#   判据刻意不只信 rc=0——串联正确性必须逐层看衔接口与时间序。
# 用法: bash 30_stage1_chain_verify.sh [产物根] [sbatch 日志]
set -u
B="${1:-/data/00950754/output/stage1_8card}"
SB="${2:-}"
PY="${PY:-/data/00950754/envs/mvp/bin/python}"
FAILS=0

echo "产物根: $B"
echo "=== 1. yaml 步数与衔接口径 ==="
for t in 1a 1b 1c; do
  echo "--- $t ---"
  grep -E "^  (train_steps|stop_steps|checkpoint_every|checkpoint_dir|resume_ckpt|reset_training_state|mvp_weights_path):" \
    "$B/yaml/$t.yaml" 2>/dev/null || { echo "  yaml 缺失"; FAILS=$((FAILS + 1)); }
done

echo ""
echo "=== 2. 加载记录（MVP 打 'Loaded model from'；2Xplat 走 mvp_weights_path） ==="
# 注意：MVP 这条打印**路径前面会换行**（"Loaded model from \n<path>, the status \nis <...>"），
# 单行 grep 只能拿到 "Loaded model from " 后半截空。必须用 tr 压平换行后再匹配。
for t in 1a 1b 1c; do
  echo "--- $t ---"
  flat=$(tr '\n' ' ' < "$B/logs/$t.log" 2>/dev/null)
  hit=$(printf '%s' "$flat" | grep -oE "Loaded model from +[^,]+" | head -1)
  if [ -n "$hit" ]; then
    echo "  $hit"
    # 判据：衔接段必须指向上一段的 ckpt，不能指向自己或别的目录
    case "$t" in
      1b) echo "$hit" | grep -q "ckpt_1a" && echo "  → 衔接 1-a ✓" \
            || { echo "  → 未指向 ckpt_1a ✗"; FAILS=$((FAILS + 1)); } ;;
    esac
  else
    echo "  (无 MVP 加载行)"
    # 1-a 必须是随机初始化（有加载行才是问题）
    if [ "$t" = "1a" ]; then echo "  → 随机初始化 ✓"; fi
    # 1-b 必须有加载行，否则没接上 1-a
    if [ "$t" = "1b" ]; then echo "  → 缺加载记录 ✗ 未接上一段"; FAILS=$((FAILS + 1)); fi
  fi
done
echo "--- 1-c（2Xplat 走 mvp_weights_path，不打印上面那条）---"
p1c=$(grep -oE 'mvp_weights_path: *"[^"]+"' "$B/yaml/1c.yaml" 2>/dev/null | head -1)
echo "  $p1c"
p1c_path=$(printf '%s' "$p1c" | sed 's/.*"\(.*\)"/\1/')
if [ -n "$p1c_path" ] && [ -f "$p1c_path" ]; then
  echo "  → 文件存在 $(stat -c%s "$p1c_path") 字节 ✓"
  printf '%s' "$p1c_path" | grep -q "ckpt_1b" && echo "  → 衔接 1-b ✓" \
    || { echo "  → 未指向 ckpt_1b ✗"; FAILS=$((FAILS + 1)); }
else
  echo "  → 文件不存在 ✗"; FAILS=$((FAILS + 1))
fi

echo ""
echo "=== 3. ckpt 时间戳（必须严格递增，否则不是真串联） ==="
prev=""
for t in 1a 1b 1c; do
  f=$(ls "$B/ckpt_$t"/ckpt_*.pt 2>/dev/null | head -1)
  if [ -z "$f" ]; then echo "$t: 无 ckpt"; FAILS=$((FAILS + 1)); continue; fi
  ts=$(stat -c %Y "$f")
  echo "$t: $(date -d "@$ts" '+%H:%M:%S')  $f"
  if [ -n "$prev" ] && [ "$ts" -le "$prev" ]; then
    echo "  时间戳未递增（$ts <= $prev）"; FAILS=$((FAILS + 1))
  fi
  prev=$ts
done

echo ""
echo "=== 4. ckpt 参数规模/步号/结构 ==="
for t in 1a 1b 1c; do
  f=$(ls "$B/ckpt_$t"/ckpt_*.pt 2>/dev/null | head -1)
  [ -z "$f" ] && continue
  "$PY" - "$f" "$t" <<'PYEOF'
import sys, torch
d = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
step = d.get("param_update_step", d.get("fwdbwd_pass_step", d.get("step", "?")))
n = sum(v.numel() for v in d["model"].values() if torch.is_tensor(v))
print(f"{sys.argv[2]}: step={step} 参数={n:,} keys={len(d['model'])} "
      f"有ema={'ema' in d} 有opt={'optimizer' in d}")
PYEOF
done

echo ""
echo "=== 5. 失败痕迹 ==="
if [ -z "$SB" ]; then
  SB=$(ls -t "$B"/logs/sbatch_*.out 2>/dev/null | head -1)
fi
echo "sbatch 日志: ${SB:-未找到}"
if [ -n "$SB" ] && [ -f "$SB" ]; then
  n=$(grep -cE "watchdog: 超时|RUN .* FAILED|EVAL_FAILED" "$SB" 2>/dev/null || true)
  echo "失败/超时痕迹条数: ${n:-0}"
  if [ "${n:-0}" != "0" ]; then FAILS=$((FAILS + 1)); fi
  echo "--- run_status ---"
  cat "$B/run_status.txt" 2>/dev/null
  tail -2 "$SB"
fi

echo ""
echo "=================================="
if [ "$FAILS" = "0" ]; then
  echo "CHAIN_VERIFY: PASS"
else
  echo "CHAIN_VERIFY: FAIL ($FAILS 项)"
fi
exit "$FAILS"

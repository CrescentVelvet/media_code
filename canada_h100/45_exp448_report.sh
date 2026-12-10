#!/bin/bash
# 45 号：一眼看 448² 实验的训练进度（只读，不占 GPU，随时可跑）
#
#   bash 45_exp448_report.sh                    # 自动挑最新的 exp448 日志
#   RUN_TAG=exp448_smoke bash 45_exp448_report.sh
#   LOG=/path/to/x.log bash 45_exp448_report.sh
#   VERBOSE=1 bash 45_exp448_report.sh          # 追加 ckpt 清单 / 分段曲线 / 评测全表
#   EVAL_OUT=/path bash 45_exp448_report.sh     # 换评测输出目录
#
# ── 为什么不复用 39 号（1-b 报告）───────────────────────────────────
# 39 号有四处**硬编码在 1-b 语境**里，直接改路径不够，会给出错误结论：
#   ① 断言 `Converted pretrained gaussian_decoder.1.weight`
#      —— 那是 `mvp_offset` 的**自动头转换**日志。本实验用 `model.mvp.MVPModel`，
#         过的是 `auto_resume_job` 的 `Loaded model from`，**永远不会打印转换日志**。
#         沿用 39 号会一直报「⚠️ 未见到头转换日志，需检查」——假告警。
#   ② 断言「不应有 optimizer 恢复」本身是对的（reset=true），但 39 号把它与
#      ①绑在同一个「跨阶段」判断里；本实验第一次启动是 reset、断点重启用
#      reset=false，两种语义都得区分（方案 §3.2.1）。
#   ③ 起点步数判定：39 号以「首步 >1 ⇒ 中途续训」来抑制假告警，逻辑可复用，
#      但它的提示文字全是 1-a→1-b 的语境。
#   ④ 目标步数 85000 与目录名对，但**评测目录/curve 文件名**带 1b 字样。
# 所以：**同 quick_status 引擎（保口径一致），断言按本实验重写**。
set -u
BASE=/data/sata/00950754/stage1_exp448
LOGS=$BASE/logs
CK=${CKPT_DIR:-$BASE/ckpt_exp448}
EVAL_OUT=${EVAL_OUT:-$BASE/ctx_fit}
PY=/data/00950754/envs/finesplat/bin/python
MC=/data/00950754/code/media_code
TARGET=${TARGET:-85000}       # 1-c/发布衔接步数；不是训练 horizon
HORIZON=120000

if [ -n "${LOG:-}" ]; then
  RUN_TAG="${RUN_TAG:-$(basename "$LOG" .log)}"
elif [ -n "${RUN_TAG:-}" ]; then
  LOG=$LOGS/$RUN_TAG.log
else
  # 裸跑时日志会落在 direct-<jobid>/train.log，不在 exp448*.log 的 glob 里。
  # 只扫 exp448*.log 会一直选中那个已经死掉的文件（mtime 冻结），进度纹丝不动。
  LOG=$(ls -1t "$LOGS"/exp448*.log "$LOGS"/direct-*/train.log 2>/dev/null | head -1)
  case "$(basename "$(dirname "${LOG:-}")")" in
    direct-*) RUN_TAG=$(basename "$(dirname "$LOG")") ;;
    *)        RUN_TAG=$(basename "${LOG:-unknown}" .log) ;;
  esac
fi

if [ -z "${LOG:-}" ] || [ ! -f "$LOG" ]; then
  echo "❌ 没有 exp448 日志 ${LOG:-（空）}"
  echo "   可用："
  ls -1t "$LOGS"/exp448*.log "$LOGS"/direct-*/train.log 2>/dev/null | sed 's/^/     /'
  exit 1
fi
LOG_AGE=$(( $(date +%s) - $(stat -c %Y "$LOG" 2>/dev/null || echo 0) ))

# ── 作业状态：优先 squeue，slurm 停用时改判进程 + 日志新鲜度
JID=$(cat "$BASE/last_job_formal" 2>/dev/null | tr -d '[:space:]')
EL_SEC=0; TL_SEC=0; STATE=""; SLURM_DOWN=0
if ! squeue --version >/dev/null 2>&1; then SLURM_DOWN=1; fi
if [ -n "$JID" ] && [ "$SLURM_DOWN" = "0" ]; then
  STATE=$(squeue -j "$JID" -h -o "%T" 2>/dev/null | head -1)
  to_sec() {
    local v="$1" d=0
    case "$v" in *-*) d=${v%%-*}; v=${v#*-} ;; esac
    local n; n=$(awk -F: '{print NF}' <<< "$v")
    case "$n" in
      3) IFS=':' read -r h m s <<< "$v" ;;
      2) IFS=':' read -r h m s <<< "0:$v" ;;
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
if [ "$SLURM_DOWN" = "1" ]; then
  NPROC=$(pgrep -u "$(id -u)" -fc "train_stage3.py --config .*exp448" 2>/dev/null || echo 0)
  if [ "${NPROC:-0}" -ge 1 ] && [ "$LOG_AGE" -lt 900 ]; then
    STATE="RUNNING"
    EL_SEC=0   # 裸跑拿不到真实起始时刻，留 0 让 quick_status 用 Iter Time 估 ETA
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
else CB=""; CG=""; CY=""; CGY=""; CR=""; fi
case "${STATE:-X}" in
  RUNNING)   if [ "$SLURM_DOWN" = "1" ]; then
               ICON="${CG}✅ running${CR}(裸跑/无队列)"
             else ICON="${CG}✅ running${CR}"; fi ;;
  PENDING)   ICON="${CY}⏳ pending${CR}" ;;
  COMPLETED) ICON="${CG}🏁 completed${CR}" ;;
  DONE)      ICON="⛔ 进程已退出" ;;
  "")        ICON="⛔ 不在队列(已结束)" ;;
  *)         ICON="⛔ $STATE" ;;
esac

if [ "$LOG_AGE" -lt 300 ]; then
  FRESH="${CG}日志 ${LOG_AGE}s 前写入${CR}"
elif [ "$LOG_AGE" -lt 900 ]; then
  FRESH="${CY}⚠️ 日志 ${LOG_AGE}s 未更新${CR}"
else
  FRESH="${CY}⚠️ 日志已 $(( LOG_AGE / 60 ))min 未更新，训练可能已停${CR}"
fi

echo ""
printf '%b\n' "${CB}🌿 FineSplat 448²/p8/10v 自一致${CR}  ${CB}$RUN_TAG${CR}  ·  $ICON  ·  $(date '+%m-%d %H:%M')"
printf '%b\n' "${CGY}   $LOG${CR}"
printf '%b\n' "   $FRESH"
printf '%b\n' "${CGY}   目标 ${TARGET} 步 · cosine horizon ${HORIZON}（两者必须分离）${CR}"

# ── 本实验特有断言 ─────────────────────────────────────────────
FIRST=$(grep -a -oE "For[a-z]*d step: +[0-9]+" "$LOG" 2>/dev/null |
        grep -oE "[0-9]+" | sort -n | head -1)
RESUME_OPT=$(grep -a -c "Resumed optimizer and lr_scheduler from" "$LOG" 2>/dev/null || echo 0)
RESUME_OPT=${RESUME_OPT%%$'\n'*}; RESUME_OPT=${RESUME_OPT:-0}
LOADED=$(grep -a -c "Loaded model from" "$LOG" 2>/dev/null || echo 0)
LOADED=${LOADED%%$'\n'*}; LOADED=${LOADED:-0}
# mvp_offset 的自动头转换日志：本实验**不该**出现（用 model.mvp）
CONV_OFFSET=$(grep -a -c "Converted pretrained gaussian_decoder.1.weight" "$LOG" 2>/dev/null || echo 0)
CONV_OFFSET=${CONV_OFFSET%%$'\n'*}; CONV_OFFSET=${CONV_OFFSET:-0}
# 头行数相关：unexpected/missing 是否为空（转换只改行数，不该增删键）
CKPT_MISS=$(grep -a -c "missing_keys=\['[^']" "$LOG" 2>/dev/null || echo 0)
CKPT_MISS=${CKPT_MISS%%$'\n'*}; CKPT_MISS=${CKPT_MISS:-0}
CKPT_UNEX=$(grep -a -c "unexpected_keys=\['[^']" "$LOG" 2>/dev/null || echo 0)
CKPT_UNEX=${CKPT_UNEX%%$'\n'*}; CKPT_UNEX=${CKPT_UNEX:-0}

MID_RESUME=0
if [ -n "${FIRST:-}" ] && [ "${FIRST:-0}" -gt 1 ]; then MID_RESUME=1; fi

echo ""
echo "── 448 实验语义自检 ───────────────────────────────"
if [ "$MID_RESUME" = "1" ]; then
  printf '  %b\n' "${CGY}ℹ️ 中途续训${CR}（首步 $FIRST）——首次启动的 reset 断言不适用"
  printf '    载入日志=%s 次 · optimizer 恢复=%s（续训时应有恢复，正常）\n' \
    "$LOADED" "$([ "$RESUME_OPT" -ge 1 ] && echo 有 || echo 无)"
else
  if [ "${LOADED:-0}" -ge 1 ]; then
    printf '  %b\n' "${CG}✅ 已载入起点权重${CR}（auto_resume_job: Loaded model from）"
  else
    printf '  %b\n' "${CY}⚠️ 未见 'Loaded model from'${CR}——首次启动必有，需检查"
  fi
  if [ "${RESUME_OPT:-0}" -eq 0 ]; then
    printf '  %b\n' "${CG}✅ 无 optimizer 恢复${CR}（reset_training_state=true，只取权重）"
  else
    printf '  %b\n' "${CY}⚠️ 出现 optimizer 恢复 ${RESUME_OPT} 次${CR}——首次启动不应继承训练状态"
  fi
  if [ -n "${FIRST:-}" ]; then
    echo "  首步 = $FIRST（reset 后应从 1 起步；≈85001 说明误接了 85K 的步数）"
  fi
fi
# 本实验用 model.mvp，不该出现 mvp_offset 的自动头转换
if [ "${CONV_OFFSET:-0}" -ge 1 ]; then
  printf '  %b\n' "${CY}⚠️ 出现 mvp_offset 头转换日志 ${CONV_OFFSET} 次${CR}"
  echo "     本实验用 model.mvp.MVPModel，转换应在 9 号脚本里离线做完；"
  echo "     运行期出现它说明 yaml 的 class_name 被改成了 mvp_offset。"
else
  printf '  %b\n' "${CG}✅ 无 mvp_offset 运行期头转换${CR}（符合 model.mvp 口径）"
fi
if [ "${CKPT_MISS:-0}" -eq 0 ] && [ "${CKPT_UNEX:-0}" -eq 0 ]; then
  printf '  %b\n' "${CG}✅ load_state_dict 无 missing/unexpected${CR}（转换只改行数未增删键）"
else
  printf '  %b\n' "${CY}⚠️ 载入有 missing=${CKPT_MISS} unexpected=${CKPT_UNEX} 行${CR}（应都为 0，需查转换脚本）"
fi

# ── 主状态（复用 quick_status，保证与 36/39 号同一渲染口径）────
"$PY" "$MC/finesplat/stage1_quick_status.py" \
  --log "$LOG" \
  --curve "$EVAL_OUT/curve.json" \
  --ckpt-dir "$CK" \
  --ckpt-every 5000 \
  --target "$TARGET" \
  --elapsed-sec "$EL_SEC" \
  --time-limit-sec "$TL_SEC" \
  --color "${COLOR:-auto}"

# ── 85K 判定档 ─────────────────────────────────────────────────
echo ""
echo "── 85K 判定档 ─────────────────────────────────────"
if [ -f "$CK/ckpt_0000000000085000.pt" ]; then
  printf '  %b\n' "${CG}✅ ckpt_0000000000085000.pt 已落盘${CR}（$(du -h "$CK/ckpt_0000000000085000.pt" | cut -f1)）"
else
  printf '  %b\n' "${CY}⏳ 85K ckpt 尚未生成${CR}"
fi
# 5K 阶段验收（方案 §3.2 的关键决策点）
if [ -f "$EVAL_OUT/step005000/ctxfit/summary.json" ]; then
  S0="$EVAL_OUT/step000000/ctxfit/summary.json"
  "$PY" - "$S0" "$EVAL_OUT/step005000/ctxfit/summary.json" <<'PYEOF'
import json, os, sys
def ld(p):
    return json.load(open(p)) if os.path.isfile(p) else None
a, b = ld(sys.argv[1]), ld(sys.argv[2])
if b is None:
    sys.exit(0)
bp = b["ctx_psnr_mean"]
print("  5K: ctx PSNR %.3f dB（flat %+.3f）" % (bp, bp - b["ctx_flat_baseline"]))
if a is None:
    print("  ⚠️ 缺 step000000 的评测，无法算 5K 相对 step-0 的增益")
    print("     ⇒ step-0 是本次实验的必要基线（方案 §7.5），必须有")
else:
    ap = a["ctx_psnr_mean"]
    d = bp - ap
    per = [r["ctx"]["psnr_mean"] for r in b.get("per_scene", [])]
    per0 = {r["scene"]: r["ctx"]["psnr_mean"] for r in a.get("per_scene", [])}
    deltas = [p - per0[r["scene"]] for p, r in zip(per, b.get("per_scene", []))
              if r["scene"] in per0]
    win = sum(1 for x in deltas if x > 0)
    print("  5K − step0 = %+.3f dB，逐场景胜率 %d/%d" %
          (d, win, len(deltas)))
    if deltas:
        s = sorted(deltas)
        med = s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s)//2 - 1] + s[len(s)//2])
        print("  逐场景配对增益中位数 %+.3f dB" % med)
        if med > 0:
            print("  ✅ 阶段验收通过（中位数 > 0）→ 可继续")
        else:
            print("  ❌ 阶段验收未过（中位数 ≤ 0）→ **暂停诊断**（方案 §3.2 的五项依次查），"
                  "不要直接放 85K")
PYEOF
else
  echo "  5K 评测尚未产出（$EVAL_OUT/step005000/ctxfit/summary.json）"
  if [ -f "$BASE/run_status_formal.txt" ]; then
    echo "  上次收尾: $(cat "$BASE/run_status_formal.txt")"
  fi
fi
if [ -f "$BASE/run_status_smoke.txt" ]; then
  echo "  冒烟实测: $(grep -E 'sec_per_step_med|gpu_mem_peak_mib' "$BASE/run_status_smoke.txt" | tr '\n' ' ')"
fi

# ── 明细 ───────────────────────────────────────────────────────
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
  echo "评测全表（10v 自一致）:"
  if [ -f "$EVAL_OUT/curve.json" ]; then
    "$PY" - "$EVAL_OUT/curve.json" <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1]))
print("  %9s %10s %10s %10s" % ("step", "ctx_psnr", "flat", "gain"))
for d in sorted(rows, key=lambda x: int(x.get("step") or 0)):
    cp, cf = d["ctx_psnr_mean"], d["ctx_flat_baseline"]
    print("  %9s %10.3f %10.3f %+10.3f" % (d["step"], cp, cf, cp - cf))
PYEOF
  else
    echo "  （还没有曲线：$EVAL_OUT/curve.json）"
  fi
  echo ""
  echo "watchdog 最近输出:"
  tail -12 "$LOGS/eval_watch_exp448.log" 2>/dev/null | sed 's/^/  /'
fi
echo ""

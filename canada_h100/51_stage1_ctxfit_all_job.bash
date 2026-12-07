#!/bin/bash
#SBATCH --job-name=s1_ctxfit_all
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/data/00950754/logs/s1_ctxfit_%j.out
# 51 号：1-a 每个 ckpt 在 monitor31 上做 context 自拟合 + held-out 对照。
#
# 目的：用 PSNR 随 step 的走势 + 渲染对照图，判断「模糊」是
#   (a) 随 step 单调改善  → 继续训能解决
#   (b) 一开始就贴 flat baseline → 链路问题，再训也白搭
#
# 口径完全由 50 号决定（同一预处理/归一化/评分/EMA 权重），本脚本只做循环。
# ctx = 模型输入视角（自一致性），tgt = 31 场景 held-out 视角（原来那个协议）。
# 两个都用官方 _save_metrics，数字可比。
#
# 每个 ckpt 独立目录，单个失败不阻塞后续；末尾聚合退出码非零。
set -u -o pipefail

PY=/data/00950754/envs/mvp/bin/python
MC=/data/00950754/code/media_code
EV=$MC/finesplat/50_eval_context_fit.py
FS=/data/00950754/repos/FineSplat
MVP=/data/00950754/repos/MVP
DATA=/data/sata/00950754/dl3dv/dl3dv_480_fs
CKPT_DIR=${CKPT_DIR:-/data/sata/00950754/stage1_formal/ckpt_1a}
OUT=${OUT:-/data/sata/00950754/ctx_fit_all}
VIEWS=${VIEWS:-6}

# 配置必须与 ckpt 阶段匹配，否则模型类/头维度对不上，check_ckpt_against 会直接失败。
#   1-a: model.mvp.MVPModel        + 16 高斯/patch + SH0 → gaussian_decoder.1.weight (224,1024)
#   1-b: model.mvp_offset.MVPModel +  4 高斯/patch + SH1 → gaussian_decoder.1.weight  (92,1024)
# CFG_STAGE 可显式指定 1a/1b；不指定时按 ckpt 头行数自动判（见 cfg_for_ckpt）。
CFG_STAGE=${CFG_STAGE:-}
CFG_1A=${CFG_1A:-$MC/finesplat/configs/stage1/app_backbone_pretrain.server.yaml}
CFG_1B=${CFG_1B:-$MC/finesplat/configs/stage1/app_backbone_finetune.server.yaml}

# 读 ckpt['model'|'ema'] 里 gaussian_decoder.1.weight 的 0 维，判断阶段。
# 224 = 1-a（16 高斯/patch × 14 通道），92 = 1-b（4 × 23）。读不到返回空。
cfg_for_ckpt() {
  "$PY" - "$1" "$CFG_1A" "$CFG_1B" "$CFG_STAGE" 2>/dev/null <<'PYEOF'
import sys, torch
ck_path, cfg_1a, cfg_1b, stage = sys.argv[1:5]
try:
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
except Exception as e:
    print("", end=""); raise SystemExit(0)
sd = ck.get("ema") or ck.get("model") or {}
w = sd.get("gaussian_decoder.1.weight")
rows = int(w.shape[0]) if w is not None and hasattr(w, "shape") else -1
if stage in ("1a", "1b"):
    print(cfg_1a if stage == "1a" else cfg_1b, end=""); raise SystemExit(0)
if rows == 224:
    print(cfg_1a, end="")
elif rows == 92:
    print(cfg_1b, end="")
else:
    print("", end="")
PYEOF
}

mkdir -p "$OUT"
{ date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } \
  > "$OUT/job_meta.txt"

echo "===== 前置门 ====="
[ -f "$EV" ] || { echo "MISSING $EV"; exit 8; }
grep -q "context 自拟合" "$EV" || { echo "STALE: $EV 不像 50 号"; exit 8; }
[ -f "$CFG_1A" ] || { echo "MISSING 1-a 配置 $CFG_1A"; exit 8; }
[ -f "$CFG_1B" ] || { echo "MISSING 1-b 配置 $CFG_1B"; exit 8; }
case "${CFG_STAGE:-}" in
  ""|1a|1b) ;;
  *) echo "CFG_STAGE 只接受 1a / 1b（或留空自动判），收到 '$CFG_STAGE'"; exit 8;;
esac
[ -d "$DATA/test" ] || { echo "MISSING $DATA/test"; exit 8; }
[ -f "$FS/src/data/DL3DV/eval_ctx${VIEWS}_tgt8.json" ] || {
  echo "MISSING fixture eval_ctx${VIEWS}_tgt8.json"; exit 8; }

# 评测器身份留痕：跨报告核对是不是同一份代码
sha256sum "$EV" "$CFG_1A" "$CFG_1B" > "$OUT/eval_identity.txt"
cat "$OUT/eval_identity.txt"
echo "  CFG_STAGE=${CFG_STAGE:-auto}（auto=按 ckpt 头行数判 224→1a / 92→1b）"

echo
echo "===== 待评 ckpt ====="
mapfile -t CKPTS < <(ls -1 "$CKPT_DIR"/ckpt_*_ema.pt 2>/dev/null | sort)
if [ ${#CKPTS[@]} -eq 0 ]; then
  # 没有导出的 ema 精简版时，退回完整 ckpt（内部同样取 ck['ema']）
  mapfile -t CKPTS < <(ls -1 "$CKPT_DIR"/ckpt_[0-9]*.pt 2>/dev/null | grep -v '_ema' | sort)
fi
[ ${#CKPTS[@]} -eq 0 ] && { echo "NO_CKPT in $CKPT_DIR"; exit 8; }
printf '  %s\n' "${CKPTS[@]}"
echo "  共 ${#CKPTS[@]} 个，views=$VIEWS"

RC_ALL=0
for CK in "${CKPTS[@]}"; do
  BASE=$(basename "$CK" .pt)
  STEP=$(echo "$BASE" | grep -oE '[0-9]{5,}' | tail -1)
  [ -z "${STEP:-}" ] && STEP=unknown
  TAG=$(printf 'step%06d' "$((10#$STEP))" 2>/dev/null || echo "step_$STEP")
  O="$OUT/$TAG"
  mkdir -p "$O"

  # 增量模式（长训 watchdog 用）：已评过的跳过；评坏被标记的跳过
  if [ "${SKIP_DONE:-0}" = "1" ]; then
    [ -f "$O/ctxfit/summary.json" ] && { echo "  SKIP $TAG (done)"; continue; }
    [ -f "$O/EVAL_SKIP" ] && { echo "  SKIP $TAG (marked EVAL_SKIP)"; continue; }
  fi
  # ckpt 可能正在写入（训练还在跑）：size 不稳定就本轮跳过，下轮再来
  if [ "${STABLE_CHECK:-0}" = "1" ]; then
    SZ1=$(stat -c%s "$CK" 2>/dev/null || echo 0)
    sleep 20
    SZ2=$(stat -c%s "$CK" 2>/dev/null || echo 1)
    if [ "$SZ1" != "$SZ2" ] || [ "$SZ1" = "0" ]; then
      echo "  SKIP $TAG (ckpt still writing: $SZ1 -> $SZ2)"
      continue
    fi
  fi

  echo
  echo "================ $BASE (tag=$TAG) ================"
  echo "$CK" > "$O/ckpt_path.txt"
  T0=$(date +%s)

  # 本 ckpt 该用哪份配置（1-a/1-b 的模型类与头维度不同，混用必 CKPT_MISMATCH）
  CKCFG=${CFG_STAGE:+$([ "$CFG_STAGE" = "1b" ] && echo "$CFG_1B" || echo "$CFG_1A")}
  if [ -z "${CKCFG:-}" ]; then
    CKCFG=$(cfg_for_ckpt "$CK")
  fi
  if [ -z "${CKCFG:-}" ] || [ ! -f "$CKCFG" ]; then
    echo "  ❌ CFG_UNRESOLVED: 无法从 ckpt 判定阶段（头行数既不是 224 也不是 92），跳过"
    echo "unresolved" > "$O/EVAL_SKIP"
    RC_ALL=1
    continue
  fi
  echo "  cfg: $(basename "$CKCFG")"

  $PY "$EV" \
    --ckpt "$CK" \
    --config "$CKCFG" \
    --data-root "$DATA" \
    --out "$O/ctxfit" \
    --views "$VIEWS" \
    --finesplat-repo "$FS" \
    --mvp-repo "$MVP"
  RC=$?
  DT=$(( $(date +%s) - T0 ))
  echo "  EXIT=$RC  elapsed=${DT}s"
  [ $RC -ne 0 ] && RC_ALL=1

  # 立刻把关键数字打到主日志，省得逐个翻 summary.json
  if [ -f "$O/ctxfit/summary.json" ]; then
    $PY - "$O/ctxfit/summary.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("  [step %s] ctx %.3f (flat %+.3f) | tgt %.3f (flat %+.3f) | ctx-tgt %+.3f"
      % (d.get("step"), d.get("ctx_psnr_mean"), d.get("ctx_gain_over_flat_db"),
         d.get("tgt_psnr_mean"), d.get("tgt_gain_over_flat_db"),
         d.get("ctx_minus_tgt_db")))
print("  [step %s] ge_ratio ctx %.4f tgt %.4f | n=%s skipped=%s"
      % (d.get("step"), d.get("ctx_ge_ratio") or -1, d.get("tgt_ge_ratio") or -1,
         d.get("n_scenes"), d.get("n_skipped")))
PYEOF
  else
    echo "  WARN: no summary.json for $TAG"
    RC_ALL=1
  fi
done

echo
echo "===== 汇总（monitor31 / ${VIEWS}v）====="
$PY - "$OUT" <<'PYEOF'
import json, os, sys
root = sys.argv[1]
rows = []
for tag in sorted(os.listdir(root)):
    p = os.path.join(root, tag, "ctxfit", "summary.json")
    if os.path.isfile(p):
        d = json.load(open(p))
        rows.append(d)
if not rows:
    print("  NO_RESULT")
    sys.exit(1)
rows.sort(key=lambda d: int(d.get("step") or 0))
print("  %9s %9s %9s %10s %10s %8s %8s" %
      ("step", "ctx", "tgt", "ctx-flat", "tgt-flat", "ctx_ge", "tgt_ge"))
for d in rows:
    print("  %9s %9.3f %9.3f %+10.3f %+10.3f %8.4f %8.4f" %
          (d.get("step"), d.get("ctx_psnr_mean"), d.get("tgt_psnr_mean"),
           d.get("ctx_gain_over_flat_db"), d.get("tgt_gain_over_flat_db"),
           d.get("ctx_ge_ratio") or -1, d.get("tgt_ge_ratio") or -1))
print()
g0, g1 = rows[0]["ctx_gain_over_flat_db"], rows[-1]["ctx_gain_over_flat_db"]
print("  ctx 增益: %+.3f → %+.3f dB（跨度 %+.3f）" % (g0, g1, g1 - g0))
if abs(g1 - g0) < 1.0 and g1 < 1.0:
    print("  判读：全程贴 flat baseline 且跨度 <1dB → 继续训到 120K 不会自己变清楚")
elif g1 > g0 + 1.0:
    print("  判读：ctx 增益在涨 → 训练确实在学，倾向继续训")
else:
    print("  判读：增益基本持平，需结合渲染图看是整体糊还是局部缺细节")
out = os.path.join(root, "curve.json")
json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("  curve: %s" % out)
PYEOF
echo "  EXIT_AGG=$RC_ALL"
echo "CTXFIT_ALL_DONE views=$VIEWS n=${#CKPTS[@]} rc=$RC_ALL"
exit $RC_ALL

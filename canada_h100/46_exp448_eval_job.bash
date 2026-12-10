#!/bin/bash
#SBATCH --job-name=exp448_eval
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/data/sata/00950754/stage1_exp448/logs/sbatch_eval_%j.out

# 46 号：448² 实验的 **10 视角自一致增量评测**（每个 ckpt 一组 PSNR）
#
# 方案：finesplat/ABLATION_448_P8_GPP64.md（§7.3 自一致模式、§7.5 评测哪些步）
#
# ── 为什么不复用 51 号（这是本脚本存在的唯一理由）──────────────────
# 51 号的 `cfg_for_ckpt` 只认两种头行数：**224（1-a）/ 92（1-b）**。
# 本实验头是 **1472 行**（64×23），51 号会判「无法从 ckpt 判定阶段」→ 写
# `EVAL_SKIP` 直接跳过**每一个** ckpt，最后报 NO_RESULT。
# 而且 51 号没有 `--self-consistency`，跑的是「ctx ∩ tgt = ∅」的留出协议，
# 与本实验的 10 进 10 出自重建口径**根本不是一件事**，数字不可比。
# 所以：**同 50 号引擎，但阶段判定与协议都由本脚本显式钉死**，不给自动判的机会。
#
# ── 口径（不可改，否则数字不可比）────────────────────────────────
#   ckpt      : 本实验自己的 ckpt_exp448（**不评 1-a/1-b/1-c**）
#   config    : exp448_formal.yaml（模型类 mvp / patch8 / opacity_degree=0）
#   fixture   : eval_ctx10_self.json（02b 派生，target ≡ context）
#   views     : 10
#   mode      : --self-consistency（跳过 ctx∩tgt 互斥检查，且不报 gap 与判读）
#   scenes    : exp448_eval_scenes.txt（**冻结清单**，方案 §7.5 要求）
#
# ── 增量语义 ────────────────────────────────────────────────────
#   SKIP_DONE=1    已出 summary.json 的跳过（watchdog 用）
#   STABLE_CHECK=1 ckpt 可能正在写：等 20s 比对大小，不稳定就跳过
#
# 用法：
#   bash 46_exp448_eval_job.bash                          # 评全部 ckpt
#   SKIP_DONE=1 bash 46_exp448_eval_job.bash              # 只评新的
#   ONLY_STEP=5000 bash 46_exp448_eval_job.bash           # 只评某一步（阶段验收）
set -u -o pipefail

PY=${PY:-/data/00950754/envs/mvp/bin/python}
MC=${MC:-/data/00950754/code/media_code}
FSDIR=$MC/finesplat
EV=$FSDIR/50_eval_context_fit.py
MVP=${MVP:-/data/00950754/repos/MVP}
FSREPO=${FSREPO:-/data/00950754/repos/FineSplat}
DATA=${DATA:-/data/sata/00950754/dl3dv/dl3dv_960_fs}
BASE=${BASE:-/data/sata/00950754/stage1_exp448}
CFG=${CFG:-$BASE/yaml/exp448_formal.yaml}
CKPT_DIR=${CKPT_DIR:-$BASE/ckpt_exp448}
OUT=${OUT:-$BASE/ctx_fit}
FIXTURE=${FIXTURE:-$FSREPO/src/data/DL3DV/eval_ctx10_self.json}
SCENES=${SCENES:-$BASE/exp448_eval_scenes.txt}
VIEWS=10

mkdir -p "$OUT"
{ date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } \
  > "$OUT/job_meta.txt" 2>/dev/null

echo "===== 前置门（口径错了就别评，评出来的数字不能用）====="
rc=0
[ -f "$EV" ] || { echo "MISSING $EV"; exit 8; }
# 50 号必须是「支持自一致模式」的那个版本（否则 --self-consistency 会被 argparse 拒）
grep -q -- "--self-consistency" "$EV" || { echo "STALE: $EV 不支持 --self-consistency"; exit 8; }
grep -q "self_consistency" "$EV" || { echo "STALE: $EV 缺自一致分支"; exit 8; }
[ -f "$CFG" ] || { echo "MISSING 配置 $CFG"; exit 8; }
[ -f "$FIXTURE" ] || { echo "MISSING fixture $FIXTURE（先跑 02b）"; exit 8; }
[ -f "$SCENES" ] || { echo "MISSING 冻结场景清单 $SCENES（方案 §7.5 要求）"; exit 8; }

# 配置必须是本实验那份：头行数 1472 + opacity_degree 0 + patch_size 8 + 10 视角
# ⚠️ 口径检查必须排在数据目录检查**之前**：口径错了应当立刻停，
#    而不是先花几十秒去 stat 一个 1 万场景的目录再报另一个错。
"$PY" - "$CFG" <<'PYEOF' || exit 8
import re, sys, pathlib
p = pathlib.Path(sys.argv[1]); t = p.read_text(encoding="utf-8")
def g(k):
    m = re.search(rf"(?m)^\s*{k}:\s*(.+?)\s*(?:#.*)?$", t)
    return m.group(1).strip() if m else None
want = {"patch_size": "8", "opacity_degree": "0", "sh_degree": "1",
        "group_size": "2", "num_views": "[10]", "target_views": "[10]"}
for k, v in want.items():
    got = g(k)
    assert got == v, f"{k} 期望 {v!r} 实际 {got!r}（配置不是 exp448）"
assert g("class_name") == "model.mvp.MVPModel", f"class_name={g('class_name')}"
print("  ✅ 配置是 exp448（patch8 / opd0 / SH1 / gs2 / 10v / mvp 类）")
PYEOF

# 冻结场景清单 vs fixture 的场景集必须一致（防「评测集悄悄缩水」）
"$PY" - "$FIXTURE" "$SCENES" <<'PYEOF' || exit 8
import json, sys
fx = json.load(open(sys.argv[1], encoding="utf-8"))
if isinstance(fx, list):
    fx = {x["scene_name"]: x for x in fx}
want = {l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
miss = sorted(want - set(fx))
assert not miss, f"清单里 {len(miss)} 个场景不在 fixture 中，e.g. {miss[:3]}"
print(f"  ✅ 清单 {len(want)} 个场景全部在 fixture 内")
PYEOF

# 数据目录放最后查：它最慢，且前几步口径不对时根本没必要碰它
[ -d "$DATA/test" ] || { echo "MISSING $DATA/test"; exit 8; }

echo "  评测器 sha256: $(sha256sum "$EV" | cut -d' ' -f1)"
sha256sum "$EV" "$CFG" "$FIXTURE" "$SCENES" > "$OUT/eval_identity.txt"
cat "$OUT/eval_identity.txt" | sed 's/^/    /'
echo "  场景数: $(grep -c . "$SCENES")"

echo
echo "===== 待评 ckpt ====="
if [ -n "${ONLY_STEP:-}" ]; then
  mapfile -t CKPTS < <(printf '%s/ckpt_%016d.pt\n' "$CKPT_DIR" "$ONLY_STEP" | while read -r p; do
    [ -f "$p" ] && echo "$p"; done)
else
  mapfile -t CKPTS < <(ls -1 "$CKPT_DIR"/ckpt_[0-9]*.pt 2>/dev/null | grep -v '_ema' | sort)
fi
[ ${#CKPTS[@]} -eq 0 ] && { echo "NO_CKPT in $CKPT_DIR"; exit 8; }
printf '  %s\n' "${CKPTS[@]}"
echo "  共 ${#CKPTS[@]} 个，views=$VIEWS（自一致）"

RC_ALL=0
for CK in "${CKPTS[@]}"; do
  B=$(basename "$CK" .pt)
  STEP=$(echo "$B" | grep -oE '[0-9]{5,}' | tail -1)
  [ -z "${STEP:-}" ] && STEP=unknown
  TAG=$(printf 'step%06d' "$((10#$STEP))" 2>/dev/null || echo "step_$STEP")
  O="$OUT/$TAG"
  mkdir -p "$O"

  if [ "${SKIP_DONE:-0}" = "1" ]; then
    [ -f "$O/ctxfit/summary.json" ] && { echo "  SKIP $TAG (done)"; continue; }
    [ -f "$O/EVAL_SKIP" ] && { echo "  SKIP $TAG (marked EVAL_SKIP)"; continue; }
  fi
  if [ "${STABLE_CHECK:-0}" = "1" ]; then
    SZ1=$(stat -c%s "$CK" 2>/dev/null || echo 0)
    sleep 20
    SZ2=$(stat -c%s "$CK" 2>/dev/null || echo 0)
    if [ "$SZ1" != "$SZ2" ] || [ "$SZ1" = "0" ]; then
      echo "  SKIP $TAG (ckpt still writing: $SZ1 -> $SZ2)"
      continue
    fi
  fi

  echo
  echo "================ $B (tag=$TAG) ================"
  echo "$CK" > "$O/ckpt_path.txt"
  T0=$(date +%s)
  "$PY" "$EV" \
    --ckpt "$CK" \
    --config "$CFG" \
    --data-root "$DATA" \
    --scenes-file "$SCENES" \
    --out "$O/ctxfit" \
    --views "$VIEWS" \
    --fixture "$FIXTURE" \
    --self-consistency \
    --finesplat-repo "$FSREPO" \
    --mvp-repo "$MVP"
  RC=$?
  DT=$(( $(date +%s) - T0 ))
  echo "  EXIT=$RC elapsed=${DT}s"
  [ $RC -ne 0 ] && RC_ALL=1

  if [ -f "$O/ctxfit/summary.json" ]; then
    "$PY" - "$O/ctxfit/summary.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
cp = d.get("ctx_psnr_mean"); cf = d.get("ctx_flat_baseline")
n = d.get("n_scenes"); ns = d.get("n_skipped")
gap = d.get("ctx_minus_tgt_db")
print("  [step %s] ctx %.3f dB | flat %.3f | 增益 %+0.3f dB | n=%s skipped=%s"
      % (d.get("step"), cp if cp is not None else float("nan"),
         cf if cf is not None else float("nan"),
         (cp - cf) if (cp is not None and cf is not None) else float("nan"), n, ns))
# 自一致模式下 gap 必须为 None：这是 50 号四处改造是否生效的现场证据
if gap is not None:
    print("  ⚠️ ctx_minus_tgt_db=%r（自一致模式应为 None，50 号改造可能未生效）" % gap)
if ns not in (0, None):
    print("  ⚠️ n_skipped=%s ≠ 0：本次评测**不得**进入对比表（方案 §7.5 第 3 条）" % ns)
PYEOF
    # 场景完整性硬断言
    "$PY" - "$O/ctxfit/summary.json" "$SCENES" "$TAG" <<'PYEOF' || RC_ALL=1
import json, sys
d = json.load(open(sys.argv[1]))
want = {l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
got = {r["scene"] for r in d.get("per_scene", [])}
ns = d.get("n_skipped")
tag = sys.argv[3]
bad = []
if ns not in (0, None):
    bad.append(f"n_skipped={ns}≠0")
if got != want:
    bad.append(f"实评场景集≠冻结清单（缺 {len(want-got)}、多 {len(got-want)}）")
if bad:
    print(f"  ❌ {tag} 完整性不通过: {'; '.join(bad)}")
    sys.exit(1)
print(f"  ✅ {tag} 完整性通过（{len(got)} 场景，skipped=0）")
PYEOF
  else
    echo "  WARN: no summary.json for $TAG"
    RC_ALL=1
  fi
done

echo
echo "===== 汇总（10v 自一致）====="
"$PY" - "$OUT" <<'PYEOF'
import json, os, sys
root = sys.argv[1]
rows = []
for tag in sorted(os.listdir(root)):
    p = os.path.join(root, tag, "ctxfit", "summary.json")
    if os.path.isfile(p):
        d = json.load(open(p))
        # 只收「自一致 + skipped=0」的行进曲线，别的会污染均值可比性
        if d.get("mode") != "self_consistency":
            print("  SKIP %s（mode=%s，非自一致）" % (tag, d.get("mode")))
            continue
        if d.get("n_skipped") not in (0, None):
            print("  SKIP %s（skipped=%s）" % (tag, d.get("n_skipped")))
            continue
        rows.append(d)
if not rows:
    print("  NO_RESULT")
    sys.exit(1)
rows.sort(key=lambda d: int(d.get("step") or 0))
print("  %9s %10s %10s %10s %6s" % ("step", "ctx_psnr", "flat", "gain", "n"))
for d in rows:
    cp, cf = d.get("ctx_psnr_mean"), d.get("ctx_flat_baseline")
    g = (cp - cf) if (cp is not None and cf is not None) else float("nan")
    print("  %9s %10.3f %10.3f %+10.3f %6s"
          % (d.get("step"), cp, cf, g, d.get("n_scenes")))
# 首末对比（自一致口径下这是「续训有没有用」的唯一依据）
if len(rows) >= 2:
    a, b = rows[0], rows[-1]
    d0 = (a["ctx_psnr_mean"] - a["ctx_flat_baseline"])
    d1 = (b["ctx_psnr_mean"] - b["ctx_flat_baseline"])
    print()
    print("  增益（相对 flat）: %+.3f → %+.3f dB（跨度 %+.3f）"
          % (d0, d1, d1 - d0))
    print("  PSNR 绝对:        %.3f → %.3f dB（%+.3f）"
          % (a["ctx_psnr_mean"], b["ctx_psnr_mean"],
             b["ctx_psnr_mean"] - a["ctx_psnr_mean"]))
out = os.path.join(root, "curve.json")
json.dump(rows, open(out, "w", encoding="utf-8", newline="\n"),
          ensure_ascii=False, indent=2)
print("  curve: %s" % out)
PYEOF
echo "  EXIT_AGG=$RC_ALL"
echo "EXP448_EVAL_DONE n=${#CKPTS[@]} rc=$RC_ALL"
exit $RC_ALL

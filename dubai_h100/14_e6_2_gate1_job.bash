#!/bin/bash
#SBATCH --job-name=e6_2_gate1
#SBATCH --partition=uae-dubai-0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out

# 14 号：E6-2 **闸门 1**（1 卡）：对某段 A 的若干档 ckpt 与起点，评几何是否学进去（E6-2 §5 趋势判据）。
#   ① 90 号：Hypersim test（有 GT）输入视角 dist 误差 + target 渲染深度误差 + floater + 近/中/远三档
#   ② 91 号：DL3DV test（无 GT）跨视角 z 一致性 AbsRel / p90
#   ③ 71 号诊断：起点 vs 末档的 dist / opacity 分布（与 06 号同口径）
# 必填：E6_2_STAGE（默认 A2）。可选：E6_2_CKPTS=20000,40000,60000；E6_2_GATE_LIMIT=40（91 号场景数上限）。
# 产出：$E6_2_BASE/gate1_<stage>/{geom90.json,cons91.json,diag_*.json,summary.txt}
set -o pipefail
SCRIPT_DIR="${DUBAI_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[ -f "$SCRIPT_DIR/_env.sh" ] || { echo "❌ 找不到 _env.sh；导出 DUBAI_DIR=<仓>/dubai_h100" >&2; exit 1; }
REPO_DIR="${DUBAI_MC:-$(dirname "$SCRIPT_DIR")}"
source "$SCRIPT_DIR/_env.sh"
FS="$REPO_DIR/finesplat"
STAGE="${E6_2_STAGE:-A2}"
CKPTS="${E6_2_CKPTS:-20000,40000,60000}"
LIMIT="${E6_2_GATE_LIMIT:-40}"
OUT=$(ls -1d "$E6_2_BASE"/formal_${STAGE}_8gpu_b* 2>/dev/null | tail -1)
[ -n "$OUT" ] || die "未见 formal_${STAGE}_8gpu_b*"
CFG="$OUT/e6_2_formal_${STAGE}.yaml"
CK="$OUT/ckpt_formal"
REF_DIR="$(dirname "$E6_2_E3_CKPT")"
G="$E6_2_BASE/gate1_${STAGE}"; mkdir -p "$G"
echo "🚀 [14] 闸门 1 段=$STAGE $(date -Is) job=${SLURM_JOB_ID:-manual} HEAD=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null)"

# Hypersim test 清单：分片清单是相对路径，按各自 part 目录转绝对后合并
HS="$E6_2_BASE/lists/hypersim_test_abs.txt"
: > "$HS"
for p in 0 1 2 3; do
    f="$DATASETS_DIR/hypersim_fs/part$p/lists/test.txt"
    [ -f "$f" ] || continue
    sed "s#^../#$DATASETS_DIR/hypersim_fs/part$p/#" "$f" >> "$HS"
done
echo "  Hypersim test: $(wc -l < "$HS") 轨迹；DL3DV test: $(wc -l < "$DL3DV_960_TEST") 场景（91 号限 $LIMIT）"

ck_args=(); labels="B"
ck_args+=(--ckpt "B=$E6_2_E3_CKPT")
for s in ${CKPTS//,/ }; do
    f="$CK/ckpt_$(printf '%016d' "$s").pt"
    [ -f "$f" ] || die "缺 $f"
    ck_args+=(--ckpt "A${s}=$f"); labels="$labels A${s}"
done
cd "$E6_2_REPO_2X" || die "cd 仓根失败"

echo "## ① 90 号 Hypersim target 深度（$labels）"
"$E6_2_PY" "$FS/90_eval_depth_geometry.py" --repo "$E6_2_REPO_2X" --scenes-file "$HS" \
    "${ck_args[@]}" --cfg "$CFG" --res "$E6_2_RES" --windows-per-scene 2 --out "$G/geom90.json" || die "90 号失败"
echo "## ② 91 号 DL3DV 一致性"
"$E6_2_PY" "$FS/91_eval_depth_consistency.py" --repo "$E6_2_REPO_2X" --scenes-file "$DL3DV_960_TEST" \
    "${ck_args[@]}" --cfg "$CFG" --res "$E6_2_RES" --windows-per-scene 1 --limit "$LIMIT" --out "$G/cons91.json" || die "91 号失败"
echo "## ③ 71 号诊断（起点 vs 末档）"
last="${CKPTS##*,}"
mkdir -p "$G/ref" "$G/last"; ln -sf "$E6_2_E3_CKPT" "$G/ref/"; ln -sf "$CK/ckpt_$(printf '%016d' "$last").pt" "$G/last/"
"$E6_2_PY" "$FS/71_diag_gaussian_health.py" --repo "$E6_2_REPO_2X" --ckpt-dir "$G/ref" --config "$CFG" \
    --data-list "$DL3DV_960_TEST" --scenes 4 --in-res "$E6_2_RES" --tgt-res "$E6_2_RES" --out "$G/diag_ref.json" || warn "71 号起点诊断失败"
"$E6_2_PY" "$FS/71_diag_gaussian_health.py" --repo "$E6_2_REPO_2X" --ckpt-dir "$G/last" --config "$CFG" \
    --data-list "$DL3DV_960_TEST" --scenes 4 --in-res "$E6_2_RES" --tgt-res "$E6_2_RES" --out "$G/diag_last.json" || warn "71 号末档诊断失败"

"$E6_2_PY" - "$G" <<'PY'
import json, sys, os
g = sys.argv[1]
def load(n):
    p = os.path.join(g, n)
    return json.load(open(p)) if os.path.exists(p) else {}
lines = []
for n, title in (("geom90.json", "90 号 Hypersim（有 GT）"), ("cons91.json", "91 号 DL3DV 一致性")):
    d = load(n)
    if not d: continue
    lines.append(f"== {title}")
    res = d.get("results") or d.get("ckpts") or {k: v for k, v in d.items() if isinstance(v, dict)}
    keys = ["in_mae_m", "tgt_mae_m", "tgt_absrel", "tgt_delta1", "tgt_floater", "tgt_cov", "psnr", "dist_cv",
            "tgt_near_mae_m", "tgt_mid_mae_m", "tgt_far_mae_m", "cons_absrel", "cons_p90"]
    for lab, r in res.items():
        s = r.get("summary", r) if isinstance(r, dict) else {}
        lines.append(f"  {lab:8s} " + "  ".join(f"{k}={s.get(k):.4g}" if isinstance(s.get(k), (int, float)) else f"{k}=na" for k in keys if k in s))
open(os.path.join(g, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
PY
echo "🎉 E6_2_GATE1_DONE → $G/summary.txt"

#!/usr/bin/env bash
# 75 号：74 号的 34 例批量壳（海思 v2，自训 1-b，224 输入 / 704 渲染）。
#
# 用法：
#   bash 75_batch_1b_hisilicon.sh                    # 全量 34 例
#   CASES=case1,case2 bash 75_batch_1b_hisilicon.sh  # 指定子集
#   CKPT=.../ckpt_0000000000085000_ema.pt bash 75_batch_1b_hisilicon.sh
#
# ⚠️ 不吞退出码：每个 case 记 rc，末尾汇总，任一失败则整体非 0。
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code
FSDIR=$MC/finesplat

DATA="${DATA:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
CKPT="${CKPT:-/mnt/d/output/model/finesplat/1b/ckpt_0000000000070000_ema.pt}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/fs_1b_224}"
CASES="${CASES:-}"

cd "$FSDIR" || exit 1
mkdir -p "$OUT_ROOT"

if [ -n "$CASES" ]; then
    LIST=$(echo "$CASES" | tr ',' '\n' | sed 's/$/_nopose_recentered/')
else
    LIST=$(ls -1d "$DATA"/case*_nopose_recentered 2>/dev/null | xargs -n1 basename)
fi

SUM="$OUT_ROOT/_summary.csv"
[ -f "$SUM" ] || echo "case,n_views,psnr_mean,psnr_min,psnr_max,alpha_mean,n_gaussians,rc" > "$SUM"

FAIL=0; N=0
for c in $LIST; do
    d="$DATA/$c"
    [ -d "$d" ] || { echo "⚠️ 缺目录 $d，跳过"; FAIL=$((FAIL+1)); continue; }
    o="$OUT_ROOT/${c%%_nopose_recentered}"
    echo "=== [$((N+1))] $c"
    "$PY" 74_infer_1b_hisilicon.py --case-dir "$d" --out "$o" --ckpt "$CKPT" \
        2>&1 | grep -E "mean PSNR|❌|Traceback|Error" | head -4
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ] && [ -f "$o/psnr.json" ]; then
        "$PY" - "$o/psnr.json" "$SUM" "$c" "$rc" <<'PYEOF'
import json, sys
p, sumf, case, rc = sys.argv[1:5]
d = json.load(open(p, encoding="utf-8"))
v = list(d["psnr_per_view"].values())
with open(sumf, "a", encoding="utf-8", newline="\n") as f:
    f.write("%s,%d,%.4f,%.4f,%.4f,%.4f,%d,%s\n" % (
        case, len(v), d["psnr_mean"], min(v), max(v),
        d["alpha_mean"], d["n_gaussians"], rc))
PYEOF
    else
        echo "❌ $c 失败 rc=$rc"
        FAIL=$((FAIL+1))
        echo "$c,0,0,0,0,0,0,$rc" >> "$SUM"
    fi
    N=$((N+1))
done

echo
echo "=== 汇总（$N 例，失败 $FAIL）==="
"$PY" - "$SUM" <<'PYEOF'
import csv, sys, statistics
rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if r["rc"] == "0"]
if not rows:
    print("没有成功的 case"); raise SystemExit(1)
ps = [float(r["psnr_mean"]) for r in rows]
print("  n=%d  mean=%.4f  median=%.4f  min=%.4f  max=%.4f" % (
    len(ps), statistics.mean(ps), statistics.median(ps), min(ps), max(ps)))
print("  alpha 均值 %.4f" % statistics.mean(float(r["alpha_mean"]) for r in rows))
PYEOF
echo "💾 $SUM"
exit $((FAIL > 0 ? 1 : 0))

#!/usr/bin/env bash
# 77 号：76 号的 34 例批量壳（1-b 海思内插轨迹视频）。
#
# 用法：
#   bash 77_batch_1b_video.sh
#   CASES=case1,case2 bash 77_batch_1b_video.sh
#
# ⚠️ 不吞退出码：任一 case 失败则整体非 0。
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
FSDIR=/mnt/c/code/media_code/finesplat

DATA="${DATA:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
CKPT="${CKPT:-/mnt/d/output/model/finesplat/1b/ckpt_0000000000070000_ema.pt}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/threeway_1b_video}"
CASES="${CASES:-}"

cd "$FSDIR" || exit 1
mkdir -p "$OUT_ROOT"

if [ -n "$CASES" ]; then
    LIST=$(echo "$CASES" | tr ',' '\n')
else
    LIST=$(ls -1d "$DATA"/case*_nopose_recentered 2>/dev/null | xargs -n1 basename | sed 's/_nopose_recentered//')
fi

FAIL=0; N=0
for c in $LIST; do
    d="$DATA/${c}_nopose_recentered"
    [ -d "$d" ] || { echo "⚠️ 缺 $d"; FAIL=$((FAIL+1)); continue; }
    o="$OUT_ROOT/$c/my1b"
    [ -f "$o/walkthrough.mp4" ] && { echo "⏭️  $c 已存在"; N=$((N+1)); continue; }
    echo "=== [$((N+1))] $c"
    "$PY" 76_render_1b_hisilicon_video.py --case-dir "$d" --out "$o" --ckpt "$CKPT" \
        2>&1 | grep -E "💾|❌|Traceback|Error" | head -3
    rc=${PIPESTATUS[0]}
    [ "$rc" -ne 0 ] && { echo "❌ $c 失败 rc=$rc"; FAIL=$((FAIL+1)); }
    N=$((N+1))
done

echo
echo "=== 视频 $N 例，失败 $FAIL ==="
echo "💾 $OUT_ROOT"
exit $((FAIL > 0 ? 1 : 0))

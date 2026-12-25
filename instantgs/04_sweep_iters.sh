#!/usr/bin/env bash
# instantgs/04_sweep_iters.sh — 扫迭代数，定位自有数据上的收敛点
#
# 背景（2026-12-25 实测）：官方默认 1000 步在自有 Remy 人像数据上严重欠拟合
#   - 默认档 1000 步：train PSNR 18.90 / test 15.89，高斯 896K
#   - Quality 档 1600 步：高斯只剩 2131（剪枝参数与本场景尺度不匹配）
# 官方 1000 步是为 Mip-NeRF360/T&T/DB 调的（get_scene_radius ≈ 3~6），
# 本场景 radius=1.035（相机只在 1m 内、人物特写），尺度差 3~5 倍。
#
# 用法：
#   CUSTOM_SCENE=~/data/instantgs/custom/remy_0426 bash instantgs/04_sweep_iters.sh
#   ITERS_LIST="1000 3000 7000" bash instantgs/04_sweep_iters.sh
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

SRC="${CUSTOM_SCENE:?必须设 CUSTOM_SCENE=<03_convert_capture.sh 输出目录>}"
ITERS_LIST="${ITERS_LIST:-1000 3000 7000 15000}"
NAME="$(basename "$SRC")"

if [ ! -f "$SRC/sparse/0/images.bin" ]; then
    echo "❌ 缺少 $SRC/sparse/0/images.bin" >&2
    exit 1
fi

echo "=============================================================="
echo " InstantGS 迭代数扫描"
echo " 官方 HEAD : $(git -C "$INSTANTGS_DIR" rev-parse --short HEAD)"
echo " 场景      : $SRC"
echo " 迭代数    : $ITERS_LIST"
echo " GPU       : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " 固定参数  : -i images --compact_box_mult 0.25 --lambda_dssim 0.65"
echo "            （官方 Deep Blending 档；不改剪枝/密度参数，只改步数）"
echo "=============================================================="

cd "$INSTANTGS_DIR" || exit 1

SUMMARY=/tmp/instantgs_sweep_${NAME}.txt
: > "$SUMMARY"

for IT in $ITERS_LIST; do
    OUT="$INSTANTGS_RESULTS_DIR/${NAME}_it${IT}"
    mkdir -p "$OUT"
    echo ""
    echo "──────── iters=$IT ────────"
    python -u train.py -s "$SRC" -m "$OUT" --eval --iterations "$IT" \
        -i images --compact_box_mult 0.25 --lambda_dssim 0.65 \
        2>&1 | tee "/tmp/instantgs_${NAME}_it${IT}.log" | grep -E "Gaussian number|Training time|Structure tensor" || true

    python -u render.py -m "$OUT" --iteration "$IT" --skip_metrics 2>&1 | tail -2 || true

    # 自行算 train/test PSNR（官方 render.py 只报 test，且不打印 train 指标）
    python - "$OUT" "$IT" <<'PY' | tee -a "$SUMMARY"
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
out, iters = Path(sys.argv[1]), sys.argv[2]
res = json.load(open(out/"results.json")).get(f"ours_{iters}", {})

def psnr_of(tag):
    d = out/tag/f"ours_{iters}"
    rd, gd = d/"renders", d/"gt"
    if not rd.exists():
        return None
    vals = []
    for f in sorted(rd.glob("*.png")):
        g = gd/f.name
        if not g.exists():
            continue
        r = np.asarray(Image.open(f).convert("RGB")).astype(np.float64)
        gg = np.asarray(Image.open(g).convert("RGB")).astype(np.float64)
        mse = ((r-gg)**2).mean()
        vals.append(10*np.log10(255.0**2/mse) if mse > 0 else 99.0)
    return (len(vals), float(np.mean(vals))) if vals else None

tr, te = psnr_of("train"), psnr_of("test")
print(f"iters={iters:>6}  N={res.get('gaussian_number','?'):>9}  "
      f"time={res.get('train_time_sec',0):6.2f}s  st={res.get('structure_tensor_time_sec',0):.3f}s  "
      f"train={tr[1] if tr else float('nan'):6.2f}(n={tr[0] if tr else 0})  "
      f"test={te[1] if te else float('nan'):6.2f}(n={te[0] if te else 0})  "
      f"mem={res.get('peak_memory_bytes',0)/2**30:.2f}GiB")
PY
done

echo ""
echo "=============================================================="
echo " 汇总（$SUMMARY）"
echo "=============================================================="
cat "$SUMMARY"

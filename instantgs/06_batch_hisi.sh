#!/usr/bin/env bash
# instantgs/06_batch_hisi.sh — 海思端侧数据批量跑 InstantGS
#
# 数据集：D:\dataset\测试数据\海思端侧重建拍摄数据v2（34 case，每 case 10 张 704²）
#   自带 COLMAP sparse（colmap_sfm_results/sparse/0），相机模型是 OPENCV → 需转 PINHOLE
#   FineSplat 基线在同目录 _batch_quad_summary.csv（s1_np/s2_np/s1_p/s2_p 四档）
#
# ⚠️ 口径（务必先读）：
#   - InstantGS 默认每 8 张留 1 张做测试 → 10 帧 = 8 训练 / 2 测试
#   - FineSplat 基线评的是「10 张输入视角自身」
#   - 所以本脚本同时算 train PSNR（对齐 FineSplat 口径）与 test PSNR（InstantGS 官方口径）
#   - InstantGS 吃 COLMAP 位姿 + 604 个稀疏点；FineSplat 无位姿自估 → 难度不对等，
#     对比时必须标注
#
# 用法：
#   bash instantgs/06_batch_hisi.sh              # 全部 case
#   CASES="case1_nopose_recentered case2_nopose_recentered" bash instantgs/06_batch_hisi.sh
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

HISI_ROOT="${HISI_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT_ROOT="$INSTANTGS_DATA_DIR/hisi"
RES_ROOT="$INSTANTGS_RESULTS_DIR/hisi"
ITERS="${ITERS:-1000}"
SUMMARY="${SUMMARY:-/tmp/instantgs_hisi_summary.csv}"

if [ ! -d "$HISI_ROOT" ]; then
    echo "❌ 数据集不存在: $HISI_ROOT" >&2
    exit 1
fi

# case 列表
if [ -n "${CASES:-}" ]; then
    CASE_LIST="$CASES"
else
    CASE_LIST=$(cd "$HISI_ROOT" && ls -d case*_nopose_recentered 2>/dev/null | sort -V)
fi
N=$(echo "$CASE_LIST" | wc -w)
echo "=============================================================="
echo " InstantGS × 海思端侧数据 批量"
echo " 官方 HEAD : $(git -C "$INSTANTGS_DIR" rev-parse --short HEAD)"
echo " 数据集    : $HISI_ROOT"
echo " case 数   : $N"
echo " 迭代数    : $ITERS"
echo " GPU       : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " 汇总      : $SUMMARY"
echo "=============================================================="

export INSTANTGS_DIR
mkdir -p "$OUT_ROOT" "$RES_ROOT"
echo "case,n_train,n_test,gaussians,train_time_sec,st_time_sec,train_psnr,test_psnr,test_ssim,test_lpips,mem_gib" > "$SUMMARY"

cd "$INSTANTGS_DIR" || exit 1
IDX=0
for CASE in $CASE_LIST; do
    IDX=$((IDX + 1))
    CD="$HISI_ROOT/$CASE"
    SC="$OUT_ROOT/$CASE"
    MD="$RES_ROOT/$CASE"
    echo ""
    echo "──────── [$IDX/$N] $CASE ────────"

    if [ ! -d "$CD/colmap_sfm_results/sparse/0" ]; then
        echo "  ⚠️ 缺 COLMAP sparse，跳过"; continue
    fi

    # 转换（幂等：已转好则跳过重解码）
    if [ ! -f "$SC/sparse/0/images.bin" ]; then
        python "$SCRIPT_DIR/05_convert_hisi.py" --case_dir "$CD" --out_dir "$SC" 2>&1 | tail -8 || {
            echo "  ❌ 转换失败，跳过"; continue; }
    else
        echo "  已转换，跳过"
    fi

    mkdir -p "$MD"
    python -u train.py -s "$SC" -m "$MD" --eval --iterations "$ITERS" \
        -i images --compact_box_mult 0.25 --lambda_dssim 0.65 \
        > "/tmp/igs_${CASE}.log" 2>&1 || { echo "  ❌ 训练失败，见 /tmp/igs_${CASE}.log"; continue; }

    python -u render.py -m "$MD" --iteration "$ITERS" > "/tmp/igs_${CASE}_render.log" 2>&1 || true
    python -u render.py -m "$MD" --iteration "$ITERS" --render_train --skip_test \
        > "/tmp/igs_${CASE}_train.log" 2>&1 || true

    python - "$MD" "$ITERS" "$CASE" >> "$SUMMARY" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
md, iters, case = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
res = json.load(open(md/"results.json")).get(f"ours_{iters}", {})

def psnr_of(tag):
    d = md/tag/f"ours_{iters}"
    rd, gd = d/"renders", d/"gt"
    if not rd.exists():
        return 0, float("nan")
    vals = []
    for f in sorted(rd.glob("*.png")):
        g = gd/f.name
        if not g.exists():
            continue
        r = np.asarray(Image.open(f).convert("RGB")).astype(np.float64)
        gg = np.asarray(Image.open(g).convert("RGB")).astype(np.float64)
        m = ((r-gg)**2).mean()
        vals.append(10*np.log10(255.0**2/m) if m > 0 else 99.0)
    return len(vals), (float(np.mean(vals)) if vals else float("nan"))

ntr, ptr = psnr_of("train")
nte, pte = psnr_of("test")
print(",".join([
    case, str(ntr), str(nte), str(res.get("gaussian_number", "")),
    f"{res.get('train_time_sec', float('nan')):.3f}",
    f"{res.get('structure_tensor_time_sec', float('nan')):.4f}",
    f"{ptr:.3f}", f"{pte:.3f}",
    f"{float(res.get('SSIM', float('nan'))):.4f}",
    f"{float(res.get('LPIPS', float('nan'))):.4f}",
    f"{res.get('peak_memory_bytes', 0)/2**30:.2f}",
]))
PY
    tail -1 "$SUMMARY"
done

echo ""
echo "=============================================================="
echo " 汇总"
echo "=============================================================="
cat "$SUMMARY"
python - "$SUMMARY" <<'PY'
import csv, sys, statistics as st
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print("(无数据)"); raise SystemExit
tr = [float(r["train_psnr"]) for r in rows if r["train_psnr"] not in ("", "nan")]
te = [float(r["test_psnr"]) for r in rows if r["test_psnr"] not in ("", "nan")]
tm = [float(r["train_time_sec"]) for r in rows if r["train_time_sec"] not in ("", "nan")]
print()
print(f"case 数        : {len(rows)}")
print(f"train PSNR     : mean={st.mean(tr):.3f}  min={min(tr):.3f}  max={max(tr):.3f}")
print(f"test  PSNR     : mean={st.mean(te):.3f}  min={min(te):.3f}  max={max(te):.3f}")
print(f"train_time_sec : mean={st.mean(tm):.3f}  min={min(tm):.3f}  max={max(tm):.3f}")
print()
print("⚠️ train PSNR 对齐 FineSplat 的「输入视角自身」口径，但 InstantGS 只用 8 张训练（另 2 张做测试）")
print("⚠️ test PSNR 是 InstantGS 官方口径（留出视角），与 FineSplat 基线不可直接比")
PY

#!/usr/bin/env bash
# 68_run_scan.sh — WSL 冒烟/正式入口：扫全部海思例的自训自一致 PSNR。
#
# 用法：
#   bash 68_run_scan.sh            # 全部 34 例（约 34 × 1.5s + 模型加载 ≈ 2 分钟）
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code

CKPT="${CKPT:-/mnt/d/output/model/finesplat/ckpt_0000000000120000_ema.pt}"
SHA="${SHA:-5b91be72f2767449}"
OUT="${OUT:-/mnt/d/output/results/finesplat_results/20261207_stage1_video/_scan_120k.json}"

cd "$MC/finesplat" || exit 1
"$PY" 68_scan_selfpsnr.py --ckpt "$CKPT" --out "$OUT" --expect-sha256 "$SHA" 2>&1 | tail -50
echo "EXIT=$?"

#!/usr/bin/env bash
# 67b_batch_video.sh — 三场景 × 两权重（120K / 100K）批量渲轨迹视频。
#
# 用户 2026-12-07 口径：
#   · 权重：120K + 100K 都渲（PSNR 峰值是 100K 19.951，120K 是 19.922；但 120K 的
#     LPIPS/SSIM/锐度更好，两段并排能直接看出"峰值 vs 终点"的观感差）
#   · 场景：先 3 例（case1 环绕型 / case2 中位 / case18 最差）
#   · 轨迹：统一沿相机序列平滑推进（不闭环、不环绕）
#
# 产出（每场景每权重一份）：
#   D:\output\results\finesplat_results\20261207_stage1_video\<case>\<step>\
#       frames/frame_*.png, walkthrough.mp4, run.json
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code
CASES="/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2"
ROOT="${ROOT:-/mnt/d/output/results/finesplat_results/20261207_stage1_video}"
CKPT_DIR="/mnt/d/output/model/finesplat"

CASESEL="${CASESEL:-case1,case2,case18}"
RSIZE="${RSIZE:-448}"
RFPS="${RFPS:-24}"
FPS_PER_SEG="${FPS_PER_SEG:-12}"
BITRATE="${BITRATE:-8M}"
# 与官方权重渲染图对拍：默认关闭。旧 s1_p/rendering 是**官方权重**产物，
# 与自训 1-a 不是同一模型，拿它当"链路对不对"的判据会误判（实测只 21 dB）。
REFCHECK="${REFCHECK:-0}"

declare -A SHA=( [120000]="5b91be72f2767449" [100000]="32b872b3ce487f32" )
STEPS="${STEPS:-120000 100000}"

cd "$MC/finesplat" || exit 1
mkdir -p "$ROOT"

SUM="$ROOT/_summary.csv"
[ -f "$SUM" ] || echo "case,step,self_psnr,n_gaussians,fwd_sec,sec_per_frame,mp4_mb,link_psnr" > "$SUM"

IFS=',' read -ra WANT <<< "$CASESEL"
for cn in "${WANT[@]}"; do
  CASE="${cn}_nopose_recentered"
  [ -d "$CASES/$CASE" ] || { echo "⚠️ 跳过：$CASE 不存在"; continue; }
  for st in $STEPS; do
    CKPT="$CKPT_DIR/ckpt_$(printf '%016d' "$st")_ema.pt"
    [ -f "$CKPT" ] || { echo "⚠️ 跳过：缺 $CKPT"; continue; }
    OUT="$ROOT/$cn/$st"
    REFARG=""
    [ "$REFCHECK" = "1" ] && REFARG="--ref-rendering $CASES/$CASE/finesplat/s1_p/000001_${cn}/rendering"
    echo
    echo "════════ $cn @ ${st} ════════"
    "$PY" 67_render_stage1_video.py \
      --ckpt "$CKPT" --case-dir "$CASES/$CASE" --out "$OUT" \
      --size "$RSIZE" --fps "$RFPS" --frames-per-seg "$FPS_PER_SEG" \
      --bitrate "$BITRATE" --expect-sha256 "${SHA[$st]}" $REFARG \
      2>&1 | tail -12
    RC=${PIPESTATUS[0]}
    if [ "$RC" -ne 0 ]; then echo "❌ [$cn@$st] exit=$RC" >&2; continue; fi
    "$PY" - "$OUT" "$cn" "$st" "$SUM" <<'PY'
import json, sys
from pathlib import Path
out, case, step, summ = sys.argv[1:5]
d = json.loads((Path(out) / "run.json").read_text(encoding="utf-8"))
row = [case, step, d["self_consistency_psnr"], d["n_gaussians"],
       d["forward_sec"], d["render_sec_per_frame"], d["mp4_mb"],
       (d.get("check") or {}).get("psnr_single_vs_batch", "")]
p = Path(summ)
old = [l for l in p.read_text(encoding="utf-8").splitlines()[1:]
       if not l.startswith(f"{case},{step},")]
p.write_text("\n".join([p.read_text(encoding="utf-8").splitlines()[0]]
                       + old + [",".join(str(x) for x in row)]) + "\n",
             encoding="utf-8", newline="\n")
print(f"  📊 自一致 {d['self_consistency_psnr']} dB → 汇总 +1 行")
PY
  done
done

echo
echo "════════ 汇总 ════════"
cat "$SUM"

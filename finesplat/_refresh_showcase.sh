#!/usr/bin/env bash
# 40K 到手后的完整链路：评测 → 重新生成汇报材料 → 打印关键对比
# 前提：_wait_and_eval40.sh 已跑完（6v + ctx 都有报告）
set -o pipefail
MC=/mnt/c/code/media_code
PY=/home/velvet/miniconda3/envs/mvp/bin/python
OB=/home/velvet/output/stage1_eval_local
OUT=/mnt/d/output/results/finesplat_results/20261204_stage1_showcase

# 1) 确认 40K 的 6v 报告存在
if ! ls "$OB/6v/ckpt_40000_ema"/run_*/report.json >/dev/null 2>&1; then
  echo "❌ 40K 的 6v 评测还没完成，先跑 _wait_and_eval40.sh"
  exit 1
fi

# 2) 打印 8→9 份的完整序列，重点看 35K→40K
echo "===== 全序列 ====="
"$PY" - <<'PYEOF'
import glob, json, os
OB = "/home/velvet/output/stage1_eval_local/6v"
rows = []
for d in sorted(glob.glob(os.path.join(OB, "ckpt_*_ema"))):
    name = os.path.basename(d)
    try:
        step = int(name.split("_")[1])
    except (IndexError, ValueError):
        continue
    run = None
    for r in reversed(sorted(glob.glob(os.path.join(d, "run_*")))):
        rp = os.path.join(r, "report.json")
        if os.path.exists(rp):
            j = json.load(open(rp))
            if j.get("status") == "succeeded":
                run = r
                break
    if not run:
        continue
    rep = json.load(open(os.path.join(run, "report.json")))
    rows.append((step, rep["mean"]["psnr"], rep["mean"]["ssim"], rep["mean"]["lpips"]))
rows.sort()
prev = None
print(f"{'step':>7} {'PSNR':>7} {'SSIM':>6} {'LPIPS':>6} {'增量':>7}")
for s, p, ss, lp in rows:
    d = "" if prev is None else f"{p - prev:+.3f}"
    print(f"{s:>7} {p:>7.3f} {ss:>6.3f} {lp:>6.3f} {d:>7}")
    prev = p
PYEOF

# 3) 重新生成汇报材料（31 场景 × 3 帧）
echo "===== 重新生成汇报材料 ====="
cd "$MC/finesplat" || exit 1
"$PY" 60_make_showcase.py --out "$OUT" --n-scenes-detail 0 --n-frames 3 2>&1 | tail -6

echo "ALL_DONE_REFRESH"

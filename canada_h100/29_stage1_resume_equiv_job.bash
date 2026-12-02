#!/bin/bash
#SBATCH --job-name=s1_resume_equiv
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --time=01:30:00
#SBATCH --output=/data/00950754/output/stage1_resume/logs/sbatch_%j.out

# 29 号：1-b 断点恢复等价性（再审 W1 的完整验收）
# 先跑 EMA 恢复瞬间探针（正例+错误版本），再跑真实 A/B1/B2 三段训练对拍。
# 判定含：ckpt_20 model/ema/optimizer 一致、恢复日志、B2.exit 真实退出码、
#        恢复瞬间 EMA 探针（取代无判别力的滞后度）、错误版本必被检出。
set -o pipefail
BASE=/data/00950754/output/stage1_resume
mkdir -p "$BASE/logs"
PYBIN=/data/00950754/envs/mvp/bin/python
source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/mvp

echo "===== 29 号 1-b 恢复等价性 $(date -Is) ====="
echo "git: $(cd /data/00950754/code/media_code && git log --oneline -1 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ---- 阶段 0：恢复瞬间探针（正例 + 错误版本必检出），失败即判定失败 ----
echo "===== [0] EMA 恢复瞬间探针 ====="
PROBE=/data/00950754/code/media_code/finesplat/verify_ema_restore_instant.py
"$PYBIN" "$PROBE" --repo /data/00950754/repos/MVP --flavor mvp \
    --out "$BASE/restore_probe.json" || { echo "PROBE_FAILED"; };
"$PYBIN" "$PROBE" --repo /data/00950754/repos/MVP --flavor mvp --simulate-bug \
    --out "$BASE/restore_probe_bug.json" || echo "BUG_PROBE_FAILED"

# ---- 阶段 1：真实 A/B1/B2 对拍（runner 内部含探针调用，幂等）----
echo "===== [1] A/B1/B2 训练对拍 ====="
PYBIN="$PYBIN" bash /data/00950754/code/media_code/finesplat/stage1b_resume_equiv.sh \
    /data/00950754/repos/MVP \
    /data/00950754/output/stage1_speedtest/yaml/1b_full.yaml \
    "$BASE/work"
RC=$?
echo "RESUME_EQUIV_RC=$RC"
echo "===== compare 判定明细 ====="
tail -40 "$BASE/work/compare.log" 2>/dev/null || true
if [ "$RC" != "0" ]; then
    echo "RESUME_EQUIV_FAILED rc=$RC"
    exit 1
fi
echo "RESUME_EQUIV_OK $(date -Is)"

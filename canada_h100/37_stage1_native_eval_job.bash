#!/bin/bash
#SBATCH --job-name=stage1_native_eval
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/data/00950754/logs/stage1_native_eval_%j.out

# 37 号：1-a / 1-b 原生模型固定验证集评测（monitor31 v1 同帧身份）。
#
# 与 26 号（c 段）的区别：26 号走 FineSplat `inference_finesplat` + TwoExpertModel，
# 并对 ckpt ema 键集设了"必须等于官方 914 键"的硬门。1-a/1-b 是 228 键的纯 MVP，
# 那道门必然挡住（详见 finesplat/STAGE1_EXECUTION_PLAN.md 的机制性依据）。
# 本作业走独立的 finesplat/evaluate_stage1_native.py：
#   - 自一致门（ckpt.ema 键集/形状 == 本模型 state_dict），不用官方当参照；
#   - 必须走训练分支（inference_mode=False）。推理分支把 Prope 网格硬编码成
#     60x34（960x544），1-a 的 224²/ patch4 需要 28x28，会直接 assert 失败。
#
# 前置门（任一失败即不启动，避免跑 1 小时才发现评测器本身是错的）：
#   ① 评测脚本与负例测试在位，且负例测试在本节点 Python 下全绿；
#   ② gsplat 能真实 GPU render（只证加载不够）；
#   ③ 目标 ckpt 存在且非目录。
#
# 用法：
#   sbatch 37_stage1_native_eval_job.bash                     # 默认评 1-a 的 5K/10K/12K
#   CKPTS="/path/a.pt /path/b.pt" sbatch 37_stage1_native_eval_job.bash
#   CONFIG=/path/1b.yaml SCENE_LIMIT=2 sbatch ...             # 快速 2 场景冒烟
set -u -o pipefail

MC=/data/00950754/code/media_code
PY=/data/00950754/envs/mvp/bin/python
MVPROOT=/data/00950754/repos/MVP
FSROOT=/data/00950754/repos/FineSplat
DATAROOT=/data/sata/00950754/dl3dv/dl3dv_480_fs
OUT=${OUT:-/data/00950754/output/stage1_eval_native}
CONFIG=${CONFIG:-/data/sata/00950754/stage1_formal/yaml/1a.yaml}
VIEWS=${VIEWS:-6}
SCENE_LIMIT=${SCENE_LIMIT:-0}
SCENESET=${SCENESET:-monitor31}
STRICT=${STRICT:---strict}

EV=$MC/finesplat/evaluate_stage1_native.py
TEST=$MC/finesplat/test_eval_native.py
SMOKE=$MC/canada_h100/27_gsplat_gpu_smoke.py

# 默认评本轮 1-a 已保存的三份 ckpt（存在才评）
CKPTS=${CKPTS:-}
if [ -z "$CKPTS" ]; then
  CKPTS=$(ls /data/sata/00950754/stage1_formal/ckpt_1a/ckpt_*.pt 2>/dev/null | sort | tr '\n' ' ')
fi

mkdir -p "$OUT"
{ date -Is; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } \
  | tee "$OUT/job_meta_${SLURM_JOB_ID}.txt"

echo "===== [0] 前置核验 ====="
[ -f "$EV" ]   || { echo "EVAL_SCRIPT_MISSING: $EV"; exit 8; }
[ -f "$TEST" ] || { echo "EVAL_TEST_MISSING: $TEST"; exit 8; }
[ -f "$CONFIG" ] || { echo "CONFIG_MISSING: $CONFIG"; exit 8; }
echo "ckpts to eval: ${CKPTS:-<none>}"
[ -n "$CKPTS" ] || { echo "NO_CKPT: 没找到任何 ckpt"; exit 8; }

md5sum "$EV" "$TEST" "$CONFIG" | tee "$OUT/script_md5_${SLURM_JOB_ID}.txt"
git -C "$MC" log -1 --format="%H %ci %s" -- finesplat/evaluate_stage1_native.py \
  2>/dev/null | tee "$OUT/eval_script_commit_${SLURM_JOB_ID}.txt" || true

# 前置门 ①：负例回归必须在**本节点这个 Python** 下全绿。
# 否则等于拿一个"检不出错版本"的评测器去出正式数字。
echo "===== [1] 负例回归（必须全绿才继续） ====="
"$PY" "$TEST" "$EV" "/tmp/ev_native_selftest_${SLURM_JOB_ID}" 2>&1 \
  | tee "$OUT/selftest_${SLURM_JOB_ID}.txt"
if [ "${PIPESTATUS[0]}" != "0" ]; then
  echo "EVAL_SELFTEST_FAILED —— 评测器自身未通过负例回归，终止（不产出任何数字）"
  exit 10
fi

# 前置门 ②：gsplat 真实 GPU render+backward（只证加载不够）
if [ -f "$SMOKE" ]; then
  echo "===== [2] gsplat GPU smoke ====="
  "$PY" "$SMOKE" 2>&1 | tee "$OUT/gsplat_smoke_${SLURM_JOB_ID}.txt"
  if [ "${PIPESTATUS[0]}" != "0" ]; then
    echo "GS_SMOKE_FAIL —— 渲染环境不可用，终止"
    exit 9
  fi
else
  echo "GS_SMOKE_MISSING（跳过，但缺少渲染环境证据）: $SMOKE"
fi

FAILS=0
N=0
for CK in $CKPTS; do
  [ -e "$CK" ] || { echo "SKIP missing: $CK"; FAILS=$((FAILS+1)); continue; }
  N=$((N+1))
  LABEL=$(basename "$CK" .pt)
  echo ""
  echo "===== [3.$N] $LABEL ====="
  ARGS=(--repo "$MVPROOT" --fs-repo "$FSROOT" --config "$CONFIG" --ckpt "$CK"
        --data-root "$DATAROOT" --views "$VIEWS" --scene-set "$SCENESET"
        --out-base "$OUT" --label "$LABEL")
  [ "$STRICT" = "--strict" ] && ARGS+=(--strict)
  [ "$SCENE_LIMIT" != "0" ] && ARGS+=(--limit "$SCENE_LIMIT")
  "$PY" "$EV" "${ARGS[@]}" 2>&1 | tee "$OUT/eval_${LABEL}_${SLURM_JOB_ID}.log"
  RC=${PIPESTATUS[0]}
  echo "EVAL_EXIT($LABEL)=$RC"
  [ "$RC" = "0" ] || FAILS=$((FAILS+1))
done

echo ""
echo "===== [4] 汇总 ====="
echo "evaluated=$N failed=$FAILS"
if [ "$FAILS" != "0" ]; then
  echo "EVAL_DONE_WITH_FAILURES n=$N fails=$FAILS"
  exit 1
fi
echo "EVAL_ALL_OK n=$N  out=$OUT"

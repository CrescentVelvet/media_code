#!/bin/bash
#SBATCH --job-name=exp448_formal
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=96:00:00
#SBATCH --output=/data/sata/00950754/stage1_exp448/logs/sbatch_%j.out

# 44 号：448²/p8/10v 自一致实验的 **正式 85K 长训**
#
# 方案：finesplat/ABLATION_448_P8_GPP64.md（§3 视角语义、§5 显存、§6 转换、§7 评测）
#
# ── 与 38 号（1-b）的六处不同，全部已核过源码 ─────────────────────────
# | 项 | 38 号 1-b | 本脚本 |
# |---|---|---|
# | 起点 | 1-a 的 120K ckpt | **mvp.pt 经 9 号转换**（opacity 9→1） |
# | 模型类 | `model.mvp_offset.MVPModel` | `model.mvp.MVPModel`（per-pixel xyz） |
# | 高斯头 | 92 行（4×23） | **1472 行（64×23）** |
# | 视角 | 四桶 [6,12,24,32] | 单桶 10 / 10（严格自一致） |
# | 分辨率 | 224 | 448（`square_crop: true`，依赖预处理补丁） |
# | 数据 | `dl3dv_480_fs` | **`dl3dv_960_fs`**（不得与 480P 混用） |
#
# ── 为什么 stop_steps=85000 而 train_steps=120000（与 1-b 同口径）───
# `train_steps` 是 cosine 的 **horizon**（决定 lr 曲线形状），`stop_steps` 是停机点。
# 混写会让 lr 曲线与 1-b 不同，历史对照失效（38 号注释已记此事）。
#
# ── 有效 batch 的硬伤（必须写进报告）──────────────────────────────
# 官方 `batch_size_per_gpu: 8`（8 卡 = 64）。本实验 448² 且每视角 20 万高斯，
# 实测只可能 1 或 2（8 卡 = 8 或 16），**与官方差 4~8 倍**。
# 这不是「85K 步等价」，报告不得让读者误以为训练量相同。
#
# ── 与 43 号的关系（不许跳过 43）────────────────────────────────
# 43 号冒烟已测出 s/step 与显存峰值。本脚本读 `run_status_smoke.txt`
# 里的 `gpu_mem_peak_mib` 决定 batch，**并在 yaml 里写死**（方案 §3.2 冻结要求）。
# 没有 43 号的产出就直接跑本脚本 = 用猜的批大小训练 3~6 天，不接受。
set -o pipefail

STOP=${STOP_STEPS:-85000}
export STOP_STEPS=$STOP
BASE=/data/sata/00950754/stage1_exp448
LOGS=$BASE/logs
CK=$BASE/ckpt_exp448
YAML=$BASE/yaml
DMON=$BASE/dmon
EVAL_OUT=$BASE/ctx_fit
PYTRAIN=/data/00950754/envs/mvp/bin/python
PYGEN=/data/00950754/envs/finesplat/bin/python
REPO=/data/00950754/repos/MVP
MC=/data/00950754/code/media_code
FSDIR=$MC/finesplat
SRCCFG=$FSDIR/configs/stage1/exp448_p8_10v.server.yaml
CVT=$BASE/ckpt_mvp_p8_op0.pt
SMOKE_STATUS=$BASE/run_status_smoke.txt
LOG=$LOGS/exp448_formal.log
mkdir -p "$LOGS" "$YAML" "$CK" "$DMON"

echo "===== [0] 前置核验 $(date -Is) ====="
echo "${SLURM_JOB_ID:-unknown}" > "$BASE/last_job_formal"
fail() { echo "PREFLIGHT_FAIL: $*"; exit 1; }

# ── 0.1 43 号必须先跑过（否则 batch/s·step 全是猜的）
[ -f "$SMOKE_STATUS" ] || fail "缺 $SMOKE_STATUS —— 先跑 43 号冒烟，不许直接正式训练"
grep -q "status=ok" "$SMOKE_STATUS" || fail "43 号冒烟没通过（见 $SMOKE_STATUS），先修再谈正式"
SPS=$(grep -oE "sec_per_step_med=[0-9.]+" "$SMOKE_STATUS" | cut -d= -f2)
MEM=$(grep -oE "gpu_mem_peak_mib=[0-9]+" "$SMOKE_STATUS" | cut -d= -f2)
echo "  43 号实测: ${SPS:-?} s/step，显存峰值 ${MEM:-?} MiB"

# batch 决策：留 6 GiB 余量给评测/碎片（H100 80GiB ≈ 81920 MiB）
BATCH=1
if [ -n "${MEM:-}" ]; then
  # 若 batch=1 的峰值低于 34 GiB，则有希望上 batch=2（翻倍还要留余量）
  if [ "${MEM:-999999}" -lt 34816 ]; then
    BATCH=2
    echo "  ⇒ 峰值 <34GiB，尝试 batch_size_per_gpu=2（8 卡有效 batch=16）"
  else
    echo "  ⇒ 峰值 ${MEM}MiB ≥34GiB，batch 保持 1（8 卡有效 batch=8，官方是 64）"
  fi
else
  echo "  ⚠️ 冒烟没记到显存峰值，batch 保守取 1"
fi
export BATCH

# ── 0.2 代码 / 数据 / 补丁
[ -f "$REPO/train_stage3.py" ] || fail "缺 train_stage3.py"
[ -f "$SRCCFG" ] || fail "缺实验配置 $SRCCFG"
grep -q "\[stage1-repro\]" "$REPO/train_stage3.py" || fail "trainer 缺 [stage1-repro] 补丁"
grep -q "\[stage1c-w5\]" "$REPO/train_stage3.py" || fail "trainer 缺 [stage1c-w5] 补丁"
[ -d /data/sata/00950754/dl3dv/dl3dv_960_fs/train ] || fail "缺 960P 训练目录"
[ -f "$CVT" ] || fail "缺起点权重 $CVT"
[ -f "$FSDIR/01d_check_self_consistency.py" ] || fail "缺 01d 自一致断言脚本"

# square_crop 补丁：正式训练**必须**在（否则 448 是 960×540 的非等比拉伸）
if grep -q "\[stage1-repro\]" "$REPO/data/dataset.py" 2>/dev/null; then
  echo "  ✅ data/dataset.py 有 [stage1-repro] 补丁（square_crop 生效）"
else
  fail "data/dataset.py 缺 [stage1-repro] 补丁 ⇒ square_crop 被静默忽略，448×448 会是非等比拉伸。先打补丁（stage1ab_setup.py），或明确改方案接受拉伸再跑。"
fi

# ── 0.3 硬门：权重自检 + 配置断言
"$PYTRAIN" "$FSDIR/mvp_pt_to_p8_op0.py" --check-only --out "$CVT" \
  || fail "起点权重自检失败"
"$PYGEN" "$FSDIR/01f_check_exp448_config.py" --config "$SRCCFG" \
  || fail "01f 配置语义断言失败"

# ── 0.4 生成正式 yaml（源=实验配置；只改落盘/起点/步数/batch）
"$PYGEN" - <<'PYEOF'
import os, re, pathlib

SRC = "/data/00950754/code/media_code/finesplat/configs/stage1/exp448_p8_10v.server.yaml"
DST = "/data/sata/00950754/stage1_exp448/yaml/exp448_formal.yaml"
CK = "/data/sata/00950754/stage1_exp448/ckpt_exp448"
CVT = "/data/sata/00950754/stage1_exp448/ckpt_mvp_p8_op0.pt"
STOP = int(os.environ["STOP_STEPS"])
BATCH = int(os.environ["BATCH"])

txt = pathlib.Path(SRC).read_text(encoding="utf-8")

def setk(txt, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*$", lambda m: m.group(1) + str(val), txt)
    assert n == 1, f"{key} 期望 1 处，实际 {n}"
    return new

txt = setk(txt, "resume_ckpt", f'"{CVT}"')
txt = setk(txt, "checkpoint_dir", f'"{CK}"')
txt = setk(txt, "reset_training_state", "true")
txt = setk(txt, "train_steps", 120000)      # cosine horizon 不动
txt = setk(txt, "stop_steps", STOP)
txt = setk(txt, "checkpoint_every", 5000)
txt = setk(txt, "batch_size_per_gpu", f"[{BATCH}]")

pathlib.Path(DST).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(DST).write_text(txt, encoding="utf-8")

want = {
    "reset_training_state": "true",
    "train_steps": "120000",
    "stop_steps": str(STOP),
    "checkpoint_every": "5000",
    "batch_size_per_gpu": f"[{BATCH}]",
    "num_views": "[10]",
    "target_views": "[10]",
    "group_size": "2",
    "patch_size": "8",
    "sh_degree": "1",
    "opacity_degree": "0",
    "scale_bias": "-6.9",
    "opacity_bias": "-2.0",
    "lr": "0.0002",
    "warmup": "3000",
    "grad_accum_steps": "1",
    "grad_checkpoint_every": "1",
    "square_crop": "true",
    "use_amp": "true",
    "amp_dtype": "bf16",
}
new = pathlib.Path(DST).read_text(encoding="utf-8")
for k, v in want.items():
    m = re.search(rf"(?m)^\s*{k}:\s*(.+?)\s*(?:#.*)?$", new)
    assert m, f"生成后找不到 {k}"
    got = m.group(1).strip()
    assert got == v, f"{k} 期望 {v!r}，实际 {got!r}"
    print(f"  OK {k} = {v}")
m = re.search(r"(?m)^\s*class_name:\s*(.+?)\s*$", new)
assert m and m.group(1).strip() == "model.mvp.MVPModel", \
    f"class_name 应为 model.mvp.MVPModel，实际 {m.group(1) if m else None}"
print(f"  OK class_name = {m.group(1).strip()}")
print("yaml ->", DST)
PYEOF
[ $? = 0 ] || fail "正式 yaml 生成或断言失败"

# ── 0.5 数据清单形态（同 43 号，但正式训练要求覆盖足够）
DP=$("$PYGEN" - "$YAML/exp448_formal.yaml" <<'PYEOF'
import re, sys, pathlib
txt = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
m = re.search(r'(?m)^\s*data_path:\s*"?([^"\n]+)"?', txt)
print(m.group(1).strip() if m else "")
PYEOF
)
[ -f "${DP:-}" ] || fail "data_path 不存在: ${DP:-空}"
NLINE=$(grep -c . "$DP" 2>/dev/null || echo 0)
echo "  data_path=$DP（$NLINE 行）"
FIRST=$(grep -m1 . "$DP")
case "$FIRST" in
  *.json) ;;
  *) fail "data_path 首行不是 .json（是 '$FIRST'）—— 必须是相机 json 清单" ;;
esac
[ "$NLINE" -ge 1000 ] || fail "正式训练清单只有 $NLINE 行，960P 应接近 10347"

echo ""
echo "===== [1] 硬门：真 batch 自一致断言（01d，方案 §3.0.3）$(date -Is) ====="
# 这是四个硬门之一：证明 input_indices 与 target_indices 是**同一组帧**。
# 单卡跑 20 个 batch，几分钟，远便宜于「训练 3 天后才发现口径不对」。
SCENES=$BASE/exp448_eval_scenes.txt
if [ -f "$SCENES" ]; then
  CUDA_VISIBLE_DEVICES=0 "$PYTRAIN" "$FSDIR/01d_check_self_consistency.py" \
    --mvp-repo "$REPO" \
    --config "$YAML/exp448_formal.yaml" \
    --data-root /data/sata/00950754/dl3dv/dl3dv_960_fs \
    --scenes-file "$SCENES" \
    --expect-views 10 \
    --n-batches 20 \
    --out "$BASE/selfcons_check.json"
  [ $? = 0 ] || fail "01d 自一致断言失败（input/target 不是同一组帧，口径不成立）"
else
  echo "  ⚠️ 缺场景清单 $SCENES，跳过 01d"
  echo "     ⚠️ 这是硬门之一，跳过意味着「10 进 10 出自重建」未被证明。"
  echo "     ⇒ 请先跑 02b 生成清单（见方案 §7.5 的冻结要求），再提交本作业。"
  fail "缺 $SCENES，硬门无法执行（不允许跳过自一致断言）"
fi

echo ""
echo "===== [2] 正式长训 ${STOP} 步（8 卡，batch=${BATCH}）$(date -Is) ====="
echo "起点: $CVT（mvp.pt → opacity_degree=0 / patch=8）"
echo "有效 batch = ${BATCH}×8 = $((BATCH * 8))（官方 64，本实验必然更小，报告须写明）"
if [ -n "${SPS:-}" ]; then
  # 用 -v 传参，别在单引号 awk 程序里拼 "$STOP"（引号嵌套易错且难读）
  awk -v s="$SPS" -v n="$STOP" \
    'BEGIN{printf "  预估墙钟: %.1f h（按冒烟 %.2f s/step 线性外推，未计评测/重启）\n", s*n/3600, s}'
fi

source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/mvp
nvidia-smi dmon -s um -d 5 -f "$DMON/exp448_formal.csv" &
DMON_PID=$!
cd "$REPO"

LOG_LINES_BEFORE=$(wc -l < "$LOG" 2>/dev/null || echo 0)
echo "日志基线行数: ${LOG_LINES_BEFORE}"

env WANDB_MODE=offline OMP_NUM_THREADS=12 \
    "$PYTRAIN" -m torch.distributed.run --nproc_per_node 8 --master_port 29533 \
    train_stage3.py --config "$YAML/exp448_formal.yaml" > >(tee -a "$LOG") 2>&1 &
TRAIN=$!
trap 'echo "SIGTERM: 转给 trainer"; kill -TERM $TRAIN 2>/dev/null' TERM

tail_new() { tail -n +$((LOG_LINES_BEFORE + 1)) "$LOG" 2>/dev/null; }

# ── 启动断言（同 43 号，但正式训练一旦错就要立刻停，别烧 3 天）
echo "等待 trainer 载入..."
OK=0
for i in $(seq 1 90); do
  if tail_new | grep -aq "Loaded model from"; then OK=1; break; fi
  kill -0 $TRAIN 2>/dev/null || break
  sleep 10
done
[ "$OK" = "1" ] || { echo "LOAD_ASSERT_FAIL"; tail_new | tail -30;
                     kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null; exit 1; }
tail_new | grep -a "Loaded model from" | head -1

# ── 断言：missing 只能含 loss_computer.*（见 43 号同名断言的详细说明）
# 实测 MVPModel 228 键 vs mvp.pt 162 键，差的 66 个全是 VGG perceptual loss，
# 按设计来自 imagenet-vgg-verydeep-19.mat（loss.py:37-66，requires_grad=False）。
# `strict=False` 会掩盖主干缺键，所以必须显式检查前缀，别指望它报错。
LOADLINE=$(tail_new | grep -a "Loaded model from" | head -1)
if echo "$LOADLINE" | grep -aq "missing_keys="; then
  # ⚠️ `[^]]*` 非贪婪：用 `\(.*\)` 会把 `unexpected_keys=[]` 一并吃进来，
  #    「全是 loss_computer」也会被误判 FAIL（已实测踩到）。
  MISSING=$(echo "$LOADLINE" | sed -n "s/.*missing_keys=\[\([^]]*\)\].*/\1/p")
  BAD=$(echo "$MISSING" | tr ',' '\n' | tr -d " '[]" | grep -v '^$' \
        | grep -v '^loss_computer\.' | head -5)
  if [ -n "${BAD:-}" ]; then
    echo "LOAD_ASSERT_FAIL: 非 loss_computer 的主干键缺失，权重文件不对或转换丢键"
    echo "$BAD" | sed 's/^/       /'
    kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
    exit 1
  fi
  echo "  ✅ missing 全部是 loss_computer.*"
fi
if tail_new | grep -aqE "unexpected_keys=\['[^']" ; then
  echo "LOAD_ASSERT_FAIL: 出现 unexpected_keys（转换不该引入新键）"
  tail_new | grep -aE "unexpected_keys=" | head -2
  kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
  exit 1
fi

if tail_new | grep -aq "Resumed optimizer and lr_scheduler from"; then
  echo "RESET_ASSERT_FAIL: reset_training_state 未生效"
  kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
  exit 1
fi
echo "  ✅ 只取权重，无 optimizer 恢复"

FIRST=""
for i in $(seq 1 40); do
  FIRST=$(tail_new | grep -a -oE "Forwad step: +[0-9]+" | head -1 | grep -oE "[0-9]+")
  [ -n "${FIRST:-}" ] && break
  sleep 10
done
echo "  首步 = ${FIRST:-unknown}"
if [ -n "${FIRST:-}" ] && [ "${FIRST:-0}" -gt 1000 ]; then
  echo "START_STEP_ASSERT_FAIL: 首步 ${FIRST} 过大"
  kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
  exit 1
fi

# ── watchdog：每 10 分钟增量评测新 ckpt（5K 阶段验收的关键数据来源）
# ⚠️ 评测必须显式带 --self-consistency 与 10v fixture，且 config 指向本实验 yaml。
#    51 号的 cfg_for_ckpt 只认 224/92 行，1472 行会被判「无法判定阶段」而跳过，
#    所以这里**不能复用 51 号**，直接调 50 号（见 45 号说明）。
watchdog() {
  sleep 600
  while kill -0 $TRAIN 2>/dev/null; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
    if [ "${FREE:-0}" -ge 20000 ]; then
      echo "[watchdog] $(date -Is) 卡0余量 ${FREE}MiB，增量评测"
      CUDA_VISIBLE_DEVICES=0 SKIP_DONE=1 STABLE_CHECK=1 \
        CKPT_DIR="$CK" OUT="$EVAL_OUT" \
        bash "$MC/canada_h100/46_exp448_eval_job.bash" \
        >> "$LOGS/eval_watch_exp448.log" 2>&1
    else
      echo "[watchdog] $(date -Is) 卡0余量仅 ${FREE}MiB <20000，跳过"
    fi
    sleep 600
  done
}
watchdog &
WATCH=$!

wait $TRAIN
RC=$?
trap - TERM
kill $WATCH 2>/dev/null || true
sleep 10
kill "$DMON_PID" 2>/dev/null || true

echo ""
echo "===== [3] 收尾：补评剩余 ckpt + 结果核验 $(date -Is) ====="
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
if [ "${FREE:-0}" -ge 20000 ]; then
  CUDA_VISIBLE_DEVICES=0 SKIP_DONE=1 STABLE_CHECK=1 \
    CKPT_DIR="$CK" OUT="$EVAL_OUT" \
    bash "$MC/canada_h100/46_exp448_eval_job.bash" 2>&1 | tail -30
else
  echo "卡0余量 ${FREE}MiB，跳过收尾评测（可事后单独提 46 号）"
fi

STEPS=$(tail_new | grep -a -oE "Forwad step: +[0-9]+" | grep -oE "[0-9]+" | sort -n | tail -1)
SAVED=$(tail_new | grep -a -oE "Saved checkpoint at step [0-9]+" | grep -oE "[0-9]+" | sort -n | tail -1)
CKN=$(ls "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
LASTN=$(ls "$CK"/ckpt_*.pt 2>/dev/null | sort | tail -1)
OOM=$(tail_new | grep -acE "CUDA out of memory" 2>/dev/null); OOM=${OOM:-0}
NAN=$(tail_new | grep -acE "(loss|Loss|total).{0,24}(nan|NaN|inf|Inf)" 2>/dev/null); NAN=${NAN:-0}
HAS85=0; [ -f "$CK/ckpt_0000000000085000.pt" ] && HAS85=1

echo "trainer rc=$RC"
echo "终步=${STEPS:-0} 末次保存=${SAVED:-none} ckpt数=$CKN 最新=$LASTN"
echo "85K 判定档 ckpt 在位=$HAS85"
echo "OOM=$OOM NaN/Inf行=$NAN"

{
  echo "job=${SLURM_JOB_ID:-unknown} rc=$RC steps=${STEPS:-0} saved=${SAVED:-none} ckpts=$CKN has85k=$HAS85 oom=$OOM nan=$NAN"
  echo "batch_per_gpu=$BATCH eff_batch_8card=$((BATCH * 8)) smoke_sps=${SPS:-?}"
} > "$BASE/run_status_formal.txt"
cat "$BASE/run_status_formal.txt"

if [ "${STEPS:-0}" = "0" ] || [ "$CKN" = "0" ] || [ "$OOM" != "0" ] || [ "$NAN" != "0" ] || [ "$RC" != "0" ] || [ "$HAS85" != "1" ]; then
  echo "FORMAL_EXP448_FAILED rc=$RC steps=${STEPS:-0} ckpts=$CKN has85k=$HAS85 oom=$OOM nan=$NAN"
  exit 1
fi
echo "FORMAL_EXP448_DONE $(date -Is) steps=${STEPS} ckpts=$CKN has85k=1 batch=$BATCH"

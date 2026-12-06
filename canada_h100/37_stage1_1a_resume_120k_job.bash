#!/bin/bash
#SBATCH --job-name=stage1_1a_r2_120k
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=96:00:00
#SBATCH --output=/data/sata/00950754/stage1_formal/logs/sbatch_%j.out

# 37 号：1-a 从 25K 续训到 120K（R2），训练期间内嵌 watchdog 每 5K 抽查。
#
# 与 35 号（R1 首轮）的关系：
#   - 同一官方配置、同一落盘目录；checkpoint_dir 不变 → auto_resume_job 自动
#     从目录内最新 ckpt（=ckpt_0000000000025000.pt）恢复 model/ema/optimizer/
#     lr_scheduler/param_update_step。R1 已验证该链路（12K→25K 续跑成功）。
#   - stop_steps=120000：与官方 train_steps 相同，即"跑满官方计划"；LR cosine
#     horizon 仍为 120K，续训段曲线与官方可比（28 号已实证 stop_steps 不动调度）。
#   - --time=96h：95K 步 × 2.39s ≈ 63h，加评测同卡开销余量充足；分区时限
#     infinite，96h 是自设保险（防僵尸作业）。
#
# 抽查（用户要求"每 5K 保存一次，用 51/52 号抽查一次"）：
#   - 训练后台跑；前台 watchdog 每 10 分钟调一次 51 号（SKIP_DONE=1 增量模式，
#     只评新 ckpt），CUDA_VISIBLE_DEVICES=0 与训练同卡 0。
#   - 显存安全：训练每卡 fb≈56GB，50 号评测 6v 峰值 ~15GB，合计 ~71GB < 80GB；
#     且每轮评测前查卡 0 余量 <18GiB 就跳过本轮（宁可少一次抽查，不挤爆训练）。
#   - 评测失败（含 OOM）：不写 summary.json，下轮自动重试；51 号 STABLE_CHECK
#     保证不读正在写入的 ckpt。
#   - 51 号成功后 watchdog 对新增 step 补 52 号 diag（ctx/tgt 锐度/高频/结构）。
#
# 前置断言（任一失败即不启动）：
#   ① 同 35 号全部环境/数据/补丁检查；
#   ② ckpt_1a 最新 ckpt 恰为 25000 且含 model/ema/optimizer/lr_scheduler 与
#     param_update_step=25000（不是别的起点）；
#   ③ yaml 官方语义断言（train_steps=120000/warmup=3000/lr=2e-4/桶/保存周期）；
#   ④ 训练启动后 4 分钟内日志必须出现 "Resumed optimizer and lr_scheduler from
#     ... ckpt_0000000000025000.pt"——确认真的从 25K 恢复，否则杀掉退出
#     （静默从零开始白跑 60h 是最贵的失败模式）。
# 不要 set -u：conda activate 的激活脚本引用未绑定变量（NVCC_PREPEND_FLAGS）
# 会直接中断作业——作业 201395040 实测死在这一行（AGENTS.md 早有此戒）。
set -o pipefail
STOP=120000
export STOP_STEPS=$STOP
BASE=/data/sata/00950754/stage1_formal
LOGS=$BASE/logs
CK=$BASE/ckpt_1a
YAML=$BASE/yaml
EVAL_OUT=/data/sata/00950754/ctx_fit_all
PYGEN=/data/00950754/envs/finesplat/bin/python
PYTRAIN=/data/00950754/envs/mvp/bin/python
REPO=/data/00950754/repos/MVP
MC=/data/00950754/code/media_code
FSDIR=$MC/finesplat
LOG=$LOGS/1a_r2.log
mkdir -p "$LOGS" "$YAML" "$CK" "$BASE/dmon"

echo "===== [0] 前置核验 $(date -Is) ====="
echo "${SLURM_JOB_ID:-unknown}" > "$BASE/last_job"
fail() { echo "PREFLIGHT_FAIL: $*"; exit 1; }
[ -f "$REPO/train_stage3.py" ] || fail "缺 $REPO/train_stage3.py"
[ -f "$FSDIR/configs/stage1/app_backbone_pretrain.server.yaml" ] || fail "缺官方 1-a 配置"
[ -d /data/sata/00950754/dl3dv/dl3dv_480_fs/train ] || fail "缺训练数据目录"
[ -f "$REPO/data/dl3dv_train.txt" ] || fail "缺数据清单"
[ "$(wc -l < "$REPO/data/dl3dv_train.txt")" = "10347" ] || fail "数据清单不是 10347 行"
grep -q "\[stage1-repro\]" "$REPO/train_stage3.py" || fail "1-a trainer 缺 [stage1-repro] 补丁"
grep -q "\[stage1c-w5\]" "$REPO/train_stage3.py" || fail "1-a trainer 缺 [stage1c-w5] 补丁"
[ -f "$MC/canada_h100/51_stage1_ctxfit_all_job.bash" ] || fail "缺 51 号评测脚本"
[ -f "$FSDIR/52_diag_render_quality.py" ] || fail "缺 52 号诊断脚本"

# ② 起点断言：最新 ckpt 必须是带训练状态的完整 ckpt，且步数 == 期望起点
#    RESUME_FROM=空 → 自动取目录内最新（默认，2026-12-06 起 110K 中断续训用）
#    RESUME_FROM=<step> → 显式指定，防"以为从 110K 起实际从别处起"
LAST=$(ls "$CK"/ckpt_[0-9]*.pt 2>/dev/null | grep -v _ema | sort | tail -1)
[ -n "$LAST" ] || fail "目录内没有 ckpt: $CK"
if [ -n "${RESUME_FROM:-}" ]; then
  WANT=$(printf "%s/ckpt_%016d.pt" "$CK" "$RESUME_FROM")
  [ "$LAST" = "$WANT" ] || fail "最新 ckpt 不是指定的 $RESUME_FROM: $LAST"
fi
START_STEP=$(basename "$LAST" .pt | grep -oE '[0-9]{5,}')
"$PYGEN" - "$LAST" "$START_STEP" <<'PYEOF'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
want = int(sys.argv[2])
need = {"model", "ema", "optimizer", "lr_scheduler", "param_update_step"}
missing = need - set(ck.keys())
assert not missing, f"ckpt 缺键: {missing}"
assert ck["param_update_step"] == want, \
    f"param_update_step={ck['param_update_step']} != 文件名步数 {want}"
print(f"  OK 起点 ckpt 完整，param_update_step={want}")
PYEOF
[ $? = 0 ] || fail "起点 ckpt 结构断言失败"

# ③ yaml：官方配置 + stop_steps=120000（与 train_steps 相同 = 跑满官方计划）
"$PYGEN" - <<'PYEOF'
import os, re, pathlib

SRC = "/data/00950754/code/media_code/finesplat/configs/stage1/app_backbone_pretrain.server.yaml"
DST = "/data/sata/00950754/stage1_formal/yaml/1a_r2_120k.yaml"
CK = "/data/sata/00950754/stage1_formal/ckpt_1a"
STOP = int(os.environ["STOP_STEPS"])

txt = pathlib.Path(SRC).read_text(encoding="utf-8")

def setk(txt, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).+$", lambda m: m.group(1) + str(val), txt)
    assert n == 1, f"{key} 期望 1 处，实际 {n}"
    return new

txt = setk(txt, "checkpoint_dir", CK)
if not re.search(r"(?m)^\s*stop_steps:", txt):
    txt, n = re.subn(r"(?m)^(\s*train_steps:[^\n]*)$",
                     lambda m: m.group(1) + f"\n  stop_steps: {STOP}", txt, count=1)
    assert n == 1, "未找到 train_steps 行"
txt = setk(txt, "stop_steps", STOP)
pathlib.Path(DST).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(DST).write_text(txt, encoding="utf-8")

want = {"train_steps": "120000", "warmup": "3000", "lr": "0.0002",
        "checkpoint_every": "5000", "grad_checkpoint_every": "1",
        "batch_size_per_gpu": "[32, 16, 8, 8]", "num_views": "[6, 12, 24, 32]",
        "stop_steps": str(STOP)}
new = pathlib.Path(DST).read_text(encoding="utf-8")
for k, v in want.items():
    m = re.search(rf"(?m)^\s*{k}:\s*(.+?)\s*(?:#.*)?$", new)
    assert m, f"生成后找不到 {k}"
    got = m.group(1).strip()
    assert got == v, f"{k} 期望 {v!r}，实际 {got!r}"
    print(f"  OK {k} = {v}")
print("yaml ->", DST)
PYEOF
[ $? = 0 ] || fail "yaml 生成或官方语义断言失败"

echo ""
echo "===== [1] 启动训练（后台）+ watchdog（前台）$(date -Is) ====="
echo "起点: $LAST  目标: 120000 步  评测落盘: $EVAL_OUT"
source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/mvp
nvidia-smi dmon -s um -d 5 -f "$BASE/dmon/1a_r2.csv" &
DMON=$!
cd "$REPO"

# resume 断言必须只认**本次运行**新增的日志行。
# 旧版 `tee -a` 追加到同一个 53MB 日志，而断言 grep 全文件 → 立刻命中上次
# 从 25000 恢复的旧记录，导致"以为从 110K 起、实际没验证"的静默放行（2026-12-06 修正）。
# 做法：记录启动前行数作为基线，断言只看基线之后的内容。
LOG_LINES_BEFORE=$(wc -l < "$LOG" 2>/dev/null || echo 0)
echo "日志基线行数: $LOG_LINES_BEFORE（断言只看这之后的新增行）"
tail_new() { tail -n +$((LOG_LINES_BEFORE + 1)) "$LOG" 2>/dev/null; }

env WANDB_MODE=offline OMP_NUM_THREADS=12 \
    "$PYTRAIN" -m torch.distributed.run --nproc_per_node 8 --master_port 29519 \
    train_stage3.py --config "$YAML/1a_r2_120k.yaml" > >(tee -a "$LOG") 2>&1 &
TRAIN=$!
trap 'echo "SIGTERM: 转给 trainer（由它/周期 ckpt 兜底）"; kill -TERM $TRAIN 2>/dev/null' TERM

# ④ resume 断言：4 分钟内日志必须确认从**本次起点**恢复
#    只看 LOG_LINES_BEFORE 之后的新增行，避免命中旧日志里的历史 resume 记录。
echo "等待 trainer 打印 resume 信息（只认基线后的新增行）..."
OK=0
for i in $(seq 1 24); do
  if tail_new | grep -aq "Resumed optimizer and lr_scheduler from"; then OK=1; break; fi
  kill -0 $TRAIN 2>/dev/null || break   # trainer 已死就别等了
  sleep 10
done
if [ "$OK" != "1" ]; then
  echo "RESUME_ASSERT_FAIL: 4 分钟内未见【本次新增】的 Resumed optimizer 日志"
  kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
  exit 1
fi
RSRC=$(tail_new | grep -a -A1 "Resumed optimizer and lr_scheduler from" | tail -1 | tr -d ' ')
WANTNAME=$(basename "$LAST")
case "$RSRC" in
  *"$WANTNAME"*) echo "  OK resume 来源 = $RSRC（期望 $WANTNAME）";;
  *) echo "RESUME_ASSERT_FAIL: 恢复来源不是 $WANTNAME: $RSRC"
     kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
     exit 1;;
esac

# watchdog：每 10 分钟增量评测新 5K ckpt（卡 0，余量不足则跳过本轮）
watchdog() {
  sleep 600   # 第一个新 ckpt(30K) 约 2h 后才出现，先睡
  while kill -0 $TRAIN 2>/dev/null; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
    if [ "${FREE:-0}" -ge 18000 ]; then
      echo "[watchdog] $(date -Is) 卡0余量 ${FREE}MiB，跑 51 号增量评测"
      CUDA_VISIBLE_DEVICES=0 SKIP_DONE=1 STABLE_CHECK=1 OUT="$EVAL_OUT" \
        bash "$MC/canada_h100/51_stage1_ctxfit_all_job.bash" \
        >> "$LOGS/eval_watch.log" 2>&1
      # 51 号完成后，对有 summary 而缺 diag 的 step 补 52 号
      for d in "$EVAL_OUT"/step*/ctxfit; do
        [ -f "$d/summary.json" ] || continue
        [ -f "$d/diag_ctx.json" ] || \
          "$PYTRAIN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split ctx \
            >> "$LOGS/eval_watch.log" 2>&1
        [ -f "$d/diag_tgt.json" ] || \
          "$PYTRAIN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split tgt \
            >> "$LOGS/eval_watch.log" 2>&1
      done
      # 把 curve.json 最新一行打到主日志，方便 36 号式跟踪
      tail -3 "$LOGS/eval_watch.log" 2>/dev/null | grep -a "step" || true
    else
      echo "[watchdog] $(date -Is) 卡0余量仅 ${FREE}MiB <18000，本轮跳过评测"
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
sleep 10   # 等 tee flush
kill "$DMON" 2>/dev/null || true

echo ""
echo "===== [2] 收尾：补评剩余 ckpt $(date -Is) ====="
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
if [ "${FREE:-0}" -ge 18000 ]; then
  CUDA_VISIBLE_DEVICES=0 SKIP_DONE=1 STABLE_CHECK=1 OUT="$EVAL_OUT" \
    bash "$MC/canada_h100/51_stage1_ctxfit_all_job.bash" 2>&1 | tail -30
  for d in "$EVAL_OUT"/step*/ctxfit; do
    [ -f "$d/summary.json" ] || continue
    [ -f "$d/diag_ctx.json" ] || \
      "$PYTRAIN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split ctx >/dev/null 2>&1
    [ -f "$d/diag_tgt.json" ] || \
      "$PYTRAIN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split tgt >/dev/null 2>&1
  done
else
  echo "卡0余量 ${FREE}MiB，跳过收尾评测（可事后单独提 51 号作业补）"
fi

echo ""
echo "===== [3] 结果核验 $(date -Is) ====="
# 同样只看本次新增行：旧日志最后一步是 110900，若 grep 全文件会把这次的空跑
# 误判成"跑到 110900"，掩盖真实失败（2026-12-06 修正）。
STEPS=$(tail_new | grep -a -oE "For[a-z]*d step: +[0-9]+" \
        | grep -oE "[0-9]+" | sort -n | tail -1)
SAVED=$(tail_new | grep -a -oE "Saved checkpoint at step [0-9]+" \
        | grep -oE "[0-9]+" | sort -n | tail -1)
CKN=$(ls "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
LASTN=$(ls "$CK"/ckpt_*.pt 2>/dev/null | sort | tail -1)
OOM=$(tail_new | grep -acE "CUDA out of memory"); OOM=${OOM:-0}
NAN=$(tail_new | grep -acE "(loss|Loss|total).{0,24}(nan|NaN|inf|Inf)"); NAN=${NAN:-0}
echo "trainer rc=$RC"
echo "终步=${STEPS:-0} 日志末次保存=${SAVED:-none} ckpt文件数=$CKN 最新=$LASTN"
echo "OOM=$OOM NaN/Inf行=$NAN"
{
  echo "job=$SLURM_JOB_ID rc=$RC steps=${STEPS:-0} saved=${SAVED:-none} ckpts=$CKN oom=$OOM nan=$NAN"
} > "$BASE/run_status.txt"
cat "$BASE/run_status.txt"

if [ "${STEPS:-0}" = "0" ] || [ "$CKN" = "0" ] || [ "$OOM" != "0" ] || [ "$NAN" != "0" ] || [ "$RC" != "0" ]; then
  echo "FORMAL_1A_R2_FAILED rc=$RC steps=${STEPS:-0} ckpts=$CKN oom=$OOM nan=$NAN"
  exit 1
fi
echo "FORMAL_1A_R2_DONE $(date -Is) steps=${STEPS} ckpts=$CKN"

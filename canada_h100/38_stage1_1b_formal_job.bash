#!/bin/bash
#SBATCH --job-name=stage1_1b_formal
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=96:00:00
#SBATCH --output=/data/sata/00950754/stage1_formal/logs/sbatch_%j.out

# 38 号：1-b 正式长训（appearance backbone finetune，gpp4 + depth/offset + SH1）。
#
# 官方口径（`src/configs/DL3DV/train/stage1/app_backbone_finetune.yaml`）：
#   - 初始化 = 1-a 的 **120K** ckpt（官方注释：released Stage 1 用本段 85K 那份）
#   - 训练语义：model.mvp_offset.MVPModel、gaussians_per_patch=4、sh_degree=1、
#     scale_bias=-5.5137、opacity_bias=4.0；其余（train_steps 120000 / warmup 3000 /
#     lr 2e-4 / 四桶 [6,12,24,32] / batch [32,16,8,8]）与 1-a 相同。
#   - 头转换：1-a 是 pixel-aligned 224 行（16 高斯/patch × 14 通道，SH0），
#     1-b 是 92 行（4 高斯/patch × 23 通道，SH1）。转换由 `mvp_offset.MVPModel
#     .load_state_dict` 的 `_expand_gaussian_head` 在加载时自动完成
#     （移植自 FineSplat `src/model/stage1.py:1094-1162`），**不需要预转换文件**。
#     转换会写入 `_image_offset_version` 标记；已转换的 ckpt 再加载会直通。
#
# 停机口径（用户 2026-12-03 已确认的方案 B）：
#   train_steps 保持官方 120000（cosine horizon 不变）+ stop_steps=85000。
#   官方自己也是跑满 120K 后取用 85K 那份，故这是"等价省算力"，不是配方变更。
#   **绝不改 train_steps=85000**——那会让 3000 步之后每一步 LR 都变（见
#   STAGE1_EXECUTION_PLAN.md 的 lr 对照表：85K horizon 在 40K 处只有 0.746×）。
#
# resume 语义（关键，与 1-a 续训不同）：
#   1-b 是**跨阶段**初始化，官方配置 `reset_training_state: true` → 只取权重，
#   optimizer/lr_scheduler/步数全部清零，cur_train_step 从 0 起算，
#   因此 stop_steps=85000 作为全局步数才正确。
#   若 1-b 中途断点重启，必须改用 `reset_training_state: false` 才会恢复步数
#   （此时 stop_steps 仍写 85000 才落在同一点；写成相对偏移会直接跨过停止点）。
#   本脚本**首次启动强制 reset_training_state: true**，并断言日志里**没有**
#   "Resumed optimizer"，避免把 1-a 的优化器状态误带进来。
set -o pipefail
STAGE=1b
STOP=85000
export STOP_STEPS=$STOP
BASE=/data/sata/00950754/stage1_formal
LOGS=$BASE/logs
CK1A=$BASE/ckpt_1a
CK=$BASE/ckpt_1b
YAML=$BASE/yaml
EVAL_OUT=/data/sata/00950754/ctx_fit_1b
PYGEN=/data/00950754/envs/finesplat/bin/python
PYTRAIN=/data/00950754/envs/mvp/bin/python
REPO=/data/00950754/repos/MVP
MC=/data/00950754/code/media_code
FSDIR=$MC/finesplat
SRCCFG=$FSDIR/configs/stage1/app_backbone_finetune.server.yaml
LOG=$LOGS/1b_formal.log
mkdir -p "$LOGS" "$YAML" "$CK" "$BASE/dmon"

echo "===== [0] 前置核验 $(date -Is) ====="
echo "${SLURM_JOB_ID:-unknown}" > "$BASE/last_job_1b"
fail() { echo "PREFLIGHT_FAIL: $*"; exit 1; }
[ -f "$REPO/train_stage3.py" ] || fail "缺 $REPO/train_stage3.py"
[ -f "$SRCCFG" ] || fail "缺 1-b 官方配置副本 $SRCCFG"
[ -d /data/sata/00950754/dl3dv/dl3dv_480_fs/train ] || fail "缺训练数据目录"
[ "$(wc -l < "$REPO/data/dl3dv_train.txt")" = "10347" ] || fail "数据清单不是 10347 行"
grep -q "\[stage1-repro\]" "$REPO/train_stage3.py" || fail "1-a trainer 缺 [stage1-repro] 补丁"
grep -q "\[stage1c-w5\]" "$REPO/train_stage3.py" || fail "1-a trainer 缺 [stage1c-w5] 补丁"
[ -f "$REPO/model/mvp_offset.py" ] || fail "缺 model/mvp_offset.py（1-b 模型类）"
[ -f "$MC/canada_h100/51_stage1_ctxfit_all_job.bash" ] || fail "缺 51 号评测脚本"
[ -f "$FSDIR/52_diag_render_quality.py" ] || fail "缺 52 号诊断脚本"

# ① 索引源：1-a 120K 权重必须在
INIT=$CK1A/ckpt_0000000000120000.pt
[ -f "$INIT" ] || fail "缺 1-a 120K 起点权重: $INIT"
echo "  起点权重: $INIT ($(du -h "$INIT" | cut -f1))"

# ② 起点结构 + 头转换可行性（实际构造 1-b 模型跑一次 load_state_dict，
#    不允许把"转换能不能成"留到训练启动后才发现）
#
# ⚠️ 必须用 **mvp env** 的 python：构造 MVPModel 会 import model.mvp →
# `sh_cuda.mvp_cuda`（CUDA 扩展，只装在 mvp env）。用 finesplat env 会在
# `ModuleNotFoundError: No module named 'mvp_cuda'` 处失败（本站干测实测触发）。
"$PYTRAIN" - "$INIT" <<'PYEOF'
import sys, torch
sys.path.insert(0, "/data/00950754/repos/MVP")
from omegaconf import OmegaConf
from model.mvp_offset import MVPModel

init = sys.argv[1]
ck = torch.load(init, map_location="cpu", weights_only=True)
need = {"model", "ema", "optimizer", "lr_scheduler", "param_update_step"}
missing = need - set(ck.keys())
assert not missing, f"1-a ckpt 缺键: {missing}"
assert ck["param_update_step"] == 120000, \
    f"1-a ckpt 步数 {ck['param_update_step']} != 120000（1-b 官方起点是 120K）"
w_src = ck["model"]["gaussian_decoder.1.weight"].shape
assert w_src == (224, 1024), f"1-a 头 {tuple(w_src)} 不是 pixel-aligned 224×1024"

cfg = OmegaConf.load(
    "/data/00950754/code/media_code/finesplat/configs/stage1/app_backbone_finetune.server.yaml")
m = MVPModel(cfg)
w_dst = m.gaussian_decoder[1].weight.shape
assert tuple(w_dst) == (92, 1024), f"1-b 头 {tuple(w_dst)} 不是 gpp4/SH1 的 92×1024"
assert m.gaussians_per_patch == 4 and m.gaussian_side == 2, \
    f"1-b 布局异常: gpp={m.gaussians_per_patch} side={m.gaussian_side}"
assert m.color_dim == 12, f"1-b color_dim={m.color_dim} 不是 SH1 的 12"

out = m.load_state_dict(dict(ck["model"]), strict=False)
assert not out.unexpected_keys, f"转换后 unexpected: {list(out.unexpected_keys)[:5]}"
assert not out.missing_keys, f"转换后 missing: {list(out.missing_keys)[:5]}"
assert int(m._image_offset_version) == 1, "转换后 _image_offset_version 标记未置位"
assert torch.isfinite(m.gaussian_decoder[1].weight).all(), "转换后头权重含 NaN/Inf"
print(f"  OK 1-a 头 {tuple(w_src)} -> 1-b 头 {tuple(m.gaussian_decoder[1].weight.shape)}, "
      f"missing=0 unexpected=0 marker=1")
print(f"  OK 1-b 布局 gpp={m.gaussians_per_patch} side={m.gaussian_side} "
      f"color_dim={m.color_dim} opacity_dim={m.opacity_dim}")
PYEOF
[ $? = 0 ] || fail "1-a→1-b 头转换断言失败"

# ③ 生成 yaml：源=1-b 官方副本，改落盘/起点路径 + stop_steps，并断言官方语义
"$PYGEN" - <<'PYEOF'
import os, re, pathlib

SRC = "/data/00950754/code/media_code/finesplat/configs/stage1/app_backbone_finetune.server.yaml"
DST = "/data/sata/00950754/stage1_formal/yaml/1b.yaml"
INIT = "/data/sata/00950754/stage1_formal/ckpt_1a/ckpt_0000000000120000.pt"
CK = "/data/sata/00950754/stage1_formal/ckpt_1b"
STOP = int(os.environ["STOP_STEPS"])

txt = pathlib.Path(SRC).read_text(encoding="utf-8")

def setk(txt, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*$", lambda m: m.group(1) + str(val), txt)
    assert n == 1, f"{key} 期望 1 处，实际 {n}"
    return new

txt = setk(txt, "resume_ckpt", f'"{INIT}"')
txt = setk(txt, "checkpoint_dir", f'"{CK}"')
# 跨阶段初始化：只取权重，不继承 1-a 的 optimizer/scheduler/步数
txt = setk(txt, "reset_training_state", "true")
# 停机上限（全局步数；reset 后 cur_train_step 从 0 起算，故此处正确）
if not re.search(r"(?m)^\s*stop_steps:", txt):
    txt, n = re.subn(r"(?m)^(\s*train_steps:[^\n]*)$",
                     lambda m: m.group(1) + f"\n  stop_steps: {STOP}", txt, count=1)
    assert n == 1, "未找到 train_steps 行"
txt = setk(txt, "stop_steps", STOP)

pathlib.Path(DST).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(DST).write_text(txt, encoding="utf-8")

# ---- 官方语义逐项断言（1-b 与 1-a 不同的那几项必须精确等于官方值）----
want = {
    "train_steps": "120000", "warmup": "3000", "lr": "0.0002",
    "checkpoint_every": "5000", "grad_checkpoint_every": "1",
    "batch_size_per_gpu": "[32, 16, 8, 8]", "num_views": "[6, 12, 24, 32]",
    "gaussians_per_patch": "4", "sh_degree": "1",
    "scale_bias": "-5.5137", "opacity_bias": "4.0",
    "stop_steps": str(STOP),
}
new = pathlib.Path(DST).read_text(encoding="utf-8")
for k, v in want.items():
    m = re.search(rf"(?m)^\s*{k}:\s*(.+?)\s*(?:#.*)?$", new)
    assert m, f"生成后找不到 {k}"
    got = m.group(1).strip()
    assert got == v, f"{k} 期望 {v!r}，实际 {got!r}"
    print(f"  OK {k} = {v}")
# class_name 必须是 1-b 的 mvp_offset（不是 1-a 的 mvp）
m = re.search(r"(?m)^\s*class_name:\s*(.+?)\s*$", new)
assert m and "mvp_offset" in m.group(1), f"class_name 不是 mvp_offset: {m.group(1) if m else None}"
print(f"  OK class_name = {m.group(1)}")
# reset_training_state 必须为 true（跨阶段不继承优化器）
assert re.search(r"(?m)^\s*reset_training_state:\s*true\s*$", new), "reset_training_state 不是 true"
print("  OK reset_training_state = true")
print("yaml ->", DST)
PYEOF
[ $? = 0 ] || fail "yaml 生成或 1-b 官方语义断言失败"

echo ""
echo "===== [1] 1-b 长训（8 卡，起点 1-a 120K）$(date -Is) ====="
echo "起点: $INIT"
echo "目标: ${STOP} 步（cosine horizon 仍为 120000，不改配方）"
LOG_LINES_BEFORE=$(wc -l < "$LOG" 2>/dev/null || echo 0)
echo "日志基线行数: ${LOG_LINES_BEFORE}（断言只看这之后的新增行）"
source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/mvp
nvidia-smi dmon -s um -d 5 -f "$BASE/dmon/1b_formal.csv" &
DMON=$!
cd "$REPO"

env WANDB_MODE=offline OMP_NUM_THREADS=12 \
    "$PYTRAIN" -m torch.distributed.run --nproc_per_node 8 --master_port 29521 \
    train_stage3.py --config "$YAML/1b.yaml" > >(tee -a "$LOG") 2>&1 &
TRAIN=$!
trap 'echo "SIGTERM: 转给 trainer"; kill -TERM $TRAIN 2>/dev/null' TERM

# 只看基线后的新增行（tee -a 追加同一文件，旧日志会误命中）
tail_new() { tail -n +$((LOG_LINES_BEFORE + 1)) "$LOG" 2>/dev/null; }

echo "等待 trainer 启动并确认头转换..."
OK=0
for i in $(seq 1 36); do
  if tail_new | grep -aq "Converted pretrained gaussian_decoder.1.weight"; then OK=1; break; fi
  kill -0 $TRAIN 2>/dev/null || break
  sleep 10
done
if [ "$OK" != "1" ]; then
  echo "CONVERSION_ASSERT_FAIL: 6 分钟内未见 'Converted pretrained gaussian_decoder.1.weight'"
  echo "（理论上转换在构造/加载时就打印；若确实没有，说明走的是已转换 ckpt 直通路径，需人工确认）"
  tail_new | tail -20
  kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
  exit 1
fi
tail_new | grep -a "Converted pretrained" | head -2

# 反向断言：跨阶段初始化**不应**出现 optimizer 恢复（否则等于把 1-a 训练状态带进来了）
if tail_new | grep -aq "Resumed optimizer and lr_scheduler from"; then
  echo "RESET_ASSERT_FAIL: 出现 optimizer 恢复日志，reset_training_state 未生效"
  tail_new | grep -a -A1 "Resumed optimizer" | head -4
  kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
  exit 1
fi
echo "  OK 无 optimizer 恢复日志（跨阶段只取权重，符合官方 reset_training_state=true）"

# 起点步数断言：reset 后首次日志的步数应该很小（不是 120000）
for i in $(seq 1 30); do
  FIRST=$(tail_new | grep -a -oE "Forwad step: +[0-9]+" | head -1 | grep -oE "[0-9]+")
  [ -n "${FIRST:-}" ] && break
  sleep 10
done
echo "  首步 = ${FIRST:-unknown}（reset 后应从 1~若干步开始，不是 120001）"
case "${FIRST:-}" in
  ""|1200[0-9][0-9]) echo "START_STEP_ASSERT_FAIL: 首步异常 ${FIRST:-none}"; 
     kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null; exit 1;;
esac

# watchdog：每 10 分钟增量评测新 5K ckpt（卡 0，余量不足则跳过）
watchdog() {
  sleep 600
  while kill -0 $TRAIN 2>/dev/null; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
    if [ "${FREE:-0}" -ge 18000 ]; then
      echo "[watchdog] $(date -Is) 卡0余量 ${FREE}MiB，跑 51 号增量评测(1b)"
      CUDA_VISIBLE_DEVICES=0 SKIP_DONE=1 STABLE_CHECK=1 \
        CKPT_DIR="$CK" OUT="$EVAL_OUT" \
        bash "$MC/canada_h100/51_stage1_ctxfit_all_job.bash" \
        >> "$LOGS/eval_watch_1b.log" 2>&1
      for d in "$EVAL_OUT"/step*/ctxfit; do
        [ -f "$d/summary.json" ] || continue
        [ -f "$d/diag_ctx.json" ] || \
          "$PYTRAIN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split ctx \
            >> "$LOGS/eval_watch_1b.log" 2>&1
        [ -f "$d/diag_tgt.json" ] || \
          "$PYTRAIN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split tgt \
            >> "$LOGS/eval_watch_1b.log" 2>&1
      done
    else
      echo "[watchdog] $(date -Is) 卡0余量仅 ${FREE}MiB <18000，本轮跳过"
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
kill "$DMON" 2>/dev/null || true

echo ""
echo "===== [2] 收尾：补评剩余 ckpt $(date -Is) ====="
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
if [ "${FREE:-0}" -ge 18000 ]; then
  CUDA_VISIBLE_DEVICES=0 SKIP_DONE=1 STABLE_CHECK=1 \
    CKPT_DIR="$CK" OUT="$EVAL_OUT" \
    bash "$MC/canada_h100/51_stage1_ctxfit_all_job.bash" 2>&1 | tail -30
  for d in "$EVAL_OUT"/step*/ctxfit; do
    [ -f "$d/summary.json" ] || continue
    [ -f "$d/diag_ctx.json" ] || \
      "$PYTRAIN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split ctx >/dev/null 2>&1
    [ -f "$d/diag_tgt.json" ] || \
      "$PYTRAIN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split tgt >/dev/null 2>&1
  done
else
  echo "卡0余量 ${FREE}MiB，跳过收尾评测（可事后单独提 51 号补评）"
fi

echo ""
echo "===== [3] 结果核验 $(date -Is) ====="
STEPS=$(tail_new | grep -a -oE "For[wad]*d step: +[0-9]+" | grep -oE "[0-9]+" | sort -n | tail -1)
SAVED=$(tail_new | grep -a -oE "Saved checkpoint at step [0-9]+" | grep -oE "[0-9]+" | sort -n | tail -1)
CKN=$(ls "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
LASTN=$(ls "$CK"/ckpt_*.pt 2>/dev/null | sort | tail -1)
OOM=$(tail_new | grep -acE "CUDA out of memory" 2>/dev/null); OOM=${OOM:-0}
NAN=$(tail_new | grep -acE "(loss|Loss|total).{0,24}(nan|NaN|inf|Inf)" 2>/dev/null); NAN=${NAN:-0}
# 85K 衔接点必须单独保留（1-c 的初始化来源）
HAS85=0
[ -f "$CK/ckpt_0000000000085000.pt" ] && HAS85=1
echo "trainer rc=$RC"
echo "终步=${STEPS:-0} 末次保存=${SAVED:-none} ckpt数=$CKN 最新=$LASTN"
echo "85K 衔接 ckpt 在位=$HAS85"
echo "OOM=$OOM NaN/Inf行=$NAN"
{
  echo "job=$SLURM_JOB_ID rc=$RC steps=${STEPS:-0} saved=${SAVED:-none} ckpts=$CKN has85k=$HAS85 oom=$OOM nan=$NAN"
} > "$BASE/run_status_1b.txt"
cat "$BASE/run_status_1b.txt"

if [ "${STEPS:-0}" = "0" ] || [ "$CKN" = "0" ] || [ "$OOM" != "0" ] || [ "$NAN" != "0" ] || [ "$RC" != "0" ] || [ "$HAS85" != "1" ]; then
  echo "FORMAL_1B_FAILED rc=$RC steps=${STEPS:-0} ckpts=$CKN has85k=$HAS85 oom=$OOM nan=$NAN"
  exit 1
fi
echo "FORMAL_1B_DONE $(date -Is) steps=${STEPS} ckpts=$CKN has85k=1"

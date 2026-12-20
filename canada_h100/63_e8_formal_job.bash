#!/bin/bash
#SBATCH --job-name=e8_formal
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=96:00:00
#SBATCH --output=/data/sata/00950754/stage1_e8/logs/formal_%j.out

# 63 号：E8 **正式 120K 训练**（8 卡）。E3 C80K 暖启 → 768² / p8 / gpp16 / DL3DV-2K。
#
# 方案：finesplat/ABLATION_768_P8_GPP16.md §3（lr 1e-5 / warmup 2000 / cosine 120K = stop）
# 前置（缺一不可）：60 号准备 ✅  61 号门 ✅  62 号冒烟 status=ok ✅
#   batch 默认取 62 号实测的 batch（E8_BATCH 可覆盖，但有效 batch 应保持 8 = E3 口径）
#
# 必填：E8_DATA_LIST。可选：E8_INIT_CKPT（默认 61 号产出的 gpp16 起点 $E8_BASE/init/e3c80k_gpp16.pt）
#   E8_RESUME=1        断点恢复（resume_ckpt=ckpt_formal，reset=false，接着步数走）
#   E8_AUTO_RESUME=1   默认 1：作业到时限/被抢占而未跑满时，自动以 RESUME=1 重新提交自己
#   E8_STOP_STEPS      默认 120000（跑满 horizon）；评测档 10K/20K/40K/80K/120K
#
# ⚠️ OUT_DIR 固定为 $E8_BASE/formal_8gpu_b<BATCH>。首次启动要求 ckpt_formal 为空（13b 会拦）。
# ⚠️ 约 60 个 ckpt × ~5 GB ≈ 300 GB，落 /data/sata（107 T）；训练完按方案 §3.5 轮转。
# ⚠️ sbatch 提交时会快照脚本本体，运行期间改本文件不影响在跑作业（AGENTS §3 事故的防线）。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC="$(dirname "$SCRIPT_DIR")"
FS="$MC/finesplat"
BASE="${E8_BASE:-/data/sata/00950754/stage1_e8}"
REPO_2X="${E8_REPO_2X:-/data/00950754/repos/2Xplat_e8}"
PY2X="${E8_PY:-/data/00950754/envs/twoxplat/bin/python}"
CFG_SRC="${E8_CFG_SRC:-$FS/configs/stage1/exp768_p8_gpp16_2xplat.yaml}"
API_KEYS="${E8_API_KEYS:-$REPO_2X/src/configs/api_keys.yaml}"
: "${E8_DATA_LIST:?❌ 请设置 E8_DATA_LIST（2K 训练清单）}"
E8_INIT_CKPT="${E8_INIT_CKPT:-$BASE/init/e3c80k_gpp16.pt}"
export E8_INIT_CKPT E8_DATA_LIST
RESUME="${E8_RESUME:-0}"
STOP="${E8_STOP_STEPS:-120000}"
CKPT_EVERY="${E8_CKPT_EVERY:-2000}"
NP=8
export HISI_B200_EXP448_REPO="$REPO_2X"

ok()   { echo "  ✅ $*"; }
warn() { echo "  ⚠️  $*"; }
die()  { echo "❌ FORMAL_FAIL: $*"; exit 1; }

mkdir -p "$BASE/logs"
echo "🚀 [63] E8 正式训练 $(date -Is)  job=${SLURM_JOB_ID:-none}"
echo "  HEAD    : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"

# ── 0. 前置：门 + 冒烟 ──
ls "$BASE"/gate/e8_01i_*.json >/dev/null 2>&1 || die "未见 61 号门的 01i 产物（$BASE/gate/e8_01i_*.json）—— 先跑 61"
SMOKE_ST=$(ls -t "$BASE"/smoke_b*/run_status_smoke.txt 2>/dev/null | head -1)
[ -n "$SMOKE_ST" ] || die "未见 62 号冒烟产物（$BASE/smoke_b*/run_status_smoke.txt）—— 先跑 62"
grep -q "status=ok" "$SMOKE_ST" || die "62 号冒烟未通过：$SMOKE_ST"
SMOKE_BATCH=$(grep -oE "batch_per_gpu=[0-9]+" "$SMOKE_ST" | cut -d= -f2)
SPS=$(grep -oE "sec_per_step_med=[0-9.]+" "$SMOKE_ST" | cut -d= -f2)
BATCH="${E8_BATCH:-$SMOKE_BATCH}"
[ -n "$BATCH" ] || die "读不到冒烟 batch"
ok "冒烟：$SMOKE_ST（${SPS:-?} s/step，batch $SMOKE_BATCH → 正式用 $BATCH）"
[ "$((BATCH * NP))" = "8" ] || warn "有效 batch = $((BATCH * NP))，与 E3 的 8 不同 —— 报告必须写明"

OUT="$BASE/formal_8gpu_b${BATCH}"
CK="$OUT/ckpt_formal"
YAML="$OUT/e8_formal.yaml"
LOG="$OUT/formal_$(date +%Y%m%d_%H%M%S).log"
DMON="$OUT/mem_$(date +%Y%m%d_%H%M%S).csv"
mkdir -p "$OUT" "$CK"
[ -f "$CFG_SRC" ] && [ -f "$E8_INIT_CKPT" ] && [ -f "$E8_DATA_LIST" ] && [ -f "$API_KEYS" ] \
    || die "缺 CFG_SRC / INIT_CKPT / DATA_LIST / API_KEYS 之一"
[ -f "$E8_INIT_CKPT" ] || die "缺 $E8_INIT_CKPT —— 先跑 61 号门"
[ -f "$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat" ] || die "缺 VGG19（先跑 60 号）"
_n_ck=$(ls -1 "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
echo "  OUT     : $OUT（已有 ckpt $_n_ck 个）"
echo "  STOP    : $STOP  horizon 120000  ckpt_every $CKPT_EVERY  → 约 $((STOP / CKPT_EVERY)) 档"
echo "  RESUME  : $RESUME"
avail=$(df -h "$BASE" | awk 'NR==2{print $4}')
echo "  输出盘可用: ${avail:-?}（约需 300 GB）"
[ -n "$SPS" ] && awk -v s="$SPS" -v n="$STOP" 'BEGIN{printf "  预估墙钟 ≈ %.1f h（冒烟步速线性外推，未计重启）\n", s*n/3600}'

"$PY2X" "$FS/13b_build_run_yaml.py" \
    --src "$CFG_SRC" --dst "$YAML" \
    --data-list "$E8_DATA_LIST" --init-ckpt "$E8_INIT_CKPT" \
    --ckpt-dir "$CK" --api-keys "$API_KEYS" \
    --stop-steps "$STOP" --ckpt-every "$CKPT_EVERY" --batch "$BATCH" --resume "$RESUME" \
    --expect-opacity-bias 4.0 --expect-scale-bias -5.5137 \
    || die "yaml 生成 / 01g 失败"

# ── 1. 启动 ──
source /data/conda/etc/profile.d/conda.sh 2>/dev/null || true
conda activate /data/00950754/envs/twoxplat 2>/dev/null || warn "conda activate 失败，直接用 $PY2X"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export WANDB_MODE=offline WANDB_SILENT=true
export PYTHONUNBUFFERED=1            # 日志重定向到文件时 python 默认块缓冲，进度 grep 会读不到新行
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export HISI_B200_TB="${HISI_B200_TB:-1}"

( while :; do
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits >> "$DMON" 2>/dev/null || break
    sleep 30
  done ) &
DMON_PID=$!
cleanup() { kill "$DMON_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

cd "$REPO_2X" || die "cd 仓根失败"
echo "🎮 $(date +%T) 启动 torchrun（8 卡，batch $BATCH）"
"$PY2X" -m torch.distributed.run --nproc_per_node "$NP" --master_port 29643 \
    "$FS/13_exp448_train.py" --repo "$REPO_2X" --config "$YAML" > "$LOG" 2>&1 &
TRAIN=$!
trap 'echo "SIGTERM → trainer"; kill -TERM $TRAIN 2>/dev/null' TERM

echo "⏳ 等待权重载入…"
for i in $(seq 1 90); do
    grep -aq "Loaded 2Xplat checkpoint in\|Resumed optimizer" "$LOG" 2>/dev/null && break
    kill -0 $TRAIN 2>/dev/null || break
    sleep 10
done
if [ "$RESUME" = "0" ]; then
    grep -aq "Loaded 2Xplat checkpoint in" "$LOG" \
        || { echo "LOAD_ASSERT_FAIL: 首次启动未见 'Loaded 2Xplat checkpoint in'"; tail -40 "$LOG"; kill -TERM $TRAIN; exit 1; }
    grep -aq "exp448-loadckpt\] head" "$LOG" \
        && { echo "LOAD_ASSERT_FAIL: 构造期报头形状不符 —— E8_INIT_CKPT 不是 10b 转换产物"; kill -TERM $TRAIN; exit 1; }
    grep -aq "Resumed optimizer and lr_scheduler" "$LOG" \
        && { echo "RESET_ASSERT_FAIL: 首次启动出现 optimizer 恢复"; kill -TERM $TRAIN; exit 1; }
    ok "首次启动：gpp16 起点同形状载入，无 optimizer 恢复"
else
    grep -aq "Resumed optimizer and lr_scheduler" "$LOG" \
        || { echo "RESUME_ASSERT_FAIL: RESUME=1 但未见 optimizer 恢复"; tail -40 "$LOG"; kill -TERM $TRAIN; exit 1; }
    ok "断点恢复：optimizer/scheduler/EMA 已恢复"
fi

echo "📊 日志: $LOG"
echo "   tail -f $LOG"
LAST_PRINT=0
while kill -0 $TRAIN 2>/dev/null; do
    now=$(date +%s)
    if [ $((now - LAST_PRINT)) -ge 1800 ]; then
        LAST_PRINT=$now
        echo "  ⏱ $(date +%T) $(grep -a 'Forward step:' "$LOG" | tail -1 | cut -c1-160)"
        age=$((now - $(stat -c %Y "$LOG")))
        [ "$age" -gt 900 ] && warn "日志 ${age}s 未更新 —— 可能静默挂死，查 nvidia-smi / squeue"
    fi
    sleep 30
done
wait $TRAIN 2>/dev/null; RC=$?
trap - TERM
cleanup

# ── 2. 收尾硬门（P1 文件名 / P1b 内部步数+有限性 / P3 退出码与 Traceback）──
echo
echo "===== [63] 收尾核验 $(date -Is) ====="
LAST=$(ls -1 "$CK"/ckpt_*.pt 2>/dev/null | sort | tail -1)
NCK=$(ls -1 "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
echo "  rc=$RC  ckpt 数=$NCK  最新=${LAST:-none}"
for f in "$CK"/ckpt_*.pt; do
    [ -e "$f" ] || continue
    printf '%s' "$(basename "$f")" | grep -qE '^ckpt_[0-9]{16}\.pt$' || die "P1 文件名不合 %016d: $(basename "$f")"
done
[ -n "$LAST" ] || die "没有任何 ckpt"
FINISHED=0
"$PY2X" - "$LAST" "$STOP" <<'PY' && FINISHED=1
import sys, torch
path, stop = sys.argv[1], int(sys.argv[2])
ck = torch.load(path, map_location="cpu", weights_only=False)
fw, pu = ck.get("fwdbwd_pass_step"), ck.get("param_update_step")
print(f"  内部 fwdbwd_pass_step={fw}  param_update_step={pu}")
assert fw is not None and pu is not None, "缺步数字段"
gap = int(fw) - int(pu)
if gap > int(fw) * 0.05:
    raise SystemExit(f"跳步 {gap}/{fw} > 5%，训练质量不可信")
bad = 0
for key in ("model", "ema"):
    for k, v in ck.get(key, {}).items():
        if hasattr(v, "dtype") and v.dtype.is_floating_point and not torch.isfinite(v).all():
            bad += 1; print(f"  ❌ 非有限 {key}.{k}")
assert bad == 0, f"{bad} 个张量含 NaN/Inf"
print("  ✅ P1b 有限性通过" + ("" if gap == 0 else f"（跳步 {gap}，<5%）"))
sys.exit(0 if int(fw) >= stop else 3)
PY
P1B_RC=$?
[ "$P1B_RC" = "0" ] || [ "$P1B_RC" = "3" ] || die "P1b 未过（rc=$P1B_RC）"
grep -qE 'Traceback \(most recent call last\)' "$LOG" && { echo "  ❌ 日志有 Traceback:"; grep -nA8 'Traceback' "$LOG" | head -20; RC=1; }
OOM=$(grep -aci "out of memory" "$LOG" || true); NAN=$(grep -ac "NaN or Inf loss" "$LOG" || true)
echo "  OOM=$OOM  NaN 跳步=$NAN"

cat > "$OUT/run_status_formal.txt" <<EOF
job=${SLURM_JOB_ID:-unknown} rc=$RC finished=$FINISHED latest=${LAST:-none} ckpts=$NCK
batch_per_gpu=$BATCH nproc=$NP eff_batch=$((BATCH * NP)) resume=$RESUME stop=$STOP
oom=${OOM:-0} nan=${NAN:-0}
yaml=$YAML
log=$LOG
EOF
cat "$OUT/run_status_formal.txt"

if [ "$FINISHED" = "1" ] && [ "$RC" = "0" ]; then
    echo "🎉 E8_FORMAL_DONE $(date -Is) → 下一步 64 号评测（10K/20K/40K/80K/120K）"
    exit 0
fi
if [ "${E8_AUTO_RESUME:-1}" = "1" ] && [ "$RC" = "0" -o "$RC" = "124" -o "$RC" = "143" -o "$RC" = "137" ]; then
    SELF="${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
    echo "♻️  未跑满（finished=$FINISHED rc=$RC），以 E8_RESUME=1 重新启动：$SELF"
    if [ "${E8_DIRECT:-0}" = "1" ]; then
        # 直跑模式（本节点 Slurm 不可用时）：nohup 重新拉起自己，日志追加到 OUT_DIR/direct_resume_*.log
        nohup env E8_DIRECT=1 E8_RESUME=1 bash "$SELF" > "$OUT/direct_resume_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
        echo "   已 nohup 拉起（pid $!），看 $OUT/direct_resume_*.log"
    else
        sbatch --export=ALL,E8_RESUME=1 "$SELF" || die "自动续提失败 —— 手动：sbatch --export=ALL,E8_RESUME=1 $SELF"
    fi
    exit 0
fi
die "训练异常结束（finished=$FINISHED rc=$RC）—— 看日志尾部后决定是否 RESUME=1 续跑"

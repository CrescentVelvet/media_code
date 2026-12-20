#!/bin/bash
#SBATCH --job-name=e8_smoke
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=02:00:00
#SBATCH --output=/data/sata/00950754/stage1_e8/logs/smoke_%j.out

# 62 号：E8 **200 步冒烟**（8 卡）。唯一目的：把方案 §5 的两个未知量钉死 ——
#   ① 显存峰值（决定 batch 能否 2）② s/step 中位数（决定 120K 墙钟）
# 外加验链路：E3 C80K 载入 + 64->16 转换行、无 optimizer 恢复、步数从 1 起、无 OOM/NaN。
# **不产出可交付权重**。产出：$E8_BASE/smoke_b<BATCH>_<jobid>/run_status_smoke.txt（63 号读它）。
#
# 前置：60 号准备 + 61 号门通过（61 号产出 $E8_BASE/init/e3c80k_gpp16.pt，已转 gpp16 的起点）。
# 必填：E8_DATA_LIST。可选：E8_INIT_CKPT（默认 61 号产物）、E8_SMOKE_BATCH（默认 1）、E8_SMOKE_STEPS（默认 200）。
#
# ⚠️ 有效 batch 口径：E3 = 4 卡 × 2 = 8。H100 8 卡 × 1 = 8 已对齐；batch 2 会变成 16，
#    只有在「batch 1 放不下」的反向情况才考虑，不要为了用满显存拉 batch（方案 §3.4）。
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
BATCH="${E8_SMOKE_BATCH:-1}"
STEPS="${E8_SMOKE_STEPS:-200}"
NP=8
OUT="$BASE/smoke_b${BATCH}_${SLURM_JOB_ID:-manual}"
CK="$OUT/ckpt_smoke"
LOG="$OUT/smoke.log"
DMON="$OUT/mem.csv"
export HISI_B200_EXP448_REPO="$REPO_2X"     # 13_exp448_train / 13b 读的仓根变量（名字沿用黄区）

ok()   { echo "  ✅ $*"; }
warn() { echo "  ⚠️  $*"; }
die()  { echo "❌ SMOKE_FAIL: $*"; exit 1; }

mkdir -p "$OUT" "$CK" "$BASE/logs"
echo "🚀 [62] E8 冒烟 ${STEPS} 步 $(date -Is)  job=${SLURM_JOB_ID:-none}"
echo "  HEAD    : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  OUT     : $OUT"
echo "  batch   : $BATCH / 卡 × $NP 卡 = 有效 $((BATCH * NP))（E3 为 8）"
[ -f "$CFG_SRC" ] || die "缺 $CFG_SRC"
[ -f "$E8_INIT_CKPT" ] || die "缺 $E8_INIT_CKPT —— 先跑 61 号门（10b 转换产物）"
[ -f "$E8_DATA_LIST" ] || die "缺 $E8_DATA_LIST"
[ -f "$API_KEYS" ] || die "缺 $API_KEYS（先跑 61 号）"
[ -z "$(ls -A "$CK" 2>/dev/null)" ] || die "$CK 非空 —— 冒烟目录必须是新的"
[ -f "$FS/13_exp448_train.py" ] || die "缺 13_exp448_train.py"
[ -f "$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat" ] || die "缺 VGG19（先跑 60 号）"

# ── yaml：horizon 仍 120000，只改 stop/checkpoint/batch ──
YAML="$OUT/e8_smoke.yaml"
"$PY2X" "$FS/13b_build_run_yaml.py" \
    --src "$CFG_SRC" --dst "$YAML" \
    --data-list "$E8_DATA_LIST" --init-ckpt "$E8_INIT_CKPT" \
    --ckpt-dir "$CK" --api-keys "$API_KEYS" \
    --stop-steps "$STEPS" --ckpt-every 100 --batch "$BATCH" \
    --expect-opacity-bias 4.0 --expect-scale-bias -5.5137 \
    || die "yaml 生成 / 01g 失败"

# ── 启动 ──
source /data/conda/etc/profile.d/conda.sh 2>/dev/null || true
conda activate /data/00950754/envs/twoxplat 2>/dev/null || warn "conda activate 失败，直接用 $PY2X"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export WANDB_MODE=offline WANDB_SILENT=true
export PYTHONUNBUFFERED=1            # 日志重定向到文件时 python 默认块缓冲，监控 grep 会读不到新行
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export HISI_B200_TB="${HISI_B200_TB:-1}"

( while :; do
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits >> "$DMON" 2>/dev/null || break
    sleep 15
  done ) &
DMON_PID=$!
cleanup() { kill "$DMON_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

cd "$REPO_2X" || die "cd 仓根失败"
echo "🎮 $(date +%T) 启动 torchrun（8 卡）"
"$PY2X" -m torch.distributed.run --nproc_per_node "$NP" --master_port 29641 \
    "$FS/13_exp448_train.py" --repo "$REPO_2X" --config "$YAML" > "$LOG" 2>&1 &
TRAIN=$!
trap 'echo "SIGTERM → trainer"; kill -TERM $TRAIN 2>/dev/null' TERM

# ── 启动断言：同形状加载（无 [exp448-loadckpt] 形状不符打印）/ 无 optimizer 恢复 / 首步 ──
echo "⏳ 等待权重载入（最多 15 分钟；首次含 gsplat JIT 编译）…"
LOADED=0
for i in $(seq 1 90); do
    if grep -aq "Loaded 2Xplat checkpoint in" "$LOG" 2>/dev/null; then LOADED=1; break; fi
    if ! kill -0 $TRAIN 2>/dev/null; then break; fi
    sleep 10
done
[ "$LOADED" = "1" ] || { echo "LOAD_ASSERT_FAIL: 未见 'Loaded 2Xplat checkpoint in'"; tail -40 "$LOG"; exit 1; }
if grep -aq "exp448-loadckpt\] head" "$LOG"; then
    echo "LOAD_ASSERT_FAIL: 构造期报头形状不符 —— E8_INIT_CKPT 不是 10b 转换产物"
    grep -a "exp448-loadckpt" "$LOG" | head -2; kill -TERM $TRAIN; exit 1
fi
ok "起点同形状加载"
grep -a "Loaded MVP appearance weights\|Loaded 2Xplat checkpoint" "$LOG" | head -2 | sed 's/^/     /'
if grep -aq "Resumed optimizer and lr_scheduler" "$LOG"; then
    echo "RESET_ASSERT_FAIL: 出现 optimizer 恢复（reset_training_state 未生效）"
    kill -TERM $TRAIN; sleep 5; kill -KILL $TRAIN 2>/dev/null; exit 1
fi
ok "只取权重，无 optimizer 恢复"

FIRST=""
for i in $(seq 1 120); do
    FIRST=$(grep -aoE "Forward step: +[0-9]+" "$LOG" 2>/dev/null | head -1 | grep -oE "[0-9]+")
    [ -n "$FIRST" ] && break
    kill -0 $TRAIN 2>/dev/null || break
    sleep 10
done
echo "  首步 = ${FIRST:-unknown}"
[ -z "$FIRST" ] || [ "$FIRST" -le 5 ] || { echo "START_STEP_ASSERT_FAIL: 首步 $FIRST"; kill -TERM $TRAIN; exit 1; }

# ── 跑到 STEPS 或自然退出 ──
for i in $(seq 1 420); do
    kill -0 $TRAIN 2>/dev/null || break
    LAST=$(grep -aoE "Forward step: +[0-9]+" "$LOG" | tail -1 | grep -oE "[0-9]+")
    [ -n "$LAST" ] && [ "$LAST" -ge "$STEPS" ] && break
    sleep 10
done
for i in $(seq 1 30); do kill -0 $TRAIN 2>/dev/null || break; sleep 10; done
if kill -0 $TRAIN 2>/dev/null; then
    warn "trainer 未自行退出，发 TERM"
    kill -TERM $TRAIN; sleep 20; kill -KILL $TRAIN 2>/dev/null || true
fi
wait $TRAIN 2>/dev/null; RC=$?
trap - TERM
cleanup

# ── 汇总 ──
echo
echo "===== [62] 结果 $(date -Is) ====="
LASTSTEP=$(grep -aoE "Forward step: +[0-9]+" "$LOG" | grep -oE "[0-9]+" | sort -n | tail -1)
OOM=$(grep -aci "out of memory" "$LOG" || true); NAN=$(grep -acE "NaN or Inf loss|loss[=:] *(nan|inf)" "$LOG" || true)
# 官方 log_to_console 把数值打在下一行："| Iter time: \n3.55s | LR: 0.000001"（H100 实测），按值所在的行取
ITERS=$(grep -aoE "^\s*[0-9]+\.[0-9]+s \| LR" "$LOG" | grep -oE "^\s*[0-9.]+" | tr -d ' ' | sort -n)
NIT=$(echo "$ITERS" | grep -c . || true)
MED=""; P90=""
if [ "${NIT:-0}" -gt 0 ]; then
    MED=$(echo "$ITERS" | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
    P90=$(echo "$ITERS" | awk '{a[NR]=$1} END{print a[int(NR*0.9)]}')
    echo "  s/step: 中位 ${MED}s  p90 ${P90}s  (n=$NIT)"
fi
GMEM=$(awk -F',' 'NF>=2{v=$2; gsub(/[ \t]/,"",v); if (v ~ /^[0-9]+$/ && v+0>m) m=v+0} END{if(m>0) print m}' "$DMON")
echo "  显存峰值（8 卡 memory.used 最大）= ${GMEM:-?} MiB / 81920"
[ -n "$MED" ] && awk -v s="$MED" 'BEGIN{printf "  外推 120K 墙钟 ≈ %.1f h（线性，未计重启/评测）\n", s*120000/3600}'
echo "  最近 5 条训练行:"
grep -a "Forward step:" "$LOG" | tail -5 | sed 's/^/     /'
echo "  rc=$RC 终步=${LASTSTEP:-0} OOM=$OOM NaN=$NAN"

STATUS=ok
[ "${LASTSTEP:-0}" -lt $((STEPS / 2)) ] && STATUS=too_few_steps
[ "${OOM:-0}" != "0" ] && STATUS=oom
[ "${NAN:-0}" != "0" ] && STATUS=nan
cat > "$OUT/run_status_smoke.txt" <<EOF
job=${SLURM_JOB_ID:-unknown} rc=$RC steps=${LASTSTEP:-0} oom=${OOM:-0} nan=${NAN:-0}
batch_per_gpu=$BATCH nproc=$NP eff_batch=$((BATCH * NP))
sec_per_step_med=${MED:-?} sec_per_step_p90=${P90:-?} n_iter=${NIT:-0}
gpu_mem_peak_mib=${GMEM:-?}
init_ckpt=$E8_INIT_CKPT
status=$STATUS
EOF
cat "$OUT/run_status_smoke.txt"
[ "$STATUS" = "ok" ] || { echo "SMOKE_FAILED status=$STATUS"; exit 1; }
echo "  ✅ 跑得动；不代表模型在工作 —— 看 Forward step 行的 psnr/loss 是否合理，再提 63 号"
echo "🎉 SMOKE_DONE"

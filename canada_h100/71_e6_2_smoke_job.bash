#!/bin/bash
#SBATCH --job-name=e6_2_smoke
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=02:00:00
#SBATCH --output=/data/sata/00950754/stage1_e6_2/logs/smoke_%j.out

# 71 号：E6-2 **冒烟**（8 卡，默认 200 步）。按 E6_2_STAGE=A|B 选清单 / lr / warmup / 起点。
#   E6_2_STAGE=A2：A 段对照臂（depth-only：RGB / perceptual / opacity 正则不进总损失，HISI_B200_DEPTH_ONLY=1），
#   清单 / lr / 起点与 A 完全相同，唯一变量是 RGB 开关；DEPTH_W 保持 1000（几何更新量与 A 一致，不重标）。
# 目的：① 显存峰值与 s/step 中位（72 号据此估墙钟）② 12d 自检硬门 ③ 深度梯度与 RGB 梯度范数比
# （HISI_B200_DEPTH_GRAD_LOG=20，weight=1000 口径下应为 RGB 的 0.1–0.4 倍，E6-1 黄区实测）
# ④ 链路：起点载入、无 optimizer 恢复、步数从 1 起、无 OOM/NaN。**不产出可交付权重**。
#
# 前置：70 号通过。必填：E6_2_STAGE、E6_2_DATA_LIST_A/B、E6_2_E3_CKPT。
#   A 段起点 = E3 C80K；B 段起点 = E6_2_INIT_CKPT（A 段某档 ckpt，默认取 formal_A 最新档）。
# 可选：E6_2_SMOKE_BATCH（默认 1）、E6_2_SMOKE_STEPS（默认 200）、E6_2_DEPTH_W（默认 1000）。
# ⚠️ 有效 batch 口径：E3 = 4 卡 × 2 = 8。H100 8 卡 × 1 = 8 已对齐；不要为用满显存拉 batch。
# 产出：$BASE/smoke_<stage>_b<BATCH>_<jobid>/run_status_smoke.txt（72 号读它，status=ok 才放行）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC="$(dirname "$SCRIPT_DIR")"
FS="$MC/finesplat"
BASE="${E6_2_BASE:-/data/sata/00950754/stage1_e6_2}"
REPO_2X="${E6_2_REPO_2X:-/data/00950754/repos/2Xplat_e8}"
PY2X="${E6_2_PY:-/data/00950754/envs/twoxplat/bin/python}"
CFG_SRC="${E6_2_CFG_SRC:-$FS/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml}"
EXP_OP="${E6_2_EXPECT_OPACITY_BIAS:-4.0}"     # 须与起点 ckpt 谱系一致（r0 从 E8-1-A1 续训时按其训练值设置）
EXP_SC="${E6_2_EXPECT_SCALE_BIAS:--6.9}"
API_KEYS="${E6_2_API_KEYS:-$REPO_2X/src/configs/api_keys.yaml}"
STEPS="${E6_2_STAGE_STEPS:-60000}"
DEPTH_W="${E6_2_DEPTH_W:-1000}"
: "${E6_2_STAGE:?❌ 请设置 E6_2_STAGE=A|B}"
: "${E6_2_DATA_LIST_A:?❌ 请设置 E6_2_DATA_LIST_A}"
: "${E6_2_DATA_LIST_B:?❌ 请设置 E6_2_DATA_LIST_B}"
: "${E6_2_E3_CKPT:?❌ 请设置 E6_2_E3_CKPT}"
export E6_2_E3_CKPT E6_2_DATA_LIST_A E6_2_DATA_LIST_B
export HISI_B200_EXP448_REPO="$REPO_2X"
export HISI_B200_ENTRY=depth                 # 13_exp448_train 据此加载 12d 注册器
NP=8
BATCH="${E6_2_SMOKE_BATCH:-1}"
SMOKE_STEPS="${E6_2_SMOKE_STEPS:-200}"

ok()   { echo "  ✅ $*"; }
warn() { echo "  ⚠️  $*"; }
die()  { echo "❌ SMOKE_FAIL: $*"; exit 1; }

case "$E6_2_STAGE" in
    A|A3) LIST="$E6_2_DATA_LIST_A"; LR=1e-5; WARM=2000; INIT="${E6_2_INIT_CKPT:-$E6_2_E3_CKPT}" ;;   # A3 = 六源版 A 段，设置同 A，仅 OUT_DIR 区分
    A2) LIST="$E6_2_DATA_LIST_A"; LR=1e-5; WARM=2000; INIT="${E6_2_INIT_CKPT:-$E6_2_E3_CKPT}"
        export HISI_B200_DEPTH_ONLY=1
        echo "🧪 [E6-2-A2] depth-only 对照臂：RGB / perceptual / opacity 正则不进总损失" ;;
    B) LIST="$E6_2_DATA_LIST_B"; LR=5e-6; WARM=1000
       INIT="${E6_2_INIT_CKPT:-$(ls -1 "$BASE"/formal_A_8gpu_b*/ckpt_formal/ckpt_*.pt 2>/dev/null | sort | tail -1)}" ;;
    *) die "E6_2_STAGE 只能是 A / A2 / A3 / B（当前 '$E6_2_STAGE'）" ;;
esac
[ "$E6_2_STAGE" = "A2" ] || unset HISI_B200_DEPTH_ONLY   # 防止从 A2 作业 --export=ALL 继承到 A / B 冒烟

OUT="$BASE/smoke_${E6_2_STAGE}_b${BATCH}_${SLURM_JOB_ID:-manual}"
CK="$OUT/ckpt_smoke"
YAML="$OUT/e6_2_smoke.yaml"
LOG="$OUT/smoke.log"
DMON="$OUT/mem.csv"

mkdir -p "$OUT" "$CK" "$BASE/logs"
echo "🚀 [71] E6-2 冒烟 段=$E6_2_STAGE ${SMOKE_STEPS} 步 $(date -Is)  job=${SLURM_JOB_ID:-none}"
echo "  HEAD    : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  OUT     : $OUT"
echo "  batch   : $BATCH / 卡 × $NP 卡 = 有效 $((BATCH * NP))（E3 为 8）"
echo "  LIST    : $LIST"
echo "  INIT    : $INIT"
echo "  lr/warm : $LR / $WARM   DEPTH_W: $DEPTH_W   horizon: $STEPS"
[ -f "$CFG_SRC" ] || die "缺 $CFG_SRC"
[ -f "$LIST" ] || die "缺清单 $LIST"
[ -f "$INIT" ] || die "缺起点 $INIT（B 段需先跑完 A 段或显式给 E6_2_INIT_CKPT）"
[ -f "$API_KEYS" ] || die "缺 $API_KEYS"
[ -z "$(ls -A "$CK" 2>/dev/null)" ] || die "$CK 非空 —— 冒烟目录必须是新的"
[ -f "$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat" ] || die "缺 VGG19（先跑 70 号）"
grep -qF "[exp448-depth] E6 深度监督：仅 data.depth_mode=on" "$REPO_2X/src/datasets/dynamic_dataset.py" \
    || die "2Xplat 仓缺深度补丁（先跑 70 号）"

# ── 0. yaml（horizon 不改，只改 stop / ckpt / batch）+ 01g ──
"$PY2X" "$FS/13b_build_run_yaml.py" \
    --src "$CFG_SRC" --dst "$YAML" \
    --data-list "$LIST" --init-ckpt "$INIT" \
    --ckpt-dir "$CK" --api-keys "$API_KEYS" \
    --stop-steps "$SMOKE_STEPS" --ckpt-every 2000 --batch "$BATCH" --resume 0 \
    --lr "$LR" --warmup "$WARM" --train-steps "$STEPS" --depth-w "$DEPTH_W" \
    --class-name src.commands.exp448_entry.DepthSupervisedTwoExpert \
 --expect-opacity-bias "$EXP_OP" --expect-scale-bias "$EXP_SC" \
    || die "yaml 生成 / 01g 失败"

# ── 0b. 12d 自检硬门（dist 反推 / NaN 掩码 / 米制口径 / 梯度回传）──
echo "## 0b. 🔴 12d 自检"
(cd "$REPO_2X" && "$PY2X" "$FS/12d_register_depth_supervision_model.py" --repo "$REPO_2X" --cfg "$YAML") \
    || die "12d 自检未过 —— 把 ❌ 项贴回给 AI"
ok "12d 自检通过"

# ── 1. 启动 ──
source /data/conda/etc/profile.d/conda.sh 2>/dev/null || true
conda activate /data/00950754/envs/twoxplat 2>/dev/null || warn "conda activate 失败，直接用 $PY2X"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export WANDB_MODE=offline WANDB_SILENT=true
export PYTHONUNBUFFERED=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export HISI_B200_TB="${HISI_B200_TB:-1}"
export HISI_B200_DEPTH_GRAD_LOG="${HISI_B200_DEPTH_GRAD_LOG:-20}"

( while :; do
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits >> "$DMON" 2>/dev/null || break
    sleep 10
  done ) & DMON_PID=$!
cleanup() { kill "$DMON_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

cd "$REPO_2X" || die "cd 仓根失败"
echo "🎮 $(date +%T) 启动 torchrun（8 卡，batch $BATCH）"
"$PY2X" -m torch.distributed.run --nproc_per_node "$NP" --master_port 29651 \
    "$FS/13_exp448_train.py" --repo "$REPO_2X" --config "$YAML" > "$LOG" 2>&1 &
TRAIN=$!
trap 'echo "SIGTERM → trainer"; kill -TERM $TRAIN 2>/dev/null' TERM
for i in $(seq 1 90); do
    grep -aq "Loaded 2Xplat checkpoint in\|Resumed optimizer" "$LOG" 2>/dev/null && break
    kill -0 $TRAIN 2>/dev/null || break
    sleep 10
done
grep -aq "Loaded 2Xplat checkpoint in" "$LOG" || { echo "LOAD_ASSERT_FAIL: 未见 'Loaded 2Xplat checkpoint in'"; tail -40 "$LOG"; kill -TERM $TRAIN; exit 1; }
grep -aq "Resumed optimizer and lr_scheduler" "$LOG" && { echo "RESET_ASSERT_FAIL: 冒烟不应恢复 optimizer"; kill -TERM $TRAIN; exit 1; }
ok "起点载入（只取权重，无 optimizer 恢复）"
FIRST=""
for i in $(seq 1 120); do
    FIRST=$(grep -aoE "Forward step: +[0-9]+" "$LOG" 2>/dev/null | head -1 | grep -oE "[0-9]+")
    [ -n "$FIRST" ] && break
    kill -0 $TRAIN 2>/dev/null || break
    sleep 10
done
echo "  首步 = ${FIRST:-unknown}"
[ -z "$FIRST" ] || [ "$FIRST" -le 5 ] || { echo "START_STEP_ASSERT_FAIL: 首步 $FIRST"; kill -TERM $TRAIN; exit 1; }

# ── 跑到 SMOKE_STEPS 或自然退出（与 62 号同款）──
for i in $(seq 1 420); do
    kill -0 $TRAIN 2>/dev/null || break
    LAST=$(grep -aoE "Forward step: +[0-9]+" "$LOG" | tail -1 | grep -oE "[0-9]+")
    [ -n "$LAST" ] && [ "$LAST" -ge "$SMOKE_STEPS" ] && break
    sleep 10
done
for i in $(seq 1 30); do kill -0 $TRAIN 2>/dev/null || break; sleep 10; done
if kill -0 $TRAIN 2>/dev/null; then
    warn "trainer 未自行退出，发 TERM"
    kill -TERM $TRAIN; sleep 20; kill -KILL $TRAIN 2>/dev/null || true
fi
wait $TRAIN 2>/dev/null; RC=$?
trap - TERM; cleanup

# ── 2. 指标与状态 ──
echo
echo "===== [71] 收尾 $(date -Is) rc=$RC ====="
LASTSTEP=$(grep -aoE "Forward step: +[0-9]+" "$LOG" | grep -oE "[0-9]+" | sort -n | tail -1)
grep -qE 'Traceback \(most recent call last\)' "$LOG" && { echo "  ❌ 日志有 Traceback:"; grep -nA8 'Traceback' "$LOG" | head -20; RC=1; }
OOM=$(grep -aci "out of memory" "$LOG" || true); NAN=$(grep -acE "NaN or Inf loss|loss[=:] *(nan|inf)" "$LOG" || true)
# 官方 log_to_console 把数值打在下一行："| Iter time: \n3.55s | LR: 0.000001"（H100 实测，62 号同款）
ITERS=$(grep -aoE "^\s*[0-9]+\.[0-9]+s \| LR" "$LOG" | grep -oE "^\s*[0-9.]+" | tr -d ' ' | sort -n)
NIT=$(echo "$ITERS" | grep -c . || true)
SPS=""; [ "${NIT:-0}" -gt 0 ] && SPS=$(echo "$ITERS" | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
MEM=$(awk -F',' 'NF>=2{v=$2; gsub(/[ \t]/,"",v); if (v ~ /^[0-9]+$/ && v+0>m) m=v+0} END{if(m>0) print m}' "$DMON")
# 12d 梯度日志（w=1 口径）：ratio = ‖∂depth/∂xyz‖ / ‖∂l2/∂xyz‖，E6-1 黄区实测 1e-4～4e-4 → ×1000 后 0.1–0.4
GRAD=$(grep -aoE "ratio=[0-9.e+-]+" "$LOG" | tail -3 | tr '\n' ' ')
STATUS=fail
# 2Xplat 仓指纹 = HEAD 短 hash / 工作区 diff（补丁）的 sha256 前 16 位；同一实验各次运行应一致，
# 变了说明续跑之间有人动过仓（README §6.9）
REPO_FP="$(git -C "$REPO_2X" rev-parse --short HEAD 2>/dev/null || echo na)/$(git -C "$REPO_2X" diff 2>/dev/null | sha256sum | cut -c1-16)"
[ "$RC" = "0" ] && [ "$OOM" = "0" ] && [ "$NAN" = "0" ] && [ -n "$SPS" ] && [ "${LASTSTEP:-0}" -ge "$SMOKE_STEPS" ] && STATUS=ok
cat > "$OUT/run_status_smoke.txt" <<EOF
stage=$E6_2_STAGE depth_only=${HISI_B200_DEPTH_ONLY:-0} status=$STATUS job=${SLURM_JOB_ID:-manual} rc=$RC steps=$SMOKE_STEPS
batch_per_gpu=$BATCH nproc=$NP eff_batch=$((BATCH * NP)) sec_per_step_med=${SPS:-na} peak_mem_mib=${MEM:-na}
oom=${OOM:-0} nan=${NAN:-0} depth_w=$DEPTH_W lr=$LR warmup=$WARM horizon=$STEPS
init=$INIT list=$LIST
last_step=${LASTSTEP:-0} grad_ratio_w1_tail=${GRAD:-na}
repo_fp=${REPO_FP:-na}
yaml=$YAML
log=$LOG
EOF
cat "$OUT/run_status_smoke.txt"
[ "$STATUS" = "ok" ] || die "冒烟未通过（看 $LOG 尾部）"
echo "🎉 E6_2_SMOKE_OK 段 $E6_2_STAGE  s/step 中位 ${SPS:-?}  峰值显存 ${MEM:-?} MiB"
[ -n "$SPS" ] && awk -v s="$SPS" -v n="$STEPS" 'BEGIN{printf "   %d 步墙钟 ≈ %.1f h（线性外推，未计重启）\n", n, s*n/3600}'

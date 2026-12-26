#!/bin/bash
#SBATCH --job-name=e6_2_smoke
#SBATCH --partition=uae-dubai-0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out

# 04 号：E6-2 **冒烟**（8 卡，默认 200 步）。原 canada_h100/71_e6_2_smoke_job.bash。
# 按 E6_2_STAGE=A1|A2|A3|B 选清单 / lr / warmup / 起点。A2 = depth-only 对照臂（HISI_B200_DEPTH_ONLY=1）。
# 目的：① 显存峰值与 s/step 中位（05 号据此估墙钟）② 12d 自检硬门 ③ 深度/RGB 梯度范数比
#       ④ 链路：起点载入、无 optimizer 恢复、步数从 1 起、无 OOM/NaN。**不产出可交付权重**。
# 前置：02 号通过。必填：E6_2_STAGE、E6_2_DATA_LIST_A/B（起点用 _env.sh 的 E6_2_E3_CKPT）。
# 可选：E6_2_SMOKE_BATCH（默认 1）、E6_2_SMOKE_STEPS（默认 200）、E6_2_DEPTH_W（默认 1000）、E6_2_INIT_CKPT。
# 产出：$E6_2_BASE/smoke_<stage>_b<BATCH>_<jobid>/run_status_smoke.txt（05 号读它，status=ok 才放行）
# 提交：cd "$E6_2_BASE/logs" && sbatch --export=ALL,E6_2_STAGE=A2,E6_2_DATA_LIST_A=...,E6_2_DATA_LIST_B=... <本脚本>
set -o pipefail
# sbatch 执行的是 spool 目录里的副本，按脚本自身位置找不到 _env.sh；提交方（07 号）导出 DUBAI_DIR 指回本目录
SCRIPT_DIR="${DUBAI_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[ -f "$SCRIPT_DIR/_env.sh" ] || { echo "❌ 找不到 _env.sh（SCRIPT_DIR=$SCRIPT_DIR）；请经 07 号提交，或导出 DUBAI_DIR=<仓>/dubai_h100" >&2; exit 1; }
REPO_DIR="${DUBAI_MC:-$(dirname "$SCRIPT_DIR")}"
source "$SCRIPT_DIR/_env.sh"
FS="$REPO_DIR/finesplat"
BASE="$E6_2_BASE"
REPO_2X="$E6_2_REPO_2X"
PY2X="$E6_2_PY"
CFG_SRC="$E6_2_CFG_SRC"
EXP_OP="$E6_2_EXPECT_OPACITY_BIAS"
EXP_SC="$E6_2_EXPECT_SCALE_BIAS"
API_KEYS="${E6_2_API_KEYS:-$REPO_2X/src/configs/api_keys.yaml}"
STEPS="${E6_2_STAGE_STEPS:-60000}"
DEPTH_W="${E6_2_DEPTH_W:-1000}"
: "${E6_2_STAGE:?❌ 请设置 E6_2_STAGE=A1|A2|A3|B}（A1 = 全 loss 四源版，旧名 A 已废弃）"
if [ "$E6_2_STAGE" = "B" ]; then : "${E6_2_DATA_LIST_B:?❌ B 段请设置 E6_2_DATA_LIST_B}"; else : "${E6_2_DATA_LIST_A:?❌ 请设置 E6_2_DATA_LIST_A}"; fi
export E6_2_E3_CKPT E6_2_DATA_LIST_A E6_2_DATA_LIST_B
export HISI_B200_EXP448_REPO="$REPO_2X"
export HISI_B200_ENTRY=depth                 # 13_exp448_train 据此加载 12d 注册器
NP=8
BATCH="${E6_2_SMOKE_BATCH:-1}"
SMOKE_STEPS="${E6_2_SMOKE_STEPS:-200}"

case "$E6_2_STAGE" in
    A1|A3) LIST="$E6_2_DATA_LIST_A"; LR=1e-5; WARM=2000; INIT="${E6_2_INIT_CKPT:-$E6_2_E3_CKPT}" ;;   # A3 = 六源版 A 段，设置同 A，仅 OUT_DIR 区分
    A2) LIST="$E6_2_DATA_LIST_A"; LR=1e-5; WARM=2000; INIT="${E6_2_INIT_CKPT:-$E6_2_E3_CKPT}"
        export HISI_B200_DEPTH_ONLY=1
        echo "🧪 [E6-2-A2] depth-only 对照臂：RGB / perceptual / opacity 正则不进总损失" ;;
    B) LIST="$E6_2_DATA_LIST_B"; LR=5e-6; WARM=1000
       # B 段按起点臂区分（2026-12-25）：B1 = 从 A1 起，B2 = 从 A2 起；目录 / 冒烟产物都带臂后缀
       : "${E6_2_B_FROM:?❌ B 段必须给 E6_2_B_FROM=A1|A2（B1 从 A1 起 = 目录 formal_A1_*，B2 从 A2 起 = formal_A2_*）}"
       INIT="${E6_2_INIT_CKPT:-$(ls -1 "$BASE"/formal_${E6_2_B_FROM}_8gpu_b*/ckpt_formal/ckpt_*.pt 2>/dev/null | sort | tail -1)}" ;;
    *) die "E6_2_STAGE 只能是 A1 / A2 / A3 / B（当前 '$E6_2_STAGE'）" ;;
esac
# 臂标签与 B 段专属开关：B1 / B2 都开 V1（渲染侧 xyz detach）；只有 B2（从 A2 起）开颜色列零初始化
ARM="${E6_2_STAGE}"; TAG="${E6_2_STAGE}"
if [ "$E6_2_STAGE" = "B" ]; then ARM="$E6_2_B_FROM"; TAG="B_${E6_2_B_FROM}"; export HISI_B200_RENDER_XYZ_DETACH=1; fi
if [ "$E6_2_STAGE" = "B" ] && [ "$E6_2_B_FROM" = "A2" ]; then export HISI_B200_COLOR_ZERO_INIT=1; fi
if [ "$E6_2_STAGE" != "B" ]; then unset HISI_B200_RENDER_XYZ_DETACH HISI_B200_COLOR_ZERO_INIT; fi
[ "$E6_2_STAGE" = "A2" ] || unset HISI_B200_DEPTH_ONLY   # 防止从 A2 作业 --export=ALL 继承到 A / B 冒烟

OUT="$BASE/smoke_${TAG}_b${BATCH}_${SLURM_JOB_ID:-manual}"
CK="$OUT/ckpt_smoke"
YAML="$OUT/e6_2_smoke.yaml"
LOG="$OUT/smoke.log"
DMON="$OUT/mem.csv"

mkdir -p "$OUT" "$CK" "$BASE/logs"
echo "🚀 [04] E6-2 冒烟 段=$E6_2_STAGE ${SMOKE_STEPS} 步 $(date -Is)  job=${SLURM_JOB_ID:-none}"
echo "  HEAD    : $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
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
[ -f "$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat" ] || die "缺 VGG19（先跑 01 号）"
grep -qF "[exp448-depth] E6 深度监督：仅 data.depth_mode=on" "$REPO_2X/src/datasets/dynamic_dataset.py" \
    || die "2Xplat 仓缺深度补丁（先跑 02 号）"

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

# ── 1. 启动（环境目录迁移过，不用 conda activate / torchrun 入口，直接 python -m）──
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

# ── 跑到 SMOKE_STEPS 或自然退出 ──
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
echo "===== [04] 收尾 $(date -Is) rc=$RC ====="
LASTSTEP=$(grep -aoE "Forward step: +[0-9]+" "$LOG" | grep -oE "[0-9]+" | sort -n | tail -1)
grep -qE 'Traceback \(most recent call last\)' "$LOG" && { echo "  ❌ 日志有 Traceback:"; grep -nA8 'Traceback' "$LOG" | head -20; RC=1; }
OOM=$(grep -aci "out of memory" "$LOG" || true); NAN=$(grep -acE "NaN or Inf loss|loss[=:] *(nan|inf)" "$LOG" || true)
# 官方 log_to_console 把数值打在下一行："| Iter time: \n3.55s | LR: 0.000001"
ITERS=$(grep -aoE "^\s*[0-9]+\.[0-9]+s \| LR" "$LOG" | grep -oE "^\s*[0-9.]+" | tr -d ' ' | sort -n)
NIT=$(echo "$ITERS" | grep -c . || true)
SPS=""; [ "${NIT:-0}" -gt 0 ] && SPS=$(echo "$ITERS" | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
MEM=$(awk -F',' 'NF>=2{v=$2; gsub(/[ \t]/,"",v); if (v ~ /^[0-9]+$/ && v+0>m) m=v+0} END{if(m>0) print m}' "$DMON")
GRAD=$(grep -aoE "ratio=[0-9.e+-]+" "$LOG" | tail -3 | tr '\n' ' ')
V1OK=$(grep -acE "V1=OK" "$LOG" || true)   # V1 生效证据（B 段；A 段为 0）
STATUS=fail
REPO_FP="$(git -C "$REPO_2X" rev-parse --short HEAD 2>/dev/null || echo na)/$(git -C "$REPO_2X" diff 2>/dev/null | sha256sum | cut -c1-16)"
[ "$RC" = "0" ] && [ "$OOM" = "0" ] && [ "$NAN" = "0" ] && [ -n "$SPS" ] && [ "${LASTSTEP:-0}" -ge "$SMOKE_STEPS" ] && STATUS=ok
cat > "$OUT/run_status_smoke.txt" <<EOF
stage=$E6_2_STAGE arm=$ARM v1=${HISI_B200_RENDER_XYZ_DETACH:-0} color_zero=${HISI_B200_COLOR_ZERO_INIT:-0} depth_only=${HISI_B200_DEPTH_ONLY:-0} status=$STATUS job=${SLURM_JOB_ID:-manual} rc=$RC steps=$SMOKE_STEPS
batch_per_gpu=$BATCH nproc=$NP eff_batch=$((BATCH * NP)) sec_per_step_med=${SPS:-na} peak_mem_mib=${MEM:-na}
oom=${OOM:-0} nan=${NAN:-0} v1_ok_lines=${V1OK:-0} depth_w=$DEPTH_W lr=$LR warmup=$WARM horizon=$STEPS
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

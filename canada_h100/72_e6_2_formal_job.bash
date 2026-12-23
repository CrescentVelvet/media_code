#!/bin/bash
#SBATCH --job-name=e6_2_formal
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=96:00:00
#SBATCH --output=/data/sata/00950754/stage1_e6_2/logs/formal_%j.out

# 72 号：E6-2 **正式训练**（8 卡），一段一个作业，按 E6_2_STAGE 切换：
#   A 段：E3 C80K 暖启 → 深度密集清单（深度样本 80%，按深度质量加权），lr 1e-5 / warmup 2000，60K
#   B 段：A 段 60K ckpt 暖启 → 产品域清单 + 30% 深度样本（UE 15% + 锚 15%），lr 5e-6 / warmup 1000，60K
#   A2 段（对照臂 E6-2-A2，2026-12-23）：与 A 段同清单 / 同 lr / 同起点 / 同 DEPTH_W，唯一变量是
#     HISI_B200_DEPTH_ONLY=1（RGB / perceptual / opacity 正则不进总损失）。B 段从 A2 起跑时用 E6_2_B_FROM=A2。
#   A3 段（E6-2-A3，2026-12-23）：六源版 A 段，设置与 A 完全相同，只是清单不同；OUT_DIR formal_A3_*，
#     与四源版（A / A2）分开。B 段从 A3 起跑时用 E6_2_B_FROM=A3。
# 两段 horizon = stop = 60000（cosine 到段末归零），ckpt 每 2000 步（30 档 / 段）。
#
# 方案：finesplat/ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md §1.3 / §1.5 / §5
# 前置：70 号通过；本段 71 号冒烟 status=ok。
# 必填：E6_2_STAGE、E6_2_DATA_LIST_A/B、E6_2_E3_CKPT（A 段起点；B 段默认取 A 段 ckpt_…0060000.pt）
# 可选：E6_2_BATCH（默认取冒烟 batch）、E6_2_DEPTH_W（默认 1000）、E6_2_INIT_CKPT（覆盖起点）、
#       E6_2_RESUME=1（断点恢复：resume_ckpt=ckpt_formal、reset=false）、E6_2_AUTO_RESUME（默认 1）
#
# ⚠️ B 段默认要求 A 段 run_status_formal.txt 里 finished=1；用 E6_2_INIT_CKPT 指定起点时可放宽。
# ⚠️ 两段 OUT_DIR 不同（formal_A_8gpu_b<BATCH> / formal_B_…），15 号那种「同目录自动续跑」的坑不存在。
# ⚠️ sbatch 提交时快照脚本本体；训练期间不要改 finesplat/13_exp448_train.py、12d 与 yaml。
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
CKPT_EVERY="${E6_2_CKPT_EVERY:-2000}"
: "${E6_2_STAGE:?❌ 请设置 E6_2_STAGE=A|B}"
: "${E6_2_DATA_LIST_A:?❌ 请设置 E6_2_DATA_LIST_A}"
: "${E6_2_DATA_LIST_B:?❌ 请设置 E6_2_DATA_LIST_B}"
: "${E6_2_E3_CKPT:?❌ 请设置 E6_2_E3_CKPT}"
export E6_2_E3_CKPT E6_2_DATA_LIST_A E6_2_DATA_LIST_B
export HISI_B200_EXP448_REPO="$REPO_2X"
export HISI_B200_ENTRY=depth
RESUME="${E6_2_RESUME:-0}"
NP=8

ok()   { echo "  ✅ $*"; }
warn() { echo "  ⚠️  $*"; }
die()  { echo "❌ FORMAL_FAIL: $*"; exit 1; }

case "$E6_2_STAGE" in
    A|A3) LIST="$E6_2_DATA_LIST_A"; LR=1e-5; WARM=2000; INIT="${E6_2_INIT_CKPT:-$E6_2_E3_CKPT}" ;;
    A2) LIST="$E6_2_DATA_LIST_A"; LR=1e-5; WARM=2000; INIT="${E6_2_INIT_CKPT:-$E6_2_E3_CKPT}"
        export HISI_B200_DEPTH_ONLY=1
        echo "🧪 [E6-2-A2] depth-only 对照臂：RGB / perceptual / opacity 正则不进总损失，DEPTH_W 保持 1000" ;;
    B) LIST="$E6_2_DATA_LIST_B"; LR=5e-6; WARM=1000
       A_OUT=$(ls -1d "$BASE"/formal_${E6_2_B_FROM:-A}_8gpu_b* 2>/dev/null | tail -1)
       if [ -z "${E6_2_INIT_CKPT:-}" ]; then
            [ -n "$A_OUT" ] || die "B 段需要 A 段产物（\$BASE/formal_${E6_2_B_FROM:-A}_8gpu_b*），或显式给 E6_2_INIT_CKPT"
           grep -q "finished=1" "$A_OUT/run_status_formal.txt" 2>/dev/null \
               || die "A 段未跑满（$A_OUT/run_status_formal.txt 无 finished=1）；要用中间档请显式给 E6_2_INIT_CKPT"
           INIT="$A_OUT/ckpt_formal/ckpt_$(printf '%016d' "$STEPS").pt"
       else
           INIT="$E6_2_INIT_CKPT"
       fi ;;
    *) die "E6_2_STAGE 只能是 A / A2 / A3 / B（当前 '$E6_2_STAGE'）" ;;
esac
[ "$E6_2_STAGE" = "A2" ] || unset HISI_B200_DEPTH_ONLY   # 防止从 A2 作业 --export=ALL 继承到 A / B

mkdir -p "$BASE/logs"
echo "🚀 [72] E6-2 正式训练 段=$E6_2_STAGE $(date -Is)  job=${SLURM_JOB_ID:-manual}"
echo "  HEAD    : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  INIT    : $INIT"
echo "  LIST    : $LIST"
echo "  lr/warm : $LR / $WARM   DEPTH_W: $DEPTH_W   horizon=stop=$STEPS   ckpt_every $CKPT_EVERY"

# ── 0. 前置：本段冒烟 + 12d 自检 ──
SMOKE_ST=$(ls -t "$BASE"/smoke_${E6_2_STAGE}_b*/run_status_smoke.txt 2>/dev/null | head -1)
[ -n "$SMOKE_ST" ] || die "未见本段（$E6_2_STAGE）71 号冒烟产物 —— 先跑 71 号"
grep -q "status=ok" "$SMOKE_ST" || die "71 号冒烟未通过：$SMOKE_ST"
SMOKE_BATCH=$(grep -oE "batch_per_gpu=[0-9]+" "$SMOKE_ST" | cut -d= -f2)
SPS=$(grep -oE "sec_per_step_med=[0-9.]+" "$SMOKE_ST" | cut -d= -f2)
BATCH="${E6_2_BATCH:-$SMOKE_BATCH}"
[ -n "$BATCH" ] || die "读不到冒烟 batch"
ok "冒烟：$SMOKE_ST（${SPS:-?} s/step，batch $SMOKE_BATCH → 正式用 $BATCH）"
[ "$((BATCH * NP))" = "8" ] || warn "有效 batch = $((BATCH * NP))，与 E3 的 8 不同 —— 报告必须写明"

OUT="$BASE/formal_${E6_2_STAGE}_8gpu_b${BATCH}"
CK="$OUT/ckpt_formal"
YAML="$OUT/e6_2_formal_${E6_2_STAGE}.yaml"
LOG="$OUT/formal_$(date +%Y%m%d_%H%M%S).log"
DMON="$OUT/mem_$(date +%Y%m%d_%H%M%S).csv"
mkdir -p "$OUT" "$CK"
[ -f "$CFG_SRC" ] && [ -f "$INIT" ] && [ -f "$LIST" ] && [ -f "$API_KEYS" ] || die "缺 CFG_SRC / INIT / LIST / API_KEYS 之一"
[ -f "$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat" ] || die "缺 VGG19（先跑 70 号）"
grep -qF "[exp448-depth] E6 深度监督：仅 data.depth_mode=on" "$REPO_2X/src/datasets/dynamic_dataset.py" \
    || die "2Xplat 仓缺深度补丁（先跑 70 号）"
_n_ck=$(ls -1 "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
echo "  OUT     : $OUT（已有 ckpt $_n_ck 个）  RESUME=$RESUME"
avail=$(df -h "$BASE" | awk 'NR==2{print $4}')
echo "  输出盘可用: ${avail:-?}（本段约 30 档 × ~5 GB）"
[ -n "$SPS" ] && awk -v s="$SPS" -v n="$STEPS" 'BEGIN{printf "  预估墙钟 ≈ %.1f h（冒烟步速线性外推，未计重启）\n", s*n/3600}'

"$PY2X" "$FS/13b_build_run_yaml.py" \
    --src "$CFG_SRC" --dst "$YAML" \
    --data-list "$LIST" --init-ckpt "$INIT" \
    --ckpt-dir "$CK" --api-keys "$API_KEYS" \
    --stop-steps "$STEPS" --ckpt-every "$CKPT_EVERY" --batch "$BATCH" --resume "$RESUME" \
    --lr "$LR" --warmup "$WARM" --train-steps "$STEPS" --depth-w "$DEPTH_W" \
    --class-name src.commands.exp448_entry.DepthSupervisedTwoExpert \
 --expect-opacity-bias "$EXP_OP" --expect-scale-bias "$EXP_SC" \
    || die "yaml 生成 / 01g 失败"
echo "## 0b. 🔴 12d 自检"
(cd "$REPO_2X" && "$PY2X" "$FS/12d_register_depth_supervision_model.py" --repo "$REPO_2X" --cfg "$YAML") \
    || die "12d 自检未过 —— 把 ❌ 项贴回给 AI"
ok "12d 自检通过"
echo "  ⚠️ 开训后看日志：step 1 的 lr 应 ≈ 0（warmup 起点）；否则 reset_training_state 未生效，停下排查"

# ── 1. 启动 ──
source /data/conda/etc/profile.d/conda.sh 2>/dev/null || true
conda activate /data/00950754/envs/twoxplat 2>/dev/null || warn "conda activate 失败，直接用 $PY2X"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export WANDB_MODE=offline WANDB_SILENT=true
export PYTHONUNBUFFERED=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export HISI_B200_TB="${HISI_B200_TB:-1}"

( while :; do
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits >> "$DMON" 2>/dev/null || break
    sleep 30
  done ) & DMON_PID=$!
cleanup() { kill "$DMON_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

cd "$REPO_2X" || die "cd 仓根失败"
echo "🎮 $(date +%T) 启动 torchrun（8 卡，batch $BATCH）"
"$PY2X" -m torch.distributed.run --nproc_per_node "$NP" --master_port 29652 \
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
    grep -aq "Resumed optimizer and lr_scheduler" "$LOG" \
        && { echo "RESET_ASSERT_FAIL: 首次启动出现 optimizer 恢复"; kill -TERM $TRAIN; exit 1; }
    ok "首次启动：只取权重，无 optimizer 恢复，步数从 0 起"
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

# ── 2. 收尾硬门（与 63 号同款：P1 文件名 / P1b 内部步数 + 有限性 / P3 退出码与 Traceback）──
echo
echo "===== [72] 收尾核验 $(date -Is) ====="
LAST=$(ls -1 "$CK"/ckpt_*.pt 2>/dev/null | sort | tail -1)
NCK=$(ls -1 "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
echo "  rc=$RC  ckpt 数=$NCK  最新=${LAST:-none}"
for f in "$CK"/ckpt_*.pt; do
    [ -e "$f" ] || continue
    printf '%s' "$(basename "$f")" | grep -qE '^ckpt_[0-9]{16}\.pt$' || die "P1 文件名不合 %016d: $(basename "$f")"
done
[ -n "$LAST" ] || die "没有任何 ckpt"
FINISHED=0
"$PY2X" - "$LAST" "$STEPS" <<'PY' && FINISHED=1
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
OOM=$(grep -aci "out of memory" "$LOG" || true); NAN=$(grep -acE "NaN or Inf loss|loss[=:] *(nan|inf)" "$LOG" || true)
echo "  OOM=$OOM  NaN 跳步=$NAN"
# 2Xplat 仓指纹（同 71 号）：同一实验各次运行 / 自动续提之间应一致；变了 = 续跑之间仓被改过
REPO_FP="$(git -C "$REPO_2X" rev-parse --short HEAD 2>/dev/null || echo na)/$(git -C "$REPO_2X" diff 2>/dev/null | sha256sum | cut -c1-16)"
echo "  repo_fp : $REPO_FP"

cat > "$OUT/run_status_formal.txt" <<EOF
stage=$E6_2_STAGE depth_only=${HISI_B200_DEPTH_ONLY:-0} job=${SLURM_JOB_ID:-unknown} rc=$RC finished=$FINISHED latest=${LAST:-none} ckpts=$NCK
batch_per_gpu=$BATCH nproc=$NP eff_batch=$((BATCH * NP)) resume=$RESUME stop=$STEPS depth_w=$DEPTH_W lr=$LR warmup=$WARM
oom=${OOM:-0} nan=${NAN:-0}
init=$INIT list=$LIST
repo_fp=$REPO_FP
yaml=$YAML
log=$LOG
EOF
cat "$OUT/run_status_formal.txt"

if [ "$FINISHED" = "1" ] && [ "$RC" = "0" ]; then
    echo "🎉 E6_2_FORMAL_DONE 段 $E6_2_STAGE $(date -Is)"
    if [ "$E6_2_STAGE" = "A" ]; then
        echo "   下一步（方案 §5 闸门 1）：73 号对 A 段 ckpt 跑 71 号 dist 直方图 + 23 号几何（Hypersim test）；"
        echo "   几何相对 E3 C80K 改善 → sbatch --export=ALL,E6_2_STAGE=B,... canada_h100/71_e6_2_smoke_job.bash，再提 72 号 B 段"
    else
        echo "   下一步：海思 34 例（本机）/ 17 号 DL3DV / 23 号几何 / 94 号外推；B20/40/60K 的 73 号直方图对照 A-60K"
    fi
    exit 0
fi
if [ "${E6_2_AUTO_RESUME:-1}" = "1" ] && [ "$RC" = "0" -o "$RC" = "124" -o "$RC" = "143" -o "$RC" = "137" ]; then
    SELF="${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
    echo "♻️  未跑满（finished=$FINISHED rc=$RC），以 E6_2_RESUME=1 重新提交：$SELF"
    if [ "${E6_2_DIRECT:-0}" = "1" ]; then
        # 直跑模式（登录节点 Slurm 不可用，README §6.8/§6.9）：nohup 重新拉起自己
        nohup env E6_2_DIRECT=1 E6_2_RESUME=1 bash "$SELF" > "$OUT/direct_resume_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
        echo "   已 nohup 拉起（pid $!），看 $OUT/direct_resume_*.log"
    else
        sbatch --export=ALL,E6_2_RESUME=1 "$SELF" || die "自动续提失败 —— 手动：sbatch --export=ALL,E6_2_RESUME=1 $SELF"
    fi
    exit 0
fi
die "训练异常结束（finished=$FINISHED rc=$RC）—— 看日志尾部后决定是否 E6_2_RESUME=1 续跑"

#!/bin/bash
#SBATCH --job-name=e6_2_formal
#SBATCH --partition=uae-dubai-0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=600G
#SBATCH --time=96:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.out

# 05 号：E6-2 **正式训练**（8 卡），一段一个作业，按 E6_2_STAGE 切换。原 canada_h100/72_e6_2_formal_job.bash。
#   A 段：起点暖启 → 深度密集清单，lr 1e-5 / warmup 2000，60K
#   B 段：A 段 60K ckpt 暖启 → 产品域清单，lr 5e-6 / warmup 1000，60K
#   A2 段（对照臂）：与 A 段同清单 / 同 lr / 同起点 / 同 DEPTH_W，唯一变量 HISI_B200_DEPTH_ONLY=1
#   A3 段：六源版 A 段，设置与 A 相同，只是清单不同
# 两段 horizon = stop = 60000（cosine 到段末归零），ckpt 每 2000 步。
#
# 方案：finesplat/ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md §1.3 / §1.5 / §5
# 前置：02 号通过；本段 04 号冒烟 status=ok。
# 必填：E6_2_STAGE、E6_2_DATA_LIST_A/B（起点与 bias 断言来自 _env.sh）
# 可选：E6_2_BATCH、E6_2_DEPTH_W（1000）、E6_2_INIT_CKPT（覆盖起点）、E6_2_RESUME=1（断点恢复）、E6_2_AUTO_RESUME（默认 1）
# ⚠️ B 段默认要求 A 段 run_status_formal.txt 里 finished=1；用 E6_2_INIT_CKPT 指定起点时可放宽。
# ⚠️ 未跑满时自动以 E6_2_RESUME=1 续提：sbatch 模式重新提交；E6_2_DIRECT=1（登录节点直跑，需 nvidia-smi 可用）用 nohup 拉起快照。
# ⚠️ sbatch 提交时快照脚本本体；直跑模式由 07 号先 cp 快照。训练期间不要改 finesplat/13_exp448_train.py、12d 与 yaml。
set -o pipefail

# sbatch 执行的是 spool 目录里的副本，按脚本自身位置找不到 _env.sh；提交方（07 号）导出 DUBAI_DIR 指回本目录
SCRIPT_DIR="${DUBAI_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[ -f "$SCRIPT_DIR/_env.sh" ] || { echo "❌ 找不到 _env.sh（SCRIPT_DIR=$SCRIPT_DIR）；请经 07 号提交，或导出 DUBAI_DIR=<仓>/dubai_h100" >&2; exit 1; }
REPO_DIR="${DUBAI_MC:-$(dirname "$SCRIPT_DIR")}"
source "$SCRIPT_DIR/_env.sh"
# SLURM_RULES §7：被抢占后 --requeue 让作业从头重跑本脚本；此时必须走断点续跑，否则会从起点重新训练。
# 只在调用方没显式给 E6_2_RESUME 时生效。
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -z "${E6_2_RESUME:-}" ]; then
    export E6_2_RESUME=1
    echo "♻️  SLURM_RESTART_COUNT=$SLURM_RESTART_COUNT → 自动 E6_2_RESUME=1（从 checkpoint_dir 最新 ckpt 续跑）"
fi
MC="$REPO_DIR"; FS="$MC/finesplat"
BASE="$E6_2_BASE"
REPO_2X="$E6_2_REPO_2X"
PY2X="$E6_2_PY"
CFG_SRC="$E6_2_CFG_SRC"
EXP_OP="$E6_2_EXPECT_OPACITY_BIAS"     # 须与起点 ckpt 谱系一致（r0 从 E8-1-A1 续训时按其训练值设置）
EXP_SC="$E6_2_EXPECT_SCALE_BIAS"
API_KEYS="${E6_2_API_KEYS:-$REPO_2X/src/configs/api_keys.yaml}"
STEPS="${E6_2_STAGE_STEPS:-60000}"
DEPTH_W="${E6_2_DEPTH_W:-1000}"
CKPT_EVERY="${E6_2_CKPT_EVERY:-2000}"
: "${E6_2_STAGE:?❌ 请设置 E6_2_STAGE=A1|A2|A3|B}（A1 = 全 loss 四源版，旧名 A 已废弃）"
if [ "$E6_2_STAGE" = "B" ]; then : "${E6_2_DATA_LIST_B:?❌ B 段请设置 E6_2_DATA_LIST_B}"; else : "${E6_2_DATA_LIST_A:?❌ 请设置 E6_2_DATA_LIST_A}"; fi
export E6_2_E3_CKPT E6_2_DATA_LIST_A E6_2_DATA_LIST_B
export HISI_B200_EXP448_REPO="$REPO_2X"
export HISI_B200_ENTRY=depth
RESUME="${E6_2_RESUME:-0}"
NP=8
SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"

case "$E6_2_STAGE" in
    A1|A3) LIST="$E6_2_DATA_LIST_A"; LR=1e-5; WARM=2000; INIT="${E6_2_INIT_CKPT:-$E6_2_E3_CKPT}" ;;
    A2) LIST="$E6_2_DATA_LIST_A"; LR=1e-5; WARM=2000; INIT="${E6_2_INIT_CKPT:-$E6_2_E3_CKPT}"
        export HISI_B200_DEPTH_ONLY=1
        echo "🧪 [E6-2-A2] depth-only 对照臂：RGB / perceptual / opacity 正则不进总损失，DEPTH_W 保持 1000" ;;
    B) LIST="$E6_2_DATA_LIST_B"; LR=5e-6; WARM=1000
       # B 段按起点臂区分（2026-12-25）：B1 = 从 A1 起，B2 = 从 A2 起；不再默认 A，避免 B1 / B2 撞目录
       : "${E6_2_B_FROM:?❌ B 段必须给 E6_2_B_FROM=A1|A2（B1 从 A1 起 = 目录 formal_A1_*，B2 从 A2 起 = formal_A2_*）}"
       A_OUT=$(ls -1d "$BASE"/formal_${E6_2_B_FROM}_8gpu_b* 2>/dev/null | tail -1)
       if [ -z "${E6_2_INIT_CKPT:-}" ]; then
            [ -n "$A_OUT" ] || die "B 段需要 A 段产物（\$BASE/formal_${E6_2_B_FROM}_8gpu_b*），或显式给 E6_2_INIT_CKPT"
           grep -q "finished=1" "$A_OUT/run_status_formal.txt" 2>/dev/null \
               || die "A 段未跑满（$A_OUT/run_status_formal.txt 无 finished=1）；要用中间档请显式给 E6_2_INIT_CKPT"
           INIT="$A_OUT/ckpt_formal/ckpt_$(printf '%016d' "$STEPS").pt"
       else
           INIT="$E6_2_INIT_CKPT"
       fi ;;
    *) die "E6_2_STAGE 只能是 A1 / A2 / A3 / B（当前 '$E6_2_STAGE'）" ;;
esac
# 臂标签与 B 段专属开关：B1 / B2 都开 V1；只有 B2（从 A2 起）开颜色列零初始化（E6-2 §1.3 / §1.6）
ARM="${E6_2_STAGE}"; TAG="${E6_2_STAGE}"
if [ "$E6_2_STAGE" = "B" ]; then ARM="$E6_2_B_FROM"; TAG="B_${E6_2_B_FROM}"; export HISI_B200_RENDER_XYZ_DETACH=1; fi
# 颜色零初始化只在首次启动做；--requeue / RESUME=1 续跑时若再次 load_ckpt，清零会把已训的颜色归零
if [ "$E6_2_STAGE" = "B" ] && [ "$E6_2_B_FROM" = "A2" ] && [ "${E6_2_RESUME:-0}" != "1" ]; then export HISI_B200_COLOR_ZERO_INIT=1; fi
if [ "$E6_2_STAGE" != "B" ]; then unset HISI_B200_RENDER_XYZ_DETACH HISI_B200_COLOR_ZERO_INIT; fi
[ "$E6_2_STAGE" = "A2" ] || unset HISI_B200_DEPTH_ONLY   # 防止从 A2 作业 --export=ALL 继承到 A / B

mkdir -p "$BASE/logs"
echo "🚀 [05] E6-2 正式训练 段=$E6_2_STAGE $(date -Is)  job=${SLURM_JOB_ID:-manual}  mode=$([ "${E6_2_DIRECT:-0}" = "1" ] && echo direct || echo sbatch)"
echo "  HEAD    : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  INIT    : $INIT"
echo "  LIST    : $LIST"
echo "  lr/warm : $LR / $WARM   DEPTH_W: $DEPTH_W   horizon=stop=$STEPS   ckpt_every $CKPT_EVERY"

# ── 0. 前置：本段冒烟 + 12d 自检 ──
SMOKE_ST=$(ls -t "$BASE"/smoke_${TAG}_b*/run_status_smoke.txt 2>/dev/null | head -1)
[ -n "$SMOKE_ST" ] || die "未见本段（$TAG）04 号冒烟产物 —— 先跑 04 号"
grep -q "status=ok" "$SMOKE_ST" || die "04 号冒烟未通过：$SMOKE_ST"
SMOKE_BATCH=$(grep -oE "batch_per_gpu=[0-9]+" "$SMOKE_ST" | cut -d= -f2)
SPS=$(grep -oE "sec_per_step_med=[0-9.]+" "$SMOKE_ST" | cut -d= -f2)
BATCH="${E6_2_BATCH:-$SMOKE_BATCH}"
[ -n "$BATCH" ] || die "读不到冒烟 batch"
ok "冒烟：$SMOKE_ST（${SPS:-?} s/step，batch $SMOKE_BATCH → 正式用 $BATCH）"
[ "$((BATCH * NP))" = "8" ] || warn "有效 batch = $((BATCH * NP))，与 E3 的 8 不同 —— 报告必须写明"

OUT="$BASE/formal_${TAG}_8gpu_b${BATCH}"
CK="$OUT/ckpt_formal"
YAML="$OUT/e6_2_formal_${TAG}.yaml"
LOG="$OUT/formal_$(date +%Y%m%d_%H%M%S).log"
DMON="$OUT/mem_$(date +%Y%m%d_%H%M%S).csv"
mkdir -p "$OUT" "$CK"
[ -f "$CFG_SRC" ] && [ -f "$INIT" ] && [ -f "$LIST" ] && [ -f "$API_KEYS" ] || die "缺 CFG_SRC / INIT / LIST / API_KEYS 之一"
[ -f "$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat" ] || die "缺 VGG19（先跑 01 号）"
grep -qF "[exp448-depth] E6 深度监督：仅 data.depth_mode=on" "$REPO_2X/src/datasets/dynamic_dataset.py" \
    || die "2Xplat 仓缺深度补丁（先跑 02 号）"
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

# ── 1. 启动（环境目录迁移过，不用 conda activate / torchrun 入口，直接 python -m）──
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

# ── 2. 收尾硬门：P1 文件名 / P1b 内部步数 + 有限性 / P3 退出码与 Traceback ──
echo
echo "===== [05] 收尾核验 $(date -Is) ====="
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
REPO_FP="$(git -C "$REPO_2X" rev-parse --short HEAD 2>/dev/null || echo na)/$(git -C "$REPO_2X" diff 2>/dev/null | sha256sum | cut -c1-16)"
echo "  repo_fp : $REPO_FP"

cat > "$OUT/run_status_formal.txt" <<EOF
stage=$E6_2_STAGE arm=$ARM v1=${HISI_B200_RENDER_XYZ_DETACH:-0} color_zero=${HISI_B200_COLOR_ZERO_INIT:-0} depth_only=${HISI_B200_DEPTH_ONLY:-0} job=${SLURM_JOB_ID:-unknown} rc=$RC finished=$FINISHED latest=${LAST:-none} ckpts=$NCK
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
    if [ "$E6_2_STAGE" = "A1" ]; then
        echo "   下一步（方案 §5 闸门 1）：06 号对 A 段 ckpt 跑 71 号 dist 直方图 + 23 号几何（Hypersim test）；"
        echo "   几何相对起点改善 → 04 号 B 段冒烟，再提 05 号 B 段"
    else
        echo "   下一步：海思 34 例（本机）/ 17 号 DL3DV / 23 号几何 / 94 号外推；B20/40/60K 的 06 号直方图对照 A-60K"
    fi
    exit 0
fi
if [ "${E6_2_AUTO_RESUME:-1}" = "1" ] && [ "$RC" = "0" -o "$RC" = "124" -o "$RC" = "143" -o "$RC" = "137" ]; then
    echo "♻️  未跑满（finished=$FINISHED rc=$RC），以 E6_2_RESUME=1 重新提交：$SELF"
    if [ "${E6_2_DIRECT:-0}" = "1" ]; then
        nohup env E6_2_DIRECT=1 E6_2_RESUME=1 DUBAI_MC="$MC" bash "$SELF" > "$OUT/direct_resume_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
        echo "   已 nohup 拉起（pid $!），看 $OUT/direct_resume_*.log"
    else
        # ⚠️ 本集群 --export=ALL,VAR=val 混合写法会被 Held（README §4.2）；必须 export 后纯 --export=ALL
        ( export E6_2_RESUME=1; sbatch --export=ALL "$SELF" ) || die "自动续提失败 —— 手动：export E6_2_RESUME=1 && sbatch --export=ALL $SELF"
    fi
    exit 0
fi
die "训练异常结束（finished=$FINISHED rc=$RC）—— 看日志尾部后决定是否 E6_2_RESUME=1 续跑"

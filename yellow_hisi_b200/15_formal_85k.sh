#!/usr/bin/env bash
# 15_formal_85k.sh —— 黄区 B200：448²/p8/gpp64/10v 的**正式 85K 训练**
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 前置（缺一不可）
# ════════════════════════════════════════════════════════════════
#   · 13_gate_checks.sh 四道门全过
#   · 14_smoke_200.sh 跑通，且**已按实测显存定下 batch**
#
# ════════════════════════════════════════════════════════════════
# ⚠️ batch 不给默认值 —— 这是刻意的
# ════════════════════════════════════════════════════════════════
#   `HISI_B200_BATCH` **必须显式给**。理由：方案 §3.2 明确「batch 由实测决定，
#   写死并记录」。若这里给默认值，峰哥可能没跑冒烟就直接跑 85K，
#   用了未经验证的 batch（可能 OOM，也可能显存浪费一半）。
#
# ════════════════════════════════════════════════════════════════
# 三个时间/资源口径（必须写进报告）
# ════════════════════════════════════════════════════════════════
#   · `stop_steps=85000` 是停机点；`train_steps=120000` 是 **cosine horizon**
#     （决定 lr 曲线形状）。**两者不能混写** —— 混写会让曲线形状与 1-b 不同，
#     历史对照失效。本脚本只改 stop_steps。
#   · **有效 batch = 卡数 × batch**，官方是 8 卡 × [4,2,1,1] = 单桶 32 视角档 batch 1。
#     本实验是单桶 10 视角，**口径不同，不可直接比「同 85K 步」**。
#   · checkpoint 每 5000 步一个，85K 共 17 个；每个约 (229 外观键 + EMA + optimizer)
#     ≈ 1.5~3 GB，**先确认磁盘够**（冒烟的 ckpt 也在盘上）。
#
# ════════════════════════════════════════════════════════════════
# 断点恢复
# ════════════════════════════════════════════════════════════════
#   `HISI_B200_RESUME=1` → `resume_ckpt` 指向 checkpoint_dir、`reset_training_state=false`
#   （恢复 model+optimizer+scheduler+EMA+步数，步数接着走）
#   缺省 → 首次启动：`resume_ckpt=""`、`reset_training_state=true`（只取权重、步数从 0）
#   ⚠️ 两种语义**不能混**：首次启动写 false 会让 optimizer 用空状态；
#     断点恢复写 true 会让**步数归零 + cosine horizon 重算 = 偷偷延长训练**。
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   HISI_B200_DATA_LIST=/path/list.txt HISI_B200_BATCH=2 HISI_B200_GPUS=4,5 \
#     bash yellow_hisi_b200/15_formal_85k.sh 2>&1 | tee ~/formal_$(date +%Y%m%d_%H%M).log
#
#   ⚠️ 裸机无 Slurm/tmux/screen（实测）→ 官方建议 `nohup`。
#     本脚本**前台**跑（便于看输出）；要长时间挂机请：
#       nohup bash yellow_hisi_b200/15_formal_85k.sh > ~/formal.log 2>&1 &
#     ⚠️ WSL 会杀 nohup，但**这是黄区裸机**，不受该限制。
set -o pipefail
# ⚠️ 不要 set -e / set -u：conda activate 的钩子会引用未定义变量导致静默退出。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
FS_DIR="$MC_DIR/finesplat"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"

hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }
ok()  { echo "  ✅ $*"; }
warn(){ echo "  ⚠️  $*"; }
bad() { echo "  ❌ $*"; }
die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }

echo "🚀 [15] 黄区 B200 正式 85K 训练  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
_dirty=$(git -C "$MC_DIR" status --porcelain 2>/dev/null | wc -l)
[ "${_dirty:-0}" -gt 0 ] && warn "工作区有 $_dirty 处未提交改动 —— 跑的不是干净版本，结论不可归因"
hr

# ════════════════════════════════════════════════════════════
echo
echo "## 0. 必填变量（batch 不给默认值，理由见头部）"
: "${HISI_B200_DATA_LIST:?❌ 请设置 HISI_B200_DATA_LIST（相机 json 绝对路径清单）}"
: "${HISI_B200_BATCH:?❌ 请设置 HISI_B200_BATCH（每卡 batch；必须由 14 号冒烟实测决定，例：1 或 2）}"

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
SRC_CKPT="$HISI_B200_MODEL_DIR/stage1_224res.pt"
MIG_CKPT="${HISI_B200_MIGRATED_CKPT:-$HISI_B200_MODEL_DIR/exp448/stage1_448_p8_gpp64.pt}"
DATA_LIST="$HISI_B200_DATA_LIST"
CFG_SRC="$FS_DIR/configs/stage1/exp448_p8_gpp64_2xplat.yaml"
GPUS="${HISI_B200_GPUS:-4,5}"
BATCH="$HISI_B200_BATCH"
STOP_STEPS="${HISI_B200_STOP_STEPS:-85000}"
CKPT_EVERY="${HISI_B200_CKPT_EVERY:-5000}"
RESUME="${HISI_B200_RESUME:-0}"
OUT_DIR="${HISI_B200_OUT_DIR:-$HISI_B200_MODEL_DIR/exp448}"
CKPT_DIR="$OUT_DIR/ckpt_formal"
LOG_DIR="$OUT_DIR/logs"
DMON_DIR="$OUT_DIR/dmon"
YAML_OUT="$OUT_DIR/yaml/exp448_formal.yaml"

NPROC=$(echo "$GPUS" | tr ',' '\n' | grep -c .)

echo "  REPO_2X    : $REPO_2X"
echo "  MIG_CKPT   : $MIG_CKPT"
echo "  DATA_LIST  : $DATA_LIST"
echo "  GPU        : $GPUS → nproc=$NPROC"
echo "  BATCH/gpu  : $BATCH → 有效 batch = $((NPROC * BATCH))"
echo "  STOP_STEPS : $STOP_STEPS  （cosine horizon 固定 120000，不改）"
echo "  CKPT_EVERY : $CKPT_EVERY  → 约 $((STOP_STEPS / CKPT_EVERY)) 个 ckpt"
echo "  RESUME     : $RESUME  （0=首次启动 / 1=断点恢复）"
echo "  CKPT_DIR   : $CKPT_DIR"
echo
echo "  ⚠️ 报告必须写明：有效 batch = $((NPROC * BATCH))，官方 8 卡×[4,2,1,1] 单桶档为 1~4"
echo "     两者口径不同（视角数 10 vs 6/12/24/32），**不可说「同 85K 步等价」**"

# ── 先检查输入，再建输出目录（README §4.3）
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓"
[ -f "$MIG_CKPT" ] || die "缺迁移产物 $MIG_CKPT（先跑 13）"
[ -f "$CFG_SRC" ] || die "缺配置 $CFG_SRC"
[ -f "$DATA_LIST" ] || die "缺数据清单 $DATA_LIST"
for _f in 13_exp448_train.py 12_register_known_camera_model.py 11_known_camera_two_expert.py; do
    [ -f "$FS_DIR/$_f" ] || die "缺 $FS_DIR/$_f"
done
ok "输入齐"

# ── 补丁复核
for _pair in "src/model/model.py|\[stage1c\]|offset 布局" \
             "src/commands/train.py|exp448-stop|stop_steps" \
             "src/datasets/dynamic_dataset.py|exp448-v10|10 视角窗口" \
             "src/model/model.py|exp448-loadckpt|构造期不做 layout 转换"; do
    _f="${_pair%%|*}"; _rest="${_pair#*|}"; _m="${_rest%%|*}"; _label="${_rest#*|}"
    grep -q "$_m" "$REPO_2X/$_f" 2>/dev/null \
        || die "补丁未打：$_label（$_f）。重跑 11"
done
if grep -qE '^\s+state_dict = self\._expand_gaussian_head\(state_dict\)\s*$' \
        "$REPO_2X/src/model/model.py"; then
    die "构造期仍调 _expand_gaussian_head —— 迁移产物会被静默损坏。重跑 11"
fi
ok "四个补丁在位"

# ── VGG19
MAT="$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat"
NO_PERC=0
if [ -f "$MAT" ] && [ "$(stat -c %s "$MAT" 2>/dev/null || echo 0)" -gt 100000000 ]; then
    ok "VGG19 权重在位"
else
    if [ "${HISI_B200_NO_PERCEPTUAL:-0}" = "1" ]; then
        warn "HISI_B200_NO_PERCEPTUAL=1 → perceptual_loss_weight=0（**偏离官方 0.2，报告必须写明**）"
        NO_PERC=1
    else
        die "缺/坏 $MAT（未设 HISI_B200_NO_PERCEPTUAL=1）"
    fi
fi

# ── 磁盘：17 个 ckpt × 约 2 GB + 冒烟产物，先看空间
mkdir -p "$LOG_DIR" "$DMON_DIR" "$(dirname "$YAML_OUT")" || die "建输出目录失败"
if [ ! -d "$CKPT_DIR" ]; then
    mkdir -p "$CKPT_DIR" || die "建 $CKPT_DIR 失败"
    ok "已建 $CKPT_DIR"
else
    ok "$CKPT_DIR 已存在（续跑场景）"
fi
_avail=$(df -h "$CKPT_DIR" 2>/dev/null | awk 'NR==2{print $4}')
echo "  输出盘可用: ${_avail:-?}"
_n_ck=$((STOP_STEPS / CKPT_EVERY))
echo "  ⚠️ 本次将产出约 $_n_ck 个 ckpt（每个约 1.5~3 GB）—— 空间不足会写到一半失败"
echo "     ⚠️ 本脚本**不删任何已有 ckpt**（README §5「检查点只增不删」）"

source "$SCRIPT_DIR/_conda.sh"
hq_conda_activate "$HISI_B200_CONDA_ENV" \
    || die "activate $HISI_B200_CONDA_ENV 失败（conda 前缀：$(hq_conda_prefix)）"
echo "  python     : $(python -V 2>&1) @ $(command -v python)"

# ════════════════════════════════════════════════════════════
echo
echo "## 1. 生成正式 yaml"
python - "$CFG_SRC" "$YAML_OUT" "$DATA_LIST" "$MIG_CKPT" "$CKPT_DIR" \
          "$STOP_STEPS" "$CKPT_EVERY" "$BATCH" "$RESUME" "${NO_PERC:-0}" <<'PY' || die "生成正式 yaml 失败"
import re, sys

(src, dst, data_list, mig, ckpt, stop_steps, ckpt_every,
 batch, resume, no_perc) = sys.argv[1:11]
txt = open(src, encoding="utf-8").read()

def setk(t, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*$", lambda m: m.group(1) + str(val), t)
    if n != 1:
        raise SystemExit(f"键 {key} 期望出现 1 次，实际 {n} 次 —— 源配置结构变了？")
    return new

txt = setk(txt, "data_path", f'"{data_list}"')
txt = setk(txt, "mvp_weights_path", f'"{mig}"')
txt = setk(txt, "checkpoint_dir", f'"{ckpt}"')
txt = setk(txt, "api_key_path", '""')
txt = setk(txt, "class_name", '"src.commands.exp448_entry.KnownCameraTwoExpert"')
# ⚠️ 只改 stop_steps，**train_steps 保持 120000**（cosine horizon 决定 lr 曲线形状）
txt = setk(txt, "stop_steps", stop_steps)
txt = setk(txt, "checkpoint_every", ckpt_every)
txt = setk(txt, "batch_size_per_gpu", f"[{batch}]")
if no_perc == "1":
    txt = setk(txt, "perceptual_loss_weight", "0.0")

if resume == "1":
    # 断点恢复：读 checkpoint_dir 里最后一个 ckpt，恢复 optimizer/scheduler/EMA/步数
    txt = setk(txt, "resume_ckpt", f'"{ckpt}"')
    txt = setk(txt, "reset_training_state", "false")
else:
    # 首次启动：resume_ckpt 留空 → 走空目录 → "No checkpoint found" → 步数从 0
    # ⚠️ 不能指向迁移产物：auto_resume_job 读 checkpoint['model']，迁移产物只有 ema
    txt = setk(txt, "resume_ckpt", '""')
    txt = setk(txt, "reset_training_state", "true")

open(dst, "w", encoding="utf-8", newline="\n").write(txt)
print(f"  ✅ 已写 {dst}")
print(f"     stop_steps={stop_steps}  train_steps=120000（horizon 未改）  checkpoint_every={ckpt_every}")
print(f"     batch_size_per_gpu=[{batch}]  resume={'断点恢复' if resume=='1' else '首次启动（步数从 0）'}")
if no_perc == "1":
    print("     perceptual_loss_weight=0.0  ⚠️ 偏离官方 0.2")
PY

python "$FS_DIR/01g_check_exp448_2xplat_config.py" --config "$YAML_OUT" --quiet \
    || die "正式 yaml 未过 58 项断言 —— 别硬跑"

# ════════════════════════════════════════════════════════════
echo
echo "## 2. 显存采样器"
DMON_CSV="$DMON_DIR/formal_$(date +%Y%m%d_%H%M).csv"
nvidia-smi dmon -s um -d 30 -f "$DMON_CSV" -i "$GPUS" >/dev/null 2>&1 &
DMON_PID=$!
echo "  dmon PID=$DMON_PID（30 秒一采，85K 步跑几小时，别采太密）→ $DMON_CSV"
cleanup() {
    if [ -n "${DMON_PID:-}" ] && kill -0 "$DMON_PID" 2>/dev/null; then
        kill "$DMON_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# ════════════════════════════════════════════════════════════
echo
echo "## 3. 启动正式训练"
LOG="$LOG_DIR/formal_$(date +%Y%m%d_%H%M).log"
echo "  日志: $LOG"
echo "  CUDA_VISIBLE_DEVICES=$GPUS  nproc=$NPROC  batch/gpu=$BATCH  stop=$STOP_STEPS"
echo "  ⚠️ 预计跑数小时到数天（按 14 号实测 s/step 推算）"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.0}"
export HISI_B200_EXP448_REPO="$REPO_2X"
export WANDB_MODE=offline
export WANDB_SILENT=true
export CUDA_VISIBLE_DEVICES="$GPUS"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

_T0=$(date +%s)
cd "$REPO_2X" || die "cd $REPO_2X 失败"
torchrun --nproc_per_node "$NPROC" --nnodes 1 \
    "$FS_DIR/13_exp448_train.py" \
    --repo "$REPO_2X" \
    --config "$YAML_OUT" \
    2>&1 | tee "$LOG"
_RC=${PIPESTATUS[0]}
_T1=$(date +%s)
echo
echo "  训练退出码 = $_RC   墙钟 = $((_T1 - _T0)) 秒 = $(awk -v s=$((_T1-_T0)) 'BEGIN{printf "%.2f h", s/3600}')"

# ════════════════════════════════════════════════════════════
echo
echo "## 4. FORMAL 汇总"
hr
GMEM=$(awk -F',' 'NR>1 && $1+0>=1 {gsub(/ /,"",$NF); if ($NF+0>m) m=$NF+0} END{print m}' \
       "$DMON_CSV" 2>/dev/null)
echo "  显存峰值(dmon) = ${GMEM:-取不到} MiB"
echo "  实际跑到的步数:"
grep -oE 'Forward step: *[0-9]+' "$LOG" 2>/dev/null | tail -1 | sed 's/^/     /' \
    || echo "     （取不到）"
echo "  NaN/Inf 跳步 = $(grep -c 'NaN or Inf loss' "$LOG" 2>/dev/null || echo 0)"
echo "  OOM          = $(grep -ci 'out of memory' "$LOG" 2>/dev/null || echo 0)"
echo "  权重加载:"
grep -E 'Loaded MVP appearance weights|Loaded 2Xplat checkpoint|exp448-loadckpt' "$LOG" 2>/dev/null \
    | head -3 | sed 's/^/     /' || echo "     （没看到加载日志 → 必须查）"
echo "  ckpt: $(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | wc -l) 个 → $CKPT_DIR"
echo "     ⚠️ 交付前必须**全量 sha256sum**（sha256_partial 查不出中间块损坏）"
echo "  日志: $LOG"
hr
if [ "$_RC" -ne 0 ]; then
    echo "❌ 训练退出码 $_RC ≠ 0 —— 贴回上面整段 + 日志尾部 50 行"
    exit "$_RC"
fi
echo "🎉 HISI_B200_FORMAL_DONE"
echo
echo "下一步："
echo "  · 评测 A/B/C 三点（方案 §2.1）：A=原 Stage-1+已知相机、B=迁移未训练、C=续训后"
echo "  · 数字回填 finesplat/EXPERIMENTS.md，标「来源：黄区手动执行」"
echo "  · ⚠️ 不得写「已验证」，写「峰哥执行，日志见 <日期>；AI 未复核机器状态」"

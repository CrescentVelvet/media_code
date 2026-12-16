#!/usr/bin/env bash
# 15b_formal_alpha_bg.sh —— 黄区 B200：E7（随机背景 + alpha_dense_loss）两段正式训练。
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 两段语义（方案 ABLATION_448_P8_GPP64_ALPHA_BG.md §7.2，峰哥 2026-12-16 拍板）
# ════════════════════════════════════════════════════════════════
#   第一段（0 → 5K）= E3 语义：train_background=white + alpha_dense_loss_weight=0。
#     AlphaBg 类在此配置下与 KC 逐位等价（12c 自检验证），故前 5K 与 E3 曲线
#     重合、归因干净。若 E3 存档 C5K ckpt 可见（HISI_B200_E3_C5K）或本目录已有
#     ckpt_...5000.pt（续跑），第一段跳过直接复用——AlphaBg 与 KC 的
#     state_dict 同构，resume 无缝。
#   第二段（5K → 120K）= E7 语义：train_background=random + alpha_dense_loss_weight>0。
#     resume_ckpt 指向第一段 ckpt 目录、reset_training_state=false。
#
# ════════════════════════════════════════════════════════════════
# ⚠️ batch 不给默认值（与 15 号同款纪律）——必须由 14b 冒烟实测决定
# ════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════
# 判据（方案 §4，峰哥拍板）
# ════════════════════════════════════════════════════════════════
#   主判定**不是** PSNR 提升：DL3DV heldout ≥ E3 C80K −0.1dB（不劣化）
#   + alpha 分布向 0/1 集中 + ED 多视角自洽性（两边无 dense GT depth，降级为
#   辅助观察）。海思 v2 34 例 self 口径沿用 E5 防作弊口径。
#
# 用法：
#   HISI_B200_DATA_LIST=/path/list.txt HISI_B200_BATCH=1 HISI_B200_GPUS=3,4,5,6 \
#     bash yellow_hisi_b200/15b_formal_alpha_bg.sh 2>&1 | tee ~/formal_e7_$(date +%Y%m%d_%H%M).log
#
#   变量（都可 export 覆盖）：
#     HISI_B200_ALPHA_W     默认 0.03（由 14b 两档冒烟定）
#     HISI_B200_PHASE1_STEPS 默认 5000（第一段停机点 = warmup K）
#     HISI_B200_STOP_STEPS  默认 120000
#     HISI_B200_E3_C5K      可选：E3 存档 C5K ckpt 目录（有则第一段跳过复用）
#     HISI_B200_OUT_DIR     默认 $MODEL_DIR/exp448_alpha_bg/${NPROC}gpu_b${BATCH}
#     HISI_B200_TARGET_SELECT 默认 random（沿用 E3 口径）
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

echo "🚀 [15b] 黄区 B200 E7 两段训练（5K warmup → 120K）  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
_dirty=$(git -C "$MC_DIR" status --porcelain 2>/dev/null | wc -l)
[ "${_dirty:-0}" -gt 0 ] && warn "工作区有 $_dirty 处未提交改动 —— 跑的不是干净版本，结论不可归因"

# ── E7 入口开关（本脚本强制）──
if [ "${HISI_B200_ENTRY:-}" != "alpha_bg" ]; then
    warn "HISI_B200_ENTRY=${HISI_B200_ENTRY:-(空)} —— 本脚本强制改写为 alpha_bg"
fi
export HISI_B200_ENTRY=alpha_bg

echo
echo "## 0. 必填变量"
: "${HISI_B200_DATA_LIST:?❌ 请设置 HISI_B200_DATA_LIST（相机 json 绝对路径清单）}"
: "${HISI_B200_BATCH:?❌ 请设置 HISI_B200_BATCH（每卡 batch；必须由 14b 冒烟实测决定）}"

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
export HISI_B200_EXP448_REPO="$REPO_2X"
MIG_CKPT="${HISI_B200_MIGRATED_CKPT:-$HISI_B200_MODEL_DIR/exp448/stage1_448_p8_gpp64.pt}"
DATA_LIST="$HISI_B200_DATA_LIST"
CFG_SRC="${HISI_B200_CFG_SRC:-$FS_DIR/configs/stage1/exp448_p8_gpp64_alpha_bg.yaml}"
GPUS="${HISI_B200_GPUS:-4,5}"
BATCH="$HISI_B200_BATCH"
ALPHA_W="${HISI_B200_ALPHA_W:-0.03}"
TRAIN_BG="${HISI_B200_TRAIN_BG:-random}"
TARGET_SELECT="${HISI_B200_TARGET_SELECT:-random}"
PHASE1_STEPS="${HISI_B200_PHASE1_STEPS:-5000}"
STOP_STEPS="${HISI_B200_STOP_STEPS:-120000}"
CKPT_EVERY="${HISI_B200_CKPT_EVERY:-5000}"
E3_C5K="${HISI_B200_E3_C5K:-}"
NPROC=$(echo "$GPUS" | tr ',' '\n' | grep -c .)

if [ -n "${HISI_B200_OUT_DIR:-}" ]; then
    OUT_DIR="$HISI_B200_OUT_DIR"
else
    OUT_DIR="$HISI_B200_MODEL_DIR/exp448_alpha_bg/${NPROC}gpu_b${BATCH}"
fi
CKPT_DIR="$OUT_DIR/ckpt_formal"
LOG_DIR="$OUT_DIR/logs"
DMON_DIR="$OUT_DIR/dmon"
YAML_A="$OUT_DIR/yaml/exp448_alpha_bg_phaseA_${NPROC}gpu_b${BATCH}.yaml"
YAML_B="$OUT_DIR/yaml/exp448_alpha_bg_phaseB_${NPROC}gpu_b${BATCH}.yaml"

echo "  REPO_2X    : $REPO_2X"
echo "  CFG_SRC    : $CFG_SRC"
echo "  GPU        : $GPUS → nproc=$NPROC   BATCH/gpu=$BATCH → 有效 batch=$((NPROC * BATCH))"
echo "  第一段     : 0→$PHASE1_STEPS（E3 语义：bg=white w=0）"
echo "  第二段     : $PHASE1_STEPS→$STOP_STEPS（E7 语义：bg=$TRAIN_BG w=$ALPHA_W）"
echo "  target     : $TARGET_SELECT（沿用 E3）"
echo "  E3_C5K     : ${E3_C5K:-（未给——第一段从零跑 5K）}"
echo "  OUT_DIR    : $OUT_DIR"

# ── 卡号校验与占用检查（与 15 号同款）──
if ! printf '%s' "$GPUS" | grep -qE '^[0-9]+(,[0-9]+)*$'; then
    die "卡号格式不对：'$GPUS'"
fi
_dup=$(echo "$GPUS" | tr ',' '\n' | sort | uniq -d | wc -l)
[ "${_dup:-0}" -gt 0 ] && die "卡号有重复：'$GPUS'"
_all_idx=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
[ -z "$_all_idx" ] && die "nvidia-smi --query-gpu=index 不可用"
_bad_gpu=0
for _g in $(echo "$GPUS" | tr ',' ' '); do
    if ! echo "$_all_idx" | grep -qx "$_g"; then
        bad "卡 $_g 不存在（本机只有：$(echo "$_all_idx" | tr '\n' ',' | sed 's/,$//')）"
        _bad_gpu=1
    fi
done
[ "$_bad_gpu" -ne 0 ] && die "卡号超范围"
echo "  全卡占用（index, 已用 MiB, 利用率%）："
_occ=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)
echo "$_occ" | sed 's/^/    /'
for _g in $(echo "$GPUS" | tr ',' ' '); do
    _used=$(printf '%s\n' "$_occ" | awk -F',' -v g="$_g" '{i=$1; u=$2; gsub(/ /,"",i); gsub(/ /,"",u); if (i==g) print u}')
    if [ -n "$_used" ] && [ "$_used" -gt 5120 ]; then
        warn "卡 $_g 已被占 ${_used} MiB —— 别人在用，叠加可能 OOM；建议换空闲卡"
    fi
done

# ── 先检查输入，再建输出目录 ──
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓"
[ -f "$MIG_CKPT" ] || die "缺迁移产物 $MIG_CKPT（先跑 13）"
[ -f "$CFG_SRC" ] || die "缺配置 $CFG_SRC"
[ -f "$DATA_LIST" ] || die "缺数据清单 $DATA_LIST"
for _f in 13_exp448_train.py 12_register_known_camera_model.py \
          11_known_camera_two_expert.py 12c_register_alpha_bg_model.py; do
    [ -f "$FS_DIR/$_f" ] || die "缺 $FS_DIR/$_f"
done
ok "输入齐（含 12c 注册器）"

# ── 补丁复核（与 15 号同款八个标记）──
for _pair in "src/model/model.py|[stage1c]|offset 布局" \
             "src/commands/train.py|exp448-stop|stop_steps" \
             "src/datasets/dynamic_dataset.py|exp448-v10|10 视角窗口" \
             "src/model/model.py|exp448-loadckpt|构造期不做 layout 转换" \
             "src/commands/train.py|[exp448-nan] 2026-12-11 审查项 1|nan_guard 数值守卫" \
             "src/commands/train.py|if not (math.isfinite(grad_norm)|梯度有限性检查" \
             "src/commands/train.py|cur_step >= total_forward_steps|>= 停止条件（恢复超步要停）" \
             "src/utils/training_utils.py|ema_restored|EMA 恢复保护（不被 decay=0 覆盖）"; do
    _f="${_pair%%|*}"; _rest="${_pair#*|}"; _m="${_rest%%|*}"; _label="${_rest#*|}"
    grep -qF "$_m" "$REPO_2X/$_f" 2>/dev/null \
        || die "补丁未打：$_label（$_f）。重跑 11"
done
ok "八个补丁标记在位"

# ── VGG19 ──
MAT="$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat"
NO_PERC=0
if [ -f "$MAT" ] && [ "$(stat -c %s "$MAT" 2>/dev/null || echo 0)" -gt 100000000 ]; then
    ok "VGG19 权重在位"
else
    if [ "${HISI_B200_NO_PERCEPTUAL:-0}" = "1" ]; then
        warn "HISI_B200_NO_PERCEPTUAL=1 → perceptual_loss_weight=0（偏离官方 0.2，报告必须写明）"
        NO_PERC=1
    else
        die "缺/坏 $MAT（未设 HISI_B200_NO_PERCEPTUAL=1）"
    fi
fi

mkdir -p "$LOG_DIR" "$DMON_DIR" "$(dirname "$YAML_A")" "$CKPT_DIR" || die "建输出目录失败"
_avail=$(df -h "$CKPT_DIR" 2>/dev/null | awk 'NR==2{print $4}')
echo "  输出盘可用: ${_avail:-?}（本次约 $((STOP_STEPS / CKPT_EVERY)) 个 ckpt × 约 2 GB）"

source "$SCRIPT_DIR/_conda.sh"
hq_conda_activate "$HISI_B200_CONDA_ENV" \
    || die "activate $HISI_B200_CONDA_ENV 失败（conda 前缀：$(hq_conda_prefix)）"
echo "  python     : $(python -V 2>&1) @ $(command -v python)"

# ════════════════════════════════════════════════════════════
# yaml 生成（A/B 共用 heredoc；phase=A|B）
# ════════════════════════════════════════════════════════════
gen_yaml() {
    local phase="$1" dst="$2" stop="$3" bg="$4" alpha_w="$5" resume_mode="$6"
    python - "$CFG_SRC" "$dst" "$DATA_LIST" "$MIG_CKPT" "$CKPT_DIR" \
              "$stop" "$CKPT_EVERY" "$BATCH" "${NO_PERC:-0}" "$TARGET_SELECT" \
              "$bg" "$alpha_w" "$resume_mode" <<'PY' || die "生成 $phase yaml 失败"
import re, sys

(src, dst, data_list, mig, ckpt, stop_steps, ckpt_every,
 batch, no_perc, target_select, train_bg, alpha_w, resume_mode) = sys.argv[1:14]
txt = open(src, encoding="utf-8").read()

def setk(t, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*$", lambda m: m.group(1) + str(val), t)
    if n != 1:
        raise SystemExit(f"键 {key} 期望出现 1 次，实际 {n} 次 —— 源配置结构变了？")
    return new

txt = setk(txt, "data_path", f'"{data_list}"')
txt = setk(txt, "mvp_weights_path", f'"{mig}"')
txt = setk(txt, "checkpoint_dir", f'"{ckpt}"')
import os as _os
_repo = _os.environ.get("HISI_B200_EXP448_REPO", "")
if not _repo:
    print("❌ HISI_B200_EXP448_REPO 未设置")
    raise SystemExit(1)
_akp = _os.environ.get(
    "HISI_B200_EXP448_API_KEYS",
    _os.path.join(_repo, "src", "configs", "api_keys.yaml"),
)
txt = setk(txt, "api_key_path", f'"{_akp}"')
_entry = _os.environ.get("HISI_B200_ENTRY", "")
if _entry != "alpha_bg":
    print(f"❌ HISI_B200_ENTRY={_entry!r} —— 15b 必须在 alpha_bg 入口下运行")
    raise SystemExit(1)
txt = setk(txt, "class_name", '"src.commands.exp448_entry.AlphaBgTwoExpert"')
txt = setk(txt, "stop_steps", stop_steps)
txt = setk(txt, "checkpoint_every", ckpt_every)
txt = setk(txt, "batch_size_per_gpu", f"[{batch}]")
if no_perc == "1":
    txt = setk(txt, "perceptual_loss_weight", "0.0")
txt = setk(txt, "target_frame_select_type", f'"{target_select}"')
txt = setk(txt, "train_background", f'"{train_bg}"')
txt = setk(txt, "alpha_dense_loss_weight", alpha_w)

import glob as _glob, os as _os
_ckpts = sorted(_glob.glob(_os.path.join(ckpt, "*.pt")))
if resume_mode == "resume":
    if not _ckpts:
        print(f"❌ 第二段 resume 但 {ckpt} 里没有 .pt —— 恢复失败，拒绝启动")
        raise SystemExit(1)
    print(f"  ♻️  断点恢复：找到 {len(_ckpts)} 个 ckpt，用最后一个 {_os.path.basename(_ckpts[-1])}")
    txt = setk(txt, "resume_ckpt", f'"{ckpt}"')
    txt = setk(txt, "reset_training_state", "false")
else:
    if _ckpts:
        print(f"❌ 第一段首次启动但 {ckpt} 已有 {len(_ckpts)} 个 .pt —— 语义不清，拒绝启动")
        raise SystemExit(1)
    print(f"  🆕 首次启动：{ckpt} 为空，步数从 0")
    txt = setk(txt, "resume_ckpt", '""')
    txt = setk(txt, "reset_training_state", "true")

open(dst, "w", encoding="utf-8", newline="\n").write(txt)
print(f"  ✅ 已写 {dst}")
print(f"     stop_steps={stop_steps}  train_steps=120000（horizon 未改）  bg={train_bg}  w={alpha_w}")
print(f"     resume={resume_mode}  checkpoint_every={ckpt_every}  batch=[{batch}]  target={target_select}")
PY
}

# ════════════════════════════════════════════════════════════
# torchrun 启动（A/B 共用）
# ════════════════════════════════════════════════════════════
run_train() {
    local label="$1" yaml="$2"
    LOG="$LOG_DIR/${label}_$(date +%Y%m%d_%H%M).log"
    echo "  日志: $LOG"
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.0}"
    export WANDB_MODE=offline
    export WANDB_SILENT=true
    export CUDA_VISIBLE_DEVICES="$GPUS"
    export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
    cd "$REPO_2X" || die "cd $REPO_2X 失败"
    torchrun --nproc_per_node "$NPROC" --nnodes 1 \
        "$FS_DIR/13_exp448_train.py" \
        --repo "$REPO_2X" \
        --config "$yaml" \
        2>&1 | tee "$LOG"
    _RC=${PIPESTATUS[0]}
    echo "  $label 训练退出码 = $_RC"
    [ "$_RC" -ne 0 ] && die "$label 训练失败（退出码 $_RC）—— 日志尾部 50 行贴回"
    return 0
}

# ════════════════════════════════════════════════════════════
echo
echo "## 1. 第一段判定（E3 语义 0→${PHASE1_STEPS}）"
_PHASE1_CKPT="$CKPT_DIR/ckpt_$(printf '%016d' "$PHASE1_STEPS").pt"
if [ -f "$_PHASE1_CKPT" ]; then
    ok "本目录已有第一段产物 $(basename "$_PHASE1_CKPT")——跳过第一段（续跑）"
elif [ -n "$E3_C5K" ] && [ -f "$E3_C5K/ckpt_$(printf '%016d' "$PHASE1_STEPS").pt" ]; then
    echo "  复用 E3 存档 C5K ckpt：$E3_C5K/ckpt_$(printf '%016d' "$PHASE1_STEPS").pt"
    echo "  ⚠️ AlphaBg 与 KC 的 state_dict 同构（12c 自检验证），resume 无缝"
    cp "$E3_C5K/ckpt_$(printf '%016d' "$PHASE1_STEPS").pt" "$_PHASE1_CKPT" \
        || die "cp E3 C5K ckpt 失败"
    ok "已复制 → $_PHASE1_CKPT（第一段跳过）"
else
    echo "  第一段从零训（0→$PHASE1_STEPS，bg=white w=0，与 KC 逐位等价）"
    gen_yaml "phaseA" "$YAML_A" "$PHASE1_STEPS" "white" "0.0" "fresh"
    python "$FS_DIR/01g_check_exp448_2xplat_config.py" --config "$YAML_A" --quiet \
        || die "第一段 yaml 未过断言"
    run_train "phaseA" "$YAML_A"
    [ -f "$_PHASE1_CKPT" ] || die "第一段结束但没有 $_PHASE1_CKPT——训练未按预期产出 C5K"
fi

# ════════════════════════════════════════════════════════════
echo
echo "## 2. 🔴 12c 自检（第二段开训前的头号硬门）"
# 自检与具体 yaml 无关（渲染自检只测链路；构造冒烟验证缺键回退路径），
# 直接用仓库基线 CFG_SRC（一定存在；第一段被跳过时 YAML_A 可能不存在）。
python "$FS_DIR/12c_register_alpha_bg_model.py" --repo "$REPO_2X" --cfg "$CFG_SRC" \
    || die "12c 自检未过 —— 把 ❌ 项贴回给 AI"

# ════════════════════════════════════════════════════════════
echo
echo "## 3. 第二段（E7 语义 ${PHASE1_STEPS}→${STOP_STEPS}：bg=$TRAIN_BG w=$ALPHA_W）"
gen_yaml "phaseB" "$YAML_B" "$STOP_STEPS" "$TRAIN_BG" "$ALPHA_W" "resume"
python "$FS_DIR/01g_check_exp448_2xplat_config.py" --config "$YAML_B" --quiet \
    || die "第二段 yaml 未过断言"

# 显存采样器（30 秒一采，整段第二段期间）
DMON_CSV="$DMON_DIR/formal_e7_$(date +%Y%m%d_%H%M).csv"
(
  while :; do
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      -i "$GPUS" >> "$DMON_CSV" 2>/dev/null || break
    sleep 30
  done
) &
DMON_PID=$!
echo "  dmon PID=$DMON_PID → $DMON_CSV"
cleanup() {
    if [ -n "${DMON_PID:-}" ] && kill -0 "$DMON_PID" 2>/dev/null; then
        kill "$DMON_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

_T0=$(date +%s)
run_train "phaseB" "$YAML_B"
_T1=$(date +%s)
echo "  第二段墙钟 = $((_T1 - _T0)) 秒 = $(awk -v s=$((_T1-_T0)) 'BEGIN{printf "%.2f h", s/3600}')"

# ════════════════════════════════════════════════════════════
echo
echo "## 4. 交付硬门（P1~P3 精简版；P4 见日志活跃度提示）"
GATE_FAIL=0
_last=$(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | tail -1)
[ -n "$_last" ] || { bad "没有 ckpt"; GATE_FAIL=1; }
if [ -n "$_last" ]; then
    _step=$(basename "$_last" | sed 's/^ckpt_0*\([0-9]\)/\1/; s/\.pt$//')
    echo "  末个 ckpt 文件名步数 = ${_step:-?}"
    [ "${_step:-0}" -ge "$STOP_STEPS" ] 2>/dev/null \
        && ok "文件名步数已到 stop_steps=$STOP_STEPS" \
        || { warn "文件名步数 ${_step:-?} < $STOP_STEPS——训练被中断；HISI_B200_RESUME 语义见 15 号"; }
    # P1b：读内部步数 + 有限性
    _PYB=""
    for _c in python python3; do
        command -v "$_c" >/dev/null 2>&1 && { _PYB="$_c"; break; }
    done
    if [ -z "$_PYB" ]; then
        warn "找不到 python，跳过内部步数核验（必须补做）"; GATE_FAIL=1
    else
        "$_PYB" - "$_last" "$STOP_STEPS" <<'PY' || GATE_FAIL=1
import sys
import torch

path, stop = sys.argv[1], int(sys.argv[2])
try:
    ck = torch.load(path, map_location="cpu", weights_only=False)
except Exception as e:
    print(f"  ❌ 读不了 ckpt: {type(e).__name__}: {e}")
    print("     → 若是 PytorchStreamReader failed reading data/… 那是中间块损坏（P2 的坑）")
    raise SystemExit(1)
fw = ck.get("fwdbwd_pass_step")
pu = ck.get("param_update_step")
print(f"  内部 fwdbwd_pass_step={fw}  param_update_step={pu}")
if fw is None or pu is None:
    print("  ❌ ckpt 缺内部步数字段——不是官方 save_checkpoint 写的")
    raise SystemExit(1)
gap = int(fw) - int(pu)
if gap > 0:
    print(f"  ⚠️ 跳过 {gap} 次 optimizer step（gap/fw={gap/fw:.1%}）")
    if gap > int(fw) * 0.05:
        print("  ❌ 跳过比例 > 5%——训练质量不可信")
        raise SystemExit(1)
bad = []
for key in ("model", "ema"):
    sd = ck.get(key)
    if not isinstance(sd, dict):
        print(f"  ❌ ckpt 缺 {key}")
        bad.append(key)
        continue
    n_nan = sum(1 for k, v in sd.items()
                if hasattr(v, "dtype") and v.dtype.is_floating_point
                and not torch.isfinite(v).all())
    if n_nan:
        bad.append(f"{key}({n_nan})")
        print(f"  ❌ {key} 有 {n_nan} 个张量含 NaN/Inf")
if bad:
    print(f"  ❌ 非有限状态 {bad}——产物不可信，不能交付")
    raise SystemExit(1)
if int(fw) < stop:
    print(f"  ⚠️ 内部步数 {fw} < stop_steps={stop}——未跑完")
else:
    print(f"  ✅ 内部步数 {fw} >= stop_steps={stop}；model/ema 全部有限")
PY
    fi
fi

# P2：全量 sha256
echo
echo "  P2. 全量 sha256（partial 查不出中间块损坏）："
if [ "${HISI_B200_SKIP_SHA:-0}" = "1" ]; then
    warn "HISI_B200_SKIP_SHA=1 → 跳过（交付前必须补做）"
else
    _n_ck=$(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | wc -l)
    if [ "$_n_ck" -eq 0 ]; then
        bad "没有 ckpt 可校验"; GATE_FAIL=1
    else
        echo "     正在算 $_n_ck 个 ckpt 的全量 sha256…"
        sha256sum "$CKPT_DIR"/*.pt 2>/dev/null > "$LOG_DIR/sha256_$(date +%Y%m%d).txt" || GATE_FAIL=1
        ok "$_n_ck 个全量 sha256 已落盘 → $LOG_DIR/sha256_$(date +%Y%m%d).txt（要贴回）"
    fi
fi

hr
if [ "$GATE_FAIL" -ne 0 ]; then
    echo "❌ 交付硬门未全过 —— 先修再谈交付"
    exit 1
fi
echo "✅ 硬门全过"
echo
echo "🎉 HISI_B200_FORMAL_ALPHA_BG_DONE"
echo
echo "下一步："
echo "  · 70 号评测（state_dict 与 KC 同构，零改动直接评）：DL3DV heldout + 海思 v2 34 例 self"
echo "  · alpha histogram 工具出「向 0/1 集中」证据（方案 §5 落地清单的监控项）"
echo "  · 数字回填 ABLATION_448_P8_GPP64_ALPHA_BG.md，标「来源：黄区手动执行」"
echo "  · 判据：DL3DV heldout ≥ E3 C80K −0.1dB（不劣化）+ alpha 集中（**不是** PSNR 提升）"

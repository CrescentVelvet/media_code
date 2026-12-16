#!/usr/bin/env bash
# 14b_smoke_alpha_bg.sh —— 黄区 B200：E7（随机背景 + alpha_dense_loss）的冒烟。
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 与 14 号的关系（E3 冒烟）
# ════════════════════════════════════════════════════════════════
#   结构复刻 14_smoke_200.sh，改动只有：
#     ① CFG_SRC 默认 E7 yaml（exp448_p8_gpp64_alpha_bg.yaml）
#     ② 强制 HISI_B200_ENTRY=alpha_bg（13 号选 12c 注册器 + class_name 改写）
#     ③ heredoc 多改两键：train_background / alpha_dense_loss_weight
#     ④ torchrun 前**先跑 12c 自检**（rand→ones 等价硬门，头号坑防线）
#   冒烟语义与 14 号一致：不产出可交付权重 / 不覆盖正式目录 / 不删任何东西。
#
# ════════════════════════════════════════════════════════════════
# 冒烟要验证的（E7 特有）
# ════════════════════════════════════════════════════════════════
#   ① 12c 自检全过（rand→ones 等价 = bg 传递链路；alpha 梯度通路）
#   ② E7 链路 200 步不崩（两路梯度 backward、alpha loss 参与）
#   ③ s·step（时间预估）。**显存不探**——B200 192GB 富裕（峰哥 2026-12-16 22:1x
#     划掉）：随机背景不新增常驻显存，backward 多一路 alpha 重放也无压力。
#   ④ alpha_mean / alpha_sat 监控在日志里可见（判据「alpha 向 0/1 集中」的落点）
#   ⑤ 权重对照（§7.4 已推导焊死 0.1 主档）：0.1 主跑 + 0.03 下限对照——冒烟
#     200 步 alpha_sat 变化有限，真正响应判读在开训后前 1–2K 步（方案 §12.2）
#
# 用法：
#   HISI_B200_DATA_LIST=/path/list.txt \
#     bash yellow_hisi_b200/14b_smoke_alpha_bg.sh 2>&1 | tee ~/smoke_e7_$(date +%Y%m%d_%H%M).log
#
#   变量（都可 export 覆盖）：
#     HISI_B200_GPUS        默认 4,5
#     HISI_B200_ALPHA_W     默认 0.03（下限对照档；主档 0.1 见方案 §7.4）
#     HISI_B200_TRAIN_BG    默认 random
#     HISI_B200_SMOKE_STEPS 默认 200
#     HISI_B200_SMOKE_BATCH 默认 1
#     HISI_B200_OUT_DIR     默认 $MODEL_DIR/exp448_smoke_alpha_bg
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

echo "🚀 [14b] 黄区 B200 E7（随机背景+alpha loss）冒烟  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
_dirty=$(git -C "$MC_DIR" status --porcelain 2>/dev/null | wc -l)
[ "${_dirty:-0}" -gt 0 ] && warn "工作区有 $_dirty 处未提交改动 —— 跑的不是干净版本，结论不可归因"

# ── E7 入口开关（本脚本强制）──
# 13 号按 env 选注册器；heredoc 的 class_name 按同一 env 改写，两边必须一致。
if [ "${HISI_B200_ENTRY:-}" != "alpha_bg" ]; then
    warn "HISI_B200_ENTRY=${HISI_B200_ENTRY:-(空)} —— 本脚本强制改写为 alpha_bg"
fi
export HISI_B200_ENTRY=alpha_bg

echo
echo "## 0. 必填变量与前置"
: "${HISI_B200_DATA_LIST:?❌ 请设置 HISI_B200_DATA_LIST（相机 json 绝对路径清单；13 号门 3 已验格式）}"

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
export HISI_B200_EXP448_REPO="$REPO_2X"
MIG_CKPT="${HISI_B200_MIGRATED_CKPT:-$HISI_B200_MODEL_DIR/exp448/stage1_448_p8_gpp64.pt}"
DATA_LIST="$HISI_B200_DATA_LIST"
CFG_SRC="${HISI_B200_CFG_SRC:-$FS_DIR/configs/stage1/exp448_p8_gpp64_alpha_bg.yaml}"
GPUS="${HISI_B200_GPUS:-4,5}"
STEPS="${HISI_B200_SMOKE_STEPS:-200}"
BATCH="${HISI_B200_SMOKE_BATCH:-1}"
ALPHA_W="${HISI_B200_ALPHA_W:-0.03}"
TRAIN_BG="${HISI_B200_TRAIN_BG:-random}"
TARGET_SELECT="${HISI_B200_TARGET_SELECT:-random}"
OUT_DIR="${HISI_B200_OUT_DIR:-$HISI_B200_MODEL_DIR/exp448_smoke_alpha_bg}"
CKPT_DIR="${HISI_B200_SMOKE_CKPT_DIR:-$OUT_DIR/ckpt_smoke}"
LOG_DIR="$OUT_DIR/logs"
DMON_DIR="$OUT_DIR/dmon"
YAML_OUT="$OUT_DIR/yaml/exp448_smoke_alpha_bg.yaml"
NPROC=$(echo "$GPUS" | tr ',' '\n' | grep -c .)

echo "  REPO_2X   : $REPO_2X"
echo "  MIG_CKPT  : $MIG_CKPT"
echo "  CFG_SRC   : $CFG_SRC"
echo "  GPU       : $GPUS → nproc=$NPROC   STEPS=$STEPS  BATCH=$BATCH"
echo "  E7 机制   : bg=$TRAIN_BG  alpha_w=$ALPHA_W  target=$TARGET_SELECT"
echo "  OUT_DIR   : $OUT_DIR"

# ── 卡号校验与占用检查（与 14 号同款）──
if ! printf '%s' "$GPUS" | grep -qE '^[0-9]+(,[0-9]+)*$'; then
    die "卡号格式不对：'$GPUS'（应为逗号分隔的数字，如 0,1）"
fi
_dup=$(echo "$GPUS" | tr ',' '\n' | sort | uniq -d | wc -l)
[ "${_dup:-0}" -gt 0 ] && die "卡号有重复：'$GPUS'"
_all_idx=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
[ -z "$_all_idx" ] && die "nvidia-smi --query-gpu=index 不可用 —— 无法校验卡号"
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
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓（先跑 05_p → 10 → 11）"
[ -f "$MIG_CKPT" ] || die "缺迁移产物 $MIG_CKPT（先跑 13_gate_checks.sh）"
[ -f "$CFG_SRC" ] || die "缺配置 $CFG_SRC"
[ -f "$DATA_LIST" ] || die "缺数据清单 $DATA_LIST"
for _f in 13_exp448_train.py 12_register_known_camera_model.py \
          11_known_camera_two_expert.py 12c_register_alpha_bg_model.py; do
    [ -f "$FS_DIR/$_f" ] || die "缺 $FS_DIR/$_f（media_code 仓不完整？push 前先确认已 commit）"
done
ok "输入齐（含 12c 注册器）"

# ── 补丁复核（与 14 号同款四个标记）──
for _pair in "src/model/model.py|\[stage1c\]|offset 布局" \
             "src/commands/train.py|exp448-stop|stop_steps" \
             "src/datasets/dynamic_dataset.py|exp448-v10|10 视角窗口" \
             "src/model/model.py|exp448-loadckpt|构造期不做 layout 转换"; do
    _f="${_pair%%|*}"; _rest="${_pair#*|}"; _m="${_rest%%|*}"; _label="${_rest#*|}"
    grep -q "$_m" "$REPO_2X/$_f" 2>/dev/null \
        || die "补丁未打：$_label（$_f）。重跑 11_fetch_repos_weights.sh"
done
ok "四个补丁在位"

# ── VGG19 权重（与 14 号同款检查）──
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

source "$SCRIPT_DIR/_conda.sh"
hq_conda_activate "$HISI_B200_CONDA_ENV" \
    || die "activate $HISI_B200_CONDA_ENV 失败（conda 前缀：$(hq_conda_prefix)）"
echo "  python    : $(python -V 2>&1) @ $(command -v python)"

# ════════════════════════════════════════════════════════════
echo
echo "## 1. 生成冒烟 yaml（E7 两键 override：bg=$TRAIN_BG w=$ALPHA_W）"
mkdir -p "$LOG_DIR" "$DMON_DIR" "$(dirname "$YAML_OUT")" "$CKPT_DIR" || die "建输出目录失败"
_smoke_old=$(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | wc -l)
if [ "${_smoke_old:-0}" -gt 0 ]; then
    die "冒烟 ckpt 目录已有 $_smoke_old 个 .pt——resume_ckpt=\"\" 会 fallback 误加载旧模型。请换新 HISI_B200_OUT_DIR 或清空该目录"
fi

python - "$CFG_SRC" "$YAML_OUT" "$DATA_LIST" "$MIG_CKPT" "$CKPT_DIR" "$STEPS" "$BATCH" \
          "${NO_PERC:-0}" "$TARGET_SELECT" "$TRAIN_BG" "$ALPHA_W" <<'PY' || die "生成冒烟 yaml 失败"
import re, sys

(src, dst, data_list, mig, ckpt, steps, batch,
 no_perc, target_select, train_bg, alpha_w) = sys.argv[1:12]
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
    print("❌ HISI_B200_EXP448_REPO 未设置，无法确定 api_keys.yaml 落点")
    raise SystemExit(1)
_akp = _os.environ.get(
    "HISI_B200_EXP448_API_KEYS",
    _os.path.join(_repo, "src", "configs", "api_keys.yaml"),
)
txt = setk(txt, "api_key_path", f'"{_akp}"')
print(f"  🔑 api_key_path = {_akp}")
# 🔴 E7 入口（2026-12-16）：与 13 号共用同一 env（本脚本已强制 alpha_bg）
_entry = _os.environ.get("HISI_B200_ENTRY", "")
if _entry != "alpha_bg":
    print(f"❌ HISI_B200_ENTRY={_entry!r} —— 14b 必须在 alpha_bg 入口下运行")
    raise SystemExit(1)
_class_name = "src.commands.exp448_entry.AlphaBgTwoExpert"
txt = setk(txt, "class_name", f'"{_class_name}"')
txt = setk(txt, "stop_steps", steps)
txt = setk(txt, "batch_size_per_gpu", f"[{batch}]")
if no_perc == "1":
    txt = setk(txt, "perceptual_loss_weight", "0.0")
txt = setk(txt, "target_frame_select_type", f'"{target_select}"')
# ── E7 机制两键（冒烟直接开，验证链路）──
txt = setk(txt, "train_background", f'"{train_bg}"')
txt = setk(txt, "alpha_dense_loss_weight", alpha_w)

open(dst, "w", encoding="utf-8", newline="\n").write(txt)
print(f"  ✅ 已写 {dst}")
print(f"     class_name={_class_name}  stop_steps={steps}（train_steps=120000 未改）")
print(f"     train_background={train_bg}  alpha_dense_loss_weight={alpha_w}  target={target_select}")
PY

python "$FS_DIR/01g_check_exp448_2xplat_config.py" --config "$YAML_OUT" --quiet \
    || die "冒烟 yaml 未过断言 —— setk 写坏了某项，别硬跑"

# ════════════════════════════════════════════════════════════
echo
echo "## 2. 🔴 12c 自检（头号硬门：rand→ones 等价 + 形状/梯度通路）"
echo "   自检失败 = bg 传递链路有分支差异，backward 复用 ctx 失效，**不许开训**"
python "$FS_DIR/12c_register_alpha_bg_model.py" --repo "$REPO_2X" --cfg "$YAML_OUT" \
    || die "12c 自检未过 —— 把上面 ❌ 项贴回给 AI"

# ════════════════════════════════════════════════════════════
echo
echo "## 3. 显存采样器（30 秒一采）"
DMON_CSV="$DMON_DIR/smoke_e7_$(date +%Y%m%d_%H%M).csv"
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

# ════════════════════════════════════════════════════════════
echo
echo "## 4. 启动冒烟（$NPROC 卡 × batch $BATCH × $STEPS 步）"
LOG="$LOG_DIR/smoke_e7_$(date +%Y%m%d_%H%M).log"
echo "  日志: $LOG"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.0}"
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
echo "  训练退出码 = $_RC   墙钟 = $((_T1 - _T0)) 秒"

# ════════════════════════════════════════════════════════════
echo
echo "## 5. SMOKE 汇总（把这一段贴回来）"
hr
GMEM=$(awk -F',' '
  NF < 2 { next }
  { v=$2; gsub(/[ \t]/,"",v);
    if (v ~ /^[0-9]+$/ && v+0>m) m=v+0 }
  END { if (m>0) print m }
' "$DMON_CSV" 2>/dev/null)
echo "  ① 显存峰值 = ${GMEM:-取不到} MiB"
echo "  ② s/step:"
grep -oE 'Iter time: [0-9.]+s' "$LOG" 2>/dev/null | awk '{print $3}' | sed 's/s$//' \
  | sort -n | awk '{a[NR]=$1; s+=$1} END{
      if (NR==0) {print "     取不到"; exit}
      printf "     样本 %d  最小 %.2f  中位 %.2f  最大 %.2f  均值 %.2f\n", NR, a[1], a[int((NR+1)/2)], a[NR], s/NR
      printf "     → 120K 步墙钟预估 ≈ %.1f h（按中位数，本次卡数口径）\n", a[int((NR+1)/2)]*120000/3600
    }'
echo "  ③ 异常检查:"
_nan=$(grep -c 'NaN or Inf loss' "$LOG" 2>/dev/null || true)
_oom=$(grep -ci 'out of memory\|CUDA out of memory' "$LOG" 2>/dev/null || true)
echo "     NaN/Inf 跳步 = ${_nan:-0}   OOM = ${_oom:-0}"
echo "  ④ alpha 监控（判据落点——向 0/1 集中则 alpha_sat → 0.5）："
grep -oE 'alpha_(mean|sat)[^,|]*' "$LOG" 2>/dev/null | head -4 | sed 's/^/     /' \
    || echo "     ⚠️ 日志里没看到 alpha_mean/alpha_sat —— 确认 log_to_console 是否带出 edict 键（待核实项）"
echo "  ⑤ 权重两档：本次 ALPHA_W=$ALPHA_W —— 再跑一遍 HISI_B200_ALPHA_W=0.1 对比 alpha 响应速度（方案 §7.4）"
echo "  ⑥ 产物: ckpt $(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | wc -l) 个 → $CKPT_DIR"
echo "     日志: $LOG"
hr
if [ "$_RC" -ne 0 ]; then
    echo "❌ 训练退出码 $_RC ≠ 0 —— 贴回上面整段 + 日志尾部 50 行"
    exit "$_RC"
fi
echo "🎉 HISI_B200_SMOKE_ALPHA_BG_DONE"
echo
echo "下一步：两档对比后（0.03/0.1），bash yellow_hisi_b200/15b_formal_alpha_bg.sh"

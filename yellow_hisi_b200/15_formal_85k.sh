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
#   🎛️ 指定卡号（2026-12-14 加）：用 HISI_B200_GPUS 前缀
#       HISI_B200_GPUS=0,1 bash yellow_hisi_b200/15_formal_85k.sh   ← 用 0,1 卡
#       脚本会先打全卡占用表并校验卡号存在、无重复；所选卡已被占 >5 GiB
#       会给警告（不硬拦——少量占用可能只是别人的小进程）。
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
# ⚠️ 必须在生成 yaml 的 heredoc **之前** export —— heredoc 在 180+ 行，
# 原先的 export 在 250+ 行会太晚（2026-12-11 实测顺序问题）。
export HISI_B200_EXP448_REPO="$REPO_2X"
SRC_CKPT="$HISI_B200_MODEL_DIR/stage1_224res.pt"
MIG_CKPT="${HISI_B200_MIGRATED_CKPT:-$HISI_B200_MODEL_DIR/exp448/stage1_448_p8_gpp64.pt}"
DATA_LIST="$HISI_B200_DATA_LIST"
# 🔴 2026-12-14 补（E4 加深消融）：CFG_SRC 加 override。
#   E4 用 depth3x yaml（nlayer 6/12/24）；若误配基线 yaml（2/4/8）+ 80 号产物（42 层），
#   strict=False 会把 28 层随机层静默丢弃 —— 训练看起来能跑，实际深度没加深。
CFG_SRC="${HISI_B200_CFG_SRC:-$FS_DIR/configs/stage1/exp448_p8_gpp64_2xplat.yaml}"
# 卡号唯一通道：HISI_B200_GPUS 环境变量（如 `HISI_B200_GPUS=0,1 bash 15_formal_85k.sh`）
GPUS="${HISI_B200_GPUS:-4,5}"
BATCH="$HISI_B200_BATCH"
STOP_STEPS="${HISI_B200_STOP_STEPS:-85000}"
CKPT_EVERY="${HISI_B200_CKPT_EVERY:-5000}"
RESUME="${HISI_B200_RESUME:-0}"
# ── 第二轮对照实验 override（2026-12-12 方案 ABLATION_448_P8_GPP64_NEXT_ROUND.md）──
#   空 = 用基线 yaml 值，第一轮实验语义不变（可复现性保持）；
#   显式给 = 在生成正式 yaml 时覆写对应键。三键都是「机制变量」，改值必须换新 OUT_DIR。
LR="${HISI_B200_LR:-}"
WARMUP="${HISI_B200_WARMUP:-}"
TARGET_SELECT="${HISI_B200_TARGET_SELECT:-}"
# ── E6 深度监督 override（2026-12-17）：HISI_B200_ENTRY=depth 时写 training.depth_loss_weight。
#   空 = 用 yaml 值（冒烟起点 1.0）；正式训练按冒烟梯度日志定值后显式给。
DEPTH_W="${HISI_B200_DEPTH_W:-}"
NPROC=$(echo "$GPUS" | tr ',' '\n' | grep -c .)

# ── 卡号校验与占用检查（2026-12-14 加，与 14 号同款）──
#   ① 格式：纯数字逗号分隔、无重复
if ! printf '%s' "$GPUS" | grep -qE '^[0-9]+(,[0-9]+)*$'; then
    die "卡号格式不对：'$GPUS'（应为逗号分隔的数字，如 0,1）"
fi
_dup=$(echo "$GPUS" | tr ',' '\n' | sort | uniq -d | wc -l)
[ "${_dup:-0}" -gt 0 ] && die "卡号有重复：'$GPUS'"
#   ② 卡号必须真实存在
_all_idx=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
[ -z "$_all_idx" ] && die "nvidia-smi --query-gpu=index 不可用 —— 无法校验卡号"
_avail_list=$(echo "$_all_idx" | tr '\n' ',' | sed 's/,$//')
_bad_gpu=0
for _g in $(echo "$GPUS" | tr ',' ' '); do
    if ! echo "$_all_idx" | grep -qx "$_g"; then
        bad "卡 $_g 不存在（本机只有：$_avail_list）"
        _bad_gpu=1
    fi
done
[ "$_bad_gpu" -ne 0 ] && die "卡号超范围"
#   ③ 占用表：全卡列出（方便换卡时挑空闲的）；所选卡已占 >5 GiB 给警告（不硬拦）
echo "  全卡占用（index, 已用 MiB, 利用率%）："
_occ=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)
echo "$_occ" | sed 's/^/    /'
_gpu_busy=0
for _g in $(echo "$GPUS" | tr ',' ' '); do
    _used=$(printf '%s\n' "$_occ" | awk -F',' -v g="$_g" '{i=$1; u=$2; gsub(/ /,"",i); gsub(/ /,"",u); if (i==g) print u}')
    if [ -n "$_used" ] && [ "$_used" -gt 5120 ]; then
        warn "卡 $_g 已被占 ${_used} MiB —— 别人在用，叠加可能 OOM；建议换空闲卡"
        _gpu_busy=1
    fi
done
if [ "$_gpu_busy" -eq 0 ]; then
    ok "卡号合法（本机共 $(echo "$_all_idx" | wc -l) 张卡），所选卡占用均 ≤ 5 GiB"
fi

# 🔴 **输出目录必须按卡数隔离**（2026-12-11 补）：
#   原实现固定写 `$OUT_DIR/ckpt_formal` —— 2 卡与 4 卡两次跑会**互相覆盖 ckpt**，
#   而且覆盖是静默的（文件名 ckpt_<16位数字>.pt 完全一样）。
#   改为默认带卡数后缀；`HISI_B200_OUT_DIR` 显式给定时尊重它（用户自己负责隔离）。
if [ -n "${HISI_B200_OUT_DIR:-}" ]; then
    OUT_DIR="$HISI_B200_OUT_DIR"
    _OUT_WHY="显式 HISI_B200_OUT_DIR（⚠️ 多次跑不同卡数时请自己保证隔离）"
else
    OUT_DIR="$HISI_B200_MODEL_DIR/exp448/${NPROC}gpu_b${BATCH}"
    _OUT_WHY="按卡数与 batch 自动隔离 → ${NPROC}gpu_b${BATCH}"
fi
CKPT_DIR="$OUT_DIR/ckpt_formal"
LOG_DIR="$OUT_DIR/logs"
DMON_DIR="$OUT_DIR/dmon"
# ⚠️ yaml 也按卡数与 batch 隔离：原来固定 `exp448_formal.yaml`，2 卡与 4 卡两次跑
#    会互相覆盖 —— 覆盖后无法回溯「2 卡那次到底用的什么配置」。
#    （yaml 可由脚本重新生成，但回溯能力丢了；log/dmon 本来就带时间戳，不会覆盖。）
YAML_OUT="$OUT_DIR/yaml/exp448_formal_${NPROC}gpu_b${BATCH}.yaml"

echo "  REPO_2X    : $REPO_2X"
echo "  MIG_CKPT   : $MIG_CKPT"
echo "  CFG_SRC    : $CFG_SRC"
echo "  DATA_LIST  : $DATA_LIST"
echo "  GPU        : $GPUS → nproc=$NPROC"
echo "  BATCH/gpu  : $BATCH → 有效 batch = $((NPROC * BATCH))"
echo "  STOP_STEPS : $STOP_STEPS  （cosine horizon 固定 120000，不改）"
echo "  CKPT_EVERY : $CKPT_EVERY  → 约 $((STOP_STEPS / CKPT_EVERY)) 个 ckpt"
echo "  RESUME     : $RESUME  （0=首次启动 / 1=断点恢复）"
echo "  LR         : ${LR:-（CFG_SRC 里的值，E6 yaml 为 1e-5）}   WARMUP: ${WARMUP:-（CFG_SRC 里的值）}   TARGET: ${TARGET_SELECT:-（CFG_SRC 里的值）}   DEPTH_W: ${DEPTH_W:-（CFG_SRC 里的值）}"
if [ -n "$LR" ] || [ -n "$WARMUP" ] || [ -n "$TARGET_SELECT" ]; then
    warn "第二轮 override 生效中 —— 必须确认 OUT_DIR 是新的，不与第一轮混"
fi
echo "  OUT_DIR    : $OUT_DIR"
echo "               （$_OUT_WHY）"
echo "  CKPT_DIR   : $CKPT_DIR"
echo
echo "  ⚠️ 报告必须写明：有效 batch = $((NPROC * BATCH))"
echo "     官方 train_update_dynamic.yaml:52-54 是**按视角分桶**的数组，**没有 10 视角档**："
echo "       num_views:          [6, 12, 24, 32]"
echo "       batch_size_per_gpu: [4,  2,  1,  1]"
echo "     → 官方 8 卡有效 batch：6视角=32 / 12视角=16 / 24视角=8 / 32视角=8"
echo "     → 本实验 10 视角**无官方对应档**，最近的是 12 视角档（官方 8 卡 = 16）"
echo "     → **不可说「85K 步等价」**：有效 batch 差 $((16 / (NPROC * BATCH) )) 倍（对 12 视角档）"
echo "     两者口径不同（视角数 10 vs 6/12/24/32），**不可说「同 85K 步等价」**"

# ── 先检查输入，再建输出目录（README §4.3）
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓"
[ -f "$MIG_CKPT" ] || die "缺迁移产物 $MIG_CKPT（先跑 13）"
[ -f "$CFG_SRC" ] || die "缺配置 $CFG_SRC"
[ -f "$DATA_LIST" ] || die "缺数据清单 $DATA_LIST"
for _f in 13_exp448_train.py 12_register_known_camera_model.py 11_known_camera_two_expert.py; do
    [ -f "$FS_DIR/$_f" ] || die "缺 $FS_DIR/$_f"
done
# 🔴 E5 级联入口（2026-12-15）：ENTRY=cascade 时 12b 注册器必须随仓到位
if [ "${HISI_B200_ENTRY:-}" = "cascade" ]; then
    [ -f "$FS_DIR/12b_register_cascade_model.py" ] \
        || die "缺 $FS_DIR/12b_register_cascade_model.py（ENTRY=cascade 需要）"
fi
# 🔴 E6 深度监督入口（2026-12-17）：ENTRY=depth 时 12d 注册器必须随仓到位
if [ "${HISI_B200_ENTRY:-}" = "depth" ]; then
    [ -f "$FS_DIR/12d_register_depth_supervision_model.py" ] \
        || die "缺 $FS_DIR/12d_register_depth_supervision_model.py（ENTRY=depth 需要）"
fi
ok "输入齐"

# ── 补丁复核
# 🔴 2026-12-12 补（GPT 审查项 1）：原先只查 4 个旧标记，**漏了 nan_guard**
#   与 EMA 恢复保护 —— 若更新编排仓后跳过 11 号，**旧版训练器仍能通过检查**，
#   等于数值保护静默失效。
#   11 号实际打 5 个补丁（见 11 号第 285-303 行），这里必须全覆盖。
#   标记取自 11 号 apply_patch 自己的参数（不另编一套，避免两处漂移）。
# 🔴 2026-12-12 再踩坑（峰哥黄区实测）：初版用 grep -q（BRE）+ 按 ERE 思维转义
#   `\(` —— BRE 里 `\(` 是**组语法**不是字面括号，报 Unmatched 误判「补丁未打」，
#   而 11 号注释（line 183-186）早就记录过这个坑（`-qF` 固定串，不转义）。
#   现统一与 11 号同款：`grep -qF`（固定字符串），参数一律不转义。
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
# E6 数据侧补丁（两处标记）；只在 ENTRY=depth 时硬要求，E3/E5/E7 链路不受影响
if [ "${HISI_B200_ENTRY:-}" = "depth" ]; then
    for _pair in "src/datasets/dynamic_dataset.py|[exp448-depth] E6 深度监督：仅 data.depth_mode=on|深度加载" \
                 "src/commands/train.py|[exp448-depth] E6 深度监督三键透传|深度透传" \
                 "src/datasets/dynamic_dataset.py|[exp448-depth-erosion2] E6 §3.2 第 4 条修订|单侧腐蚀" \
                 "src/datasets/dynamic_dataset.py|[exp448-window] E6 §3.3 退路|窗口可配置"; do
        _f="${_pair%%|*}"; _rest="${_pair#*|}"; _m="${_rest%%|*}"; _label="${_rest#*|}"
        grep -qF "$_m" "$REPO_2X/$_f" 2>/dev/null \
            || die "补丁未打：$_label（$_f）。重跑 11（2xplat_exp448_depth_supervision.patch）"
    done
    ok "E6 深度监督补丁两处标记在位"
fi
if grep -qE '^\s+state_dict = self\._expand_gaussian_head\(state_dict\)\s*$' \
        "$REPO_2X/src/model/model.py"; then
    die "构造期仍调 _expand_gaussian_head —— 迁移产物会被静默损坏。重跑 11"
fi
ok "八个补丁标记在位（含 nan_guard / 梯度有限性 / >= 停止 / EMA 恢复保护）"

# ── VGG19
MAT="$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat"
NO_PERC=0
# 2026-12-17：仓内缺失/不完整时，从 dataset/ 的手动副本自动复制（黄区直连 vlfeat.org 极慢）
if _m="$(hq_ensure_vgg19 "$REPO_2X")"; then
    MAT="$_m"
    ok "VGG19 权重在位 ($(( $(stat -c %s "$MAT") / 1024 / 1024 )) MiB)"
elif [ -f "$MAT" ] && [ "$(stat -c %s "$MAT" 2>/dev/null || echo 0)" -gt 100000000 ]; then
    ok "VGG19 权重在位（<500MB，疑似不完整；若 loadmat 报错请重下）"
else
    warn "仓内无完整 VGG19，且 ${HISI_B200_VGG19_SRC:-$HISI_B200_STAGE_SRC} 下也无手动副本"
fi
if ! [ -f "$MAT" ] || ! [ "$(stat -c %s "$MAT" 2>/dev/null || echo 0)" -gt 100000000 ]; then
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
if [ "${HISI_B200_ENTRY:-}" = "depth" ]; then
    echo
    echo "## 0b. 🔴 12d 自检（E6 开训前的硬门：dist 反推 / NaN 掩码 / 米制口径 / 梯度回传）"
# 🔴 2026-12-17 黄区踩坑：自检构造的模型会按**相对路径** pretrained_weights/… 读 VGG19
#    （loss.py:107），必须在 2Xplat 仓根下运行，否则找不到文件 → 触发隐式 wget → 半截文件 →
#    「Mat file appears to be truncated」。先验 loadmat，再在仓根下跑自检。
VGG_MAT="$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat"
python - "$VGG_MAT" <<'PY' || die "VGG19 .mat 不可读（$VGG_MAT）——删掉它后重跑本脚本（会从 dataset/ 手动副本自动归位），或检查手动副本是否完整（官方 534,904,783 字节）"
import os, sys
p = sys.argv[1]
sz = os.path.getsize(p) if os.path.exists(p) else 0
print(f"  VGG19 .mat: {sz} 字节（官方 534,904,783）")
if sz < 534_000_000:
    print("  ❌ 大小不足，疑似未下完"); raise SystemExit(1)
import scipy.io
try:
    scipy.io.loadmat(p)
except Exception as e:
    print(f"  ❌ loadmat 失败: {type(e).__name__}: {e}"); raise SystemExit(1)
print("  ✅ loadmat 通过")
PY
(cd "$REPO_2X" && python "$FS_DIR/12d_register_depth_supervision_model.py" --repo "$REPO_2X" --cfg "$CFG_SRC") \
    || die "12d 自检未过 —— 把 ❌ 项贴回给 AI"
    # lr 曲线验证点（方案 §6）：step 1 应 ≈0（warmup 起点）；若为峰值/余弦中段 → 状态被意外恢复
    echo "  ⚠️ 开训后看日志：step 1 的 lr 应 ≈ 0、step 2000 ≈ 1e-5；否则 reset_training_state 未生效，停下排查"
fi
echo
echo "## 1. 生成正式 yaml"
python - "$CFG_SRC" "$YAML_OUT" "$DATA_LIST" "$MIG_CKPT" "$CKPT_DIR" \
          "$STOP_STEPS" "$CKPT_EVERY" "$BATCH" "$RESUME" "${NO_PERC:-0}" \
          "$LR" "$WARMUP" "$TARGET_SELECT" "$DEPTH_W" <<'PY' || die "生成正式 yaml 失败"
import re, sys

(src, dst, data_list, mig, ckpt, stop_steps, ckpt_every,
 batch, resume, no_perc, lr, warmup, target_select, depth_w) = sys.argv[1:15]
txt = open(src, encoding="utf-8").read()

def setk(t, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*$", lambda m: m.group(1) + str(val), t)
    if n != 1:
        raise SystemExit(f"键 {key} 期望出现 1 次，实际 {n} 次 —— 源配置结构变了？")
    return new

txt = setk(txt, "data_path", f'"{data_list}"')
txt = setk(txt, "mvp_weights_path", f'"{mig}"')
txt = setk(txt, "checkpoint_dir", f'"{ckpt}"')
# 🔴 2026-12-11 审查指出、已用源码核实：官方 init_utils.py:216 是
#    `assert os.path.exists(config.training.api_key_path)`，`""` 必然失败。
#    这里写**实际路径**（13 号会确保该文件存在）。
#    落点与 13_exp448_train.py::_ensure_api_keys 的默认一致：
#      $HISI_B200_EXP448_REPO/src/configs/api_keys.yaml
#    可用 HISI_B200_EXP448_API_KEYS 覆盖。
# ⚠️ heredoc 里没有 `repo` 变量（参数走 sys.argv），所以从环境变量取仓根。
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
# 🔴 E5 级联入口开关（2026-12-15）：HISI_B200_ENTRY=cascade → class_name 指向
#   CascadeTwoExpert（12b 注册）；无 env 保持 KnownCameraTwoExpert（E3/E4 不变）。
#   与 13_exp448_train.py 的注册器选择共用同一 env，两边必须一致。
_entry = _os.environ.get("HISI_B200_ENTRY", "")
_class_name = {
    "cascade": "src.commands.exp448_entry.CascadeTwoExpert",
    "depth":   "src.commands.exp448_entry.DepthSupervisedTwoExpert",   # E6（12d 注册）
}.get(_entry, "src.commands.exp448_entry.KnownCameraTwoExpert")
txt = setk(txt, "class_name", f'"{_class_name}"')
print(f"  🔗 class_name = {_class_name}（HISI_B200_ENTRY={_entry or '(空)'}）")
# ⚠️ 只改 stop_steps，**train_steps 保持 120000**（cosine horizon 决定 lr 曲线形状）
txt = setk(txt, "stop_steps", stop_steps)
txt = setk(txt, "checkpoint_every", ckpt_every)
txt = setk(txt, "batch_size_per_gpu", f"[{batch}]")
if no_perc == "1":
    txt = setk(txt, "perceptual_loss_weight", "0.0")
# ── 第二轮对照实验 override（空 = 保持基线值）──
#   E1：lr=1e-5 + warmup=2000（target 不动）；
#   E2/E3：target_frame_select_type=random（⚠️ 需先改 01g 断言 15 与 13 号门 4，否则被 gate 拦）。
_overridden = []
if lr:
    txt = setk(txt, "lr", lr)
    _overridden.append(f"lr={lr}")
if warmup:
    txt = setk(txt, "warmup", warmup)
    _overridden.append(f"warmup={warmup}")
if target_select:
    txt = setk(txt, "target_frame_select_type", f'"{target_select}"')
    _overridden.append(f"target_frame_select_type={target_select}")
if depth_w:
    # E6：仅 depth_supervision yaml 有此键；基线 yaml 给了会报「键出现 0 次」→ 正确失败
    txt = setk(txt, "depth_loss_weight", depth_w)
    _overridden.append(f"depth_loss_weight={depth_w}")

# 🔴 2026-12-11 审查指出、已用源码核实的坑：
#    官方 train.py:250 是 `ckpt_load_path = resume_ckpt or checkpoint_dir`
#    → resume_ckpt="" 时会 **fallback 到 checkpoint_dir**。
#    所以「首次启动」若 checkpoint_dir 非空，仍会**误加载旧模型**
#    （只重置 optimizer/scheduler/步数，model 权重是旧的），后续保存还会覆盖旧 ckpt。
#    反过来 RESUME=1 指向空目录时，补丁允许从 step 0 开始，不算「恢复失败」。
#    → 这里在**写 yaml 之前**就按目录实际内容判定，不合规直接停。
import glob as _glob, os as _os
_ckpts = sorted(_glob.glob(_os.path.join(ckpt, "*.pt")))
if resume == "1":
    # 断点恢复：必须真的找到 ckpt，否则就是假恢复
    if not _ckpts:
        print(f"❌ HISI_B200_RESUME=1 但 {ckpt} 里没有 .pt —— 恢复失败，拒绝启动")
        print("   → 想从零开始请设 HISI_B200_RESUME=0")
        raise SystemExit(1)
    print(f"  ♻️  断点恢复：找到 {len(_ckpts)} 个 ckpt，用最后一个 {_os.path.basename(_ckpts[-1])}")
    txt = setk(txt, "resume_ckpt", f'"{ckpt}"')
    txt = setk(txt, "reset_training_state", "false")
else:
    # 首次启动：checkpoint_dir 必须为空 —— 否则 fallback 会误加载旧模型
    if _ckpts:
        print(f"❌ HISI_B200_RESUME=0（首次启动）但 {ckpt} 已有 {len(_ckpts)} 个 .pt：")
        for _c in _ckpts[:5]:
            print(f"     {_os.path.basename(_c)}")
        print("   → 官方 `resume_ckpt or checkpoint_dir` 会 fallback 到该目录，**误加载旧模型**并可能覆盖")
        print("   → 要接着跑请设 HISI_B200_RESUME=1；要从零开始请先清空该目录或换新目录")
        raise SystemExit(1)
    print(f"  🆕 首次启动：{ckpt} 为空，步数从 0")
    # ⚠️ 不能指向迁移产物：auto_resume_job 读 checkpoint['model']，迁移产物只有 ema
    txt = setk(txt, "resume_ckpt", '""')
    txt = setk(txt, "reset_training_state", "true")

open(dst, "w", encoding="utf-8", newline="\n").write(txt)
print(f"  ✅ 已写 {dst}")
print(f"     stop_steps={stop_steps}  train_steps=120000（horizon 未改）  checkpoint_every={ckpt_every}")
print(f"     batch_size_per_gpu=[{batch}]  resume={'断点恢复' if resume=='1' else '首次启动（步数从 0）'}")
if no_perc == "1":
    print("     perceptual_loss_weight=0.0  ⚠️ 偏离官方 0.2")
if _overridden:
    print(f"     ⚠️ 第二轮 override: {', '.join(_overridden)}")
    if target_select == "random":
        print("     ⚠️ target=random：train loss/PSNR 变为部分 held-out 口径，与第一轮曲线不可逐点比")
PY

python "$FS_DIR/01g_check_exp448_2xplat_config.py" --config "$YAML_OUT" --quiet \
    || die "正式 yaml 未过 58 项断言 —— 别硬跑"

# ════════════════════════════════════════════════════════════
echo
echo "## 2. 显存采样器"
DMON_CSV="$DMON_DIR/formal_$(date +%Y%m%d_%H%M).csv"
# 🔴 2026-12-11 实测：**dmon 的 `-f` 是进程结束才落盘**（-d 5 无 -c 跑 13 秒文件仍 0 字节；
#    -c 20 跑完才写出）。训练期间读文件永远为空 → 改用 --query-gpu 循环采样（每条立即 append）。
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    -i "$GPUS" > /dev/null 2>&1 || echo "  ⚠️  nvidia-smi --query-gpu 不可用，显存采样会缺"
(
  while :; do
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      -i "$GPUS" >> "$DMON_CSV" 2>/dev/null || break
    sleep 30
  done
) &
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
# 🔴 2026-12-11 实测纠正（同 14 号）：dmon 输出**空格分隔**不是逗号，
#    且最后一列是 ccpm（值可能是 `-`）；显存是 **fb 列（第 8 列）**。
#    原 `awk -F','` 取 `$NF` 实测得到 0 → 「低于容量 60% 就增大 batch」会失真。
# 格式：`index, MiB`（noheader,nounits），无表头、逗号分隔；每行一张卡一次采样。
GMEM=$(awk -F',' '
  NF < 2 { next }
  { v=$2; gsub(/[ \t]/,"",v);
    if (v ~ /^[0-9]+$/ && v+0>m) m=v+0 }
  END { if (m>0) print m }
' "$DMON_CSV" 2>/dev/null)
echo "  显存峰值(query-gpu memory.used 最大) = ${GMEM:-取不到} MiB"
echo "  实际跑到的步数:"
grep -oE 'Forward step: *[0-9]+' "$LOG" 2>/dev/null | tail -1 | sed 's/^/     /' \
    || echo "     （取不到）"
echo "  NaN/Inf 跳步 = $(grep -c 'NaN or Inf loss' "$LOG" 2>/dev/null || true)"
echo "  OOM          = $(grep -ci 'out of memory' "$LOG" 2>/dev/null || true)"
echo "  权重加载:"
grep -E 'Loaded MVP appearance weights|Loaded 2Xplat checkpoint|exp448-loadckpt' "$LOG" 2>/dev/null \
    | head -3 | sed 's/^/     /' || echo "     （没看到加载日志 → 必须查）"
echo "  ckpt: $(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | wc -l) 个 → $CKPT_DIR"
echo "  日志: $LOG"
hr

# ════════════════════════════════════════════════════════════
# 蓝区 H100 踩过的四个坑，逐条做成硬门（finesplat/OFFICIAL_BUGS_AND_PITFALLS.md）
# ════════════════════════════════════════════════════════════
echo
echo "## 5. 交付前硬门（对应蓝区 P1~P4）"
GATE_FAIL=0

# ── P1：ckpt 文件名是 16 位补零，数错零就 PREFLIGHT_FAIL ──
#   官方 save_checkpoint 写 `ckpt_{cur_step:016}.pt` → 85000 是
#   ckpt_0000000000085000.pt（**16 位数字段**）。蓝区 40 号原写 15 位，
#   1-a 时还踩过「14 位全 MISSING」。
echo "  P1. ckpt 文件名格式（官方 %016d）："
_bad_name=0
for _f in "$CKPT_DIR"/*.pt; do
    [ -e "$_f" ] || continue
    _b=$(basename "$_f")
    if ! printf '%s' "$_b" | grep -qE '^ckpt_[0-9]{16}\.pt$'; then
        bad "  文件名不合 %016d 格式: $_b"
        _bad_name=1
    fi
done
if [ "$_bad_name" -eq 0 ]; then
    ok "全部符合 ckpt_<16位数字>.pt"
else
    GATE_FAIL=1
    echo "     → 不是训练写的（可能是手工改名/拷贝）。官方只写 %016d，"
    echo "        评测脚本若按固定位数拼路径会找不到。"
fi
# ── P1b：只查文件名不可靠 —— 必须读 ckpt **内部**步数（审查项 3）──
# 🔴 2026-12-11 审查指出：官方跳过 optimizer step 时**仍推进 scheduler**，
#    所以「文件名步数到了」不等于「有效更新数到了」。官方 save_checkpoint 存了
#    两个字段（training_utils.py:222-243）：
#      fwdbwd_pass_step   = cur_step        （前向次数，含跳过的）
#      param_update_step  = param_step      （**成功更新次数**）
#    验收必须看 param_update_step，且要核 model/EMA/optimizer 的浮点状态有限。
_last=$(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | tail -1)
if [ -n "$_last" ]; then
    _step=$(basename "$_last" | sed 's/^ckpt_0*\([0-9]\)/\1/; s/\.pt$//')
    echo "     末个 ckpt 文件名步数 = ${_step:-?}"
    if [ "${_step:-0}" -ge "$STOP_STEPS" ] 2>/dev/null; then
        ok "文件名步数已到 stop_steps=$STOP_STEPS"
    else
        warn "文件名步数 ${_step:-?} < stop_steps=$STOP_STEPS —— 训练被中断或未跑完"
        echo "     → 恢复用 HISI_B200_RESUME=1 重跑本脚本（会接着步数走）"
    fi

    # ── 读内部步数 + 有限性检查（真正的验收判据）──
    # 15 号在 §0 已 hq_conda_activate，所以 python 可用；仍做自检兜底
    _PYB=""
    for _c in python python3; do
        command -v "$_c" >/dev/null 2>&1 && { _PYB="$_c"; break; }
    done
    if [ -z "$_PYB" ]; then
        warn "找不到 python，**跳过内部步数核验**（审查项 3 要求必须做）"
        echo "     → 手工核（用 env 的 python）："
        echo "         python - <<'EOF'"
        echo "         import torch; ck=torch.load('<ckpt>', map_location='cpu', weights_only=False)"
        echo "         print(ck['fwdbwd_pass_step'], ck['param_update_step'])"
        echo "         EOF"
        GATE_FAIL=1
    else
        "$_PYB" - "$_last" "$STOP_STEPS" <<'PY' || GATE_FAIL=1
import sys
import torch

path, stop = sys.argv[1], int(sys.argv[2])
try:
    ck = torch.load(path, map_location="cpu", weights_only=False)
except Exception as e:
    print(f"  ❌ 读不了 ckpt: {type(e).__name__}: {e}")
    print("     → 若是 PytorchStreamReader failed reading data/… 那是**中间块损坏**（P2 的坑）")
    raise SystemExit(1)

fw = ck.get("fwdbwd_pass_step")
pu = ck.get("param_update_step")
print(f"  内部 fwdbwd_pass_step  = {fw}   （前向次数，含被跳过的）")
print(f"  内部 param_update_step = {pu}   （**成功更新次数**）")
if fw is None or pu is None:
    print("  ❌ ckpt 缺 fwdbwd_pass_step / param_update_step —— 不是官方 save_checkpoint 写的")
    raise SystemExit(1)

# 🔴 核心：跳步会让 fw > pu，必须显式报出来
gap = int(fw) - int(pu)
if gap > 0:
    print(f"  ⚠️ 前向 {fw} 次但只成功更新 {pu} 次 —— **跳过 {gap} 次 optimizer step**")
    print("     → 官方实现里跳步仍推进 scheduler（审查项 3），")
    print("        所以「跑满 stop_steps」不等于「有效训练量到 stop_steps」")
    print("     → 打了 2xplat_exp448_nan_guard.patch 后异常会**统一终止**而非跳过；")
    print("        若这里 gap>0，说明训练时用的**不是**打过该补丁的仓")
    if gap > int(fw) * 0.05:
        print(f"  ❌ 跳过比例 {gap/fw:.1%} > 5% —— 训练质量不可信")
        raise SystemExit(1)
else:
    print("  ✅ 无跳步：前向次数 == 成功更新次数")

# 有限性：model / EMA / optimizer 的浮点状态
bad = []
for key in ("model", "ema"):
    sd = ck.get(key)
    if not isinstance(sd, dict):
        print(f"  ❌ ckpt 缺 {key}")
        bad.append(key)
        continue
    n_nan = 0
    for k, v in sd.items():
        if hasattr(v, "dtype") and v.dtype.is_floating_point:
            if not torch.isfinite(v).all():
                n_nan += 1
                if n_nan <= 3:
                    print(f"     {key}.{k} 含非有限值")
    if n_nan:
        bad.append(f"{key}({n_nan} 个张量)")
        print(f"  ❌ {key} 有 {n_nan} 个张量含 NaN/Inf")

opt = ck.get("optimizer")
if isinstance(opt, dict):
    n_bad = 0
    for st in opt.get("state", {}).values():
        for k, v in st.items():
            if hasattr(v, "dtype") and v.dtype.is_floating_point:
                if not torch.isfinite(v).all():
                    n_bad += 1
    if n_bad:
        bad.append(f"optimizer({n_bad} 项)")
        print(f"  ❌ optimizer state 有 {n_bad} 项含 NaN/Inf")
    else:
        print("  ✅ optimizer state 全部有限")
else:
    print("  ⚠️ ckpt 没有 optimizer 字段（不一定是问题，但要确认）")

if bad:
    print(f"  ❌ **非有限状态: {bad}** —— 训练产物不可信，不能交付")
    raise SystemExit(1)

if int(fw) < stop:
    print(f"  ⚠️ 内部步数 {fw} < stop_steps={stop} —— 训练未跑完（文件名可能不可靠）")
else:
    print(f"  ✅ 内部步数 {fw} >= stop_steps={stop}")
print("  ✅ P1b 内部步数与有限性核验通过")
PY
    fi
fi

# ── P2：sha256_partial 查不出中间块损坏 ──
#   1-b 115K 把中间块损坏的 ckpt 判为合格，torch.load 才报
#   `PytorchStreamReader failed reading data/15`。
#   铁律：交付前全量 sha256sum。
echo
echo "  P2. 全量 sha256（partial 只算首尾 16MB，查不出中间块损坏）："
if [ "${HISI_B200_SKIP_SHA:-0}" = "1" ]; then
    warn "HISI_B200_SKIP_SHA=1 → 跳过（**交付前必须补做**）"
else
    _n_ck=$(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | wc -l)
    if [ "$_n_ck" -eq 0 ]; then
        bad "没有 ckpt 可校验"
        GATE_FAIL=1
    else
        echo "     正在算 $_n_ck 个 ckpt 的全量 sha256（每个约 2 GB，17 个约需数分钟）…"
        _sha_fail=0
        for _f in "$CKPT_DIR"/*.pt; do
            [ -e "$_f" ] || continue
            _h=$(sha256sum "$_f" 2>/dev/null | awk '{print $1}')
            if [ -z "$_h" ]; then
                bad "  算不出: $(basename "$_f")"
                _sha_fail=1
            else
                printf '     %s  %s\n' "${_h:0:16}…" "$(basename "$_f")"
            fi
        done
        if [ "$_sha_fail" -eq 0 ]; then
            ok "$_n_ck 个全量 sha256 已算（完整值见 $LOG_DIR/sha256_$(date +%Y%m%d).txt）"
            # 落盘完整值，供日后比对
            sha256sum "$CKPT_DIR"/*.pt 2>/dev/null > "$LOG_DIR/sha256_$(date +%Y%m%d).txt" || true
            echo "     ⚠️ 这些值要贴回给我 —— 交付时随 ckpt 一起记录"
        else
            GATE_FAIL=1
            echo "     → 读不到文件 = 磁盘/权限问题，先查再谈交付"
        fi
    fi
fi

# ── P3：| tail 吞退出码 + 「文件存在即已完成」 ──
#   蓝区 55 号只 echo 不 exit，rc 恒 0；失败时写的 1301 字节 report.json
#   被当完成跳过。本脚本已用 PIPESTATUS[0] 取退出码，这里再确认一次。
echo
echo "  P3. 退出码与日志完整性："
if [ "$_RC" -eq 0 ]; then
    ok "训练退出码 = 0（取自 \${PIPESTATUS[0]}，不是 tail）"
else
    bad "训练退出码 = $_RC"
    GATE_FAIL=1
fi
# 官方 save_checkpoint 每次都会打 "Saved checkpoint at step N"
_n_saved=$(grep -c 'Saved checkpoint at step' "$LOG" 2>/dev/null || true)
echo "     日志里 'Saved checkpoint' 出现 ${_n_saved:-0} 次（ckpt 实际 $_n_ck 个）"
if [ "${_n_saved:-0}" != "$_n_ck" ]; then
    warn "两者不一致 —— 可能有 ckpt 写失败或被手工增删"
fi
# 官方到步会正常退出；没有 traceback
if grep -qE 'Traceback \(most recent call last\)' "$LOG" 2>/dev/null; then
    bad "日志里有 Traceback"
    GATE_FAIL=1
    grep -nE 'Traceback \(most recent call last\)' "$LOG" | head -3 | sed 's/^/       /'
else
    ok "日志无 Traceback"
fi

# ── P4：watchdog 随旧作业被 SIGTERM 带走，静默 27 小时 ──
#   蓝区 1-b 的 watchdog 是脚本里的 bash 后台函数，父作业死它就死，
#   eval_watch.log mtime 冻结，评测落后 6 个 ckpt 一天没人发现。
#   本脚本的 dmon 已用 trap cleanup 收，但**没有**「日志 mtime 超时告警」。
echo
echo "  P4. 日志活跃度（防「静默挂死」，蓝区曾静默 27 小时）："
_now=$(date +%s)
_mt=$(stat -c %Y "$LOG" 2>/dev/null || echo "$_now")
_age=$((_now - _mt))
echo "     日志最后更新: ${_age} 秒前"
if [ "$_age" -gt 900 ]; then
    warn "日志超过 15 分钟没更新（$_age 秒）"
    echo "     → 若训练已结束，这是正常的；若还在跑，可能是**静默挂死**（GPU 空转）"
    echo "     → 查：nvidia-smi 看利用率 + ps 看 torchrun 进程"
else
    ok "日志 15 分钟内有更新"
fi
echo "     dmon 采样 CSV: $DMON_CSV（$(wc -l < "$DMON_CSV" 2>/dev/null || echo 0) 行）"
echo "     ⚠️ dmon 是本脚本的后台进程，**父进程死它就死**（同蓝区 P4 的坑）。"
echo "        长时间挂机请用 nohup 跑本脚本，别在会被杀的会话里跑。"

hr
if [ "$GATE_FAIL" -ne 0 ]; then
    echo "❌ 交付硬门未全过（上面标 ❌ 的项）—— 先修再谈交付"
    exit 1
fi
echo "✅ P1~P4 交付硬门全过"
echo
echo "🎉 HISI_B200_FORMAL_DONE"
echo
echo "下一步："
echo "  · 评测 A/B/C 三点（方案 §2.1）：A=原 Stage-1+已知相机、B=迁移未训练、C=续训后"
echo "  · 数字回填 finesplat/EXPERIMENTS.md，标「来源：黄区手动执行」"
echo "  · ⚠️ 不得写「已验证」，写「峰哥执行，日志见 <日期>；AI 未复核机器状态」"
echo "  · ⚠️ **P6 语义**：官方 stage1_224res.pt 的 step=5000 **不是** param_update_step"
echo "    （官方顶层只有 ['ema','step']）。引用时写「官方发布 Stage-1 权重，step 字段 5000」，"
echo "    不要当成功更新步数。"

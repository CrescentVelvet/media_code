#!/usr/bin/env bash
# 14_smoke_200.sh —— 黄区 B200：448²/p8/gpp64/10v 的 **200 步冒烟**（唯一目的：测未知量）
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 为什么必须先冒烟
# ════════════════════════════════════════════════════════════════
#   方案 §5.3 的两项最大未知**区间太宽**：3~6 s/step、85K 步 70~142h（差 2 倍）。
#   而且 `batch_size_per_gpu` 该取 1 还是 2 **完全取决于实测显存**。
#   200 步就能把这两个数字钉死，成本约 20~40 分钟。
#
#   ⚠️ B200 是 sm_100 / 192 GB，**H100 的 batch 与显存数值不可照搬**
#     （AGENTS.md §11.5）。1-a 在 H100 上 8 卡 dmon 峰值 58.1 GiB，但那含
#     stage3 的 32v×6400 token attention；本实验是 10v×2000 token 级，
#     两项方向相反，**净结果无法先验判断**。
#
# ════════════════════════════════════════════════════════════════
# 本脚本测什么（判定看这四项）
# ════════════════════════════════════════════════════════════════
#   ① 显存峰值 → 决定 batch 能否从 1 提到 2
#   ② s/step 中位数 → 回填方案 §5.3、推算 85K 墙钟
#   ③ 无 OOM / 无 NaN / 无 Inf（官方对 NaN/Inf 只跳步不报错，必须自己查）
#   ④ 前若干步的 loss / psnr 量级（**诊断项，不作硬门**：结构变了，量级本就不可预期）
#
# ════════════════════════════════════════════════════════════════
# ⚠️ 三个「不」字
# ════════════════════════════════════════════════════════════════
#   · **不产出可交付权重**：stop_steps=200，checkpoint 落在 smoke 专用目录
#   · **不覆盖正式 checkpoint_dir**：用 HISI_B200_SMOKE_CKPT_DIR，缺省在 OUT_DIR 下
#   · **不删任何东西**：冒烟产物留着供排查（README §5「检查点只增不删」）
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   bash yellow_hisi_b200/14_smoke_200.sh 2>&1 | tee ~/smoke_$(date +%Y%m%d_%H%M).log
#
#   🎛️ 指定卡号（2026-12-14 加）：用 HISI_B200_GPUS 前缀
#       HISI_B200_GPUS=0,1 bash yellow_hisi_b200/14_smoke_200.sh   ← 用 0,1 卡
#       脚本会先打全卡占用表并校验卡号存在、无重复；所选卡已被占 >5 GiB
#       会给警告（不硬拦——少量占用可能只是别人的小进程）。
#
#   变量（都可 export 覆盖）：
#     HISI_B200_DATA_LIST      ⚠️ 必须（13 号门 3 已验过格式）
#     HISI_B200_GPUS           默认 4,5   ← 指定卡号的唯一通道（卡号会变，只放这里）
#     HISI_B200_SMOKE_STEPS    默认 200
#     HISI_B200_SMOKE_BATCH    默认 1     ← 探显存上限时改成 2 再跑一遍
#     HISI_B200_OUT_DIR        默认 $MODEL_DIR/exp448_smoke
#
#   跑完把「SMOKE 汇总」那一段贴回来。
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

echo "🚀 [14] 黄区 B200 200 步冒烟  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
_dirty=$(git -C "$MC_DIR" status --porcelain 2>/dev/null | wc -l)
[ "${_dirty:-0}" -gt 0 ] && warn "工作区有 $_dirty 处未提交改动 —— 跑的不是干净版本，结论不可归因"
hr

# ════════════════════════════════════════════════════════════
echo
echo "## 0. 必填变量与前置"
: "${HISI_B200_DATA_LIST:?❌ 请设置 HISI_B200_DATA_LIST（相机 json 绝对路径清单；13 号门 3 已验格式）}"

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
# ⚠️ 必须在生成 yaml 的 heredoc **之前** export —— heredoc 在 180+ 行，
# 原先的 export 在 250+ 行会太晚（2026-12-11 实测顺序问题）。
export HISI_B200_EXP448_REPO="$REPO_2X"
SRC_CKPT="$HISI_B200_MODEL_DIR/stage1_224res.pt"
MIG_CKPT="${HISI_B200_MIGRATED_CKPT:-$HISI_B200_MODEL_DIR/exp448/stage1_448_p8_gpp64.pt}"
DATA_LIST="$HISI_B200_DATA_LIST"
# 🔴 2026-12-14 补（E4 加深消融）：CFG_SRC 加 override（与 15 号同通道）。
#   误配基线 yaml + 80 号产物会把 28 层随机层静默丢弃，冒烟验证失效。
CFG_SRC="${HISI_B200_CFG_SRC:-$FS_DIR/configs/stage1/exp448_p8_gpp64_2xplat.yaml}"
# 卡号唯一通道：HISI_B200_GPUS 环境变量（如 `HISI_B200_GPUS=0,1 bash 14_smoke_200.sh`）
GPUS="${HISI_B200_GPUS:-4,5}"
STEPS="${HISI_B200_SMOKE_STEPS:-200}"
BATCH="${HISI_B200_SMOKE_BATCH:-1}"
# ── 第二轮对照实验 override（与 15 号同通道，空 = 用基线 yaml 值）──
#   冒烟要验证的正是 override 后的 lr/warmup/target 是否不崩 —— 不传则冒烟跑基线值，
#   对 E1（lr/warmup 变更）验证失效。
LR="${HISI_B200_LR:-}"
WARMUP="${HISI_B200_WARMUP:-}"
TARGET_SELECT="${HISI_B200_TARGET_SELECT:-}"
# ── E6 深度监督（2026-12-17）：DEPTH_W 写 training.depth_loss_weight；GRAD_LOG 控制梯度日志频率
DEPTH_W="${HISI_B200_DEPTH_W:-}"
if [ "${HISI_B200_ENTRY:-}" = "depth" ]; then
    # 冒烟默认每 20 步打一次 l2/depth 对 dist 的梯度范数（方案 §8 步骤 3 定权重用）
    export HISI_B200_DEPTH_GRAD_LOG="${HISI_B200_DEPTH_GRAD_LOG:-20}"
fi
OUT_DIR="${HISI_B200_OUT_DIR:-$HISI_B200_MODEL_DIR/exp448_smoke}"
CKPT_DIR="${HISI_B200_SMOKE_CKPT_DIR:-$OUT_DIR/ckpt_smoke}"
LOG_DIR="$OUT_DIR/logs"
DMON_DIR="$OUT_DIR/dmon"
YAML_OUT="$OUT_DIR/yaml/exp448_smoke.yaml"

# 卡号 → torchrun 的 nproc 与 CUDA_VISIBLE_DEVICES
# ⚠️ VIS=none（实测）⇒ 物理编号即程序内编号；设了 CUDA_VISIBLE_DEVICES 后程序内是 0..N-1
NPROC=$(echo "$GPUS" | tr ',' '\n' | grep -c .)

echo "  REPO_2X   : $REPO_2X"
echo "  SRC_CKPT  : $SRC_CKPT"
echo "  MIG_CKPT  : $MIG_CKPT"
echo "  DATA_LIST : $DATA_LIST"
echo "  CFG_SRC   : $CFG_SRC"
echo "  GPU       : $GPUS  → nproc_per_node=$NPROC"
echo "  STEPS     : $STEPS   BATCH/gpu: $BATCH  → 有效 batch = $((NPROC * BATCH))"
echo "  LR/WARMUP/TARGET: ${LR:-基线} / ${WARMUP:-基线} / ${TARGET_SELECT:-基线}"
echo "  OUT_DIR   : $OUT_DIR"
echo "  CKPT_DIR  : $CKPT_DIR"
echo "  ⚠️ 有效 batch 与官方 8 卡×[4,2,1,1] 的差异必须在报告里写明（方案 §3.2 硬伤）"

# ── 卡号校验与占用检查（2026-12-14 加：4,5 被人占了的教训）──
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

# ── 先检查输入，再建输出目录（README §4.3）
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓（先跑 05_p → 10 → 11）"
[ -f "$SRC_CKPT" ] || die "缺源权重 $SRC_CKPT"
[ -f "$MIG_CKPT" ] || die "缺迁移产物 $MIG_CKPT（先跑 13_gate_checks.sh，它会生成）"
[ -f "$CFG_SRC" ] || die "缺配置 $CFG_SRC"
[ -f "$DATA_LIST" ] || die "缺数据清单 $DATA_LIST"
for _f in 13_exp448_train.py 12_register_known_camera_model.py \
          11_known_camera_two_expert.py 10_migrate_stage1_p4_to_p8.py; do
    [ -f "$FS_DIR/$_f" ] || die "缺 $FS_DIR/$_f（media_code 仓不完整？push 前先确认已 commit）"
done
# 🔴 E5 级联入口（2026-12-15）：ENTRY=cascade 时 12b 注册器必须随仓到位
if [ "${HISI_B200_ENTRY:-}" = "cascade" ]; then
    [ -f "$FS_DIR/12b_register_cascade_model.py" ] \
        || die "缺 $FS_DIR/12b_register_cascade_model.py（ENTRY=cascade 需要）"
fi
# 🔴 E6 深度监督入口（2026-12-17）：ENTRY=depth 时 12d 注册器 + 数据侧补丁必须到位
if [ "${HISI_B200_ENTRY:-}" = "depth" ]; then
    [ -f "$FS_DIR/12d_register_depth_supervision_model.py" ] \
        || die "缺 $FS_DIR/12d_register_depth_supervision_model.py（ENTRY=depth 需要）"
    for _pair in "src/datasets/dynamic_dataset.py|[exp448-depth] E6 深度监督：仅 data.depth_mode=on|深度加载" \
                 "src/commands/train.py|[exp448-depth] E6 深度监督三键透传|深度透传" \
                 "src/datasets/dynamic_dataset.py|[exp448-depth-erosion2] E6 §3.2 第 4 条修订|单侧腐蚀" \
                 "src/datasets/dynamic_dataset.py|[exp448-window] E6 §3.3 退路|窗口可配置"; do
        _f="${_pair%%|*}"; _rest="${_pair#*|}"; _m="${_rest%%|*}"; _label="${_rest#*|}"
        grep -qF "$_m" "$REPO_2X/$_f" 2>/dev/null \
            || die "补丁未打：$_label（$_f）。重跑 11（2xplat_exp448_depth_supervision.patch）"
    done
fi
ok "输入齐"

# ── 补丁复核（13 号已验，这里再确认一次：补丁掉了会静默走偏）
for _pair in "src/model/model.py|\[stage1c\]|offset 布局" \
             "src/commands/train.py|exp448-stop|stop_steps" \
             "src/datasets/dynamic_dataset.py|exp448-v10|10 视角窗口" \
             "src/model/model.py|exp448-loadckpt|构造期不做 layout 转换"; do
    _f="${_pair%%|*}"; _rest="${_pair#*|}"; _m="${_rest%%|*}"; _label="${_rest#*|}"
    grep -q "$_m" "$REPO_2X/$_f" 2>/dev/null \
        || die "补丁未打：$_label（$_f）。重跑 11_fetch_repos_weights.sh"
done
if grep -qE '^\s+state_dict = self\._expand_gaussian_head\(state_dict\)\s*$' \
        "$REPO_2X/src/model/model.py"; then
    die "构造期仍调 _expand_gaussian_head —— 迁移产物会被静默损坏。重跑 11"
fi
ok "四个补丁在位"

# ── VGG19 权重（perceptual_loss_weight=0.2 的隐式依赖，11 号已预置）
MAT="$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat"
NO_PERC=0
# 2026-12-17：仓内缺失/不完整时，从 dataset/ 的手动副本自动复制（黄区直连 vlfeat.org 极慢）
if _m="$(hq_ensure_vgg19 "$REPO_2X")"; then
    MAT="$_m"
    ok "VGG19 权重在位 ($(( $(stat -c %s "$MAT") / 1024 / 1024 )) MiB)"
fi
if [ -f "$MAT" ]; then
    _msz=$(stat -c %s "$MAT" 2>/dev/null || echo 0)
    if [ "$_msz" -gt 100000000 ]; then
        ok "VGG19 权重在位 ($((_msz / 1024 / 1024)) MiB)"
    else
        die "$MAT 只有 $_msz 字节 —— 是坏文件，官方 loadmat 会报无关错误。重跑 11"
    fi
else
    bad "缺 $MAT"
    echo "     → perceptual_loss_weight=0.2 会让 LossComputer 构造期自己 wget vlfeat.org"
    echo "        （实测不通），失败不抛异常、只留坏文件，到 scipy.io.loadmat 才炸"
    echo "     → 处置二选一（都要贴回告诉我）："
    echo "        a) 把 548MB 的 .mat 放到 \$HISI_B200_STAGE_SRC 后重跑 05_p_stage.sh + 11"
    echo "        b) 设 HISI_B200_NO_PERCEPTUAL=1 —— **这是改配方**（官方是 0.2），报告必须写明"
    if [ "${HISI_B200_NO_PERCEPTUAL:-0}" = "1" ]; then
        warn "HISI_B200_NO_PERCEPTUAL=1 → perceptual_loss_weight 强制 0（**偏离官方配方**）"
        NO_PERC=1
    else
        die "VGG19 权重缺失（未设 HISI_B200_NO_PERCEPTUAL=1）"
    fi
fi

source "$SCRIPT_DIR/_conda.sh"
hq_conda_activate "$HISI_B200_CONDA_ENV" \
    || die "activate $HISI_B200_CONDA_ENV 失败（conda 前缀：$(hq_conda_prefix)）"
echo "  python    : $(python -V 2>&1) @ $(command -v python)"

# ════════════════════════════════════════════════════════════
echo
echo "## 1. 生成冒烟 yaml（源=实验配置，只改路径与步数）"
# ⚠️ 不手写 yaml：源配置已过 01g 的 58 项断言，改动越少越不容易漏。
mkdir -p "$LOG_DIR" "$DMON_DIR" "$(dirname "$YAML_OUT")" "$CKPT_DIR" || die "建输出目录失败"

# 🔴 与 15 号同款防护（2026-12-12 补）：冒烟 heredoc 不改 resume_ckpt/reset_training_state，
#   保持基线 `\"\"`/`true`。官方 `auto_resume_job` 是 `resume_ckpt or checkpoint_dir`，
#   `\"\"` 会 fallback 到 checkpoint_dir —— 冒烟 ckpt 目录若有第一轮产物，
#   会**误加载旧模型权重**（步数从 0 但 model 是旧冒烟末态，完全违背冒烟「从迁移产物起步」的本意）。
#   第一轮冒烟时目录空所以侥幸，第二轮重跑必踩。强制空目录，拒绝就换新 HISI_B200_OUT_DIR。
_smoke_old=$(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | wc -l)
if [ "${_smoke_old:-0}" -gt 0 ]; then
    echo "  ❌ 冒烟 ckpt 目录已有 $_smoke_old 个 .pt："
    ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | head -5 | sed 's/^/     /'
    die "resume_ckpt=\"\" 会 fallback 到 checkpoint_dir 误加载旧模型。请换新 HISI_B200_OUT_DIR（如 exp448_smoke_e1）或清空该目录"
fi
ok "冒烟 ckpt 目录为空（首次启动语义干净）"

python - "$CFG_SRC" "$YAML_OUT" "$DATA_LIST" "$MIG_CKPT" "$CKPT_DIR" "$STEPS" "$BATCH" \
          "${NO_PERC:-0}" "$LR" "$WARMUP" "$TARGET_SELECT" "$DEPTH_W" <<'PY' || die "生成冒烟 yaml 失败"
import re, sys

(src, dst, data_list, mig, ckpt, steps, batch,
 no_perc, lr, warmup, target_select, depth_w) = sys.argv[1:13]
txt = open(src, encoding="utf-8").read()

def setk(t, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*$", lambda m: m.group(1) + str(val), t)
    if n != 1:
        raise SystemExit(f"键 {key} 期望出现 1 次，实际 {n} 次 —— 源配置结构变了？")
    return new

# 路径三项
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
# class_name 必须是注册后的薄壳（13 号会打印这个值）
# 🔴 E5 级联入口开关（2026-12-15）：HISI_B200_ENTRY=cascade → CascadeTwoExpert
#   （12b 注册）；无 env 保持 KnownCameraTwoExpert（E3/E4 不变）。
#   与 13/15 号共用同一 env，两边必须一致。
_entry = _os.environ.get("HISI_B200_ENTRY", "")
_class_name = {
    "cascade": "src.commands.exp448_entry.CascadeTwoExpert",
    "depth":   "src.commands.exp448_entry.DepthSupervisedTwoExpert",   # E6（12d 注册）
}.get(_entry, "src.commands.exp448_entry.KnownCameraTwoExpert")
txt = setk(txt, "class_name", f'"{_class_name}"')
# 冒烟：stop_steps 压到 STEPS；**train_steps 保持 120000**
# ⚠️ train_steps 是 cosine horizon，改它会改 lr 曲线形状 → 与正式训练不可比
txt = setk(txt, "stop_steps", steps)
# batch：冒烟要探显存，允许覆盖
txt = setk(txt, "batch_size_per_gpu", f"[{batch}]")
if no_perc == "1":
    txt = setk(txt, "perceptual_loss_weight", "0.0")
# ── 第二轮对照实验 override（空 = 保持基线值，与 15 号同通道）──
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

open(dst, "w", encoding="utf-8", newline="\n").write(txt)
print(f"  ✅ 已写 {dst}")
print(f"     data_path          = {data_list}")
print(f"     mvp_weights_path   = {mig}")
print(f"     checkpoint_dir     = {ckpt}")
print(f"     class_name         = {_class_name}  (HISI_B200_ENTRY={_entry or '(空)'})")
print(f"     stop_steps         = {steps}   train_steps = 120000（cosine horizon 未改）")
print(f"     batch_size_per_gpu = [{batch}]")
if no_perc == "1":
    print("     perceptual_loss_weight = 0.0  ⚠️ 偏离官方 0.2")
if _overridden:
    print(f"     ⚠️ 第二轮 override: {', '.join(_overridden)}")
PY

# ── 生成后再跑一次断言（防 setk 把值写坏）
python "$FS_DIR/01g_check_exp448_2xplat_config.py" --config "$YAML_OUT" --quiet \
    || die "冒烟 yaml 未通过 58 项断言 —— setk 写坏了某项，别硬跑"

# ════════════════════════════════════════════════════════════
echo
echo "## 2. 显存采样器（dmon，5 秒一采）"
# nvidia-smi dmon 的 hbm 列是 MiB；只采我们用的卡
DMON_CSV="$DMON_DIR/smoke_$(date +%Y%m%d_%H%M).csv"
# 🔴 2026-12-11 实测「显存峰值 = 取不到」—— 原实现把 dmon 的 stderr 丢进 /dev/null，
#    失败时完全看不出原因。且 `-s um` 是按 H100 经验写的，**B200 的列可能不同**
#    （HBM3e 可能报 hbm 而非 fb），写死 $8 会取到非数字。
#
# 改为：① 错误落文件 ② 启动后自检表头 ③ **按表头动态定位显存列**（不写死列号）
#       ④ 失败时给出可手工执行的诊断命令，而不是只报「取不到」
DMON_ERR="$DMON_DIR/dmon_err_$(date +%Y%m%d_%H%M).txt"
# 🔴 2026-12-11 峰哥实测「显存峰值取不到 / 文件 0 字节」——本机已复现并定位根因：
#    **dmon 的 `-f` 是「进程结束才落盘」**。实测：
#      · `dmon -s um -d 5 -f X`（无 -c）跑 13 秒 → 文件始终 **0 字节**
#      · `dmon -s um -d 1 -c 20 -f X` → 前 8 秒 0 字节，**跑完才写出 22 行**
#    训练期间去读这个文件，永远是空的（不是自检时机问题）。
#
#    改用 `--query-gpu` 循环采样：**每条立即 append 落盘**，实测 3 秒就有 3 行。
#    输出格式 `index, MiB`（用 noheader,nounits，无表头纯数字，好解析）。
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    -i "$GPUS" > /dev/null 2>"$DMON_ERR"   # 先探一次，确认命令可用
if [ $? -ne 0 ]; then
    bad "nvidia-smi --query-gpu 不可用"
    sed 's/^/       /' "$DMON_ERR" 2>/dev/null | head -5
    DMON_OK=0
else
    (
      while :; do
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
          -i "$GPUS" >> "$DMON_CSV" 2>>"$DMON_ERR" || break
        sleep 5
      done
    ) &
    DMON_PID=$!
fi
echo "  dmon PID=$DMON_PID → $DMON_CSV"
sleep 6
# ── 自检：dmon 是否真活着 + 表头长什么样 ──
if ! kill -0 "$DMON_PID" 2>/dev/null; then
    bad "dmon 启动后立刻退出了（显存采样不可用）"
    echo "     stderr:"; sed 's/^/       /' "$DMON_ERR" 2>/dev/null | head -8
    echo "     → 手工诊断：nvidia-smi dmon -s um -c 1 2>&1 | head -6"
    echo "     → 若 dmon 不可用，14 号会改用训练日志里的 torch 显存统计（见汇总 §4）"
    DMON_OK=0
else
    DMON_OK=1
    echo "  dmon 表头:"
    grep '^#' "$DMON_CSV" 2>/dev/null | head -2 | sed 's/^/     /'
    _hdr=$(grep -m1 '^# *gpu' "$DMON_CSV" 2>/dev/null || true)
    [ -z "$_hdr" ] && warn "采样文件里没有表头行，显存列定位可能失败"
fi
# ⚠️ 退出时必须收掉采样器，否则会一直挂着
cleanup() {
    if [ -n "${DMON_PID:-}" ] && kill -0 "$DMON_PID" 2>/dev/null; then
        kill "$DMON_PID" 2>/dev/null || true
        echo "  (dmon 已停)"
    fi
}
trap cleanup EXIT INT TERM

# ════════════════════════════════════════════════════════════
echo
echo "## 3. 启动训练（$NPROC 卡 × batch $BATCH × $STEPS 步）"
LOG="$LOG_DIR/smoke_$(date +%Y%m%d_%H%M).log"
echo "  日志: $LOG"
echo "  CUDA_VISIBLE_DEVICES=$GPUS  nproc_per_node=$NPROC"
echo "  ⚠️ 官方 init_wandb_and_backup 会 dump config + 备份 src/utils/ 到 checkpoint_dir"

# 环境：钉 arch（gsplat 已编好，这里只是防 JIT 二次编译用错架构）
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.0}"
# ⚠️ 上行被阻断 → 必须 offline（13 号也会 setdefault，这里显式设，双保险）
export WANDB_MODE=offline
export WANDB_SILENT=true
export CUDA_VISIBLE_DEVICES="$GPUS"
# 官方 init_distributed 读 RANK/WORLD_SIZE/LOCAL_RANK（torchrun 提供）
# NCCL 调试：真出问题时有信息可看
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

_T0=$(date +%s)
# 13 号必须在仓根跑（官方按相对路径找 pretrained_weights/）；它自己会 chdir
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
echo "## 4. SMOKE 汇总（把这一段贴回来）"
hr
# ① 显存峰值：--query-gpu 的 memory.used（MiB）
# 🔴 2026-12-11 两次修正：
#   第一次：原 `dmon -s um -f` 解析错（空格分隔、末列是 ccpm、显存在 fb 第 8 列），
#           改成了按表头动态定位。
#   第二次（峰哥实测「取不到 / 0 字节」）：**dmon 的 -f 是进程结束才落盘**，
#           训练期间文件恒为 0 字节 → 改用 `--query-gpu` 循环采样（每条立即 append）。
#   现在格式是 `index, MiB`（noheader,nounits），无表头、逗号分隔。
#   每行一张卡的一次数值；峰值 = 所有行、所有卡的最大值。
GMEM=$(awk -F',' '
  NF < 2 { next }                               # 列不够
  { v=$2; gsub(/[ \t]/,"",v);                   # 去空格
    if (v ~ /^[0-9]+$/ && v+0>m) m=v+0 }
  END { if (m>0) print m }
' "$DMON_CSV" 2>/dev/null)

if [ -z "${GMEM:-}" ]; then
    bad "显存峰值**取不到**（dmon 采样失效）"
    echo "     采样文件: $DMON_CSV"
    if [ -f "$DMON_CSV" ]; then
        echo "     文件大小: $(stat -c %s "$DMON_CSV" 2>/dev/null) 字节，行数 $(wc -l < "$DMON_CSV" 2>/dev/null)"
        echo "     实际表头与首行:"
        head -4 "$DMON_CSV" 2>/dev/null | sed 's/^/       /'
    else
        echo "     ❌ 文件不存在 —— dmon 根本没写出东西"
    fi
    [ -s "$DMON_ERR" ] && { echo "     dmon stderr:"; sed 's/^/       /' "$DMON_ERR" | head -6; }
    echo "     → 手工诊断：nvidia-smi dmon -s um -c 1 2>&1 | head -6"
    echo "     → 换用法试：nvidia-smi --query-gpu=index,memory.used --format=csv -l 5"
    echo "     → 训练日志里若有 torch 显存统计会在 ① 之后单独列出"
else
    echo "  ① 显存峰值(dmon 显存列最大) = $GMEM MiB"
    awk -v m="$GMEM" 'BEGIN{printf "     ≈ %.1f GiB / 卡（192 GB 标称，HGX 实配约 180 GB）\n", m/1024}'
    awk -v m="$GMEM" 'BEGIN{
      if (m*2 < 175*1024) printf "     ✅ batch 翻倍预估 %.1f GiB < 175 GB，可试 HISI_B200_SMOKE_BATCH=2\n", m*2/1024
      else printf "     ⚠️ batch 翻倍预估 %.1f GiB ≥ 175 GB，**不要**加 batch\n", m*2/1024
    }'
fi
[ -n "${GMEM:-}" ] && awk -v m="$GMEM" 'BEGIN{printf "     ≈ %.1f GiB / 卡（192 GB 标称，HGX 实配约 180 GB）\n", m/1024}'

# ② s/step：官方 log_to_console 打 "Iter time: X.XXs"
# ①b 兜底：从训练日志里抓 torch 自己报的显存（若官方/补丁打了该统计）
#     🔴 2026-12-11 补实现：原脚本两处提示「改用训练日志里的 torch 显存统计（见 §4b）」
#     但**根本没有 §4b 段**——只承诺没实现（今天第三次「说了没做」）。
#     这里真正实现：有就列出来，没有就明说没有，不含糊。
_tm=$(grep -oiE '(max_memory_allocated|peak.*mem|memory.*GiB|cuda.*mem[^ ]*)[^,|]*' "$LOG" 2>/dev/null \
      | head -3 || true)
if [ -n "${_tm:-}" ]; then
    echo "  ①b 训练日志里的 torch 显存统计:"
    echo "$_tm" | sed 's/^/     /'
else
    echo "  ①b 训练日志里**没有** torch 显存统计（官方 2Xplat 不打这个，需靠上面的采样器）"
fi

echo "  ② s/step（官方打印 Iter time）:"
grep -oE 'Iter time: [0-9.]+s' "$LOG" 2>/dev/null | awk '{print $3}' | sed 's/s$//' \
  | sort -n | awk '{a[NR]=$1; s+=$1} END{
      if (NR==0) {print "     取不到（训练没跑到打印步数？）"; exit}
      printf "     样本 %d  最小 %.2f  中位 %.2f  最大 %.2f  均值 %.2f\n", NR, a[1], a[int((NR+1)/2)], a[NR], s/NR
      printf "     → 85K 步墙钟预估 ≈ %.1f h（按中位数，2 卡口径）\n", a[int((NR+1)/2)]*85000/3600
    }'

# ③ NaN / Inf / OOM
echo "  ③ 异常检查:"
_nan=$(grep -c 'NaN or Inf loss' "$LOG" 2>/dev/null || true)
_oom=$(grep -ci 'out of memory\|CUDA out of memory' "$LOG" 2>/dev/null || true)
_nk=$(grep -ci 'no kernel image\|invalid device function' "$LOG" 2>/dev/null || true)
echo "     NaN/Inf 跳步 = ${_nan:-0}   OOM = ${_oom:-0}   arch 不匹配 = ${_nk:-0}"
[ "${_nan:-0}" -gt 0 ] && warn "有 ${_nan:-0} 次 NaN/Inf 跳步（官方只跳步不报错，必须看）"
[ "${_oom:-0}" -gt 0 ] && bad "发生 OOM → batch=$BATCH 在本机不可行，见方案 §5.2（只能降 batch）"
[ "${_nk:-0}" -gt 0 ]  && bad "arch 不匹配 → gsplat 不是为 sm_100 编的，重跑 10（它钉 TORCH_CUDA_ARCH_LIST=10.0）"

# ④ loss / psnr 量级（诊断项，不作硬门）
echo "  ④ loss / psnr 轨迹（诊断，不作硬门）:"
grep -oE 'Forward step: *[0-9]+.*' "$LOG" 2>/dev/null | head -3 | sed 's/^/     /'
echo "     ..."
grep -oE 'Forward step: *[0-9]+.*' "$LOG" 2>/dev/null | tail -3 | sed 's/^/     /'
echo "     ⚠️ 结构变了（p4→p8、gpp4→64），首步 loss 量级本就不可预期，别当失败判据"

# ⑤ 权重加载确认（方案 §2.5：看逐键核验，不看步数）
echo "  ⑤ 权重加载确认:"
grep -E 'Loaded MVP appearance weights|Loaded 2Xplat checkpoint|exp448-loadckpt' "$LOG" 2>/dev/null \
    | head -3 | sed 's/^/     /' || echo "     （没看到加载日志 → 必须查）"
echo "     ⚠️ 步数从 0 起是**设计如此**（reset_training_state=true），不是加载失败"

# ⑥ 产物
echo "  ⑥ 产物:"
echo "     ckpt: $(ls -1 "$CKPT_DIR"/*.pt 2>/dev/null | wc -l) 个 → $CKPT_DIR"
echo "     日志: $LOG"
echo "     dmon: $DMON_CSV"
hr
if [ "$_RC" -ne 0 ]; then
    echo "❌ 训练退出码 $_RC ≠ 0 —— 贴回上面整段 + 日志尾部 50 行"
    exit "$_RC"
fi
echo "🎉 HISI_B200_SMOKE_DONE"
echo
echo "下一步（先看上面 ①② 再决定）："
echo "  · 显存有余（峰值 < 60% 卡容量）→ HISI_B200_SMOKE_BATCH=2 再跑一遍本脚本对比"
echo "  · 数字满意 → bash yellow_hisi_b200/15_formal_85k.sh"
echo "  · ⚠️ 报告必须写明「有效 batch = $((NPROC * BATCH))，官方为 64（8 卡 × [4,2,1,1]）」"

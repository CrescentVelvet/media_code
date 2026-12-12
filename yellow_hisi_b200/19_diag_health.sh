#!/usr/bin/env bash
# 19_diag_health.sh —— 黄区 B200：阶段 0 诊断薄壳（判定 R1/R2/R3 → 建议 E1/E2/E3）
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 与 13/14/15 号同款：脚本内部自己 source _paths.sh + _conda.sh，
# **不需要手动 source**（2026-12-12 峰哥踩坑后定：手动 python 命令
# 漏 source _paths.sh 导致 CODE_ROOT/MODEL_DIR/DATA_LIST 为空，三连报错）。
# 薄壳只做黄区特化：定位第一轮产物、激活 env、把报告落到 DIAG_DIR。
# 诊断主体 finesplat/71_diag_gaussian_health.py 无黄区专属内容，留在算法目录。
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   bash yellow_hisi_b200/19_diag_health.sh        # 全部默认（第一轮 4gpu_b2）
#
#   变量（都可 export 覆盖）：
#     HISI_B200_DIAG_DIR       被诊断的训练输出目录（默认 exp448/4gpu_b2）
#     HISI_B200_DIAG_CKPT_DIR  ckpt 目录（默认 $DIAG_DIR/ckpt_formal）
#     HISI_B200_DIAG_CONFIG    正式 yaml（默认 $DIAG_DIR/yaml/exp448_formal_4gpu_b2.yaml）
#     HISI_B200_DIAG_LOG       训练日志（默认在 $DIAG_DIR 下自动找最新 .log；
#                              找不到段 1 跳过，段 3 照常跑，不阻断）
#     HISI_B200_DIAG_REPO      2Xplat 仓（默认 $HISI_B200_CODE_ROOT/2Xplat）
#     HISI_B200_DIAG_CKPTS     要诊断的档位步数（逗号分隔；空=全部档位）
#     HISI_B200_DIAG_SCENES    前向诊断场景数（默认 2）
#     HISI_B200_DIAG_OUT       报告 json（默认 $DIAG_DIR/diag_report_<时间戳>.json）
#     GPU                      选卡（段 3 前向要 GPU；默认沿用当前可见卡）
#     HISI_B200_DATA_LIST      数据清单（_paths.sh 默认，13 号同款）
set -o pipefail
# ⚠️ 不要 set -e / set -u：conda activate 的钩子会引用未定义变量导致静默退出。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
FS_DIR="$MC_DIR/finesplat"

# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_conda.sh"

die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }
ok()  { echo "  ✅ $*"; }
warn(){ echo "  ⚠️  $*"; }
hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }

echo "════════════════════════════════════════════════════════════"
echo "  19_diag_health.sh —— 阶段 0 诊断（判定 R1/R2/R3）"
echo "  git HEAD: $(git -C "$MC_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "════════════════════════════════════════════════════════════"

# ── 1. 参数 ───────────────────────────────────────────────────
DIAG_DIR="${HISI_B200_DIAG_DIR:-$HISI_B200_MODEL_DIR/exp448/4gpu_b2}"
CKPT_DIR="${HISI_B200_DIAG_CKPT_DIR:-$DIAG_DIR/ckpt_formal}"
CONFIG="${HISI_B200_DIAG_CONFIG:-$DIAG_DIR/yaml/exp448_formal_4gpu_b2.yaml}"
REPO="${HISI_B200_DIAG_REPO:-$HISI_B200_CODE_ROOT/2Xplat}"
LOG="${HISI_B200_DIAG_LOG:-}"
SCENES="${HISI_B200_DIAG_SCENES:-2}"
CKPTS="${HISI_B200_DIAG_CKPTS:-}"
OUT="${HISI_B200_DIAG_OUT:-$DIAG_DIR/diag_report_$(date +%Y%m%d_%H%M).json}"

echo "## 1. 参数核对"
echo "  DIAG_DIR : $DIAG_DIR（被诊断的训练输出）"
echo "  ckpt-dir : $CKPT_DIR"
echo "  config   : $CONFIG"
echo "  repo     : $REPO"
echo "  data-list: $HISI_B200_DATA_LIST"
echo "  scenes   : $SCENES   ckpts: ${CKPTS:-全部档位}"

[ -d "$REPO" ] || die "2Xplat 仓不存在: $REPO"
[ -d "$CKPT_DIR" ] || die "ckpt 目录不存在: $CKPT_DIR（第一轮还没产出 ckpt？）"
ls "$CKPT_DIR"/*.pt >/dev/null 2>&1 || die "ckpt 目录没有 .pt: $CKPT_DIR"
[ -f "$CONFIG" ] || die "config 不存在: $CONFIG"
[ -f "$HISI_B200_DATA_LIST" ] || die "data_list 不存在: $HISI_B200_DATA_LIST（先跑 07 号）"

# 日志：显式指定优先；否则在 DIAG_DIR 内自动找最新（maxdepth 3 兜住 logs/ 子目录）。
# ⚠️ 限定在 DIAG_DIR 内找——不跨目录，避免第二轮训练启动后误拿第二轮日志污染诊断。
if [ -z "$LOG" ]; then
    LOG=$(find "$DIAG_DIR" -maxdepth 3 -name '*.log' -printf '%T@ %p\n' 2>/dev/null \
          | sort -rn | head -1 | cut -d' ' -f2-)
    if [ -n "$LOG" ]; then
        echo "  log      : $LOG（自动选中最新）"
    else
        warn "$DIAG_DIR 下没找到 .log —— 段 1 日志分析跳过，段 3 ckpt 前向照常跑"
    fi
else
    echo "  log      : $LOG（显式指定）"
    [ -f "$LOG" ] || die "显式指定的日志不存在: $LOG"
fi

# wandb（可选，段 2）：DIAG_DIR 内自动探测，找不到传空（段 2 标注不可得，不阻断）
WANDB_DIR=""
_cand=$(find "$DIAG_DIR" -maxdepth 3 -type d -name 'wandb' 2>/dev/null | head -1)
[ -n "$_cand" ] && WANDB_DIR="$_cand" && echo "  wandb    : $WANDB_DIR（自动探测）"
[ -z "$WANDB_DIR" ] && echo "  wandb    : 未找到（段 2 标注不可得，R1 用段 1 兜底）"

# GPU 选卡（段 3 前向要 GPU）
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU" \
    && echo "  GPU      : $GPU（CUDA_VISIBLE_DEVICES）"

# ── 2. env ────────────────────────────────────────────────────
echo
echo "## 2. env"
if ! hq_conda_activate "$HISI_B200_CONDA_ENV"; then
    die "activate $HISI_B200_CONDA_ENV 失败（先确认 conda env list）"
fi
ok "env: $HISI_B200_CONDA_ENV → $(command -v python)"

# ── 3. 诊断 ───────────────────────────────────────────────────
echo
hr
echo "## 3. 诊断（71 号，判定 R1/R2/R3）"
_ARGS=(--repo "$REPO" --ckpt-dir "$CKPT_DIR" --config "$CONFIG"
       --data-list "$HISI_B200_DATA_LIST" --out "$OUT"
       --scenes "$SCENES" --device cuda)
[ -n "$LOG" ] && _ARGS+=(--log "$LOG")
[ -n "$WANDB_DIR" ] && _ARGS+=(--wandb-dir "$WANDB_DIR")
[ -n "$CKPTS" ] && _ARGS+=(--ckpts "$CKPTS")
python "$FS_DIR/71_diag_gaussian_health.py" "${_ARGS[@]}" \
    || die "诊断失败（见上面输出）"

# ── 4. 汇总 ───────────────────────────────────────────────────
echo
hr
echo "## DIAG 汇总（把这一段贴回来）"
hr
[ -f "$OUT" ] && echo "  报告: $OUT  ($(stat -c %s "$OUT" 2>/dev/null) 字节)" \
              || echo "  ❌ 报告没生成: $OUT"
echo "  ⚠️ 阈值是推导值（--depth-drop 0.7 / --scale-half 0.5 等），"
echo "     可按实测校准后重跑（变量覆盖即可，不用改脚本）"
echo
echo "🎉 Done."

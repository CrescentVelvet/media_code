#!/usr/bin/env bash
# 16_plot_curve.sh —— 黄区 B200：对 14/15 号的训练日志画 loss/psnr 曲线。
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 为什么是薄壳（而不是把 py 搬进来）
# ════════════════════════════════════════════════════════════════
#   按 AGENTS.md §「机器目录 vs 算法目录」：
#     · 通用脚本 → 各自算法目录（`finesplat/`），跨机可跑
#     · 只在这台机器上跑的 → `yellow_hisi_b200/`
#   `finesplat/16_plot_train_curve.py` **没有任何黄区专属内容**
#   （无 /srv 路径、无 HISI_* 变量、不碰 GPU），纯粹「读日志 → 出图」，
#   本机 WSL / 蓝区 H100 都能用 → **留在 finesplat/**，是通用工具。
#   本文件只做黄区特化：定位日志、激活 env、把图落到 OUT_DIR。
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   # 画 15 号正式训练（自动找最新日志）
#   bash yellow_hisi_b200/16_plot_curve.sh
#
#   # 画 14 号冒烟
#   PLOT_TARGET=smoke bash yellow_hisi_b200/16_plot_curve.sh
#
#   # 指定日志
#   PLOT_LOG=/path/to/xxx.log bash yellow_hisi_b200/16_plot_curve.sh
#
#   变量（都可 export 覆盖）：
#     PLOT_TARGET       formal（默认）| smoke
#     PLOT_LOG          直接指定日志路径（优先于 PLOT_TARGET）
#     PLOT_STEP_WINDOW  按真实步数分箱（默认 1000，推荐；0=按记录数）
#     HISI_B200_OUT_DIR 与 14/15 号同一个变量，指定则直接用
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
hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }

echo "════════════════════════════════════════════════════════════"
echo "  16_plot_curve.sh —— 训练曲线绘图"
echo "  git HEAD: $(git -C "$MC_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "════════════════════════════════════════════════════════════"

# ── 1. 定位日志 ────────────────────────────────────────────────
PLOT_TARGET="${PLOT_TARGET:-formal}"
PLOT_LOG="${PLOT_LOG:-}"

if [ -n "$PLOT_LOG" ]; then
    echo "  日志来源  : PLOT_LOG 显式指定"
elif [ "$PLOT_TARGET" = "smoke" ]; then
    OUT_DIR="${HISI_B200_OUT_DIR:-$HISI_B200_MODEL_DIR/exp448_smoke}"
    LOG_DIR="$OUT_DIR/logs"
    echo "  日志来源  : 14 号冒烟（$LOG_DIR）"
elif [ "$PLOT_TARGET" = "formal" ]; then
    # 15 号的 OUT_DIR 取决于 NPROC/BATCH（见 15 号第 99-102 行），
    # 这里不猜具体子目录，直接在 exp448/ 下找最新的 formal_*.log。
    OUT_DIR="${HISI_B200_OUT_DIR:-$HISI_B200_MODEL_DIR/exp448}"
    LOG_DIR="$OUT_DIR/logs"
    echo "  日志来源  : 15 号正式（$LOG_DIR，含各 gpu_bN 子目录的兜底搜索）"
else
    die "PLOT_TARGET=$PLOT_TARGET 无效（只能是 formal 或 smoke）"
fi

if [ -z "$PLOT_LOG" ]; then
    [ -d "$OUT_DIR" ] || die "输出根不存在: $OUT_DIR（14/15 号还没跑过？）"
    # ⚠️ 15 号的日志在 `exp448/<N>gpu_b<B>/logs/`（多一层子目录，见 15 号第 99-106 行），
    #    所以这里用 maxdepth 4 兜住 `logs/*.log` 与 `*/logs/*.log` 两种布局。
    PLOT_LOG=$(find "$OUT_DIR" -maxdepth 4 -name '*.log' -printf '%T@ %p\n' 2>/dev/null \
               | sort -rn | head -1 | cut -d' ' -f2-)
    [ -n "$PLOT_LOG" ] || die "$OUT_DIR 下没找到 .log（maxdepth 4）"
    echo "  选中日志  : $PLOT_LOG（最新的一个）"
fi
[ -f "$PLOT_LOG" ] || die "日志不存在: $PLOT_LOG"

# ── 2. env（需要 matplotlib）────────────────────────────────────
# 绘图不碰 GPU，但需要 finesplat env 里的 matplotlib。
if ! hq_conda_activate "$HISI_B200_CONDA_ENV"; then
    die "activate $HISI_B200_CONDA_ENV 失败（先确认 conda env list）"
fi
ok "env: $HISI_B200_CONDA_ENV → $(command -v python)"

if ! python -c "import matplotlib" 2>/dev/null; then
    echo "  ⚠️  $HISI_B200_CONDA_ENV 缺 matplotlib"
    echo "     → pip install matplotlib   或   conda install -c conda-forge matplotlib"
    die "缺 matplotlib，无法画图"
fi
ok "matplotlib $(python -c 'import matplotlib;print(matplotlib.__version__)' 2>/dev/null)"

# ── 3. 画图 ────────────────────────────────────────────────────
echo
hr
PLOT_STEP_WINDOW="${PLOT_STEP_WINDOW:-1000}"
PLOT_OUT="$OUT_DIR/curve_$(basename "$PLOT_LOG" .log).png"
PLOT_CSV="$OUT_DIR/curve_$(basename "$PLOT_LOG" .log).csv"

echo "## 绘图"
echo "  日志     : $PLOT_LOG"
echo "  分箱     : step-window=$PLOT_STEP_WINDOW（>0 按真实步数，推荐）"
echo "  输出 png : $PLOT_OUT"
echo "  输出 csv : $PLOT_CSV"
echo

python "$FS_DIR/16_plot_train_curve.py" "$PLOT_LOG" \
    --out "$PLOT_OUT" --csv "$PLOT_CSV" --step-window "$PLOT_STEP_WINDOW" \
    || die "绘图失败（见上面输出）"

# ── 4. 汇总 ────────────────────────────────────────────────────
echo
hr
echo "## PLOT 汇总（把这一段贴回来）"
hr
if [ -f "$PLOT_OUT" ]; then
    echo "  曲线图 : $PLOT_OUT  ($(stat -c %s "$PLOT_OUT" 2>/dev/null) 字节)"
else
    echo "  ❌ 曲线图没生成：$PLOT_OUT"
fi
[ -f "$PLOT_CSV" ] && echo "  指标表 : $PLOT_CSV  ($(wc -l < "$PLOT_CSV" 2>/dev/null) 行)"
echo
echo "  ⚠️ 图在黄区本地，AI 看不到。要看图请："
echo "     · 用 codeagent（黄区本地 AI）描述，或"
echo "     · 把 png 想办法弄出来（黄区上行被阻断，可能需要走审批）"
echo "  ⚠️ 判读提醒："
echo "     · 首步 loss 量级本就不可预期（p4→p8、gpp4→64 结构变了），别当失败判据"
echo "     · loss 降但 psnr 不升 = 过拟合或 lr 太高"
echo "     · s/step 首条偏大（含编译/预热），看均值或中位数"
echo
echo "🎉 Done."

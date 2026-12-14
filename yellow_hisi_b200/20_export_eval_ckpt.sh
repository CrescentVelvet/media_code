#!/usr/bin/env bash
# 20_export_eval_ckpt.sh —— 黄区 B200：把 80K（及可选对照点）的训练 ckpt 导出成
#                          **仅评测用**的瘦身 pt（只留 EMA），方便下载回本机评测。
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 为什么需要（峰哥 2026-12-14 要求）
# ════════════════════════════════════════════════════════════════
#   训练 ckpt 每个 5.0 GB（model 1.60 + ema 1.60 + optimizer 1.93），
#   下载回本机评测太慢。只留 EMA 后 **1.43~1.54 GB（3.25×）**。
#
#   **评测口径零影响**（已回原文核实）：
#     · `finesplat/70_eval_abc_dl3dv.py:481` 是 `sd = ck.get("ema", ck.get("model", ck))`
#       —— 本来就优先读 ema，导出 pt 读到的 state_dict 与原 ckpt **逐字节相同**。
#     · 官方 `model.py:1265` 的 `load_ckpt` 同样只读 `checkpoint["ema"]`。
#   所以这不是近似、不是有损，是**完全等价**。
#
# ════════════════════════════════════════════════════════════════
# 红线（峰哥 2026-12-14 明确要求，脚本里已硬编码保护）
# ════════════════════════════════════════════════════════════════
#   1. **原始 pt 不删、不改、不覆盖** —— 77 号只读源文件，且拒绝「输出目录 == 源目录」。
#   2. **不做 fp16 / 量化** —— 任何精度改动都会让本地评测与服务器不可比。
#   3. 导出 pt **不能续训**（缺 optimizer）；续训仍用 ckpt_formal 里的原始 ckpt。
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   # 默认：只导 80K（主点）
#   bash yellow_hisi_b200/20_export_eval_ckpt.sh
#
#   # 顺带导对照点（5K/10K/40K，做内插视角/收敛分析用）
#   EXPORT_STEPS=5000,10000,40000,80000 bash yellow_hisi_b200/20_export_eval_ckpt.sh
#
#   # 换轮次目录（默认跟随 17 号的 E3 目录 4gpu_b2_e3）
#   EXPORT_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2/ckpt_formal \
#     bash yellow_hisi_b200/20_export_eval_ckpt.sh
#
#   变量：
#     EXPORT_STEPS      要导的步数，逗号分隔（默认 "80000"）
#     EXPORT_CKPT_DIR   源 ckpt 目录（默认 $HISI_B200_MODEL_DIR/exp448/4gpu_b2_e3/ckpt_formal）
#     EXPORT_OUT_DIR    输出目录（默认 <源目录的父目录>/ckpt_eval；**不得等于源目录**）
#     EXPORT_FORCE      1 = 覆盖已存在的导出文件（默认 0 跳过）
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
echo "  📦 20_export_eval_ckpt.sh —— 导出仅评测用 pt（只留 EMA）"
echo "  🔖 git HEAD: $(git -C "$MC_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "════════════════════════════════════════════════════════════"

# ── 1. 源目录（与 17 号的默认保持一致：E3 = 4gpu_b2_e3）──────────
# 🔴 2026-12-14：17 号默认已切到 E3（第二轮），本脚本跟随；
#    要导第一轮请显式给 EXPORT_CKPT_DIR（多轮并存时裸跑容易导错对象）。
if [ -n "${EXPORT_CKPT_DIR:-}" ]; then
    SRC_DIR="$EXPORT_CKPT_DIR"
    _SRC_WHY="显式 EXPORT_CKPT_DIR"
else
    SRC_DIR="$HISI_B200_MODEL_DIR/exp448/4gpu_b2_e3/ckpt_formal"
    _SRC_WHY="默认 E3（第二轮）；第一轮请设 EXPORT_CKPT_DIR=…/4gpu_b2/ckpt_formal"
fi
echo "  📂 源目录 : $SRC_DIR"
echo "     （$_SRC_WHY）"
[ -d "$SRC_DIR" ] || die "源目录不存在: $SRC_DIR
   → 多轮并存时默认只指 E3；第一轮用：
     EXPORT_CKPT_DIR=\$HISI_B200_MODEL_DIR/exp448/4gpu_b2/ckpt_formal \\
       bash yellow_hisi_b200/20_export_eval_ckpt.sh"

# 多轮并存时列出全部候选，避免静默导错对象（与 17 号同款防护）
_cands=$(find "$HISI_B200_MODEL_DIR/exp448" -maxdepth 2 -name ckpt_formal -type d 2>/dev/null | sort)
_n_cand=$(printf '%s\n' "$_cands" | grep -c . || true)
if [ "$_n_cand" -gt 1 ]; then
    warn "exp448 下有 $_n_cand 个 ckpt_formal 目录（多轮并存），本次只导上面那一个："
    printf '%s\n' "$_cands" | sed 's/^/       /'
fi

# ── 2. 步数与输出目录 ───────────────────────────────────────────
STEPS="${EXPORT_STEPS:-80000}"
OUT_DIR="${EXPORT_OUT_DIR:-$(dirname "$SRC_DIR")/ckpt_eval}"
echo "  🎯 步数   : $STEPS"
echo "  💾 输出   : $OUT_DIR"

# 🔴 红线硬保护：输出目录绝不能是源目录（否则会覆盖原始 ckpt）
if [ "$(cd "$SRC_DIR" 2>/dev/null && pwd)" = "$(cd "$OUT_DIR" 2>/dev/null && pwd 2>/dev/null || echo "$OUT_DIR")" ]; then
    die "输出目录不能等于源目录（会覆盖原始 ckpt）: $OUT_DIR"
fi

# ── 3. 磁盘空间 ────────────────────────────────────────────────
_n_want=$(printf '%s' "$STEPS" | tr ',' '\n' | grep -c . || true)
_avail=$(df -P "$SRC_DIR" 2>/dev/null | awk 'NR==2{print $4}')
echo "  💿 磁盘   : 可用 $([ -n "$_avail" ] && echo "$((_avail / 1024 / 1024)) GB" || echo '?')"
echo "     本次约产出 $_n_want × 1.5 GB ≈ $((_n_want * 15 / 10)) GB（只增不删）"
echo "     ⚠️ 本脚本**不删任何原始 ckpt**（红线）"

# ── 4. env ─────────────────────────────────────────────────────
if ! hq_conda_activate "$HISI_B200_CONDA_ENV"; then
    die "activate $HISI_B200_CONDA_ENV 失败（先 conda env list 确认）"
fi
ok "env: $HISI_B200_CONDA_ENV → $(command -v python)"
python -c 'import torch' 2>/dev/null || die "env 里没有 torch"

# ── 5. 导出 ────────────────────────────────────────────────────
echo
hr
echo "## 🚀 开始导出（原始 pt 只读不改）"
hr
echo

_ARGS=(--ckpt-dir "$SRC_DIR" --steps "$STEPS" --out-dir "$OUT_DIR")
[ "${EXPORT_FORCE:-0}" = "1" ] && _ARGS+=(--force)

python "$FS_DIR/77_export_eval_ckpt.py" "${_ARGS[@]}" || die "77 号导出失败（见上面输出）"

# ── 6. 汇总 ────────────────────────────────────────────────────
echo
hr
echo "## 📊 汇总（把这一段贴回来）"
hr
_n_out=$(find "$OUT_DIR" -maxdepth 1 -name 'ckpt_*.pt' 2>/dev/null | wc -l)
_sz_out=$(du -sh "$OUT_DIR" 2>/dev/null | cut -f1)
echo "  💾 导出目录 : $OUT_DIR"
echo "  📦 文件数   : $_n_out 个  合计 ${_sz_out:-?}"
echo
echo "  ⚠️ 下载与使用须知："
echo "     · 导出 pt 与原 ckpt 的 ema **逐字节相同**（77 号已逐键 torch.equal 校验）"
echo "     · 70/71/72/73 号可直接吃（都优先读 ema），评测数字与服务器一致"
echo "     · **不能续训**（缺 optimizer）；续训仍用 $SRC_DIR 的原始 ckpt"
echo "     · 原始 ckpt 一个没动、没删"
echo
echo "🎉 Done."

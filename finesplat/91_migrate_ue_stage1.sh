#!/usr/bin/env bash
# 91_migrate_ue_stage1.sh — 阶段 0-e：把官方 stage1_224res.pt 迁成 p8/gpp64 起点权重。
#
# 方案：finesplat/ADAPT_UE_PORTRAIT_448.md §9.1 的 0-e（唯一入口）。
#
# ## 它只做三件事
#
#   1. 校验源权重（大小 + 可加载），不符就**停**，不猜；
#   2. 调 `10_migrate_stage1_p4_to_p8.py` 做迁移（纯 CPU）；
#   3. 调 `10 --verify` 做「与源重算期望值逐位相等」的核验。
#
# 不训练、不评测、不碰显卡。跑完只多一个 .pt 文件。
#
# ## 为什么必须核验而不是看"没报错"
#
# `10` 号头注释记录的两种静默失败：
#   · 高斯头若误除以 16 → 4 个高斯深度都变 1/16，**几何全错且不报错**；
#   · tokenizer 若用 repeat_interleave 而非 tile → 形状一样、数值不同，**不报错**。
# 所以 `--verify` 必须带 `--src`（与源重算值逐位比），只查形状会放过这两种。
#
# ## 幂等与覆盖
#
# 目标已存在时：sha256 与本次「重算的期望值」一致 → 跳过；不一致 → **报错退出**，
# 不静默覆盖（`10` 的产物是可复现的确定性结果，不一致说明源变了或产物被改过）。
# 确实要重做：`FORCE=1 bash finesplat/91_migrate_ue_stage1.sh`
#
# ## 用法
#
#   # 蓝区服务器（默认路径就是 §9.1 记录的那份）
#   bash finesplat/91_migrate_ue_stage1.sh
#
#   # 换源/换落点
#   SRC=/path/stage1_224res.pt DST=/path/out.pt bash finesplat/91_migrate_ue_stage1.sh
#
#   # 只核验已存在的产物（不重算）
#   VERIFY_ONLY=1 bash finesplat/91_migrate_ue_stage1.sh
# ==============================================================================
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

# ── 路径（蓝区默认，全部可覆盖）────────────────────────────────────────────
BLUE_MODEL_DIR="${BLUE_MODEL_DIR:-/data/00950754/model/finesplat/train}"
SRC="${SRC:-$BLUE_MODEL_DIR/stage1_224res.pt}"
DST="${DST:-$BLUE_MODEL_DIR/stage1_448_p8_gpp64_ue.pt}"

# §9.1 的 0-e 记录的实测大小（2026-12-01 落盘）。不符就停：说明源不是那一份。
EXPECT_SRC_BYTES="${EXPECT_SRC_BYTES:-6153204103}"
ALLOW_SIZE_MISMATCH="${ALLOW_SIZE_MISMATCH:-0}"
FORCE="${FORCE:-0}"
VERIFY_ONLY="${VERIFY_ONLY:-0}"

MIG="$SCRIPT_DIR/10_migrate_stage1_p4_to_p8.py"

echo "🚀 [91] 阶段 0-e：Stage-1 起点权重迁移（p4/gpp4 → p8/gpp64）"
echo "  📥 源   : $SRC"
echo "  💾 目标 : $DST"
echo "  🐍 env  : $CONDA_ENV"
echo "  🔧 模式 : $([ "$VERIFY_ONLY" = "1" ] && echo '只核验' || echo '迁移 + 核验')"

# ── 前置检查 ────────────────────────────────────────────────────────────────
[ -f "$MIG" ] || { echo "❌ 缺迁移脚本: $MIG" >&2; exit 1; }
[ -f "$SRC" ] || { echo "❌ 源权重不存在: $SRC" >&2
    echo "   → 蓝区应为 $BLUE_MODEL_DIR/stage1_224res.pt（§9.1 已记录 6,153,204,103 B）" >&2
    echo "   → 若落点不同：SRC=/your/path bash finesplat/91_migrate_ue_stage1.sh" >&2
    exit 1; }

SRC_BYTES=$(stat -c %s "$SRC" 2>/dev/null || stat -f %z "$SRC" 2>/dev/null)
if [ -z "$SRC_BYTES" ]; then
    echo "❌ 取不到源文件大小: $SRC" >&2; exit 1
fi
echo "  📏 源大小: $SRC_BYTES B"
if [ "$SRC_BYTES" != "$EXPECT_SRC_BYTES" ]; then
    if [ "$ALLOW_SIZE_MISMATCH" = "1" ]; then
        echo "  ⚠️  大小与 §9.1 记录不符（期望 $EXPECT_SRC_BYTES），已按 ALLOW_SIZE_MISMATCH=1 继续"
    else
        echo "❌ 源大小与 §9.1 记录的 $EXPECT_SRC_BYTES B 不符（实得 $SRC_BYTES）" >&2
        echo "   这不是同一份 stage1_224res.pt。确认无误请加 ALLOW_SIZE_MISMATCH=1" >&2
        exit 1
    fi
fi

_sha256() {  # $1 = path；全量算，不给 partial（memory 记的筋：partial 查不出中间块损坏）
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

# ── 只核验模式 ──────────────────────────────────────────────────────────────
if [ "$VERIFY_ONLY" = "1" ]; then
    [ -f "$DST" ] || { echo "❌ VERIFY_ONLY=1 但产物不存在: $DST" >&2; exit 1; }
    echo
    echo "🔍 只核验（不重算）"
    python "$MIG" --verify "$DST" --verify-src "$SRC"
    RC=$?
    if [ $RC -ne 0 ]; then echo "❌ 核验失败 rc=$RC" >&2; exit $RC; fi
    echo "  sha256: $(_sha256 "$DST")"
    echo "🎉 产物核验通过"
    exit 0
fi

# ── 已存在时的幂等判定 ──────────────────────────────────────────────────────
# 判据不是"文件存在即完成"（memory 记过：55_eval_local_31 因此把失败报告当完成），
# 而是"存在 且 通过 --verify 且 sha256 与本次重算一致"。--verify 内部会与源重算比对，
# 已足够；sha256 只用于告诉用户产物指纹。
if [ -f "$DST" ] && [ "$FORCE" != "1" ]; then
    echo
    echo "⏭  目标已存在，先核验再决定是否跳过：$DST"
    if python "$MIG" --verify "$DST" --verify-src "$SRC" >/tmp/_91_verify.log 2>&1; then
        grep -E "逐位相等|齐全|形状与源一致|核验通过" /tmp/_91_verify.log | sed 's/^/    /'
        echo "  sha256: $(_sha256 "$DST")"
        echo "🎉 已存在且核验通过，跳过迁移（要重做：FORCE=1）"
        exit 0
    fi
    echo "  ⚠️  已存在的产物核验未通过，日志末 15 行：" >&2
    tail -15 /tmp/_91_verify.log | sed 's/^/    /' >&2
    echo "❌ 已存在但不合格。确认要覆盖请加 FORCE=1" >&2
    exit 1
fi

# ── 迁移 ────────────────────────────────────────────────────────────────────
echo
echo "🔄 迁移中（纯 CPU，~10 min 量级；6.1 GB 读 + 写）"
T0=$(date +%s)
python "$MIG" --src "$SRC" --dst "$DST"
RC=$?
T1=$(date +%s)

if [ $RC -ne 0 ]; then
    echo "❌ 迁移失败 rc=$RC（用时 $((T1-T0))s）" >&2
    exit $RC
fi
[ -f "$DST" ] || { echo "❌ 迁移返回成功但产物不存在: $DST" >&2; exit 1; }
echo "  ⏱  用时 $((T1-T0))s"

# ── 迁移后核验（硬门）──────────────────────────────────────────────────────
echo
echo "🔍 迁移后核验（与源重算期望值逐位比）"
python "$MIG" --verify "$DST" --verify-src "$SRC"
RC=$?
if [ $RC -ne 0 ]; then
    echo "❌ 核验未通过 rc=$RC —— 产物不可用于训练，不要往下走" >&2
    exit $RC
fi

# ── 汇总 ────────────────────────────────────────────────────────────────────
DST_BYTES=$(stat -c %s "$DST" 2>/dev/null || stat -f %z "$DST" 2>/dev/null)
echo
echo "=== 0-e 汇总 ==="
echo "  ✅ 源     : $SRC ($SRC_BYTES B)"
echo "  ✅ 产物   : $DST ($DST_BYTES B)"
echo "  ✅ sha256 : $(_sha256 "$DST")"
echo "  ⚠️  这是**有损迁移**：64 个高斯里只有 16 种独立取值，tokenizer 4 子块共享权重。"
echo "      → 损失量由 92 号（0-f Step-0 对齐）实测，不是靠估计。"
echo
echo "  下一步: python finesplat/92_ue_step0_align.py --dry-check"
echo "          （先 CPU 验四臂都能建出来+装入权重，再上卡）"
echo "  若 92 号报「高斯头在装入过程中被改写了」→ 补布局标记后重跑："
echo "          python finesplat/93_fix_image_offset_marker.py --ckpt $DST --apply"
echo "🎉 Done."

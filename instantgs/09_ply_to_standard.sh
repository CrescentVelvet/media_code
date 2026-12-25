#!/usr/bin/env bash
# instantgs/09_ply_to_standard.sh — 批量把 InstantGS 私有 PLY 转成标准 3DGS PLY
#
# 为什么（2026-12-25 峰哥实测）：InstantGS 导出的 PLY 不是标准 3DGS 格式，
# SuperSplat 打开是彩色雪花。差异：
#   f_rest_0..44  是 char(int8 量化码)，标准是 float
#   多一个 f_rest_exponent element（每 32 个高斯一块的 SH 块指数），标准没有
# SuperSplat 按 float 读 char → 字节错位 → 颜色/协方差全乱。
# 细节与反量化公式见 09_ply_to_standard.py 文件头（已回官方源码核对）。
#
# 用法：
#   bash instantgs/09_ply_to_standard.sh hisi/case1_nopose_recentered
#   bash instantgs/09_ply_to_standard.sh all      # 全部（每个约 2.3x 原大小）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

WHAT="${1:?用法: bash 09_ply_to_standard.sh <scene|all>}"

conv() {
    local md="$INSTANTGS_RESULTS_DIR/$1"
    [ -d "$md" ] || { echo "  ⚠️ 跳过（不存在）: $1"; return 0; }
    # 幂等：已转过就跳过
    if ls "$md"/point_cloud/iteration_*/point_cloud_standard.ply >/dev/null 2>&1; then
        echo "  ⏭️  已转换，跳过: $1"
        return 0
    fi
    python "$SCRIPT_DIR/09_ply_to_standard.py" --model_dir "$md" 2>&1 | sed 's/^/     /'
}

echo "=============================================================="
echo " InstantGS 私有 PLY → 标准 3DGS PLY"
echo " 源: $INSTANTGS_RESULTS_DIR"
echo "=============================================================="

if [ "$WHAT" = "all" ]; then
    for d in "$INSTANTGS_RESULTS_DIR"/*/; do
        [ -d "$d" ] || continue
        n=$(basename "$d")
        [ "$n" = "hisi" ] && continue
        echo "── $n"
        conv "$n"
    done
    for d in "$INSTANTGS_RESULTS_DIR"/hisi/*/; do
        [ -d "$d" ] || continue
        echo "── hisi/$(basename "$d")"
        conv "hisi/$(basename "$d")"
    done
else
    echo "── $WHAT"
    conv "$WHAT"
fi

echo ""
echo "🎉 完成。用 SuperSplat 打开 point_cloud_standard.ply（原 point_cloud.ply 保留不动）"

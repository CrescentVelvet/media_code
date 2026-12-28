#!/usr/bin/env bash
# 79_batch_e6_2_b4_ply.sh — E6-2-B4（从 A1 60K 起，严格冻结几何、只训 192 行颜色；768²/p8/gpp16）
# 在海思 34 例上出 PLY + self PSNR@704（口径同 78 / 43：768 输入 → 704 渲染，10 输入视角 self）。
#
# 权重：本机下载档 D:\dataset\模型结果\E6-2-B4-ABLATION_768_P8_GPP16（默认 12K 末档 EMA）。
#   也镜像在 D:\dataset\测试数据\前馈重建训练结果\E6-2-B4-ABLATION_768_P8_GPP16\。
#   README：B4 几何与 A1-60K 逐位相同；B4 与 A1 的差只能归因颜色。
# 对照：B3 12K（从 A2 起）↔ B4 12K（从 A1 起），唯一差异是几何起点。
#
# 用法（WSL）：
#   bash hisilicon_bench/79_batch_e6_2_b4_ply.sh                 # 12K 全量 34 例
#   CASES="case1 case6" bash hisilicon_bench/79_batch_e6_2_b4_ply.sh
#   STEP=4000 bash hisilicon_bench/79_batch_e6_2_b4_ply.sh       # 只跑 4K 档（可选）
#   FORCE=1 ...                                                  # 重跑已有结果
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CK_DIR="${B4_CK_DIR:-/mnt/d/dataset/模型结果/E6-2-B4-ABLATION_768_P8_GPP16}"
STEP="${STEP:-12000}"
K=$((STEP / 1000))
CK="$CK_DIR/ckpt_$(printf '%016d' "$STEP").pt"
CFG="$SCRIPT_DIR/../finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml"
OUT_BASE="/mnt/d/output/results/hisilicon_bench"
OUT_ROOT="${OUT_ROOT:-$OUT_BASE/e6_2_b4_${K}k}"
LABEL="${LABEL:-e6_2_b4_${K}k}"

[ -f "$CK" ] || { echo "❌ 缺 B4 权重: $CK" >&2; exit 1; }
[ -f "$CFG" ] || { echo "❌ 缺配置: $CFG" >&2; exit 1; }
echo "🚀 [79] E6-2-B4 step ${STEP}（${K}K）→ $OUT_ROOT"
CKPT="$CK" CONFIG="$CFG" IN_RES=768 TGT_RES=704 OUT_ROOT="$OUT_ROOT" LABEL="$LABEL" \
    bash "$SCRIPT_DIR/43_batch_b003.sh"
rc=$?
echo "🎉 [79] 完成 rc=$rc。PLY：$OUT_ROOT/case*/${LABEL}_*.ply"
exit $rc

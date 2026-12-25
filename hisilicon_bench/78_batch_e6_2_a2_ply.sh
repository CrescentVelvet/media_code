#!/usr/bin/env bash
# 78_batch_e6_2_a2_ply.sh — E6-2-A2（depth-only，768²/p8/gpp16）20K / 40K / 60K 三档 EMA
# 在海思 34 例上出 PLY（供人工检查点云质量，判断深度监督的几何效果）。
#
# 复用 43 号（2Xplat 链路：768 输入 → 704 渲染 → PLY），配置用 b005_eval yaml
# （scale_bias −6.9 / opacity_bias −2.0，与 E8-1-A1 谱系一致；E6-2-A2 从它续训）。
# ⚠️ A2 只训了 depth，RGB 头未经训练：PLY 的**颜色**与 self PSNR 没有参考意义，只看几何。
#
# 用法（WSL）：bash hisilicon_bench/78_batch_e6_2_a2_ply.sh            # 三档全跑
#            STEPS="60000" bash hisilicon_bench/78_batch_e6_2_a2_ply.sh  # 只跑一档
#            FORCE=1 ...                                                 # 重跑已有结果
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CK_DIR="/mnt/d/dataset/测试数据/前馈重建训练结果/E6-2-A2-ABLATION_768_P8_GPP16"
CFG="$SCRIPT_DIR/../finesplat/configs/stage1/exp768_p8_gpp16_b005_eval.yaml"
OUT_BASE="/mnt/d/output/results/hisilicon_bench"
STEPS="${STEPS:-20000 40000 60000}"

for S in $STEPS; do
    K=$((S / 1000))
    CK="$CK_DIR/ckpt_$(printf '%016d' "$S").pt"
    [ -f "$CK" ] || { echo "❌ 缺 $CK"; exit 1; }
    echo "🚀 [78] E6-2-A2 step ${S}（${K}K）→ $OUT_BASE/e6_2_a2_${K}k"
    CKPT="$CK" CONFIG="$CFG" IN_RES=768 TGT_RES=704 \
    OUT_ROOT="$OUT_BASE/e6_2_a2_${K}k" LABEL="e6_2_a2_${K}k" \
        bash "$SCRIPT_DIR/43_batch_b003.sh"
done
echo "🎉 [78] 完成。PLY：$OUT_BASE/e6_2_a2_{20,40,60}k/case*/e6_2_a2_*k_*.ply"

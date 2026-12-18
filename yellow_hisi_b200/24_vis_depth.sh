#!/usr/bin/env bash
# 24_vis_depth.sh —— 黄区 B200：E6 / E6-mix 深度监督可视化（93 号）
#
# 对 Hypersim test 的前几个场景，每个窗口出一张图：行 = 各 ckpt（B=E3 C80K 为参照 + E6 各档位），
# 每 ckpt 两行（输入视角=被监督 / target 视角=未监督），五列：GT 图 | 渲染图 | GT 深度 | 预测深度 | |预测−GT|。
# 用途：直观确认深度监督「学到了什么」——target 行的预测深度是否贴合 GT、差异图是否只在边缘/遮挡区。
#
# 用法：
#   bash yellow_hisi_b200/24_vis_depth.sh 2>&1 | tee ~/e6_vis_$(date +%Y%m%d_%H%M).log
# 变量（都可 export 覆盖）：
#   HISI_B200_E6_OUT_DIR   默认 ~/w00950754/model/exp448/4gpu_b2_e6mix2（ckpt 在其 ckpt_formal/）
#   ABC_STEPS              要画的 E6 档位（默认 40000,80000,120000；缺的自动跳过）
#   HISI_B200_E3_C80K      B 点
#   HISI_B200_HYPERSIM_TEST 默认 ~/w00950754/dataset/Hypersim_e6_converted/lists/test.txt
#   VIS_LIMIT / VIS_WINDOWS 场景数（默认 4）/ 每场景窗口数（默认 1）
#   VIS_OUT                默认 $HISI_B200_E6_OUT_DIR/vis_depth
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
FS_DIR="$MC_DIR/finesplat"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"

hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }
ok()  { echo "  ✅ $*"; }
warn(){ echo "  ⚠️  $*"; }
die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }

echo "🖼️ [24] 黄区 B200 E6 深度可视化  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
hr

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
E6_DIR="${HISI_B200_E6_OUT_DIR:-$HISI_B200_MODEL_DIR/exp448/4gpu_b2_e6mix2}"
CKPT_DIR="$E6_DIR/ckpt_formal"
E3_C80K="${HISI_B200_E3_C80K:-$HOME/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt}"
STEPS="${ABC_STEPS:-40000,80000,120000}"
HYP_LIST="${HISI_B200_HYPERSIM_TEST:-$HOME/w00950754/dataset/Hypersim_e6_converted/lists/test.txt}"
LIMIT="${VIS_LIMIT:-4}"
WINDOWS="${VIS_WINDOWS:-1}"
OUT_DIR="${VIS_OUT:-$E6_DIR/vis_depth}"
GPUS="${ABC_GPUS:-0}"

[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓 $REPO_2X"
[ -f "$FS_DIR/93_vis_depth.py" ] || die "缺 $FS_DIR/93_vis_depth.py"
[ -f "$E3_C80K" ] || die "缺 E3 C80K：$E3_C80K"
[ -f "$HYP_LIST" ] || die "缺 Hypersim test 清单：$HYP_LIST"

CKPT_ARGS="--ckpt=B=$E3_C80K"
_n=0
for _st in $(echo "$STEPS" | tr ',' ' '); do
    _f=$(printf 'ckpt_%016d.pt' "$_st" 2>/dev/null) || die "ABC_STEPS 里有非数字: $_st"
    if [ -f "$CKPT_DIR/$_f" ]; then
        CKPT_ARGS="$CKPT_ARGS --ckpt=D$((_st / 1000))K=$CKPT_DIR/$_f"; _n=$((_n + 1))
    else
        warn "档位 D$((_st / 1000))K 无 ckpt（$CKPT_DIR/$_f），跳过"
    fi
done
[ "$_n" -gt 0 ] || warn "没有可画的 E6 ckpt，只画 B 点"

echo "  E6 ckpt  : $CKPT_DIR（档位 $STEPS，命中 $_n 个）"
echo "  Hypersim : $HYP_LIST   场景数 $LIMIT × 窗口 $WINDOWS"
echo "  GPU      : $GPUS   输出: $OUT_DIR"
mkdir -p "$OUT_DIR" || die "建 $OUT_DIR 失败"

source "$SCRIPT_DIR/_conda.sh"
hq_conda_activate "$HISI_B200_CONDA_ENV" || die "activate $HISI_B200_CONDA_ENV 失败"
export CUDA_VISIBLE_DEVICES="$GPUS" WANDB_MODE=offline WANDB_SILENT=true
cd "$REPO_2X" || die "cd $REPO_2X 失败"
python "$FS_DIR/93_vis_depth.py" \
    --repo "$REPO_2X" --scenes-file "$HYP_LIST" \
    $CKPT_ARGS --limit "$LIMIT" --windows-per-scene "$WINDOWS" --out-dir "$OUT_DIR" \
    || die "93 号失败 —— 把上面整段贴回"

hr
echo "✅ 图已落盘：$OUT_DIR/{scene}__w{n}.png（每张：行=ckpt×视角类型，列=GT/渲染/GT深度/预测深度/差异）"
echo "   · 看点：target(unsupervised) 行的 pred depth 是否贴合 GT depth；差异图应只在边缘/遮挡区亮；"
echo "     B 行与 D 行并排即深度监督的净效果。index.json 含每格的 MAE/δ1/PSNR。"
echo "🎉 HISI_B200_E6_VIS_DONE"

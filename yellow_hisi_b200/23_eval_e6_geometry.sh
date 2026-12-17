#!/usr/bin/env bash
# 23_eval_e6_geometry.sh —— 黄区 B200：E6 几何评测（90 号 Hypersim 有 GT + 91 号 DL3DV 跨视角一致性）
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#
# 回答的问题（方案 §7 / §11）：深度监督有没有让**几何**变好——PSNR 对几何不敏感，
# 这里直接测几何：B 点（E3 C80K）与 E6 各档位并排。
#   ① 90 号：Hypersim test（有 GT）
#        输入视角 dist 误差（被监督视角，机制验证）
#        target 视角渲染深度误差（**未被监督**的视角 = 真 3D 一致性，命题 A 的核心证据）
#        floater 占比 / dist 直方图 / 变异系数 cv（小 = 坍缩）
#   ② 91 号：DL3DV test（无 GT）
#        跨视角 z 深度一致性 |z_proj − z_tgt| / z_tgt（几何能否迁移到真实数据）
#        dist cv（71 号同款坍缩诊断）
#
# ⚠️ 黄区 gsplat 版本可能与本机不同：90 号的深度渲染只用稳定接口（距离当颜色 + alpha
#    归一化），失败自动退到 render_mode=ED；报告 json 里有 gsplat 版本与 strategy 字段。
#
# 用法：
#   bash yellow_hisi_b200/23_eval_e6_geometry.sh 2>&1 | tee ~/e6_geom_$(date +%Y%m%d_%H%M).log
#
# 变量（都可 export 覆盖）：
#   HISI_B200_E6_OUT_DIR       默认 ~/w00950754/model/exp448/4gpu_b2_e6（ckpt 在其 ckpt_formal/）
#   HISI_B200_E3_C80K          默认 ~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt
#   ABC_STEPS                  要评的 E6 档位，逗号分隔（默认 40000,80000,120000；缺的档位自动跳过）
#   HISI_B200_HYPERSIM_TEST    默认 ~/w00950754/dataset/Hypersim_e6_converted/lists/test.txt（81 号产物）
#   ABC_SCENES_FILE            DL3DV test 清单（默认与 17 号同款 dl3dv_test.txt）
#   ABC_GPUS                   评测用卡（默认 0）
#   GEOM_LIMIT                 每边只评前 N 个场景（默认 0 = 全量；先小试再全量）
#   GEOM_WINDOWS               每场景窗口数（默认 90 号 2 / 91 号 1）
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
die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }

echo "🚀 [23] 黄区 B200 E6 几何评测  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
hr

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
E6_DIR="${HISI_B200_E6_OUT_DIR:-$HISI_B200_MODEL_DIR/exp448/4gpu_b2_e6}"
CKPT_DIR="$E6_DIR/ckpt_formal"
E3_C80K="${HISI_B200_E3_C80K:-$HOME/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt}"
STEPS="${ABC_STEPS:-40000,80000,120000}"
HYP_LIST="${HISI_B200_HYPERSIM_TEST:-$HOME/w00950754/dataset/Hypersim_e6_converted/lists/test.txt}"
DL3DV_LIST="${ABC_SCENES_FILE:-$(dirname "$HISI_B200_CODE_ROOT")/dl3dv_960_fs/dl3dv_test.txt}"
GPUS="${ABC_GPUS:-0}"
LIMIT="${GEOM_LIMIT:-0}"
WIN="${GEOM_WINDOWS:-}"
OUT_DIR="$E6_DIR/eval_geom"

[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓 $REPO_2X"
grep -qF "[exp448-depth]" "$REPO_2X/src/datasets/dynamic_dataset.py" 2>/dev/null \
    || die "2Xplat 未打 E6 数据补丁（90 号复用其 _load_depth_stack）——先跑 11 号"
for _f in 90_eval_depth_geometry.py 91_eval_depth_consistency.py 70_eval_abc_dl3dv.py; do
    [ -f "$FS_DIR/$_f" ] || die "缺 $FS_DIR/$_f"
done
[ -f "$E3_C80K" ] || die "缺 E3 C80K：$E3_C80K"
[ -f "$HYP_LIST" ] || die "缺 Hypersim test 清单：$HYP_LIST（先跑 22 号）"
[ -f "$DL3DV_LIST" ] || die "缺 DL3DV test 清单：$DL3DV_LIST（或 export ABC_SCENES_FILE）"

# 组装 ckpt 列表：B=E3 C80K + 各档位（缺的跳过并警告）
CKPT_ARGS="--ckpt=B=$E3_C80K"
_n=0
for _st in $(echo "$STEPS" | tr ',' ' '); do
    _f=$(printf 'ckpt_%016d.pt' "$_st" 2>/dev/null) || die "ABC_STEPS 里有非数字: $_st"
    if [ -f "$CKPT_DIR/$_f" ]; then
        CKPT_ARGS="$CKPT_ARGS --ckpt=D$(( _st / 1000 ))K=$CKPT_DIR/$_f"
        _n=$((_n + 1))
    else
        warn "档位 D$((_st / 1000))K 无 ckpt（$CKPT_DIR/$_f），跳过"
    fi
done
[ "$_n" -gt 0 ] || warn "E6 目录里没有可评的 ckpt，只评 B 点"

echo "  REPO_2X   : $REPO_2X"
echo "  B 点      : $E3_C80K"
echo "  E6 ckpt   : $CKPT_DIR（档位 $STEPS，命中 $_n 个）"
echo "  Hypersim  : $HYP_LIST"
echo "  DL3DV     : $DL3DV_LIST"
echo "  GPU       : $GPUS   LIMIT=$LIMIT   输出: $OUT_DIR"

mkdir -p "$OUT_DIR" || die "建 $OUT_DIR 失败"
source "$SCRIPT_DIR/_conda.sh"
hq_conda_activate "$HISI_B200_CONDA_ENV" \
    || die "activate $HISI_B200_CONDA_ENV 失败（conda 前缀：$(hq_conda_prefix)）"
echo "  python    : $(python -V 2>&1) @ $(command -v python)"
python -c "import gsplat; print('  gsplat    :', getattr(gsplat, '__version__', '?'))" 2>/dev/null \
    || warn "训练 env 里 import gsplat 失败——评测会在渲染时报错"
export CUDA_VISIBLE_DEVICES="$GPUS"
export WANDB_MODE=offline WANDB_SILENT=true

_TS=$(date +%Y%m%d_%H%M)
LIM_ARG=""; [ "$LIMIT" != "0" ] && LIM_ARG="--limit $LIMIT"
WIN_ARG=""; [ -n "$WIN" ] && WIN_ARG="--windows-per-scene $WIN"

echo
hr
echo "## ① 90 号：Hypersim test（有 GT）—— 输入 dist / target 渲染深度 / floater / PSNR"
hr
cd "$REPO_2X" || die "cd $REPO_2X 失败"
python "$FS_DIR/90_eval_depth_geometry.py" \
    --repo "$REPO_2X" --scenes-file "$HYP_LIST" \
    $CKPT_ARGS $LIM_ARG $WIN_ARG \
    --out "$OUT_DIR/hypersim_geom_${_TS}.json" \
    || die "90 号失败 —— 把上面整段贴回"

echo
hr
echo "## ② 91 号：DL3DV test（无 GT）—— 跨视角深度一致性 / dist cv"
hr
python "$FS_DIR/91_eval_depth_consistency.py" \
    --repo "$REPO_2X" --scenes-file "$DL3DV_LIST" \
    $CKPT_ARGS $LIM_ARG \
    --out "$OUT_DIR/dl3dv_consistency_${_TS}.json" \
    || die "91 号失败 —— 把上面整段贴回"

hr
echo "✅ 几何评测完成：$OUT_DIR"
echo "   · hypersim_geom_${_TS}.json   → 贴回汇总表（B vs D 各档位）"
echo "   · dl3dv_consistency_${_TS}.json"
echo "   · 判读（方案 §7）：target 渲染深度误差显著下降 = 几何真变好；"
echo "     DL3DV 一致性误差下降 = 迁移到真实数据；PSNR 只作对照（命题 B）。"
echo
echo "🎉 HISI_B200_E6_GEOMETRY_DONE"

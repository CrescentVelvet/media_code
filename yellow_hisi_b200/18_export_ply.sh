#!/usr/bin/env bash
# 18_export_ply.sh —— 黄区 B200：把 70/17 号评测点的高斯点云导出成 PLY（挑 N 个场景）。
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 为什么需要（峰哥 2026-12-12 要求）
# ════════════════════════════════════════════════════════════════
#   17 号只出**指标 + 拼图**，看不到几何。5K/10K 的 heldout 视角对不对、
#   点云有没有空洞/重影/漂浮物，**只能看 PLY 才踏实**。
#
# ════════════════════════════════════════════════════════════════
# 与 17 号的关系
# ════════════════════════════════════════════════════════════════
#   · 复用 17 号的权重定位逻辑（ABC_CKPT_A/B/C、ABC_EXTRA_STEPS）
#   · **不跑评测指标**，只导 PLY → 比 17 号快
#   · 默认 `--limit 20`（峰哥定：不必跑满 100+ 测试样例）
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   # 挑 20 个场景，导出全部点（默认）
#   bash yellow_hisi_b200/18_export_ply.sh
#
#   # 换场景数
#   PLY_LIMIT=5 bash yellow_hisi_b200/18_export_ply.sh
#
#   # 只导某一点
#   PLY_ONLY=c bash yellow_hisi_b200/18_export_ply.sh
#
#   # 全部场景（慢）
#   PLY_LIMIT=0 bash yellow_hisi_b200/18_export_ply.sh
#
#   变量：
#     PLY_LIMIT        场景数上限（默认 20；0=全部）
#     PLY_ONLY         只导某点：a / b / c / x0 / x1（逗号分隔）
#     PLY_DIR          输出根目录（默认 $MODEL_DIR/exp448/ply）
#     ABC_EXTRA_STEPS  与 17 号同（默认 "5000,10000"）
#     ABC_CKPT_A/B/C   与 17 号同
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
echo "  18_export_ply.sh —— 高斯点云导出 PLY"
echo "  git HEAD: $(git -C "$MC_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "════════════════════════════════════════════════════════════"

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"

# ── 1. 权重（与 17 号同一套逻辑）──────────────────────────────
CKPT_A="${ABC_CKPT_A:-$HISI_B200_MODEL_DIR/stage1_224res.pt}"
CKPT_B="${ABC_CKPT_B:-$HISI_B200_MODEL_DIR/exp448/stage1_448_p8_gpp64.pt}"

_C_DIR="$HISI_B200_MODEL_DIR/exp448/4gpu_b2/ckpt_formal"
if [ ! -d "$_C_DIR" ]; then
    _C_DIR=$(find "$HISI_B200_MODEL_DIR/exp448" -maxdepth 2 -name ckpt_formal \
             -type d 2>/dev/null | head -1)
    [ -n "$_C_DIR" ] && warn "4gpu_b2/ckpt_formal 不存在，自动定位到：$_C_DIR"
fi

if [ -n "${ABC_CKPT_C:-}" ]; then
    CKPT_C="$ABC_CKPT_C"
elif [ -n "$_C_DIR" ]; then
    CKPT_C=$(find "$_C_DIR" -maxdepth 1 -name 'ckpt_*.pt' 2>/dev/null | sort | tail -1)
else
    CKPT_C=""
fi

# 额外 C 类点（与 17 号同）
EXTRA_ARGS=()
if [ -n "${ABC_EXTRA:-}" ]; then
    _IFS_OLD="$IFS"; IFS=','
    for _it in $ABC_EXTRA; do
        [ -n "$_it" ] || continue
        _lb="${_it%%=*}"; _pth="${_it#*=}"
        [ -f "$_pth" ] || die "ABC_EXTRA 里的权重不存在: $_pth"
        EXTRA_ARGS+=(--ckpt-extra "$_lb=$_pth")
    done
    IFS="$_IFS_OLD"
else
    ABC_EXTRA_STEPS="${ABC_EXTRA_STEPS:-5000,10000}"
    _IFS_OLD="$IFS"; IFS=','
    for _st in $ABC_EXTRA_STEPS; do
        [ -n "$_st" ] || continue
        _f=$(printf 'ckpt_%016d.pt' "$_st" 2>/dev/null) || die "步数不是数字: $_st"
        _pth="$_C_DIR/$_f"
        [ -f "$_pth" ] || { warn "跳过 $_st（不存在: $_pth）"; continue; }
        if [ $((_st % 1000)) -eq 0 ]; then _lb="C$((_st / 1000))K"; else _lb="C${_st}"; fi
        EXTRA_ARGS+=(--ckpt-extra "$_lb=$_pth")
    done
    IFS="$_IFS_OLD"
fi

echo "  A (官方 224² 基线) : $CKPT_A"
echo "  B (迁移未训练)     : $CKPT_B"
echo "  C (续训最大步)     : ${CKPT_C:-<未找到>}"
for _a in "${EXTRA_ARGS[@]}"; do
    [ "$_a" = "--ckpt-extra" ] && continue
    echo "  额外点 ${_a%%=*}  : ${_a#*=}"
done
[ -f "$CKPT_A" ] || die "A 点权重不存在: $CKPT_A"
[ -f "$CKPT_B" ] || die "B 点权重不存在: $CKPT_B"
[ -n "$CKPT_C" ] || die "C 点权重没找到（设 ABC_CKPT_C 指定）"
[ -f "$CKPT_C" ] || die "C 点权重不存在: $CKPT_C"
ok "权重齐备"

# ── 2. 场景清单（与 17 号同）──────────────────────────────────
SCENES_FILE="${ABC_SCENES_FILE:-$(dirname "$HISI_B200_CODE_ROOT")/dl3dv_960_fs/dl3dv_test.txt}"
echo "  场景清单           : $SCENES_FILE"
[ -f "$SCENES_FILE" ] || die "场景清单不存在: $SCENES_FILE
   → 07 号默认只转 train；test 清单要显式指定：
     HISI_B200_SUBSET=test bash 07_p_convert_dl3dv.sh
   → 或 export ABC_SCENES_FILE=<你的 test 清单绝对路径>"

_n_scene=$(grep -cve '^[[:space:]]*$' "$SCENES_FILE" 2>/dev/null | head -1)
case "$_n_scene" in ''|*[!0-9]*) _n_scene=0 ;; esac
[ "$_n_scene" -gt 0 ] || die "清单是空的或读不到: $SCENES_FILE"

_bad=$(grep -vc '\.json$' "$SCENES_FILE" 2>/dev/null | head -1)
case "$_bad" in ''|*[!0-9]*) _bad=0 ;; esac
if [ "$_bad" -ne 0 ]; then
    echo "  不以 .json 结尾的行（前 5 条）:"
    grep -vn '\.json$' "$SCENES_FILE" 2>/dev/null | head -5 | sed 's/^/     /'
    die "清单有 $_bad 行不以 .json 结尾（要的是相机 json 绝对路径）"
fi
ok "清单格式校验通过（$_n_scene 行）"

# ── 3. env + GPU ───────────────────────────────────────────────
if ! hq_conda_activate "$HISI_B200_CONDA_ENV"; then
    die "activate $HISI_B200_CONDA_ENV 失败"
fi
ok "env: $HISI_B200_CONDA_ENV → $(command -v python)"
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓: $REPO_2X"

# 与 17 号同：默认 0 号卡（训练占 3,4,5,6）
ABC_GPUS="${ABC_GPUS:-0}"
export CUDA_VISIBLE_DEVICES="$ABC_GPUS"
echo "  导出用卡   : $ABC_GPUS"

# ── 4. 导出 ────────────────────────────────────────────────────
PLY_LIMIT="${PLY_LIMIT:-20}"
PLY_DIR="${PLY_DIR:-$HISI_B200_MODEL_DIR/exp448/ply_$(date +%Y%m%d_%H%M)}"
mkdir -p "$PLY_DIR" 2>/dev/null || die "建不了输出目录: $PLY_DIR"

echo
hr
echo "## 开始导出"
echo "  场景上限   : $PLY_LIMIT（0=全部；清单共 $_n_scene 个）"
echo "  只导       : ${PLY_ONLY:-全部点}"
echo "  输出根目录 : $PLY_DIR"
hr
echo

_ARGS=(--repo "$REPO_2X"
       --scenes-file "$SCENES_FILE"
       --ckpt-a "$CKPT_A"
       --ckpt-b "$CKPT_B"
       --ckpt-c "$CKPT_C"
       --ply-dir "$PLY_DIR"
       --limit "$PLY_LIMIT")
[ ${#EXTRA_ARGS[@]} -gt 0 ] && _ARGS+=("${EXTRA_ARGS[@]}")
[ -n "${PLY_ONLY:-}" ] && _ARGS+=(--only "$PLY_ONLY")

python "$FS_DIR/71_export_abc_ply.py" "${_ARGS[@]}" || die "导出失败（见上面输出）"

# ── 5. 汇总 ────────────────────────────────────────────────────
echo
hr
echo "## PLY 导出汇总（把这一段贴回来）"
hr
_n_ply=$(find "$PLY_DIR" -name '*.ply' 2>/dev/null | wc -l)
_sz=$(du -sh "$PLY_DIR" 2>/dev/null | cut -f1)
echo "  PLY 文件数 : $_n_ply"
echo "  总大小     : ${_sz:-?}"
for _d in "$PLY_DIR"/*/; do
    [ -d "$_d" ] || continue
    _c=$(find "$_d" -name '*.ply' 2>/dev/null | wc -l)
    printf '    %-24s %s 个\n' "$(basename "$_d")" "$_c"
done
echo
echo "  🔴 **保密**：PLY 含场景几何，**留在黄区本地**"
echo "     绝不上传、绝不 git add（AGENTS.md:72）"
echo "  ⚠️ 看图建议用 CloudCompare / MeshLab（看几何最稳）"
echo "     · 点云在**归一化系**下（平均输入相机系 + 单位尺度），不是原始米制"
echo "     · 颜色是 SH DC 项近似（无方向），看形状可靠、看颜色细节不准"
echo "  🔴 **别用「17 号渲染 30dB」当几何正常的证据**（2026-12-12 核实）："
echo "     · 渲染器对 xyz 零变换 → 导出的点就是渲染用的点，几何只在**输入视角**成立"
echo "     · 训练是纯自重建（target≡input）→ 跨视角一致性压力为零"
echo "     · 官方 loss 无深度监督 → 飞点在训练视角投影是**亚像素**，梯度≈0，"
echo "       **永远不会被优化掉**（dist=50 时投影半径仅 0.0075 px）"
echo "     · 包围盒被飞点撑大 → SuperSplat 按包围盒取景，真实几何缩成中心一点"
echo "  💡 判读 71 号新加的「几何健康」段（**把那一段贴回来**）："
echo "     · 场景外占比 r>5 <1% 且 亚像素 <1% → 几何健康，「几片」是查看器取景问题"
echo "     · r>5 ≥5% → **退化解坐实**（无深度监督 + 纯自重建，不是导出 bug）"
echo "     · 逐视角 r 中位数能看出是**个别视角**飘还是**全体**飘"
echo "  💡 对比要点：5K/10K/40K 应在同一场景下**几何逐步变清晰**"
echo
echo "🎉 Done."

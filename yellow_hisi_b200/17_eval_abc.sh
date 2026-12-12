#!/usr/bin/env bash
# 17_eval_abc.sh —— 黄区 B200：调 finesplat/70_eval_abc_dl3dv.py 做 A/B/C 三点配对评测。
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 为什么是薄壳（不把 py 搬进来）
# ════════════════════════════════════════════════════════════════
#   按 AGENTS.md「机器目录 vs 算法目录」：
#     · `finesplat/70_eval_abc_dl3dv.py` 是**通用评测工具**（无黄区路径、不碰集群
#       概念），本机 WSL / 蓝区 H100 都能跑 → **留在 finesplat/**。
#     · 本文件只做黄区特化：填三个权重地址、定位清单、激活 env、落结果。
#
# ════════════════════════════════════════════════════════════════
# 三个评测点（70 号头部有完整口径声明，务必先读）
# ════════════════════════════════════════════════════════════════
#   A = 224²/p4/gpp4 + 官方 opacity，官方 stage1_224res.pt      → 原模型基线
#   B = 448²/p8/gpp64，迁移产物**未训练**                      → 结构迁移本身的变化
#   C = 同 B，续训后 ckpt                                      → 训练收益
#   C−B 续训是否有效；C−A 整套方案净收益；B−A 迁移与配置变化的影响
#
#   ⚠️ **C−A 不能读作「p8/gpp64 带来 X dB」** —— A 与 B/C 混了两个差异
#      （结构 + opacity 参数化），方案 §2.1 明确本轮不归因单项改动。
#   ⚠️ **self ≠ 泛化** —— self 渲染输入视角自身（模型看过这些图），
#      heldout 才是真泛化，两者分开报。
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   # 三点一起评（推荐；三点必须同场景同帧才有可比性）
#   bash yellow_hisi_b200/17_eval_abc.sh
#
#   # 只评单点（调试）
#   ABC_ONLY=c bash yellow_hisi_b200/17_eval_abc.sh
#
#   # 指定 C 点 ckpt（默认自动找 ckpt_format/ 里步数最大的）
#   ABC_CKPT_C=/path/ckpt_0000000000040000.pt bash yellow_hisi_b200/17_eval_abc.sh
#
#   变量（都可 export 覆盖）：
#     ABC_CKPT_A / ABC_CKPT_B / ABC_CKPT_C   三个权重（见下方默认值）
#     ABC_SCENES_FILE   测试场景清单（每行一个 opencv_cameras.json 绝对路径）
#     ABC_ONLY          只评某点：a / b / c（默认全评）
#     ABC_LIMIT         只评前 N 个场景（默认 0=全量；先小试再全量）
#     ABC_OUT           结果 json 落点
#     ABC_SHEET_DIR     拼图输出目录（默认 $OUT_DIR/sheets）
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
echo "  17_eval_abc.sh —— A/B/C 三点配对评测"
echo "  git HEAD: $(git -C "$MC_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "════════════════════════════════════════════════════════════"

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"

# ── 1. 三个权重 ────────────────────────────────────────────────
# A/B 与 13 号的约定一致（13_gate_checks.sh:85/87）；C 是 15 号产物。
# ⚠️ 15 号写的是 `ckpt_formal`，但峰哥实测目录名是 `ckpt_format`
#    —— 两处都试，取存在的那个（目录名不一致可能是手动改过或不同批次）。
CKPT_A="${ABC_CKPT_A:-$HISI_B200_MODEL_DIR/stage1_224res.pt}"
CKPT_B="${ABC_CKPT_B:-$HISI_B200_MODEL_DIR/exp448/stage1_448_p8_gpp64.pt}"

_C_DIR=""
for _d in "$HISI_B200_MODEL_DIR/exp448/4gpu_b2/ckpt_format" \
          "$HISI_B200_MODEL_DIR/exp448/4gpu_b2/ckpt_formal"; do
    [ -d "$_d" ] && { _C_DIR="$_d"; break; }
done
if [ -z "$_C_DIR" ]; then
    # 兜底：exp448 下任意 *gpu_b*/ckpt_format|formal
    _C_DIR=$(find "$HISI_B200_MODEL_DIR/exp448" -maxdepth 2 \
             \( -name ckpt_format -o -name ckpt_formal \) -type d 2>/dev/null | head -1)
fi
[ -n "$_C_DIR" ] && warn "C 点 ckpt 目录自动定位：$_C_DIR"

if [ -n "${ABC_CKPT_C:-}" ]; then
    CKPT_C="$ABC_CKPT_C"
elif [ -n "$_C_DIR" ]; then
    # 取步数最大的（文件名 ckpt_{step:016}.pt，按名字排序即按步数）
    CKPT_C=$(find "$_C_DIR" -maxdepth 1 -name 'ckpt_*.pt' 2>/dev/null | sort | tail -1)
else
    CKPT_C=""
fi

echo "  A (官方 224² 基线) : $CKPT_A"
echo "  B (迁移未训练)     : $CKPT_B"
echo "  C (续训后)         : ${CKPT_C:-<未找到>}"
[ -f "$CKPT_A" ] || die "A 点权重不存在: $CKPT_A（先跑 11 号下载，或设 ABC_CKPT_A）"
[ -f "$CKPT_B" ] || die "B 点权重不存在: $CKPT_B（先跑 11/13 号迁移，或设 ABC_CKPT_B）"
if [ -z "$CKPT_C" ]; then
    die "C 点权重没找到（15 号还没跑完？或设 ABC_CKPT_C=<ckpt 绝对路径>）"
fi
[ -f "$CKPT_C" ] || die "C 点权重不存在: $CKPT_C"
ok "三个权重都在"

# ⚠️ sha256_partial 查不出中间块损坏（项目踩过：115K corrupted 被当合格），
#    这里只做「文件存在 + 非零」，完整性需交付前全量 sha256sum 比对。
for _f in "$CKPT_A" "$CKPT_B" "$CKPT_C"; do
    _sz=$(stat -c %s "$_f" 2>/dev/null || echo 0)
    [ "$_sz" -gt 0 ] || die "权重文件是 0 字节: $_f"
done

# ── 2. 场景清单 ────────────────────────────────────────────────
# 70 号要求：每行一个 opencv_cameras.json 的**绝对路径**。
# ⚠️ 70 号的用法示例里写了 `--data-root`，但**argparse 里没有这个参数**
#    （2026-12-12 核实）—— 它是从 json 路径反推场景目录的，不需要 data-root。
#    照示例写会直接报 unrecognized arguments。
# 默认找 07 号产出的 test 清单（07 号 SUBSET 默认 train，test 要显式指定）：
#   HISI_B200_SUBSET=test bash 07_p_convert_dl3dv.sh  → dl3dv_test.txt
SCENES_FILE="${ABC_SCENES_FILE:-$(dirname "$HISI_B200_CODE_ROOT")/dl3dv_960_fs/dl3dv_test.txt}"
echo "  场景清单           : $SCENES_FILE"
[ -f "$SCENES_FILE" ] || die "场景清单不存在: $SCENES_FILE
   → 07 号默认只转 train；test 清单要显式指定：
     HISI_B200_SUBSET=test bash 07_p_convert_dl3dv.sh
   → 或 export ABC_SCENES_FILE=<你的 test 清单绝对路径>"

_n_scene=$(grep -cve '^\s*$' "$SCENES_FILE" 2>/dev/null || echo 0)
echo "  清单行数           : $_n_scene"
[ "$_n_scene" -gt 0 ] || die "清单是空的: $SCENES_FILE"

# 13 号门 3 的同款硬要求：每行必须 .json 结尾（这里提前拦，别等 70 号跑一半才炸）
_bad=$(grep -vce '\.json$' "$SCENES_FILE" 2>/dev/null || echo 0)
[ "$_bad" -eq 0 ] || die "清单有 $_bad 行不以 .json 结尾（70 号要的是相机 json 绝对路径，不是 scene_id）"

# ── 3. env ─────────────────────────────────────────────────────
if ! hq_conda_activate "$HISI_B200_CONDA_ENV"; then
    die "activate $HISI_B200_CONDA_ENV 失败（先 conda env list 确认）"
fi
ok "env: $HISI_B200_CONDA_ENV → $(command -v python)"
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓: $REPO_2X（先跑 11 号）"

# ── 4. 跑评测 ──────────────────────────────────────────────────
ABC_ONLY="${ABC_ONLY:-}"
ABC_LIMIT="${ABC_LIMIT:-0}"
ABC_OUT="${ABC_OUT:-$HISI_B200_MODEL_DIR/exp448/abc_eval_$(date +%Y%m%d_%H%M).json}"
ABC_SHEET_DIR="${ABC_SHEET_DIR:-$(dirname "$ABC_OUT")/sheets}"
mkdir -p "$(dirname "$ABC_OUT")" "$ABC_SHEET_DIR" 2>/dev/null || true

echo
hr
echo "## 开始评测"
echo "  渲染分辨率 : 448²（三点统一；A 的输入 224²、B/C 的输入 448²）"
echo "  模式       : self,heldout（self=自重建非泛化，heldout=真泛化，分开报）"
echo "  只评       : ${ABC_ONLY:-三点全评}"
echo "  场景上限   : ${ABC_LIMIT}（0=全量）"
echo "  结果 json  : $ABC_OUT"
echo "  拼图目录   : $ABC_SHEET_DIR"
hr
echo

ARGS=(--repo "$REPO_2X"
      --scenes-file "$SCENES_FILE"
      --ckpt-a "$CKPT_A"
      --ckpt-b "$CKPT_B"
      --ckpt-c "$CKPT_C"
      --out "$ABC_OUT"
      --sheet-dir "$ABC_SHEET_DIR")
[ -n "$ABC_ONLY" ] && ARGS+=(--only "$ABC_ONLY")
[ "$ABC_LIMIT" != "0" ] && ARGS+=(--limit "$ABC_LIMIT")

python "$FS_DIR/70_eval_abc_dl3dv.py" "${ARGS[@]}" || die "70 号评测失败（见上面输出）"

# ── 5. 汇总 ────────────────────────────────────────────────────
echo
hr
echo "## ABC 汇总（把这一段贴回来）"
hr
if [ -f "$ABC_OUT" ]; then
    echo "  结果 json : $ABC_OUT  ($(stat -c %s "$ABC_OUT" 2>/dev/null) 字节)"
else
    echo "  ❌ 结果 json 没生成: $ABC_OUT"
fi
_n_sheet=$(find "$ABC_SHEET_DIR" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l)
echo "  拼图      : $_n_sheet 张 → $ABC_SHEET_DIR"
echo
echo "  ⚠️ 报数纪律（70 号头部口径声明，必须随数字一起写）："
echo "     · C−A 只能读作「整套方案净收益」，**不能说「p8/gpp64 带来 X dB」**"
echo "       （A 与 B/C 混了结构 + opacity 两个差异，本轮不归因单项）"
echo "     · self 是自重建（模型看过这些图），**不能当泛化**；heldout 才是真泛化"
echo "     · A 的高斯数是 B/C 的 1/4（224²/p4/gpp4=50,176 vs 448²/p8/gpp64=200,704）"
echo "       —— 这是模型能力差异，本来就该体现在数字里"
echo "  ⚠️ 结果与拼图都在黄区本地，AI 看不到。要看图请用 codeagent 或走审批导出。"
echo
echo "🎉 Done."

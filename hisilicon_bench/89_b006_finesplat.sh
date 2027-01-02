#!/usr/bin/env bash
# 89_b006_finesplat.sh — 一键：在 FineSplat 兼容仓上跑 TwinSplat B006（768²/p8/gpp16），源仓一行不改。
#
# ## 两种放法都能跑（自动识别）
#   A) **放进 FineSplat 仓根**（同事用）：脚本与 89_b006_finesplat.py 同在仓根，
#      自动把 --repo 指向自己所在的仓，不需要任何路径配置。
#   B) 放在 media_code/hisilicon_bench/（本仓用）：回落到 REPO 默认值（可用 REPO= 覆盖）。
#   判据：脚本所在目录有没有 `src/model/stage1.py`。
#
# ## 同事最少要做的（只有两个路径）
#   CKPT=/path/to/twinsplatB006_768b_p8g16_28k.pt \\
#   DATA_ROOT=/path/to/海思端侧重建拍摄数据v2 \\
#     bash 89_b006_finesplat.sh
#
#   env 默认 `finesplat`；不是这个名字就 CONDA_ENV=<你的env名>（或 FINESPLAT_ENV=<env绝对路径>）。
#   CUDA 头文件 / 官方仓路径 全部自动探测。
#
# ## 与 57 号（B003）的差别
#   B003 = 448²/p8/gpp64（2Xplat ckpt，但 head 形状与官方 Stage1Model 相同，官方短路直接放行）。
#   B006 = 768²/p8/gpp16，**TwinSplat 分支权重**（98a60ca2）：
#     · 权重没有 `_image_offset_version` 标记 → 官方 `_expand_gaussian_head` 会把 depth/offset
#       改写（权重静默损坏）→ 脚本子类加了「shape 相同即放行」的短路；
#     · 前向三处改动（rotation += [1,0,0,0] / opacity ÷ Y00 / feature tanh×2）→ 绑在
#       `appearance_backbone.gaussians_from_raw` 实例上。
#   其余（归一化 / raymap / 高斯解码 / gsplat 渲染 / PLY 导出）全走官方实现。
#
# ## 已实测对拍（2026-12-30，本机 WSL / 3090）
#   34 例 self PSNR@704 均值 **24.6309 dB**（min 17.13 / max 29.67）；
#   case1 = **29.336 dB**。
#
# 用法：
#   bash 89_b006_finesplat.sh                    # 全部 34 例
#   CASES="case1 case6" bash 89_b006_finesplat.sh
#   FORCE=1 bash 89_b006_finesplat.sh            # 重跑已有结果
#   PLY=1 bash 89_b006_finesplat.sh              # 额外导 PLY + cameras.json
#   SAVE_RENDER=1 bash 89_b006_finesplat.sh      # 落 704 渲染图
#
# 环境：自己的 finesplat env（单 env 够用，同 57 号实测）。首次跑 gsplat 会 JIT 编译
#       CUDA 扩展，约 2～3 分钟（3090 实测 132 秒），之后有缓存。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_NAME="89_b006_finesplat.py"
[ -f "$SCRIPT_DIR/$PY_NAME" ] || {
    echo "❌ 缺 $SCRIPT_DIR/$PY_NAME（两个文件必须放同一目录）" >&2; exit 1; }

CONDA_ENV="${CONDA_ENV:-finesplat}"
E="${FINESPLAT_ENV:-$HOME/miniconda3/envs/$CONDA_ENV}"
[ -x "$E/bin/python" ] || { echo "❌ 缺 $E/bin/python（可用 CONDA_ENV=<你的env名> 或 FINESPLAT_ENV=<env绝对路径> 指定）" >&2; exit 1; }

# ── 自动探测 CUDA_HOME 与 include（同 57 号，两种 conda cuda-toolkit 布局都兼容）──
CUDA_HOME="${CUDA_HOME:-}"
if [ -z "$CUDA_HOME" ]; then
    for cand in "$E" "$HOME/miniconda3/envs/vggt_human" /usr/local/cuda; do
        if [ -x "$cand/bin/nvcc" ] && [ -f "$cand/nvvm/bin/cicc" ]; then
            CUDA_HOME="$cand"; break
        fi
    done
fi
CUDA_INC=""
for cand in \
    "${CUDA_HOME:+$CUDA_HOME/include}" \
    "$E/include" \
    "$E/targets/x86_64-linux/include" \
    "$E"/lib/python3*/site-packages/nvidia/cuda_runtime/include; do
    [ -n "$cand" ] && [ -f "$cand/cuda_runtime_api.h" ] && { CUDA_INC="$cand"; break; }
done
if [ -z "$CUDA_INC" ]; then
    echo "❌ 找不到 cuda_runtime_api.h（试过 \$CUDA_HOME/include、$E/include、" >&2
    echo "   $E/targets/x86_64-linux/include、pip nvidia/cuda_runtime/include）" >&2
    echo "   装：conda install -n $CONDA_ENV -c nvidia cuda-toolkit 或用 CUDA_HOME= 指定" >&2
    exit 1
fi
[ -n "$CUDA_HOME" ] && export CUDA_HOME
export CPATH="$CUDA_INC:${CPATH:-}"
export PATH="$E/bin:/usr/bin:/bin"
[ -n "${CC:-}" ] && export CC
[ -n "${CXX:-}" ] && export CXX

echo "  ✅ env    : $E"
echo "  ✅ CUDA   : ${CUDA_HOME:-（未找到 nvcc，仅用头文件）}"
echo "  ✅ include: $CUDA_INC"

# ── REPO 自动识别（放进仓里就不用手配）──
if [ -f "$SCRIPT_DIR/src/model/stage1.py" ]; then
    REPO_DEFAULT="$SCRIPT_DIR"
    IN_REPO=1
else
    REPO_DEFAULT="/mnt/c/code/FineSplat"
    IN_REPO=0
fi
REPO="${REPO:-$REPO_DEFAULT}"
CKPT="${CKPT:-}"
DATA_ROOT="${DATA_ROOT:-}"
OUT_ROOT="${OUT_ROOT:-}"
if [ -z "$OUT_ROOT" ]; then
    OUT_ROOT="$SCRIPT_DIR/b006_out"
fi
IN_RES="${IN_RES:-768}"
TGT_RES="${TGT_RES:-704}"     # 🔴 704 = 与 hisilicon_bench 主榜同分母；改 448 就不同分母
LABEL="${LABEL:-b006}"

if [ -z "$CKPT" ]; then
    echo "❌ 未指定权重。请：CKPT=/path/to/twinsplatB006_768b_p8g16_28k.pt bash $(basename "$0")" >&2
    exit 1
fi
if [ -z "$DATA_ROOT" ]; then
    echo "❌ 未指定数据根。请：DATA_ROOT=/path/to/海思数据 bash $(basename "$0")" >&2
    echo "   数据根下应有 case<N>_nopose_recentered/cameras_mvp.json + images/" >&2
    exit 1
fi

[ -f "$CKPT" ] || { echo "❌ 缺 ckpt: $CKPT" >&2; exit 1; }
[ -d "$REPO" ] || { echo "❌ 缺 FineSplat 仓: $REPO（脚本所在目录不是仓根时用 REPO= 指定）" >&2; exit 1; }
[ -d "$DATA_ROOT" ] || { echo "❌ 缺数据根: $DATA_ROOT" >&2; exit 1; }

# ── 官方仓源码必须未被改（本方案的核心承诺：src/ 一行不改）──
# 只看 `status --porcelain` 会误报（Windows autocrlf 导致的换行差异），
# 用 -c core.autocrlf=true 归一化后比内容；未跟踪文件（脚本自身、b006_out/）不算改源码。
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    if git -C "$REPO" -c core.autocrlf=true diff --quiet HEAD -- 2>/dev/null; then
        echo "  ✅ 仓源码未改 @ $(git -C "$REPO" rev-parse --short HEAD)"
    else
        echo "❌ $REPO 的已跟踪文件有实质改动 —— 本方案要求官方 src/ 一行不改" >&2
        git -C "$REPO" diff HEAD --ignore-cr-at-eol --stat >&2
        exit 1
    fi
fi

echo "🚀 [89] B006 on FineSplat 兼容仓 | label=$LABEL"
echo "  🏋️ ckpt   : $(basename "$CKPT")"
echo "  📐 输入 ${IN_RES}² → 渲染 ${TGT_RES}²（与主榜同分母）"
echo "  📷 位姿   : cameras_mvp.json（海思端侧）"
echo "  💾 输出   : $OUT_ROOT"
if [ "$IN_REPO" = "1" ]; then
    echo "  🔧 repo   : $REPO（脚本就在仓根，自动识别）"
else
    echo "  🔧 repo   : $REPO"
fi

EXTRA=()
[ "${PLY:-0}" = "1" ] && EXTRA+=(--ply)
[ "${SAVE_RENDER:-0}" = "1" ] && EXTRA+=(--save-render)
[ "${FORCE:-0}" = "1" ] && EXTRA+=(--force)
[ -n "${CASES:-}" ] && EXTRA+=(--cases $CASES)

# 🔴 长跑改代码会破坏 bash 的字节偏移读取（AGENTS.md §3）→ 跑快照，放 OUT_ROOT 下不污染仓
SNAP_DIR="$OUT_ROOT/.snap"
mkdir -p "$SNAP_DIR"
SNAP="$SNAP_DIR/$(basename "$0").$$"
cp "$SCRIPT_DIR/$(basename "$0")" "$SNAP"
cp "$SCRIPT_DIR/$PY_NAME" "$SNAP_DIR/${PY_NAME%.py}.$$.py"
bash -n "$SNAP" || { echo "❌ 快照语法检查失败" >&2; exit 1; }

"$E/bin/python" "$SNAP_DIR/${PY_NAME%.py}.$$.py" \
    --repo "$REPO" --ckpt "$CKPT" \
    --data-root "$DATA_ROOT" --out "$OUT_ROOT" \
    --label "$LABEL" --in-res "$IN_RES" --tgt-res "$TGT_RES" \
    "${EXTRA[@]}"
RC=$?

echo
echo "=== 汇总 ==="
[ $RC -eq 0 ] && echo "  ✅ 完成，产物根: $OUT_ROOT" || echo "  ❌ 退出码 $RC"
echo "  📄 汇总 json: $OUT_ROOT/summary_${LABEL}_${TGT_RES}.json"
echo "  🔴 对拍基准: case1 应为 29.336 dB（34 例均值 24.6309）"
exit $RC

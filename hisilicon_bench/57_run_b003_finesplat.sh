#!/usr/bin/env bash
# 57_run_b003_finesplat.sh —— 一键：在**官方 FineSplat 仓**上跑 B003，官方仓一行不改。
#
# ## 回答「要不要改 inference_finesplat.py / 6v/posed.yaml」
#   **都不用改。** 两条路都不走：
#   · 不改 `src/commands/inference_finesplat.py` —— 官方入口把 stage-2 refiner、
#     DA3（1320M / 5GB）与输入=渲染分辨率焊死在一起，B003 三项都不匹配。
#     本方案用 `57_b003_finesplat.py` 这个**薄壳**继承官方 `Stage1Model`，
#     只覆盖 `_build_geometry_modules`（DA3 置 None），其余（归一化 / raymap /
#     高斯解码 / gsplat 渲染 / PLY 导出）全部调官方实现。
#   · 不改 `src/configs/DL3DV/eval/6v/posed.yaml` —— B003 是 p8/gpp64/448²，
#     与那份 224²/p4/gpp4/6v 无关；混用会形状不匹配。配置写在 57 的 MODEL_CFG 里，
#     推理时从 yaml 读反而更容易配错。
#
# ## 已实测对拍（2026-12-15，本机 WSL / 3090）
#   case1 self PSNR@704 = **28.5241**，与 handoff §8 的 44 号 gsplat 渲 PLY
#   （28.5241）逐位一致，与 72 号 native（28.5242）差 0.0001 dB。
#   → 官方仓链路与 2Xplat 链路**数值等价**，可以直接用这一份。
#   → 单 finesplat env 与三 env 混搭也**逐位一致**（都是 28.5241）。
#
# ## 环境（历史包袱说明）
#   旧版 43+44 号走 2Xplat，必须三个 env 混搭（finesplat 的 python + vggt_human 的
#   CUDA_HOME + flashworld 的 gcc 12.4）。**本 57 号不需要** —— 只用 finesplat 一个 env
#   即可（实测 case1 28.5241，与混搭逐位一致）。见下方「为什么需要 CPATH」。
# 用法：
#   bash 57_run_b003_finesplat.sh                    # 全部 34 例
#   CASES="case1 case6" bash 57_run_b003_finesplat.sh
#   FORCE=1 bash 57_run_b003_finesplat.sh            # 重跑已有结果
#   PLY=1 bash 57_run_b003_finesplat.sh              # 额外导 PLY + cameras.json
#   SAVE_RENDER=1 bash 57_run_b003_finesplat.sh      # 落 704 渲染图
# ## 环境：优先用你自己的 finesplat env（**单 env 就够**，已实测）
#   同事配好的官方 finesplat env 直接可用，**不需要另外两个 env**。
#   脚本自动探测 CUDA 头文件在哪（conda env 有三种布局），并把缺失的 include
#   补进 CPATH —— 这是单 env 唯一需要额外处理的一点（见下方「为什么需要 CPATH」）。
#
#   ### 为什么需要 CPATH（实测踩到的两个坑）
#   conda 装 cuda-toolkit 的 env，CUDA 头文件**通常不在 `$CUDA_HOME/include`**，
#   而在 `$CUDA_HOME/targets/x86_64-linux/include`。torch 的 cpp_extension 只会
#   加 `-isystem $CUDA_HOME/include`，于是报
#     `fatal error: cuda_runtime_api.h: No such file or directory`
#   ① 若把 CUDA_HOME 改指 `targets/x86_64-linux` → 头文件找到了，但 nvcc 会去
#      `$CUDA_HOME/nvvm/bin` 找 `cicc`（实际在 env 根的 `nvvm/bin/`）→
#      `sh: 1: cicc: not found`，**也不行**。
#   ② 正解：CUDA_HOME 保持 env 根 + `CPATH` 补 targets include。实测跑通，
#      case1 = 28.5241，与三 env 混搭**逐位一致**。
#
#   ### gcc
#   系统 gcc 13.3 编译普通 C 没问题；gsplat 的 nvcc 编译若报 `unsupported`，
#   再用 `CC=/path/to/gcc-12 CXX=/path/to/g++-12` 指一个 12.x 的（本机 flashworld 有）。
#   默认**不覆盖** CC/CXX，让 nvcc 用系统默认。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"

# CONDA_ENV 可覆盖成同事自己的 env 名（默认 finesplat）
CONDA_ENV="${CONDA_ENV:-finesplat}"
E="${FINESPLAT_ENV:-$HOME/miniconda3/envs/$CONDA_ENV}"
[ -x "$E/bin/python" ] || { echo "❌ 缺 $E/bin/python（可用 CONDA_ENV=<你的env名> 或 FINESPLAT_ENV=<env绝对路径> 指定）" >&2; exit 1; }

# ── 自动探测 CUDA_HOME 与 include ──
# 🔴 CUDA_HOME 与 include 必须**分开**定（实测踩到的坑）：
#   conda env 的 `targets/x86_64-linux/bin/nvcc` 只是**指向 env 根的软链**
#   （`-> ../../../bin/nvcc`），所以把 CUDA_HOME 指到 `targets/x86_64-linux`
#   时 nvcc 能找到，但 nvcc 会在 `$CUDA_HOME/nvvm/bin` 之外找 cicc →
#   `sh: 1: cicc: not found`（实际 cicc 在 env 根的 `nvvm/bin/`）。
#   ⇒ **CUDA_HOME 一律优先取 env 根**（那里 nvcc/nvvm/cicc 齐备）；
#     include 则在三个候选里找，哪个有 cuda_runtime_api.h 用哪个。
CUDA_HOME="${CUDA_HOME:-}"
if [ -z "$CUDA_HOME" ]; then
    for cand in "$E" "$HOME/miniconda3/envs/vggt_human" /usr/local/cuda; do
        # 必须同时有 nvcc 与 nvvm/bin/cicc，否则 nvcc 编译 .cu 会失败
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
    echo "   你的 env 可能没装 cuda-toolkit。装：conda install -n $CONDA_ENV -c nvidia cuda-toolkit" >&2
    echo "   或用 CUDA_HOME=/path/to/cuda 指定外部 toolkit" >&2
    exit 1
fi
[ -n "$CUDA_HOME" ] && export CUDA_HOME
# CPATH 让 nvcc/g++ 找到头文件（头文件不在 $CUDA_HOME/include 时必需）
export CPATH="$CUDA_INC:${CPATH:-}"
export PATH="$E/bin:/usr/bin:/bin"
# CC/CXX 默认不覆盖；用户显式给了才用（gsplat 报 unsupported 时才需要）
[ -n "${CC:-}" ] && export CC
[ -n "${CXX:-}" ] && export CXX

echo "  ✅ env    : $E"
echo "  ✅ CUDA   : ${CUDA_HOME:-（未找到 nvcc，仅用头文件）}"
echo "  ✅ include: $CUDA_INC"

REPO="${REPO:-/mnt/c/code/FineSplat}"
CKPT="${CKPT:-/mnt/d/dataset/测试数据/前馈重建训练结果/B003-ABLATION_448_P8_GPP64_e3/ckpt_0000000000080000.pt}"
DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/b003_finesplat}"
IN_RES="${IN_RES:-448}"
TGT_RES="${TGT_RES:-704}"     # 🔴 704 = 与四方榜同分母；改 448 就不同分母
LABEL="${LABEL:-b003}"

[ -f "$CKPT" ] || { echo "❌ 缺 ckpt: $CKPT" >&2; exit 1; }
[ -d "$REPO" ] || { echo "❌ 缺 FineSplat 仓: $REPO" >&2; exit 1; }
[ -d "$DATA_ROOT" ] || { echo "❌ 缺数据根: $DATA_ROOT" >&2; exit 1; }

# ── 官方仓必须干净（这是本方案的核心承诺：仓一行不改）──
# 🔴 只看 `status --porcelain` 会**误报整仓 117 个文件被改**：
#    Windows 侧 core.autocrlf=true → checkout 成 CRLF，WSL 侧 git 按 LF 比较，
#    于是每个 .py 都显示 M（实测 `diff --stat` 是 104244 增 104244 删，
#    纯换行、无一处实质改动）。`update-index --refresh` 也救不了（WSL 与
#    Windows 的 stat 缓存不共享）。
#    正解：`-c core.autocrlf=true` 让 WSL 侧按同样规则归一化；或用
#    `--ignore-cr-at-eol` 只比内容。两者都实测为空 = 真的没改。
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    if git -C "$REPO" -c core.autocrlf=true diff --quiet HEAD -- 2>/dev/null; then
        echo "  ✅ 官方仓干净 @ $(git -C "$REPO" rev-parse --short HEAD)（内容与 HEAD 一致）"
    else
        echo "❌ $REPO 有实质内容改动 —— 本方案要求官方仓一行不改" >&2
        git -C "$REPO" diff HEAD --ignore-cr-at-eol --stat >&2
        exit 1
    fi
fi

echo "🚀 [57] B003 on 官方 FineSplat | label=$LABEL"
echo "  🏋️ ckpt   : $(basename "$CKPT")"
echo "  📐 输入 ${IN_RES}² → 渲染 ${TGT_RES}²（与四方榜同分母）"
echo "  📷 位姿   : cameras_mvp.json（海思端侧）"
echo "  💾 输出   : $OUT_ROOT"
echo "  🔧 repo   : $REPO（不改）"

EXTRA=()
[ "${PLY:-0}" = "1" ] && EXTRA+=(--ply)
[ "${SAVE_RENDER:-0}" = "1" ] && EXTRA+=(--save-render)
[ "${FORCE:-0}" = "1" ] && EXTRA+=(--force)
[ -n "${CASES:-}" ] && EXTRA+=(--cases $CASES)

# 🔴 长跑改代码会破坏 bash 的字节偏移读取 → 跑快照（AGENTS.md §3）
SNAP_DIR="$OUT_ROOT/.snap"
mkdir -p "$SNAP_DIR"
SNAP="$SNAP_DIR/$(basename "$0").$$"
cp "$SCRIPT_DIR/$(basename "$0")" "$SNAP"
cp "$SCRIPT_DIR/57_b003_finesplat.py" "$SNAP_DIR/57_b003_finesplat.$$.py"
bash -n "$SNAP" || { echo "❌ 快照语法检查失败" >&2; exit 1; }

"$E/bin/python" "$SNAP_DIR/57_b003_finesplat.$$.py" \
    --repo "$REPO" --ckpt "$CKPT" \
    --data-root "$DATA_ROOT" --out "$OUT_ROOT" \
    --label "$LABEL" --in-res "$IN_RES" --tgt-res "$TGT_RES" \
    "${EXTRA[@]}"
RC=$?

echo
echo "=== 汇总 ==="
[ $RC -eq 0 ] && echo "  ✅ 完成，产物根: $OUT_ROOT" || echo "  ❌ 退出码 $RC"
echo "  📄 汇总 json: $OUT_ROOT/summary_${LABEL}_${TGT_RES}.json"
echo "  🔴 对拍基准: case1 应为 28.5241 dB（handoff §8）"
exit $RC

#!/usr/bin/env bash
# 57_run_b003_finesplat.sh —— 一键：在**官方 FineSplat 仓**上跑 B003，官方仓一行不改。
#
# ## 回答「要不要改 inference_finesplat.py / 6v/posed.yaml」
#   **都不用改。** 两条路都不走：
#   · 不改 `src/commands/inference_finesplat.py` —— 官方入口把 stage-2 refiner、
#     DA3（1320M / 5GB）与输入=渲染分辨率焊死在一起，B003 三项都不匹配。
#     本方案用 `57a_b003_finesplat.py` 这个**薄壳**继承官方 `Stage1Model`，
#     只覆盖 `_build_geometry_modules`（DA3 置 None），其余（归一化 / raymap /
#     高斯解码 / gsplat 渲染 / PLY 导出）全部调官方实现。
#   · 不改 `src/configs/DL3DV/eval/6v/posed.yaml` —— B003 是 p8/gpp64/448²，
#     与那份 224²/p4/gpp4/6v 无关；混用会形状不匹配。配置写在 57a 的 MODEL_CFG 里，
#     推理时从 yaml 读反而更容易配错。
#
# ## 已实测对拍（2026-12-15，本机 WSL / 3090）
#   case1 self PSNR@704 = **28.5241**，与 handoff §8 的 44 号 gsplat 渲 PLY
#   （28.5241）逐位一致，与 72 号 native（28.5242）差 0.0001 dB。
#   → 官方仓链路与 2Xplat 链路**数值等价**，可以直接用这一份。
#
# ## 环境（三个 env 混搭，handoff §3）
#   python  ← finesplat（要 gsplat / lpips / skimage / imageio）
#   CUDA_HOME ← vggt_human（finesplat 缺 include/cuda_runtime_api.h）
#   gcc/g++ ← flashworld（12.4；系统 13.3 报 unsupported）
#   CUDA_HOME 指错时报错伪装成 `ImportError: cannot import name 'csrc' from 'gsplat'`
#
# 用法：
#   bash 57_run_b003_finesplat.sh                    # 全部 34 例
#   CASES="case1 case6" bash 57_run_b003_finesplat.sh
#   FORCE=1 bash 57_run_b003_finesplat.sh            # 重跑已有结果
#   PLY=1 bash 57_run_b003_finesplat.sh              # 额外导 PLY + cameras.json
#   SAVE_RENDER=1 bash 57_run_b003_finesplat.sh      # 落 704 渲染图
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"

E="$HOME/miniconda3/envs/finesplat"
CU="$HOME/miniconda3/envs/vggt_human"
GCC="$HOME/miniconda3/envs/flashworld/bin"
export CUDA_HOME="$CU"
export PATH="$GCC:$CU/bin:$E/bin:/usr/bin:/bin"
export CC="$GCC/gcc"
export CXX="$GCC/g++"

# ── 前置断言（PLAYBOOK §5.1：缺头文件时 gsplat JIT 失败且报错极具误导性）──
for p in "$E/bin/python" "$CU/include/cuda_runtime_api.h" "$GCC/gcc" "$GCC/g++"; do
    [ -e "$p" ] || { echo "❌ 缺 $p（见 B003_REPRO_HANDOFF.md §3 的 env 混搭）" >&2; exit 1; }
done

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
cp "$SCRIPT_DIR/57a_b003_finesplat.py" "$SNAP_DIR/57a_b003_finesplat.$$.py"
bash -n "$SNAP" || { echo "❌ 快照语法检查失败" >&2; exit 1; }

"$E/bin/python" "$SNAP_DIR/57a_b003_finesplat.$$.py" \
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

#!/usr/bin/env bash
# 43_batch_b003.sh — B003（448²/p8/gpp64 消融 E3 80K）全量 34 例推理 → 导出 PLY + self PSNR。
#
# ## B003 是什么
# 黄区 B200 训的 `ABLATION_448_P8_GPP64_e3` 的 **80K 原始 ckpt**（5.0 GB，非 77 号瘦身版）。
# 架构是 **2Xplat**（不是 FineSplat Stage1Model），与 448 B001 的两处形状差异即 P8/GPP64 的体现：
#   gaussian_decoder.1.weight  1472 vs 92   （1472 = 64×23，gpp64）
#   image_tokenizer.1.weight    768 vs 192  （768 = 8×96，patch 8）
# 所以**不能用 `71_batch_s1_448.sh`**（FineSplat 推理入口会形状不匹配），必须走 72 号的 2Xplat 链路。
#
# ## 口径（对齐 hisilicon_bench 铁律 1/2/3）
#   输入分辨率 448（= 训练分辨率，不外推）
#   渲染分辨率 **704**（强制统一）→ 必须 `--tgt-res 704`（72 号默认 448，不改就与四方榜不同分母）
#   评测视角   10 个输入视角自身（self），与四方榜同口径
#   位姿       cameras_mvp.json（海思端侧），与主榜同源
#   Stage      只跑 Stage-1（2Xplat 本身无 stage-2 精修）
#
# ## 已验证（2026-12-14，case1）
#   · 72 号 native self PSNR = 28.5242
#   · 用导出的 PLY 走 gsplat 渲 704 = 28.5241，逐视角最大差 0.001 dB
#   → **两条链路等价**，B003 可直接用 PLY 走与四方榜完全相同的渲染口径。
#
# ## 环境（PLAYBOOK §5.2 + 三个实测坑）
#   CUDA_HOME=vggt_human（finesplat 缺 cuda_runtime_api.h）
#   gcc 必须 12.4（flashworld env），系统 13.3 报 unsupported
#   中文路径必须用 ASCII 通配符 glob，且要跨两层中文目录：/mnt/d/dataset/*/*/...
#
# 用法：
#   bash 43_batch_b003.sh                    # 全部 34 例
#   CASES="case1 case6" bash 43_batch_b003.sh
#   FORCE=1 bash 43_batch_b003.sh            # 重跑已有结果
#
# B004（E4 depth3x 42 层）用法（2026-12-15 加，全部走 override，脚本本体通用）：
#   CKPT=/mnt/d/dataset/测试数据/前馈重建训练结果/B004-ABLATION_448_P8_GPP64_DEPTH3X/ckpt_0000000000040000.pt \
#   CONFIG=/mnt/c/code/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth3x.yaml \
#   OUT_ROOT=/mnt/d/output/results/hisilicon_bench/b004_e4_40k \
#   LABEL=b004_e4_40k \
#     bash 43_batch_b003.sh
#   ⚠️ CONFIG 必须是 depth3x yaml（6/12/24 层）——配基线 14 层 yaml 时
#   70 号 unexpected 硬门会拦（28 层被静默丢弃，结果完全错）。
#
# B005（E5 cascade 三级联）用法（2026-12-15 加，全部走 override，脚本本体通用）：
#   🔴 必须带 HISI_B200_ENTRY=cascade —— 70 号按它选 12b 注册器构造 Cascade 模型；
#   不带则构造 14 层 KC，602 个 m1./m2./m3. 键全 unexpected 被硬门拦（结果完全错）。
#   CKPT=<20 号导出的 E5 瘦身 pt 绝对路径> \
#   CONFIG=/mnt/c/code/media_code/finesplat/configs/stage1/exp448_p8_gpp64_cascade.yaml \
#   OUT_ROOT=/mnt/d/output/results/hisilicon_bench/b005_e5_<step>k \
#   LABEL=b005_e5_<step>k \
#   HISI_B200_ENTRY=cascade \
#     bash 43_batch_b003.sh
#   ⚠️ CONFIG 必须是 cascade yaml（nlayer 2/4/8 + cascade 段）——配基线/depth3x yaml
#   都会被 70 号硬门拦（键集合对不上）。
#   渲染：ARM=b004_e4_40k python 44_render_b003_704.py
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"

E=$HOME/miniconda3/envs/finesplat
CU=$HOME/miniconda3/envs/vggt_human
GCC=$HOME/miniconda3/envs/flashworld/bin
export CUDA_HOME="$CU"
export PATH="$GCC:$CU/bin:$E/bin:/usr/bin:/bin"
export CC="$GCC/gcc"
export CXX="$GCC/g++"

# 前置断言：CUDA_HOME 缺头文件时 gsplat JIT 会失败且报错极具误导性（PLAYBOOK §5.1）
if [ ! -f "$CUDA_HOME/include/cuda_runtime_api.h" ]; then
    echo "❌ CUDA_HOME=$CUDA_HOME 缺 include/cuda_runtime_api.h" >&2
    exit 1
fi

CKPT="${CKPT:-/mnt/d/dataset/测试数据/前馈重建训练结果/B200消融-ABLATION_448_P8_GPP64_e3/ckpt_0000000000080000.pt}"
REPO="${REPO:-/mnt/c/code/2Xplat}"
CONFIG="${CONFIG:-$MC_DIR/finesplat/configs/stage1/exp448_p8_gpp64_2xplat.yaml}"
DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/b003}"
IN_RES="${IN_RES:-448}"
TGT_RES="${TGT_RES:-704}"
FORCE="${FORCE:-0}"
# label 进 metrics 文件名与 PLY 文件名前缀；B004 必须 override（2026-12-15 加）
LABEL="${LABEL:-b003}"

[ -f "$CKPT" ] || { echo "❌ 缺 ckpt: $CKPT" >&2; exit 1; }
[ -d "$REPO" ] || { echo "❌ 缺 2Xplat 仓: $REPO" >&2; exit 1; }

if [ -z "${CASES:-}" ]; then
    CASES=$(ls -d "$DATA_ROOT"/case*_nopose_recentered 2>/dev/null \
        | sed 's|.*/\(case[0-9]*\)_nopose_recentered|\1|' | sort -V | tr '\n' ' ')
fi
N=$(echo $CASES | wc -w)

echo "🚀 [43] B003 批量推理（2Xplat 链路）| $N 例 | label=$LABEL"
echo "  🏋️ ckpt   : $(basename "$CKPT")"
echo "  📐 输入 ${IN_RES}² → 渲染 ${TGT_RES}²（与四方榜同分母）"
echo "  📷 位姿   : cameras_mvp.json（海思端侧）"
echo "  💾 输出   : $OUT_ROOT"
echo "  🔧 repo   : $REPO"

mkdir -p "$OUT_ROOT"
OK=0; SKIP=0; FAIL=0; FAILED=""

for CASE in $CASES; do
    OUT="$OUT_ROOT/$CASE"
    if [ -f "$OUT/metrics_${LABEL}.json" ] && [ "$FORCE" != "1" ]; then
        echo "⏭️  [$CASE] 已有结果，跳过"
        SKIP=$((SKIP+1)); continue
    fi
    mkdir -p "$OUT"
    # 🔴 glob 必须从 DATA_ROOT 拼，**不能写死 `/mnt/d/dataset/*/*/`**
    #    （2026-12-15 修：换机器/换数据根目录时写死路径会直接 glob 不到场景）。
    #    直接用 $DATA_ROOT/$CASE_nopose_recentered/cameras_mvp.json —— 不需要通配，
    #    因为 72 号只吃 glob 匹配到的第一个场景，给精确路径同样成立。
    CAM_JSON="$DATA_ROOT/${CASE}_nopose_recentered/cameras_mvp.json"
    if [ ! -f "$CAM_JSON" ]; then
        echo "  ❌ [$CASE] 缺相机 $CAM_JSON" >&2
        FAIL=$((FAIL+1)); FAILED="$FAILED $CASE"; continue
    fi
    "$E/bin/python" "$MC_DIR/finesplat/72_rebuild_views.py" \
        --repo "$REPO" --config "$CONFIG" \
        --ckpt "$CKPT" --label "$LABEL" \
        --scenes-glob "$CAM_JSON" \
        --n-scenes 1 \
        --in-res "$IN_RES" --tgt-res "$TGT_RES" \
        --num-input 10 --num-target 10 \
        --out "$OUT" --ply \
        >"$OUT/log.log" 2>&1
    RC=$?
    if [ $RC -ne 0 ]; then
        echo "  ❌ [$CASE] 失败 rc=$RC，见 $OUT/log.log" >&2
        FAIL=$((FAIL+1)); FAILED="$FAILED $CASE"; continue
    fi
    PSNR=$(grep -oE 'self +PSNR = [0-9.]+' "$OUT/log.log" | head -1 | grep -oE '[0-9.]+$')
    NPT=$(grep -oE 'n_points[^0-9]*[0-9]+' "$OUT/log.log" | head -1 | grep -oE '[0-9]+$')
    echo "  ✅ [$CASE] self PSNR@${TGT_RES} = ${PSNR:-?} dB | points=${NPT:-?}"
    OK=$((OK+1))
done

echo
echo "=== 汇总 ==="
echo "  ✅ 成功 $OK | ⏭️ 跳过 $SKIP | ❌ 失败 $FAIL"
[ -n "$FAILED" ] && echo "  失败案例:$FAILED"
echo "  产物根: $OUT_ROOT"
echo "  下一步: 44_render_b003_704.py（用 PLY 走四方榜同款 gsplat 渲染口径）"

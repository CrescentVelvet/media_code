#!/usr/bin/env bash
# 75_batch_e6_2_fiveway_videos.sh — E6-2 r0 五臂内插轨迹视频（海思 v2 34 例口径）。
#
# 五臂（PLY 全部由 43 号批量推理导出，同一 2Xplat 归一化系、同一 cameras_mvp.json）：
#   e8_start ← e8a1_50k_v2      起点 E8-1-A1 50K（画质基线）
#   a1_60k   ← e6_2_a1_60k      A1：深度 + RGB 联合训练（几何收益成立）
#   a2_60k   ← e6_2_a2_60k      A2：depth-only（几何最强、颜色崩）
#   b2_60k   ← e6_2_b2_60k      B2：A2 起 + V1 渲染侧 detach（几何漂移）
#   b3_12k   ← e6_2_b3_12k      B3：A2 几何严格冻结 + 只训 192 行颜色
#
# 复用 26 号的 b003 通道：它就是「2Xplat 归一化系 PLY + cameras_mvp.json」的通用渲染入口，
# 与臂无关（69 号的 e8_768_* 也是走这条）。26 号输出落在 <out>/b003/，渲完搬到 <OUT>/<case>/<arm>/。
#
# 用法：
#   bash 75_batch_e6_2_fiveway_videos.sh                       # 默认 6 例代表
#   CASES="case1 case6" bash 75_batch_e6_2_fiveway_videos.sh
#   ARMS="b3_12k" bash 75_batch_e6_2_fiveway_videos.sh         # 只补某一臂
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

if [ ! -f "$CUDA_HOME/include/cuda_runtime_api.h" ]; then
    echo "❌ CUDA_HOME=$CUDA_HOME 缺 include/cuda_runtime_api.h" >&2
    exit 1
fi

HB_ROOT="${HB_ROOT:-/mnt/d/output/results/hisilicon_bench}"
DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT_ROOT="${OUT_ROOT:-$HB_ROOT/e6_2_fiveway_video}"
# 与 43 号推理同一份 yaml（bias −6.9 / −2.0，scene_scale 与 b005_eval 一致）
export FLOP_CONFIG="${FLOP_CONFIG:-$MC_DIR/finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
SIZE="${SIZE:-704}"
FPS="${FPS:-24}"
FPS_PER_SEG="${FPS_PER_SEG:-12}"
CRF="${CRF:-20}"

declare -A ROOT_OF=(
    [e8_start]="$HB_ROOT/e8a1_50k_v2"
    [a1_60k]="$HB_ROOT/e6_2_a1_60k"
    [a2_60k]="$HB_ROOT/e6_2_a2_60k"
    [b2_60k]="$HB_ROOT/e6_2_b2_60k"
    [b3_12k]="$HB_ROOT/e6_2_b3_12k"
)
# 默认 6 例：覆盖 self PSNR 高/中/低与两臂差异最大的 case
CASES="${CASES:-case1 case6 case8 case16 case26 case31}"
ARMS="${ARMS:-e8_start a1_60k a2_60k b2_60k b3_12k}"

N=$(echo $CASES | wc -w)
echo "🚀 [75] E6-2 五臂轨迹视频 | $N case × $(echo $ARMS | wc -w) 臂"
echo "  📁 输出 : $OUT_ROOT"
echo "  ⚙️  CONFIG : $(basename "$FLOP_CONFIG")"
echo "  🎥 ${SIZE}² @ ${FPS}fps，${FPS_PER_SEG} 帧/段，CRF $CRF"

mkdir -p "$OUT_ROOT"
FAIL=0
i=0

render_arm() {
    local case="$1" arm="$2" root="$3"
    local tmp="$OUT_ROOT/$case/.$arm.tmp"
    rm -rf "$tmp"
    "$E/bin/python" "$SCRIPT_DIR/26_render_threeway_video.py" \
        --case "$case" --out "$tmp" --data-root "$DATA_ROOT" \
        --b003-root "$root" \
        --size "$SIZE" --fps "$FPS" --frames-per-seg "$FPS_PER_SEG" \
        --arms "b003" --crf "$CRF"
    local rc=$?
    if [ $rc -ne 0 ] || [ ! -d "$tmp/b003" ]; then
        echo "  ❌ $case $arm 渲染失败 rc=$rc" >&2
        rm -rf "$tmp"
        return 1
    fi
    mkdir -p "$OUT_ROOT/$case/$arm"
    rm -rf "$OUT_ROOT/$case/$arm/frames"
    mv "$tmp/b003/frames" "$OUT_ROOT/$case/$arm/frames"
    mv "$tmp/b003/walkthrough.mp4" "$OUT_ROOT/$case/$arm/walkthrough.mp4" 2>/dev/null
    rm -rf "$tmp"
    return 0
}

for case in $CASES; do
    i=$((i+1))
    echo "── [$i/$N] $case"
    for arm in $ARMS; do
        root="${ROOT_OF[$arm]:-}"
        if [ -z "$root" ] || [ ! -d "$root/$case" ]; then
            echo "  ❌ $case $arm：缺 $root/$case" >&2
            FAIL=$((FAIL+1)); continue
        fi
        render_arm "$case" "$arm" "$root" || FAIL=$((FAIL+1))
    done
done

echo
echo "=== 汇总 ==="
echo "  ✅ 完成 $((N-FAIL))/$N | ❌ 失败 $FAIL"
echo "  产物根: $OUT_ROOT"

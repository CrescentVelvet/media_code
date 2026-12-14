#!/usr/bin/env bash
# 45_batch_fiveway_videos.sh — 五方内插轨迹视频批处理。
#
# ## 五臂
#   hisi   海思竞品            海思端侧系（stage1_cameras.json）
#   fs224  FineSplat 原版      FineSplat 归一化系（自带 cameras.json）
#   fs448  448 增训 B001       FineSplat 归一化系
#   b002   896 增训 B002       FineSplat 归一化系（裸 PLY，相机借 fs448）
#   b003   448/p8/gpp64 消融   **2Xplat 归一化系**（cameras_mvp.json 现算）
#
# 🔴 b003 的系与前四臂都不同，**不能借 fs448 的相机**（会整体错位）。
#    归一化复用 `73_interp_fourway_video.cams_from_mvp_json()`，不自己重写。
#
# ## 复用
# 前四臂在 `fourway_video/` 里已有 109 帧（2026-12-12 产出，逐字节验证过），
# 这里硬链接过来只重编码，**只光栅化 b003** → 省 4/5 时间。
#
# ## 环境（PLAYBOOK §2.11）
#   python=finesplat（imageio） CUDA_HOME=vggt_human（头文件） gcc=flashworld（12.4）
#
# 用法：
#   bash 45_batch_fiveway_videos.sh
#   CASES="case1 case6" bash 45_batch_fiveway_videos.sh
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

E=$HOME/miniconda3/envs/finesplat
CU=$HOME/miniconda3/envs/vggt_human
GCC=$HOME/miniconda3/envs/flashworld/bin
export CUDA_HOME="$CU"
export PATH="$GCC:$CU/bin:$E/bin:/usr/bin:/bin"
export CC="$GCC/gcc"
export CXX="$GCC/g++"

# 前置断言：CUDA_HOME 缺头文件时 gsplat JIT 失败且报错极具误导性（PLAYBOOK §5.1）
if [ ! -f "$CUDA_HOME/include/cuda_runtime_api.h" ]; then
    echo "❌ CUDA_HOME=$CUDA_HOME 缺 include/cuda_runtime_api.h" >&2
    exit 1
fi

DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
FS448_ROOT="${FS448_ROOT:-/mnt/d/output/results/hisilicon_bench/fs448}"
B002_PLY_ROOT="${B002_PLY_ROOT:-/mnt/d/dataset/测试数据/前馈重建训练结果/ply_448_896_B001_46k}"
B003_ROOT="${B003_ROOT:-/mnt/d/output/results/hisilicon_bench/b003}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/fiveway_video}"
REUSE_FROM="${REUSE_FROM:-/mnt/d/output/results/hisilicon_bench/fourway_video}"
SIZE="${SIZE:-704}"
FPS="${FPS:-24}"
FPS_PER_SEG="${FPS_PER_SEG:-12}"
CRF="${CRF:-20}"
ARMS="${ARMS:-hisi,fs224,fs448,b002,b003}"

if [ -z "${CASES:-}" ]; then
    CASES=$(ls -d "$DATA_ROOT"/case*_nopose_recentered 2>/dev/null \
        | sed 's#.*/##; s#_nopose_recentered##' \
        | sort -t e -k2 -n | tr '\n' ' ')
fi
N=$(echo $CASES | wc -w)

echo "🚀 [45] 五方轨迹视频 | $N case × arms=$ARMS"
echo "  📁 输出: $OUT_ROOT"
echo "  ♻️  复用源: $REUSE_FROM（前四臂只重编码）"
echo "  🎥 ${SIZE}² @ ${FPS}fps，${FPS_PER_SEG} 帧/段，CRF $CRF"

mkdir -p "$OUT_ROOT"
FAIL=0
i=0
for case in $CASES; do
    i=$((i+1))
    echo "── [$i/$N] $case"
    # 前四臂硬链接复用（b003 必须现渲）
    for arm in $(echo "$ARMS" | tr ',' ' '); do
        [ "$arm" = "b003" ] && continue
        OLD="$REUSE_FROM/$case/$arm/frames"
        DST="$OUT_ROOT/$case/$arm/frames"
        if [ -d "$OLD" ] && [ ! -d "$DST" ]; then
            mkdir -p "$(dirname "$DST")"
            if ! cp -al "$OLD" "$DST" 2>/dev/null; then
                mkdir -p "$DST"
                if ln -f "$OLD"/*.png "$DST"/ 2>/dev/null; then :; else cp -a "$OLD"/. "$DST"/; fi
            fi
            mkdir -p "$OUT_ROOT/$case/$arm"
            "$E/bin/python" - "$DST" "$OUT_ROOT/$case/$arm/walkthrough.mp4" "$FPS" "$CRF" <<'PYEOF' || true
import sys
sys.path.insert(0, "/mnt/c/code/media_code/hisilicon_bench")
from importlib import import_module
m = import_module("26_render_threeway_video")
from pathlib import Path
n = m.write_video(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), crf=int(sys.argv[4]))
print(f"  ♻️  {sys.argv[2]} 复用 {n} 帧重编码")
PYEOF
        fi
    done
    "$E/bin/python" "$SCRIPT_DIR/26_render_threeway_video.py" \
        --case "$case" \
        --out "$OUT_ROOT/$case" \
        --data-root "$DATA_ROOT" \
        --fs448-root "$FS448_ROOT" \
        --b002-ply-root "$B002_PLY_ROOT" \
        --b003-root "$B003_ROOT" \
        --size "$SIZE" --fps "$FPS" --frames-per-seg "$FPS_PER_SEG" \
        --arms "$ARMS" --crf "$CRF" --reuse-frames
    if [ $? -ne 0 ]; then
        echo "  ❌ $case 失败" >&2
        FAIL=$((FAIL+1))
    fi
done

echo
echo "=== 汇总 ==="
echo "  ✅ 完成 $((N-FAIL))/$N | ❌ 失败 $FAIL"
echo "  产物根: $OUT_ROOT"

#!/usr/bin/env bash
# 四方（海思 / FineSplat 原版224 / 448增训B001 / 896增训B002）逐 case 轨迹视频批量渲染。
#
# 与三方版（26 号脚本逐个手跑）的区别：把 34 case 的循环固化下来，arm 可配。
# b002 是**裸 PLY，无 cameras.json**，相机借 fs448 同名 cameras.json（同归一化系，
# 见 36_render_b002_704.py 头注释的质心实测）。
#
# ⚠️ 必须显式给 CUDA_HOME，否则 gsplat JIT 失败并被静默吞成
#    AttributeError: 'NoneType' has no attribute 'CameraModelType'
#
# ⚠️⚠️ 关键：**python 用 finesplat，CUDA_HOME 用 vggt_human** —— 跨 env 混搭，不是笔误。
#    这是 2026-12-10 手工跑通三方视频时的组合，本轮我把它改成「两边都用 finesplat」，
#    结果全量失败。两个 env 各缺一半，必须互补：
#
#    | 需要的东西 | vggt_human | finesplat |
#    |---|---|---|
#    | gsplat 预编译/可编译 | ✅ py310_cu121 缓存就绪 | ❌ 需 JIT，且默认找不到头文件 |
#    | CUDA 头 cuda_runtime_api.h | ✅ `$env/include/` | ⚠️ 只在 `$env/targets/x86_64-linux/include/` |
#    | imageio（写帧/编码） | ❌ 无（2026-12-12 才补装，且缺 imageio_ffmpeg） | ✅ imageio + imageio_ffmpeg 内置 ffmpeg |
#    | ffmpeg 可执行 | ✅ `$env/bin/ffmpeg` | ✅ 由 imageio_ffmpeg 提供 |
#
#    所以：`PY=finesplat/python`（要 imageio）+ `CUDA_HOME=vggt_human`（要 include/ 里的
#    CUDA 头）。把 CUDA_HOME 指到 finesplat 根目录时，torch 找 `$CUDA_HOME/include`
#    找不到 cuda_runtime_api.h，报：
#        c10/cuda/CUDAStream.h:3:10: fatal error: cuda_runtime_api.h: No such file or directory
#    然后被 gsplat 的 _backend 包成 `ImportError: cannot import name 'csrc'`
#    + `_jit_compile() missing 2 required positional arguments`，表面症状与真因完全不像。
#
# ⚠️ 另一个坑：`export VAR="${VAR:-default}"` 会**沿用外部已设值**。
#    10 号那次之所以成功，是因为我手写的 wrapper 里 export 了 CUDA_HOME=vggt_human；
#    换成不设该变量的全量 wrapper 后，默认值（当时写的 finesplat）生效，才炸的。
#
# 用法：
#   bash 37_render_fourway_videos.sh              # 全量 34 case × 4 arm
#   CASES="case1 case6" bash 37_render_fourway_videos.sh
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$HOME/miniconda3/envs/finesplat/bin/python}"

# CUDA_HOME 指向 **vggt_human**（不是因为要用它的 python，而是因为它有 include/cuda_runtime_api.h）
export CUDA_HOME="${CUDA_HOME:-$HOME/miniconda3/envs/vggt_human}"
export CC="${CC:-x86_64-conda-linux-gnu-gcc}"
export CXX="${CXX:-x86_64-conda-linux-gnu-g++}"
export PATH="$CUDA_HOME/bin:/usr/bin:/bin"

OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/fourway_video}"
DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
FS448_ROOT="${FS448_ROOT:-/mnt/d/output/results/hisilicon_bench/fs448}"
B002_PLY_ROOT="${B002_PLY_ROOT:-/mnt/d/dataset/测试数据/前馈重建训练结果/ply_448_896_B001_46k}"
ARMS="${ARMS:-hisi,fs224,fs448,b002}"
SIZE="${SIZE:-704}"
FPS="${FPS:-24}"
FPS_PER_SEG="${FPS_PER_SEG:-12}"
CRF="${CRF:-20}"

CASES="${CASES:-}"
if [ -z "$CASES" ]; then
    CASES=$(ls -d "$DATA_ROOT"/case*_nopose_recentered 2>/dev/null \
            | sed 's#.*/##; s#_nopose_recentered##' \
            | sort -t e -k2 -n | tr '\n' ' ')
fi
N=$(echo $CASES | wc -w)

# 已渲过的 arm 直接硬链接复用（同卷瞬间完成），只渲缺的。
# 依据：2026-12-12 实测 case1 的 hisi/fs224/fs448 共 327 帧与此前三方版**逐字节相同**
# （复用 26 号脚本同一套轨迹与 PLY，代码路径未变），所以不必重渲。
REUSE_FROM="${REUSE_FROM:-/mnt/d/output/results/hisilicon_bench/threeway_video}"

echo "🚀 [37] 四方轨迹视频 | $N case × arms=$ARMS"
echo "  📁 输出: $OUT_ROOT"
echo "  ♻️  复用源: $REUSE_FROM（有则硬链接，不重渲）"
echo "  🎥 ${SIZE}² @ ${FPS}fps，${FPS_PER_SEG} 帧/段，CRF $CRF"

mkdir -p "$OUT_ROOT"
FAIL=0
i=0
for case in $CASES; do
    i=$((i+1))
    echo "── [$i/$N] $case"
    # 三个旧 arm 若已在复用源渲过，硬链接过来（省一次光栅化）；b002 是新增，旧目录没有
    for arm in $(echo "$ARMS" | tr ',' ' '); do
        [ "$arm" = "b002" ] && continue
        OLD="$REUSE_FROM/$case/$arm/frames"
        NEW="$OUT_ROOT/$case/$arm/frames"
        if [ -d "$OLD" ] && [ ! -d "$NEW" ]; then
            mkdir -p "$(dirname "$NEW")"
            if ! cp -al "$OLD" "$NEW" 2>/dev/null; then
                mkdir -p "$NEW"; cp -a "$OLD"/. "$NEW"/ 2>/dev/null
            fi
            echo "  ♻️  $arm: 复用 $OLD（$(ls "$NEW" | wc -l) 帧）"
        fi
    done
    "$PY" "$SCRIPT_DIR/26_render_threeway_video.py" \
        --case "$case" \
        --out "$OUT_ROOT/$case" \
        --data-root "$DATA_ROOT" \
        --fs448-root "$FS448_ROOT" \
        --b002-ply-root "$B002_PLY_ROOT" \
        --size "$SIZE" --fps "$FPS" --frames-per-seg "$FPS_PER_SEG" \
        --arms "$ARMS" --crf "$CRF" --reuse-frames
    if [ $? -ne 0 ]; then
        echo "  ❌ $case 失败" >&2
        FAIL=$((FAIL+1))
    fi
done

if [ "$FAIL" -ne 0 ]; then
    echo "❌ $FAIL/$N 个 case 失败" >&2
    exit 1
fi
echo "🎉 Done: $OUT_ROOT（$N case × $(echo $ARMS | tr ',' '\n' | wc -l) arm）"

#!/usr/bin/env bash
# 64_batch_sixway_e6_videos.sh — 六方内插轨迹视频（五方复用 + E6 depth supervision 新渲）。
#
# 由 58 号（E5 版）复制：E6 推理结构与 B003 相同、同在 2Xplat 归一化系，
# 相机同样走 _b003_c2w_intr()，只是 PLY 根目录与 yaml 换成 E6 的。
#
# ## 六臂
#   hisi / fs224 / fs448 / b002 / b003   ← 复用 fiveway_video 的 109 帧
#   b004   448²/p8/gpp64 + **随机背景 + alpha_dense_loss**（E6，E3 C80K 续训 120K）
#
# 🔴 E6 与 B003 同在 2Xplat 归一化系，相机都走 `cameras_mvp.json`。
#    26 号里两者共用 `_b003_c2w_intr()`；FLOP_CONFIG 传 E6 的 depth_supervision yaml
#    （结构与基线相同，scene_scale 一致），保持「yaml 跟着 arm 走」的纪律。
#
# 用法：
#   bash 64_batch_sixway_e6_videos.sh
#   CASES="case1 case6" bash 64_batch_sixway_e6_videos.sh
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
    echo "❌ CUDA_HOME=$CUDA_HOME 缺 include/cuda_runtime_api.h（PLAYBOOK §5.1）" >&2
    exit 1
fi

DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
FS448_ROOT="${FS448_ROOT:-/mnt/d/output/results/hisilicon_bench/fs448}"
B002_PLY_ROOT="${B002_PLY_ROOT:-/mnt/d/dataset/测试数据/前馈重建训练结果/ply_448_896_B001_46k}"
B003_ROOT="${B003_ROOT:-/mnt/d/output/results/hisilicon_bench/b003}"
E6_ROOT="${E6_ROOT:-/mnt/d/output/results/hisilicon_bench/e6_depthsup_120k}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/sixway_e6_video}"
REUSE_FROM="${REUSE_FROM:-/mnt/d/output/results/hisilicon_bench/fiveway_video}"
# 🔴 E5 的相机归一化必须用 cascade yaml（26 号读 FLOP_CONFIG）
export FLOP_CONFIG="${FLOP_CONFIG:-$MC_DIR/finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml}"
SIZE="${SIZE:-704}"
FPS="${FPS:-24}"
FPS_PER_SEG="${FPS_PER_SEG:-12}"
CRF="${CRF:-20}"
OLD_ARMS="${OLD_ARMS:-hisi fs224 fs448 b002 b003}"

if [ -z "${CASES:-}" ]; then
    CASES=$(ls -d "$DATA_ROOT"/case*_nopose_recentered 2>/dev/null \
        | sed 's#.*/##; s#_nopose_recentered##' \
        | sort -t e -k2 -n | tr '\n' ' ')
fi
N=$(echo $CASES | wc -w)

echo "🚀 [64] 六方轨迹视频（E6）| $N case"
echo "  📁 输出     : $OUT_ROOT"
echo "  ♻️  复用源   : $REUSE_FROM（五臂只重编码）"
echo "  🆕 新渲     : b004（E6 depth supervision）← $E6_ROOT"
echo "  ⚙️  CONFIG   : $(basename "$FLOP_CONFIG")"
echo "  🎥 ${SIZE}² @ ${FPS}fps，${FPS_PER_SEG} 帧/段，CRF $CRF"

mkdir -p "$OUT_ROOT"
FAIL=0
i=0
for case in $CASES; do
    i=$((i+1))
    echo "── [$i/$N] $case"
    for arm in $OLD_ARMS; do
        OLD="$REUSE_FROM/$case/$arm/frames"
        DST="$OUT_ROOT/$case/$arm/frames"
        if [ -d "$OLD" ] && [ ! -d "$DST" ]; then
            mkdir -p "$(dirname "$DST")"
            if ! cp -al "$OLD" "$DST" 2>/dev/null; then
                mkdir -p "$DST"
                if ln -f "$OLD"/*.png "$DST"/ 2>/dev/null; then :; else cp -a "$OLD"/. "$DST"/; fi
            fi
        fi
    done
    # 🔴 26 号的 b003 通道渲出来的帧落在 <out>/b003/ 下，要改名成 b004。
    #    但 **b003 自己的帧也复用在这个目录**（五方复用），不能整目录 mv！
    #    （2026-12-15 实测踩坑：整目录 mv 会把 b003 的帧一起带走，
    #     导致 b003 变空、b004 里混着 b003 的旧帧。）
    #    做法：先让 26 号渲到临时目录，再把 b004 的帧/mp4 搬进正式位置。
    TMP_OUT="$OUT_ROOT/$case/.b004_tmp"
    rm -rf "$TMP_OUT"
    "$E/bin/python" "$SCRIPT_DIR/26_render_threeway_video.py" \
        --case "$case" \
        --out "$TMP_OUT" \
        --data-root "$DATA_ROOT" \
        --fs448-root "$FS448_ROOT" \
        --b002-ply-root "$B002_PLY_ROOT" \
        --b003-root "$E6_ROOT" \
        --size "$SIZE" --fps "$FPS" --frames-per-seg "$FPS_PER_SEG" \
        --arms "b003" --crf "$CRF"
    if [ $? -ne 0 ]; then
        echo "  ❌ $case b004 渲染失败" >&2
        rm -rf "$TMP_OUT"
        FAIL=$((FAIL+1)); continue
    fi
    if [ -d "$TMP_OUT/b003" ]; then
        mkdir -p "$OUT_ROOT/$case/b004"
        rm -rf "$OUT_ROOT/$case/b004/frames"
        mv "$TMP_OUT/b003/frames" "$OUT_ROOT/$case/b004/frames"
        mv "$TMP_OUT/b003/walkthrough.mp4" "$OUT_ROOT/$case/b004/walkthrough.mp4" 2>/dev/null
    fi
    rm -rf "$TMP_OUT"
    # 前五臂重编码（帧已硬链接过来）
    "$E/bin/python" - "$OUT_ROOT/$case" "$OLD_ARMS" "$FPS" "$CRF" <<'PYEOF' || true
import sys
sys.path.insert(0, "/mnt/c/code/media_code/hisilicon_bench")
from importlib import import_module
from pathlib import Path
m = import_module("26_render_threeway_video")
out, arms, fps, crf = Path(sys.argv[1]), sys.argv[2].split(), int(sys.argv[3]), int(sys.argv[4])
for arm in arms:
    fd = out / arm / "frames"
    if fd.is_dir():
        n = m.write_video(fd, out / arm / "walkthrough.mp4", fps, crf=crf)
        print(f"  ♻️  {arm}: 复用 {n} 帧重编码")
PYEOF
done

echo
echo "=== 汇总 ==="
echo "  ✅ 完成 $((N-FAIL))/$N | ❌ 失败 $FAIL"
echo "  产物根: $OUT_ROOT"

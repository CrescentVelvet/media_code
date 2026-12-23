#!/usr/bin/env bash
# 69_batch_fiveway_e8_videos.sh — 五方内插轨迹视频（三臂复用 + E8 两个 ckpt 新渲）。
#
# 由 64 号（E7 六方版）改写。五臂：
#   hisi / fs448 / b003        ← 复用 fiveway_video 的帧（只重编码）
#   e8_768_6k                   ← 43 号 LABEL=e8_768_6k 的 PLY（768²/p8/gpp16，续训 6K）
#   e8_768_26k                ← 43 号 LABEL=e8_768_26k 的 PLY（同配方，再续 20K）
#
# 🔴 E8 与 B003 同在 2Xplat 归一化系，相机走 cameras_mvp.json，26 号里共用
#    `_b003_c2w_intr()`；FLOP_CONFIG 传 E8 的评测 yaml（结构键与 768 训练 yaml 相同，
#    scene_scale 一致），保持「yaml 跟着 arm 走」的纪律。
# 🔴 26 号的 b003 通道把帧落在 <out>/b003/，每个新臂渲到独立临时目录再搬到正式位置，
#    不能整目录 mv（会把复用的 b003 帧一起带走，见 PLAYBOOK §2.15）。
#
# 用法：
#   bash 69_batch_fiveway_e8_videos.sh
#   NEW_ARMS="e8_768_40k e8_768_40k_accpose" bash 69_batch_fiveway_e8_videos.sh   # 只渲指定臂（位姿根按臂自动选）
#   CASES="case1 case6" bash 69_batch_fiveway_e8_videos.sh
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
B003_ROOT="${B003_ROOT:-/mnt/d/output/results/hisilicon_bench/b003}"
B002_PLY_ROOT="${B002_PLY_ROOT:-/mnt/d/dataset/测试数据/前馈重建训练结果/ply_448_896_B001_46k}"
E8_6K_ROOT="${E8_6K_ROOT:-/mnt/d/output/results/hisilicon_bench/e8_768_6k}"
E8_40K_ROOT="${E8_40K_ROOT:-/mnt/d/output/results/hisilicon_bench/e8_768_40k}"
E8_40K_ACCPOSE_ROOT="${E8_40K_ACCPOSE_ROOT:-/mnt/d/output/results/hisilicon_bench/e8_768_40k_accpose}"
DATA_ROOT_ACCPOSE="${DATA_ROOT_ACCPOSE:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v3_accpose}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/fiveway_e8_video}"
REUSE_FROM="${REUSE_FROM:-/mnt/d/output/results/hisilicon_bench/fiveway_video}"
export FLOP_CONFIG="${FLOP_CONFIG:-$MC_DIR/finesplat/configs/stage1/exp768_p8_gpp16_b005_eval.yaml}"
SIZE="${SIZE:-704}"
FPS="${FPS:-24}"
FPS_PER_SEG="${FPS_PER_SEG:-12}"
CRF="${CRF:-20}"
OLD_ARMS="${OLD_ARMS:-hisi fs448 b003}"

if [ -z "${CASES:-}" ]; then
    CASES=$(ls -d "$DATA_ROOT"/case*_nopose_recentered 2>/dev/null \
        | sed 's#.*/##; s#_nopose_recentered##' \
        | sort -t e -k2 -n | tr '\n' ' ')
fi
N=$(echo $CASES | wc -w)

echo "🚀 [69] 五方轨迹视频（E8）| $N case"
echo "  📁 输出     : $OUT_ROOT"
echo "  ♻️  复用源   : $REUSE_FROM（三臂只重编码）"
echo "  🆕 新渲     : ${NEW_ARMS:-e8_768_6k e8_768_40k}（位姿根：v2=$DATA_ROOT ；v3=$DATA_ROOT_ACCPOSE）"
echo "  ⚙️  CONFIG   : $(basename "$FLOP_CONFIG")"
echo "  🎥 ${SIZE}² @ ${FPS}fps，${FPS_PER_SEG} 帧/段，CRF $CRF"

mkdir -p "$OUT_ROOT"
FAIL=0
i=0
render_arm() {
    # $1 case  $2 arm 名  $3 PLY 根目录
    local case="$1" arm="$2" root="$3"
    local tmp="$OUT_ROOT/$case/.$arm.tmp"
    rm -rf "$tmp"
    "$E/bin/python" "$SCRIPT_DIR/26_render_threeway_video.py" \
        --case "$case" --out "$tmp" --data-root "$droot" \
        --fs448-root "$FS448_ROOT" --b002-ply-root "$B002_PLY_ROOT" \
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
    # NEW_ARMS 可只渲其中一臂（例：换臂时只渲新臂，旧臂的帧已存在）
    for arm in ${NEW_ARMS:-e8_768_6k e8_768_40k}; do
        # 位姿根目录按臂选：*_accpose 臂用 v3_accpose，其余用 v2（26 号 --data-root）
        droot="$DATA_ROOT"; case "$arm" in *_accpose) droot="$DATA_ROOT_ACCPOSE" ;; esac
        case "$arm" in
            e8_768_6k) root="$E8_6K_ROOT" ;;
            e8_768_40k) root="$E8_40K_ROOT" ;;
            e8_768_40k_accpose) root="$E8_40K_ACCPOSE_ROOT" ;;
            *) echo "  ❌ 未知 arm $arm" >&2; continue 2 ;;
        esac
        render_arm "$case" "$arm" "$root" || { FAIL=$((FAIL+1)); continue 2; }
    done
    # 复用的三臂重编码（帧已硬链接过来）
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

#!/usr/bin/env bash
# 76_prep_ppt_video_assets.sh — 为 PPT 准备压缩视频副本与首帧封面。
#
# 输入：75 号产物 <OUT_ROOT>/<case>/<arm>/walkthrough.mp4（704² / 24fps / CRF 20，约 1.5 MB/段）
# 输出：
#   $ASSET_ROOT/video/<case>_<arm>.mp4   嵌入 PPT 用的压缩副本（同分辨率，CRF 26）
#   $ASSET_ROOT/poster/<case>_<arm>.jpg  首帧封面（create_video 的 poster_image）
#
# 为什么要压：17 例 × 5 臂 = 85 段，原片直嵌 PPT 约 135 MB；CRF 26 约降到 1/3，
# 704² 分辨率与帧率不变，PPT 里的观感差异肉眼难辨。
#
# 用法：
#   bash 76_prep_ppt_video_assets.sh
#   CASES="case1 case2" ARMS="e8_start b3_12k" bash 76_prep_ppt_video_assets.sh
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
E=$HOME/miniconda3/envs/finesplat
FFMPEG="$E/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2"

HB_ROOT="${HB_ROOT:-/mnt/d/output/results/hisilicon_bench}"
OUT_ROOT="${OUT_ROOT:-$HB_ROOT/e6_2_fiveway_video}"
ASSET_ROOT="${ASSET_ROOT:-/mnt/d/ppt/_src/20261228-E6-2五方对比A1A2B2B3/assets}"
CRF="${CRF:-26}"
PRESET="${PRESET:-slow}"

CASES="${CASES:-case1 case2 case3 case4 case5 case8 case9 case12 case17 case18 case19 case21 case22 case23 case25 case28 case30}"
ARMS="${ARMS:-e8_start a1_60k a2_60k b2_60k b3_12k}"

if [ ! -x "$FFMPEG" ]; then
    echo "❌ 找不到 ffmpeg：$FFMPEG" >&2
    exit 1
fi

mkdir -p "$ASSET_ROOT/video" "$ASSET_ROOT/poster"
echo "🎬 [76] 压缩 + 抽首帧 | $(echo $CASES | wc -w) case × $(echo $ARMS | wc -w) 臂"
echo "  📁 资产根 : $ASSET_ROOT"
echo "  ⚙️  CRF $CRF / preset $PRESET（分辨率与帧率不变）"

FAIL=0
N=0
for case in $CASES; do
    for arm in $ARMS; do
        src="$OUT_ROOT/$case/$arm/walkthrough.mp4"
        dst="$ASSET_ROOT/video/${case}_${arm}.mp4"
        jpg="$ASSET_ROOT/poster/${case}_${arm}.jpg"
        N=$((N+1))
        if [ ! -f "$src" ]; then
            echo "  ❌ 缺源文件 $src" >&2
            FAIL=$((FAIL+1)); continue
        fi
        "$FFMPEG" -y -loglevel error -i "$src" \
            -c:v libx264 -crf "$CRF" -preset "$PRESET" -pix_fmt yuv420p \
            -movflags +faststart "$dst" || { echo "  ❌ 压缩失败 $case $arm" >&2; FAIL=$((FAIL+1)); continue; }
        # 首帧封面：取第 0 帧（正放起点），JPEG 质量 3（约等于 q≈85）
        "$FFMPEG" -y -loglevel error -i "$src" -vframes 1 -q:v 3 "$jpg" \
            || { echo "  ❌ 抽帧失败 $case $arm" >&2; FAIL=$((FAIL+1)); continue; }
    done
    echo "  ✅ $case 完成"
done

echo
echo "=== 汇总 ==="
echo "  ✅ 成功 $((N-FAIL))/$N | ❌ 失败 $FAIL"
echo "  视频总计: $(du -sh "$ASSET_ROOT/video" | cut -f1)"
echo "  封面总计: $(du -sh "$ASSET_ROOT/poster" | cut -f1)"

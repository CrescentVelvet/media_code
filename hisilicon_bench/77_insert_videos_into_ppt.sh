#!/usr/bin/env bash
# 77_insert_videos_into_ppt.sh — 把 76 号准备的压缩视频按页批量嵌进 PPT。
#
# ⚠️ 本脚本在 **Windows 侧（Git Bash）** 运行，不是 WSL：slidep 是 Windows 工具，
#    WSL 里调不到。路径一律写 Windows 形式（D:/...）。76 号在 WSL 跑（用 ffmpeg）。
#
# 每页五臂，坐标沿用第 13 页（成品 960×540 pt）：
#   x = 45 / 220.9 / 396.8 / 572.6 / 748.5，y = 162，167.6 × 167.6
# 封面用 76 号抽的首帧（poster_image），单击播放、循环、静音。
#
# 页序（0-based page_index）：case1→12、case2→13 … case30→28。
# 该页序由 slides_video/v??_*.slide 插入时确定，改页序须同步改本脚本的 CASE_INDEX。
#
# ⚠️ create_video 只写会话，最后必须 save_file 才落盘（本脚本末尾已含）。
#
# 用法：
#   bash 77_insert_videos_into_ppt.sh                 # 全部 17 例
#   CASES="case1 case8" bash 77_insert_videos_into_ppt.sh
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PPTX="${PPTX:-D:/ppt/_src/20261228-E6-2五方对比A1A2B2B3/20261228-E6-2五方对比A1A2B2B3.pptx}"
ASSET_ROOT="${ASSET_ROOT:-D:/ppt/_src/20261228-E6-2五方对比A1A2B2B3/assets}"

CASES="${CASES:-case1 case2 case3 case4 case5 case8 case9 case12 case17 case18 case19 case21 case22 case23 case25 case28 case30}"

# case → 0-based page_index（case1 是第 13 页 = index 12，之后依次 +1）
declare -A CASE_INDEX=(
    [case1]=12  [case2]=13  [case3]=14  [case4]=15  [case5]=16
    [case8]=17  [case9]=18  [case12]=19 [case17]=20 [case18]=21
    [case19]=22 [case21]=23 [case22]=24 [case23]=25 [case25]=26
    [case28]=27 [case30]=28
)
# arm → x_pt
declare -A ARM_X=(
    [e8_start]=45
    [a1_60k]=220.9
    [a2_60k]=396.8
    [b2_60k]=572.6
    [b3_12k]=748.5
)
ARMS="${ARMS:-e8_start a1_60k a2_60k b2_60k b3_12k}"

Y_PT=162
W_PT=167.6
H_PT=167.6

echo "🎞️  [77] 嵌入视频 | $(echo $CASES | wc -w) case × $(echo $ARMS | wc -w) 臂"
echo "  📄 PPTX : $PPTX"

FAIL=0
N=0
for case in $CASES; do
    idx="${CASE_INDEX[$case]:-}"
    if [ -z "$idx" ]; then
        echo "  ❌ 未知 case $case（未在 CASE_INDEX 里）" >&2
        FAIL=$((FAIL+1)); continue
    fi
    for arm in $ARMS; do
        x="${ARM_X[$arm]:-}"
        mp4="$ASSET_ROOT/video/${case}_${arm}.mp4"
        jpg="$ASSET_ROOT/poster/${case}_${arm}.jpg"
        N=$((N+1))
        if [ ! -f "$mp4" ] || [ ! -f "$jpg" ]; then
            echo "  ❌ 缺资产 $case $arm（先跑 76 号）" >&2
            FAIL=$((FAIL+1)); continue
        fi
        out=$(slidep edit call create_video "{\"file_path\":\"$PPTX\",\"page_index\":$idx,\"media_file\":\"$mp4\",\"x_pt\":$x,\"y_pt\":$Y_PT,\"width_pt\":$W_PT,\"height_pt\":$H_PT,\"volume_percent\":0,\"start_mode\":\"click\",\"loop\":true,\"poster_image\":\"$jpg\"}" 2>&1 | tail -1)
        case "$out" in
            *'"ok":true'*) ;;
            *) echo "  ❌ 插入失败 $case $arm : $out" >&2; FAIL=$((FAIL+1));;
        esac
    done
    echo "  ✅ $case（page_index $idx）"
done

echo
echo "=== 保存 ==="
slidep edit call save_file "{\"file_path\":\"$PPTX\"}" 2>&1 | tail -1

echo
echo "=== 汇总 ==="
echo "  ✅ 成功 $((N-FAIL))/$N | ❌ 失败 $FAIL"

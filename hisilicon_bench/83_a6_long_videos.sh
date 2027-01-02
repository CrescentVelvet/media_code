#!/usr/bin/env bash
# 83_a6_long_videos.sh — E6-2-A6 LONG 同轨迹 2x2/2x4 对比视频与静态抽帧。
# 仅渲染已归档 PLY，不重新训练、不改评测数据。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
E=$HOME/miniconda3/envs/finesplat
CU=$HOME/miniconda3/envs/vggt_human
GCC=$HOME/miniconda3/envs/flashworld/bin
export CUDA_HOME="$CU"
export PATH="$GCC:$CU/bin:$E/bin:/usr/bin:/bin"
export CC="$GCC/gcc" CXX="$GCC/g++"
FFMPEG="$HOME/miniconda3/envs/flashworld/bin/ffmpeg"
PY="$HOME/miniconda3/envs/finesplat/bin/python"
DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/dataset/实验结果/E6-2-A6-LONG-60K-开发评测/videos}"
CASES="${CASES:-case11 case16 case25}"
SEED="${SEED:-777}"
FPS="${FPS:-24}"
FPS_PER_SEG="${FPS_PER_SEG:-12}"
CRF="${CRF:-20}"
SIZE="${SIZE:-704}"

declare -A ROOT_OF=(
  [a5_60k]="/mnt/d/dataset/实验结果/E6-2-A5-ABLATION_768_P8_GPP16-60K-重建ply"
  [e8_50k]="/mnt/d/dataset/实验结果/E8-1-A1-ABLATION_768_P8_GPP16-50K-重建ply"
  [a6_5k_old]="/mnt/d/dataset/实验结果/E6-2-A6-ABLATION_768_P8_GPP16-5K-重建ply"
  [a6_long_5k]="/mnt/d/dataset/实验结果/E6-2-A6-LONG_768_P8_GPP16-5K-重建ply"
  [a6_long_10k]="/mnt/d/dataset/实验结果/E6-2-A6-LONG_768_P8_GPP16-10K-重建ply"
  [a6_long_20k]="/mnt/d/dataset/实验结果/E6-2-A6-LONG_768_P8_GPP16-20K-重建ply"
  [a6_long_30k]="/mnt/d/dataset/实验结果/E6-2-A6-LONG_768_P8_GPP16-30K-重建ply"
  [a6_long_40k]="/mnt/d/dataset/实验结果/E6-2-A6-LONG_768_P8_GPP16-40K-重建ply"
  [a6_long_50k]="/mnt/d/dataset/实验结果/E6-2-A6-LONG_768_P8_GPP16-50K-重建ply"
  [a6_long_60k]="/mnt/d/dataset/实验结果/E6-2-A6-LONG_768_P8_GPP16-60K-重建ply"
)

render_arm() {
  local case="$1" arm="$2" root="${ROOT_OF[$2]}"
  local dst="$OUT_ROOT/$case/$arm"
  if [ -f "$dst/walkthrough.mp4" ] && [ "$(find "$dst/frames" -maxdepth 1 -name 'frame_*.png' 2>/dev/null | wc -l)" -ge 109 ]; then
    echo "  ⏭️  $case $arm 已存在，跳过"; return 0
  fi
  [ -d "$root/$case" ] || { echo "❌ 缺 PLY 目录 $root/$case" >&2; return 1; }
  local tmp="$OUT_ROOT/$case/.$arm.tmp"; rm -rf "$tmp"
  echo "  🎬 $case $arm"
  "$E/bin/python" "$SCRIPT_DIR/26_render_threeway_video.py" --case "$case" --out "$tmp" \
    --data-root "$DATA_ROOT" --b003-root "$root" --size "$SIZE" --fps "$FPS" \
    --frames-per-seg "$FPS_PER_SEG" --arms b003 --crf "$CRF" >/dev/null 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || [ ! -d "$tmp/b003" ]; then echo "❌ 渲染失败 $case $arm rc=$rc" >&2; rm -rf "$tmp"; return 1; fi
  mkdir -p "$dst"; rm -rf "$dst/frames"; mv "$tmp/b003/frames" "$dst/frames"; mv "$tmp/b003/walkthrough.mp4" "$dst/walkthrough.mp4"; rm -rf "$tmp"
}

compose4() {
  local case="$1" out="$2" a="$3" b="$4" c="$5" d="$6"
  "$FFMPEG" -y -loglevel error -i "$OUT_ROOT/$case/$a/walkthrough.mp4" -i "$OUT_ROOT/$case/$b/walkthrough.mp4" \
    -i "$OUT_ROOT/$case/$c/walkthrough.mp4" -i "$OUT_ROOT/$case/$d/walkthrough.mp4" \
    -filter_complex "[0:v][1:v]hstack=inputs=2[top];[2:v][3:v]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]" \
    -map "[v]" -c:v libx264 -preset medium -crf "$CRF" -pix_fmt yuv420p -movflags +faststart "$out"
}

compose_grid_frame() {
  local case="$1" idx="$2" out="$3" a="$4" b="$5" c="$6" d="$7"
  local f; f=$(printf 'frame_%04d.png' "$idx")
  "$FFMPEG" -y -loglevel error -i "$OUT_ROOT/$case/$a/frames/$f" -i "$OUT_ROOT/$case/$b/frames/$f" \
    -i "$OUT_ROOT/$case/$c/frames/$f" -i "$OUT_ROOT/$case/$d/frames/$f" \
    -filter_complex "[0:v][1:v]hstack=inputs=2[top];[2:v][3:v]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]" \
    -map "[v]" -frames:v 1 "$out"
}

mkdir -p "$OUT_ROOT"
FAIL=0
for case in $CASES; do
  echo "=== $case ==="
  for arm in a5_60k e8_50k a6_5k_old a6_long_60k; do render_arm "$case" "$arm" || FAIL=$((FAIL+1)); done
  if [ "$case" = case25 ]; then
    for arm in a6_long_5k a6_long_10k a6_long_20k a6_long_30k a6_long_40k a6_long_50k; do render_arm "$case" "$arm" || FAIL=$((FAIL+1)); done
  fi
  compose4 "$case" "$OUT_ROOT/$case/named_4arm.mp4" a5_60k e8_50k a6_5k_old a6_long_60k || FAIL=$((FAIL+1))
  # deterministic anonymous permutation of the four core arms
  read -r -a ANON <<< "$("$PY" -c 'import random; a=["a5_60k","e8_50k","a6_5k_old","a6_long_60k"]; random.Random(777).shuffle(a); print(" ".join(a))')"
  compose4 "$case" "$OUT_ROOT/$case/anon_4arm.mp4" "${ANON[0]}" "${ANON[1]}" "${ANON[2]}" "${ANON[3]}" || FAIL=$((FAIL+1))
  "$PY" - "$case" "${ANON[0]}" "${ANON[1]}" "${ANON[2]}" "${ANON[3]}" <<'PY' > "$OUT_ROOT/$case/anon_4arm_map.json"
import json,sys
case,*arms=sys.argv[1:]
print(json.dumps({"case":case,"seed":777,"layout":{"top_left":arms[0],"top_right":arms[1],"bottom_left":arms[2],"bottom_right":arms[3]},"note":"人工盲评材料；AI 抽帧观察不能代替人工盲评通过"},ensure_ascii=False,indent=2))
PY
  for idx in 0 6 18 30 54 78 102; do compose_grid_frame "$case" "$idx" "$OUT_ROOT/$case/grid_4arm_${idx}.png" a5_60k e8_50k a6_5k_old a6_long_60k || FAIL=$((FAIL+1)); done
done

# case25: 2x4 trend across 5K..60K + A5
if [ -d "$OUT_ROOT/case25/a6_long_50k" ] && [ -f "$OUT_ROOT/case25/a6_long_60k/walkthrough.mp4" ]; then
  A=(a6_long_5k a6_long_10k a6_long_20k a6_long_30k a6_long_40k a6_long_50k a6_long_60k a5_60k)
  "$FFMPEG" -y -loglevel error \
    -i "$OUT_ROOT/case25/${A[0]}/walkthrough.mp4" -i "$OUT_ROOT/case25/${A[1]}/walkthrough.mp4" \
    -i "$OUT_ROOT/case25/${A[2]}/walkthrough.mp4" -i "$OUT_ROOT/case25/${A[3]}/walkthrough.mp4" \
    -i "$OUT_ROOT/case25/${A[4]}/walkthrough.mp4" -i "$OUT_ROOT/case25/${A[5]}/walkthrough.mp4" \
    -i "$OUT_ROOT/case25/${A[6]}/walkthrough.mp4" -i "$OUT_ROOT/case25/${A[7]}/walkthrough.mp4" \
    -filter_complex "[0:v][1:v][2:v][3:v]hstack=inputs=4[top];[4:v][5:v][6:v][7:v]hstack=inputs=4[bot];[top][bot]vstack=inputs=2[v]" \
    -map "[v]" -c:v libx264 -preset medium -crf "$CRF" -pix_fmt yuv420p -movflags +faststart "$OUT_ROOT/case25/trend_2x4.mp4" || FAIL=$((FAIL+1))
  "$PY" - <<'PY' > "$OUT_ROOT/case25/trend_2x4_map.json"
import json
print(json.dumps({"case":"case25","layout":{"top":[f"a6_long_{s}k" for s in (5,10,20,30)],"bottom":["a6_long_40k","a6_long_50k","a6_long_60k","a5_60k"]},"note":"A6 LONG 五至六十千步与 A5 60K 同轨迹对照"},ensure_ascii=False,indent=2))
PY
fi

echo "=== DONE failures=$FAIL out=$OUT_ROOT ==="
exit $([ "$FAIL" -eq 0 ] && echo 0 || echo 1)
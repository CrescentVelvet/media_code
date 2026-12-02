#!/usr/bin/env bash
# 16_batch_quad_cases.sh — 对整个海思 v2 样例集批量跑四模式，并导出 PLY 与轨迹视频
#
# 每例产出（都在样例自己的 finesplat/ 下，不污染仓库）：
#   ply/<case>_<mode>.ply       点云，固定命名，便于直接给外部工具
#                               （四模式 + s1_sfm，后者缺位时自动跳过）
#   orbit_<mode>/orbit.mp4      沿该例 context 相机闭环的轨迹渲染（PPT 用）
#   s1_np/ s2_np/ s1_p/ s2_p/   原有四模式产物（metrics/rendering/target）
#   s1_sfm/                     第三位姿来源（COLMAP SfM），单独脚本 17 补跑
#
# 四模式口径见 13_case_quad.sh。批量脚本只做「循环 + 失败隔离 + 汇总」，
# 单例逻辑仍由 13 承担，避免两处口径分叉。
#
# 用法：
#   bash finesplat/16_batch_quad_cases.sh                # 全部 case
#   ONLY=3,7 bash finesplat/16_batch_quad_cases.sh       # 只跑指定编号（调试/补齐）
#
# 可选环境变量：
#   CASES_ROOT   默认 /mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2
#   RENDER_SIZE  轨迹渲染边长，默认 352（PPT 格子 272pt，352 不虚）
#   BITRATE      默认 2M（136 段视频要一起塞进一份 pptx，8M 会让文件到 750MB）
#   FPS          默认 12
#   FRAMES_PER_SEG 默认 8（10 段 → 80 帧 ≈ 6.7 s）
#   FORCE=1      四模式与轨迹视频都重跑
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

CASES_ROOT="${CASES_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
RENDER_SIZE="${RENDER_SIZE:-352}"
FPS="${FPS:-12}"
BITRATE="${BITRATE:-2M}"
FRAMES_PER_SEG="${FRAMES_PER_SEG:-8}"
FORCE="${FORCE:-0}"

[ -d "$CASES_ROOT" ] || { echo "❌ CASES_ROOT 不存在: $CASES_ROOT" >&2; exit 1; }

SUMMARY="$CASES_ROOT/_batch_quad_summary.csv"
if [ "$FORCE" = "1" ] || [ ! -f "$SUMMARY" ]; then
    echo "case,mode,psnr,ssim,lpips,infer_sec,video" > "$SUMMARY"
fi

pick_cases() {
    local all=()
    while IFS= read -r d; do all+=("$d"); done < <(
        find "$CASES_ROOT" -maxdepth 1 -type d -name 'case*_nopose_recentered' | sort -V)
    if [ -z "${ONLY:-}" ]; then
        printf '%s\n' "${all[@]}"
        return
    fi
    local want n d
    IFS=',' read -ra want <<< "$ONLY"
    for n in "${want[@]}"; do
        d="$CASES_ROOT/case${n}_nopose_recentered"
        [ -d "$d" ] || { echo "⚠️  跳过 case$n（目录不存在）" >&2; continue; }
        printf '%s\n' "$d"
    done
}

mapfile -t CASES < <(pick_cases)
echo "🚀 [16] 批量四模式：${#CASES[@]} 例 @ $CASES_ROOT"

for idx in "${!CASES[@]}"; do
    CASE_DIR="${CASES[$idx]}"
    CASE_NAME="$(basename "$CASE_DIR")"
    SHORT="${CASE_NAME%%_*}"
    echo
    echo "════════ [$((idx + 1))/${#CASES[@]}] $CASE_NAME ════════"

    if ! CASE_DIR="$CASE_DIR" FORCE="$FORCE" bash "$SCRIPT_DIR/13_case_quad.sh"; then
        echo "❌ [$CASE_NAME] 四模式失败，跳过本例" >&2
        continue
    fi

    FS="$CASE_DIR/finesplat"
    SCENE="$SHORT"
    mkdir -p "$FS/ply"

    # 五个 tag：四模式 + s1_sfm。s1_sfm 是后补的第三位姿来源，
    # case6（SfM 只注册 2/10）与 case14（9/10）没有，下面按存在性过滤。
    TAGS=(s1_np s2_np s1_p s2_p)
    [ -d "$FS/s1_sfm" ] && TAGS+=(s1_sfm)

    # 1) PLY 固定命名导出
    for tag in "${TAGS[@]}"; do
        src="$FS/$tag/000001_$SCENE/point_cloud.ply"
        [ -f "$src" ] || { echo "  ⚠️  [$tag] 缺 point_cloud.ply，跳过导出" >&2; continue; }
        cp -f "$src" "$FS/ply/${CASE_NAME}_${tag}.ply"
    done
    echo "  💾 PLY: $FS/ply/（${#TAGS[@]} 份）"

    # 2) 轨迹视频（同一批 context 相机 → 相对轨迹一致，可并排比）
    for tag in "${TAGS[@]}"; do
        ply="$FS/$tag/000001_$SCENE/point_cloud.ply"
        cams="$FS/$tag/000001_$SCENE/cameras.json"
        odir="$FS/orbit_$tag"
        if [ "$FORCE" != "1" ] && [ -f "$odir/orbit.mp4" ]; then
            echo "  ⏭  [$tag] orbit.mp4 已存在"
            continue
        fi
        [ -f "$ply" ] && [ -f "$cams" ] || { echo "  ❌ [$tag] 缺 ply/cameras" >&2; continue; }
        python "$SCRIPT_DIR/07_render_path.py" \
            --ply "$ply" --cameras "$cams" --out "$odir" \
            --frames-per-seg "$FRAMES_PER_SEG" --size "$RENDER_SIZE" --fps "$FPS" \
            --bitrate "$BITRATE" \
            >"$FS/logs/render_$tag.log" 2>&1
        if [ $? -ne 0 ]; then
            echo "  ❌ [$tag] 渲染失败，看 $FS/logs/render_$tag.log" >&2
            tail -5 "$FS/logs/render_$tag.log" >&2
            continue
        fi
        echo "  🎥 [$tag] $(du -h "$odir/orbit.mp4" | cut -f1)"
    done

    # 3) 汇总追加
    python - "$FS" "$CASE_NAME" "$SUMMARY" <<'PY'
import csv
import json
import sys
from pathlib import Path

fs, case, summary = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
short = case.split("_")[0]
tags = ["s1_np", "s2_np", "s1_p", "s2_p"]
if (fs / "s1_sfm").is_dir():
    tags.append("s1_sfm")
rows = []
for tag in tags:
    m = fs / tag / f"000001_{short}" / "metrics.json"
    if not m.exists():
        continue
    s = json.loads(m.read_text(encoding="utf-8"))["summary"]
    sec = fs / "logs" / f"{tag}.sec"
    vid = (fs / f"orbit_{tag}" / "orbit.mp4").exists()
    rows.append([case, tag, f"{s['psnr']:.4f}", f"{s['ssim']:.4f}", f"{s['lpips']:.4f}",
                 int(sec.read_text().strip()) if sec.exists() else "",
                 int(vid)])

# 同一 case 重跑时先删旧行，避免 CSV 出现重复
old = []
if summary.exists():
    with summary.open(encoding="utf-8", newline="") as f:
        old = [r for r in csv.reader(f) if r and r[0] != case]
with summary.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerows(old)
    w.writerows(rows)
print("  📊 汇总 +%d 行" % len(rows))
PY
done

echo
echo "🎉 批量结束。汇总：$SUMMARY"

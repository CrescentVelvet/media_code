#!/usr/bin/env bash
# 13_case_quad.sh — 外部样例（端侧管线导出目录）多模式一把跑完，产物落在样例自己的 finesplat/
#
# 为什么要这个脚本：11 只负责把端侧 `*_stage1_cameras.json` 转成 FineSplat 格式，四模式还得
# 手工拼 `STAGE1_ONLY × POSES_JSON`，容易漏掉某一格或用错 SCENE_NAME 导致 metrics 覆盖。
# 这里把「转换 → 各模式跑 → 汇总」串成一条命令，结果按模式分目录，互不覆盖。
#
#   s1_np   Stage 1 纯前馈      × 无位姿（DA3 自预测）
#   s1_p    Stage 1 纯前馈      × 端侧 JSON 位姿（竞品位姿）
#   s2_np   Stage 1 + 4 步精修  × 无位姿
#   s2_p    Stage 1 + 4 步精修  × 端侧 JSON 位姿
#   s1_sfm  Stage 1 纯前馈      × COLMAP SfM 位姿（可选，仅当样例有 colmap_sfm_results/）
#
# 三种「位姿来源」对比看 s1_np / s1_p / s1_sfm 三行：同一 Stage-1 权重、同一批图，
# 只换喂进去的相机，差值即「位姿来源」本身的贡献。
#
# 用法：
#   CASE_DIR=/mnt/d/dataset/.../case2_nopose_recentered bash finesplat/13_case_quad.sh
#
# 可选环境变量：
#   OUT_ROOT     默认 $CASE_DIR/finesplat（各模式产物 + logs + 汇总）
#   RESIZE       默认 224（官方推理口径）
#   NUM_VIEWS    默认读 JSON 的 viewCount
#   CAM_JSON     样例里有多份 *_stage1_cameras.json 时显式指定
#   SCENE_NAME   默认取目录名第一个 `_` 之前的部分（case2_nopose_recentered → case2）
#   FORCE=1      已有 metrics.json 也重跑（默认跳过，便于断点续跑）
#   STAGE1_CKPT  Stage-1-only 权重，默认 $MODEL_DIR/stage1_from_finesplat_224res.pt
#   SFM_NPZ      SfM 结果路径，默认 $CASE_DIR/colmap_sfm_results/cameras.npz
#   SKIP_SFM=1   不跑 s1_sfm（默认只要 npz 存在就跑）
#   SFM_ALLOW_PARTIAL=1  SfM 注册不全时也跑（需配合裁剪后的图片目录，见 11a 头部）
#
# 注意：中文路径经 wsl.exe 传参会被吞，务必写进脚本文件再执行，或先 cd 到仓库根用相对路径。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

CASE_DIR="${CASE_DIR:?❌ 指定 CASE_DIR=<样例目录>（含 images/ 与 *_stage1_cameras.json）}"
CASE_DIR="$(cd "$CASE_DIR" && pwd)" || { echo "❌ CASE_DIR 不存在"; exit 1; }
OUT_ROOT="${OUT_ROOT:-$CASE_DIR/finesplat}"
RESIZE="${RESIZE:-224}"
FORCE="${FORCE:-0}"
STAGE1_CKPT="${STAGE1_CKPT:-$MODEL_DIR/stage1_from_finesplat_224res.pt}"

IMAGES_DIR="$CASE_DIR/images"
[ -d "$IMAGES_DIR" ] || { echo "❌ 缺图片目录 $IMAGES_DIR" >&2; exit 1; }
[ -f "$STAGE1_CKPT" ] || {
    echo "❌ 缺 Stage-1 权重 $STAGE1_CKPT（先跑 09_make_stage1_ckpt.py）" >&2; exit 1; }

if [ -n "${CAM_JSON:-}" ]; then
    CAM_JSON="$(cd "$(dirname "$CAM_JSON")" && pwd)/$(basename "$CAM_JSON")"
else
    mapfile -t _cams < <(find "$CASE_DIR" -maxdepth 1 -name '*_stage1_cameras.json' | sort)
    if [ ${#_cams[@]} -ne 1 ]; then
        echo "❌ 样例里应恰好有一份 *_stage1_cameras.json，实际 ${#_cams[@]} 份；用 CAM_JSON= 显式指定" >&2
        exit 1
    fi
    CAM_JSON="${_cams[0]}"
    unset _cams
fi

SCENE_NAME="${SCENE_NAME:-$(basename "$CASE_DIR" | cut -d_ -f1)}"
NUM_VIEWS="${NUM_VIEWS:-$(python -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["viewCount"])' "$CAM_JSON")}"
N_IMAGES=$(find "$IMAGES_DIR" -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) | wc -l)
[ "$N_IMAGES" -eq "$NUM_VIEWS" ] || {
    echo "❌ 图片 $N_IMAGES 张 ≠ JSON viewCount $NUM_VIEWS" >&2; exit 1; }

mkdir -p "$OUT_ROOT/logs"
CAM_OUT="$OUT_ROOT/${SCENE_NAME}_cameras_finesplat.json"

echo "🚀 [13] 四模式：$CASE_DIR"
echo "  🖼  输入   : $N_IMAGES 张（$(python -c '
import sys
from pathlib import Path
try:
    from PIL import Image
    p = sorted(Path(sys.argv[1]).glob("*.png"))[0]
    w, h = Image.open(p).size
    print(f"{w}×{h}")
except Exception:
    print("?")
' "$IMAGES_DIR")），viewCount=$NUM_VIEWS"
echo "  📷 位姿   : $CAM_JSON"
echo "  💾 输出   : $OUT_ROOT"

# 1) 端侧相机 → FineSplat 格式（内含 OpenGL→CV 翻转与 max|C| 归一，失败会 exit）
python "$SCRIPT_DIR/11_convert_hisilicon_cameras.py" \
    --json "$CAM_JSON" --images "$IMAGES_DIR" --out "$CAM_OUT" || exit 1

# 2) COLMAP SfM 位姿（可选）：npz 已是 OpenCV，不翻轴、不做 max|C| 归一
SFM_OUT=""
if [ "${SKIP_SFM:-0}" != "1" ]; then
    SFM_NPZ="${SFM_NPZ:-$CASE_DIR/colmap_sfm_results/cameras.npz}"
    if [ -f "$SFM_NPZ" ]; then
        SFM_OUT="$OUT_ROOT/${SCENE_NAME}_sfm_cameras.json"
        SFM_ARGS=(--npz "$SFM_NPZ" --images "$IMAGES_DIR" --out "$SFM_OUT")
        [ "${SFM_ALLOW_PARTIAL:-0}" = "1" ] && SFM_ARGS+=(--allow-partial)
        echo "  🧭 SfM   : $SFM_NPZ"
        if ! python "$SCRIPT_DIR/11a_convert_sfm_cameras.py" "${SFM_ARGS[@]}"; then
            echo "⚠️  SfM 位姿转换失败，跳过 s1_sfm（不影响其它模式）" >&2
            SFM_OUT=""
        fi
    else
        echo "  ⏭  SfM   : 无 $SFM_NPZ，跳过 s1_sfm"
    fi
fi

run_mode() {
    local name="$1"; shift
    local out="$OUT_ROOT/$name"
    local metrics="$out/000001_$SCENE_NAME/metrics.json"
    if [ "$FORCE" != "1" ] && [ -f "$metrics" ]; then
        echo "⏭  [$name] 已有 metrics.json，跳过（FORCE=1 可重跑）"
        return 0
    fi
    mkdir -p "$out"
    echo "▶️  [$name] $*"
    local t0 t1
    t0=$(date +%s)
    env IMAGES_DIR="$IMAGES_DIR" SCENE_NAME="$SCENE_NAME" NUM_VIEWS="$NUM_VIEWS" \
        OUT_DIR="$out" RESIZE="$RESIZE" "$@" \
        bash "$SCRIPT_DIR/02_run_inference.sh" \
        >"$OUT_ROOT/logs/$name.log" 2>"$OUT_ROOT/logs/$name.err"
    local rc=$?
    t1=$(date +%s)
    echo "$((t1 - t0))" > "$OUT_ROOT/logs/$name.sec"
    if [ $rc -ne 0 ]; then
        echo "❌ [$name] 失败 exit=$rc，看 $OUT_ROOT/logs/$name.err" >&2
        tail -20 "$OUT_ROOT/logs/$name.err" >&2
        return $rc
    fi
    grep -E '^Average:' "$OUT_ROOT/logs/$name.log" | sed "s/^/   [$name] /"
    return 0
}

set -e
run_mode s2_np
run_mode s1_np STAGE1_ONLY=1 STAGE1_CKPT="$STAGE1_CKPT"
run_mode s2_p  CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$CAM_OUT"
run_mode s1_p  CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$CAM_OUT" STAGE1_ONLY=1 STAGE1_CKPT="$STAGE1_CKPT"
if [ -n "$SFM_OUT" ]; then
    run_mode s1_sfm CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$SFM_OUT" STAGE1_ONLY=1 STAGE1_CKPT="$STAGE1_CKPT"
fi
set +e

# 3) 汇总（按列名重排，`Average` 行列序是 psnr,lpips,ssim）
python - "$OUT_ROOT" "$SCENE_NAME" "$N_IMAGES" "$NUM_VIEWS" "$RESIZE" "$CASE_DIR" <<'PY'
import json
import sys
from pathlib import Path

root, scene, n_img, n_view, resize, case_dir = sys.argv[1:7]
modes = [
    ("s1_np", "Stage-1", "DA3 自预测"),
    ("s1_p", "Stage-1", "竞品位姿"),
    ("s1_sfm", "Stage-1", "SfM 位姿"),
    ("s2_np", "Stage-1+2", "DA3 自预测"),
    ("s2_p", "Stage-1+2", "竞品位姿"),
]

rows = []
for tag, stage, pose in modes:
    m = Path(root) / tag / f"000001_{scene}" / "metrics.json"
    sec = Path(root) / "logs" / f"{tag}.sec"
    if not m.exists():
        rows.append((tag, stage, pose, None, None, None, None))
        continue
    s = json.loads(m.read_text(encoding="utf-8"))["summary"]
    rows.append((tag, stage, pose, s["psnr"], s["ssim"], s["lpips"],
                 float(sec.read_text().strip()) if sec.exists() else None))

def fmt(v, nd):
    return "—" if v is None else f"{v:.{nd}f}"

lines = [
    f"# 多模式汇总：{Path(case_dir).name}",
    "",
    f"- 输入：{n_img} 张，{resize}² 推理（原图见 case 目录），自一致评测（同一批图既是 context 也是 target）",
    "- 三种位姿来源：竞品位姿（端侧 `*_stage1_cameras.json`）/ DA3 自预测 / COLMAP SfM",
    "",
    "| 模式 | 位姿来源 | PSNR↑ | SSIM↑ | LPIPS↓ | 耗时 |",
    "|---|---|---|---|---|---|",
]
for tag, stage, pose, psnr, ssim, lpips, sec in rows:
    lines.append(f"| {stage} | {pose} | {fmt(psnr, 3)} | {fmt(ssim, 4)} | "
                 f"{fmt(lpips, 4)} | {'—' if sec is None else f'{sec:.0f} s'} |")
lines += ["", "目录：`s1_np` / `s2_np` / `s1_p` / `s2_p` / `s1_sfm`；日志在 `logs/`。", ""]
out_md = Path(root) / "quad_summary.md"
out_md.write_text("\n".join(lines), encoding="utf-8", newline="\n")

with (Path(root) / "quad_summary.csv").open("w", encoding="utf-8", newline="\n") as f:
    f.write("mode,stage,pose,psnr,ssim,lpips,seconds\n")
    for tag, stage, pose, psnr, ssim, lpips, sec in rows:
        f.write(f"{tag},{stage},{pose},{psnr},{ssim},{lpips},{sec}\n")

print()
print(out_md.read_text(encoding="utf-8"))
PY

echo "🎉 全部完成：$OUT_ROOT"

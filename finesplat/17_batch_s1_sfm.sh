#!/usr/bin/env bash
# 17_batch_s1_sfm.sh — 对海思 v2 全样例只补跑 s1_sfm（Stage-1 × COLMAP SfM 位姿）
#
# 只做 s1_sfm 一档，不重跑已有的 s1_np/s1_p/s2_*，用于给已完成四模式的样例补第三个位姿来源。
# 汇总口径与 13_case_quad.sh 一致，写 <case>/finesplat/psnr_s1_sfm.txt，
# 全量结果另存 $CASES_ROOT/_batch_s1_sfm_summary.csv。
#
# 用法：
#   bash finesplat/17_batch_s1_sfm.sh
#   ONLY=5,6,14 bash finesplat/17_batch_s1_sfm.sh
#   FORCE=1 bash finesplat/17_batch_s1_sfm.sh          # 已有结果也重跑
#
# 可选环境变量：
#   CASES_ROOT   默认 /mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2
#   RESIZE       默认 224（与 s1_np / s1_p 同口径，必须一致）
#   STAGE1_CKPT  默认 $MODEL_DIR/stage1_from_finesplat_224res.pt
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

CASES_ROOT="${CASES_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
RESIZE="${RESIZE:-224}"
FORCE="${FORCE:-0}"
STAGE1_CKPT="${STAGE1_CKPT:-$MODEL_DIR/stage1_from_finesplat_224res.pt}"

[ -d "$CASES_ROOT" ] || { echo "❌ CASES_ROOT 不存在: $CASES_ROOT" >&2; exit 1; }
[ -f "$STAGE1_CKPT" ] || { echo "❌ 缺 Stage-1 权重 $STAGE1_CKPT" >&2; exit 1; }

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
SUMMARY="$CASES_ROOT/_batch_s1_sfm_summary.csv"
if [ "$FORCE" = "1" ] || [ ! -f "$SUMMARY" ]; then
    echo "case,psnr,ssim,lpips,infer_sec,sfm_registered,sfm_total,status" > "$SUMMARY"
fi

echo "🚀 [17] s1_sfm 批量：${#CASES[@]} 例 @ $CASES_ROOT"
OK=0; FAIL=0; SKIP=0

for idx in "${!CASES[@]}"; do
    CASE_DIR="${CASES[$idx]}"
    CASE_NAME="$(basename "$CASE_DIR")"
    SHORT="${CASE_NAME%%_*}"
    FS="$CASE_DIR/finesplat"
    NPZ="$CASE_DIR/colmap_sfm_results/cameras.npz"
    SFM_JSON="$FS/${SHORT}_sfm_cameras.json"
    OUT="$FS/s1_sfm"
    METRICS="$OUT/000001_$SHORT/metrics.json"

    echo
    echo "════════ [$((idx + 1))/${#CASES[@]}] $CASE_NAME ════════"

    if [ "$FORCE" != "1" ] && [ -f "$METRICS" ]; then
        echo "  ⏭  已有 s1_sfm/metrics.json，跳过（FORCE=1 可重跑）"
        SKIP=$((SKIP + 1))
        continue
    fi
    if [ ! -f "$NPZ" ]; then
        echo "  ⏭  无 SfM 结果（$NPZ），跳过"
        echo "$CASE_NAME,,,,,,,no_sfm" >> "$SUMMARY"
        SKIP=$((SKIP + 1))
        continue
    fi

    mkdir -p "$FS/logs"
    # 1) 转换（--allow-partial 让注册不全的 case 也能出结果；帧数不匹配会在下面拦住）
    if ! python "$SCRIPT_DIR/11a_convert_sfm_cameras.py" \
            --npz "$NPZ" --images "$CASE_DIR/images" --out "$SFM_JSON" --allow-partial \
            >"$FS/logs/sfm_convert.log" 2>&1; then
        echo "  ❌ SfM 转换失败，看 $FS/logs/sfm_convert.log"
        tail -3 "$FS/logs/sfm_convert.log" | sed 's/^/     /'
        echo "$CASE_NAME,,,,,,,convert_failed" >> "$SUMMARY"
        FAIL=$((FAIL + 1))
        continue
    fi
    REG=$(python -c '
import json, sys
b = json.load(open(sys.argv[1], encoding="utf-8"))
print(b["registered"], b.get("total_images") or b["registered"])
' "$SFM_JSON")
    N_REG="${REG%% *}"; N_TOT="${REG##* }"

    # PosedDataset 要求相机数 == 图片数；注册不全的 case 直接记为不可用，
    # 不拿「前 N 张图 + N 个相机」凑，否则 target 视角对不上，指标无意义。
    if [ "$N_REG" != "$N_TOT" ]; then
        echo "  ⚠️  SfM 只注册 $N_REG/$N_TOT 帧，跳过（口径不可比）"
        echo "$CASE_NAME,,,,,,,$N_REG/$N_TOT,partial_sfm" >> "$SUMMARY"
        SKIP=$((SKIP + 1))
        continue
    fi

    # 2) 推理
    T0=$(date +%s)
    mkdir -p "$OUT"
    env IMAGES_DIR="$CASE_DIR/images" SCENE_NAME="$SHORT" NUM_VIEWS="$N_TOT" \
        OUT_DIR="$OUT" RESIZE="$RESIZE" \
        CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$SFM_JSON" \
        STAGE1_ONLY=1 STAGE1_CKPT="$STAGE1_CKPT" \
        bash "$SCRIPT_DIR/02_run_inference.sh" \
        >"$FS/logs/s1_sfm.log" 2>"$FS/logs/s1_sfm.err"
    RC=$?
    T1=$(date +%s)
    echo "$((T1 - T0))" > "$FS/logs/s1_sfm.sec"

    if [ $RC -ne 0 ] || [ ! -f "$METRICS" ]; then
        echo "  ❌ 推理失败 exit=$RC，看 $FS/logs/s1_sfm.err"
        tail -5 "$FS/logs/s1_sfm.err" | sed 's/^/     /'
        echo "$CASE_NAME,,,,,,,$N_REG/$N_TOT,infer_failed" >> "$SUMMARY"
        FAIL=$((FAIL + 1))
        continue
    fi

    LINE=$(python - "$METRICS" "$((T1 - T0))" "$N_REG" "$N_TOT" <<'PY'
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))["summary"]
print(f"{s['psnr']:.4f},{s['ssim']:.4f},{s['lpips']:.4f},{sys.argv[2]},{sys.argv[3]}/{sys.argv[4]},ok")
PY
)
    echo "$CASE_NAME,$LINE" >> "$SUMMARY"
    echo "  ✅ $(echo "$LINE" | cut -d, -f1) dB  ($((T1 - T0)) s)"
    echo "$LINE" | cut -d, -f1 > "$FS/psnr_s1_sfm.txt"
    OK=$((OK + 1))
done

echo
echo "════════ 完成：成功 $OK，失败 $FAIL，跳过 $SKIP ════════"
echo "汇总：$SUMMARY"

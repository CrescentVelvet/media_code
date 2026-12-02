#!/usr/bin/env bash
# 19_ablation_viewcount.sh — 6 图 vs 10 图输入，在**同一批 6 个 GT 视角**上比 PSNR
#
# 为什么要有这个脚本：官方训练是 6/12/24/32 分桶，我们推理一直用 10 图（海思样例原生的
# 10 个采集视角）。10 不在桶里会不会吃亏、减少到 6 图会不会反而更高，需要一个受控实验。
#
# 公平性设计（这是本脚本的全部价值，改动前先读）：
#   1. 分母固定为 6 个视角。两臂都只在这 6 个视角上算 PSNR，绝不出现「10 图渲染 10 个
#      视角」的旧口径——那样分母不同、数字不可比。
#   2. 6 个视角是**均匀抽**的，不是「前 6 张」。`ext_dataset._evenly_spaced(10,6)` 给出
#      下标 [0,2,4,5,7,9]（source 000/006/012/015/021/027），保住完整弧段；只取前 6 会
#      把基线截到 59%，那是「更差的小子集」而不是「6 图配置」。
#   3. 两臂用**同一批** 6 张 GT 图与同一份相机 JSON 切片，唯一变量是 context 视角数。
#   4. 位姿来源固定为竞品位姿（s1_p）与 COLMAP SfM 二选一，默认 s1_p；DA3 自预测位姿
#      在不同视角数下会给出不同位姿，那会把「位姿估计质量」混进「视角数」这个变量。
#
# 用法：
#   # 先小批验证（默认 case1/case6/case14/case12/case24）
#   bash finesplat/19_ablation_viewcount.sh
#   # 指定 case
#   CASES="case1 case16" bash finesplat/19_ablation_viewcount.sh
#   # 换 SfM 位姿做稳健性检查
#   POSE=s1_sfm bash finesplat/19_ablation_viewcount.sh
#
# 结果：$OUT_ROOT/<case>/{v6,v10}/metrics.json + 汇总 vcount_summary.md
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

DATA_ROOT="${DATA_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/hisilicon_bench/vcount_ablation}"
POSE="${POSE:-s1_p}"
CASES="${CASES:-case1 case6 case14 case12 case24}"
N_SUB="${N_SUB:-6}"          # 子集视角数（本实验的唯一自变量）
STAGE1_CKPT="${STAGE1_CKPT:-$MODEL_DIR/stage1_from_finesplat_224res.pt}"
RESIZE="${RESIZE:-224}"
FORCE="${FORCE:-0}"

[ -f "$STAGE1_CKPT" ] || { echo "❌ 缺 Stage-1 权重: $STAGE1_CKPT" >&2; exit 1; }

echo "🚀 [19] 视角数消融：10 图 vs ${N_SUB} 图（同一批 ${N_SUB} 个 GT 视角）"
echo "  📁 数据   : $DATA_ROOT"
echo "  📷 位姿   : $POSE（固定，不让位姿质量混入变量）"
echo "  🏋️ 权重   : $STAGE1_CKPT"
echo "  💾 输出   : $OUT_ROOT"
echo "  🎯 cases  : $CASES"

mkdir -p "$OUT_ROOT"

for CASE in $CASES; do
    CASE_DIR="$DATA_ROOT/${CASE}_nopose_recentered"
    if [ ! -d "$CASE_DIR" ]; then
        echo "⏭️  跳过 $CASE：无 $CASE_DIR" >&2
        continue
    fi

    # 复用既有 s1_p / s1_sfm 推理产出的 cameras.json（context/target 相机同源，已验差 0）
    CAM_JSON=$(ls "$CASE_DIR"/finesplat/"$POSE"/*/cameras.json 2>/dev/null | head -1)
    if [ -z "$CAM_JSON" ]; then
        echo "⏭️  跳过 $CASE：无 $POSE 的 cameras.json（先跑 13/17 生成 PLY 与相机）" >&2
        continue
    fi

    echo
    echo "🔄 [$CASE] 准备两臂输入"
    # 建两套 staging：v6 目录放 6 张（context 与 target 同源）、t6 目录放同一批 6 张 target。
    # v10 臂也指向 t6 作为 TARGET_DIR —— 这正是「10 图输入、只在 6 视角评估」。
    PREP=$(python - "$CASE_DIR" "$CAM_JSON" "$OUT_ROOT/$CASE" "$N_SUB" "$POSE" <<'PY'
import glob, json, os, shutil, sys

case_dir, cam_json, out_case, n_sub, pose = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
import numpy as np
from PIL import Image

blob = json.load(open(cam_json, encoding="utf-8"))
names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(case_dir, "images", "view_*.png")))
n_all = len(names)

# 与 ext_dataset._evenly_spaced 完全同一套下标，保证「A 臂抽到的 6 视角」
# 就是「B 臂被评估的 6 视角」
if n_sub >= n_all:
    idx = list(range(n_all))
else:
    idx = sorted({int(round(i)) for i in np.linspace(0, n_all - 1, n_sub)})

imgs6 = out_case + "/in6"
tgt6 = out_case + "/tg6"
for d in (imgs6, tgt6):
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
for i in idx:
    shutil.copy2(os.path.join(case_dir, "images", names[i]), os.path.join(imgs6, names[i]))
    shutil.copy2(os.path.join(case_dir, "images", names[i]), os.path.join(tgt6, names[i]))

# 相机 JSON 切片：context 与 target 都只保留这 6 个下标
sub = {"convention": blob.get("convention"), "image_size": blob["image_size"],
       "context": {"c2w": [blob["context"]["c2w"][i] for i in idx],
                   "fxfycxcy": [blob["context"]["fxfycxcy"][i] for i in idx]},
       "target": {"c2w": [blob["target"]["c2w"][i] for i in idx],
                  "fxfycxcy": [blob["target"]["fxfycxcy"][i] for i in idx]}}
cam6 = out_case + "/cam6.json"
json.dump(sub, open(cam6, "w", encoding="utf-8"), indent=2)

print("%s %s %s" % (imgs6, tgt6, cam6))
print("   idx=%s  names=%s" % (idx, [names[i] for i in idx]), file=sys.stderr)
PY
)
    if [ -z "$PREP" ]; then echo "❌ [$CASE] 准备失败" >&2; continue; fi
    IMGS6=$(echo "$PREP" | sed -n 1p | awk '{print $1}')
    TGT6=$(echo "$PREP" | sed -n 1p | awk '{print $2}')
    CAM6=$(echo "$PREP" | sed -n 1p | awk '{print $3}')
    echo "  ✅ 6 视角 staging: $IMGS6"

    # A 臂：6 图输入，6 视角评估
    # B 臂：10 图输入（原 images 目录），但 target 换成同一批 6 张 → 分母一致
    run_arm() {
        local arm="$1" image_dir="$2" nview="$3" target="$4"
        local out="$OUT_ROOT/$CASE/$arm"
        if [ -f "$out/000001_$CASE/metrics.json" ] && [ "$FORCE" != "1" ]; then
            echo "  ⏭️  [$CASE/$arm] 已有结果，跳过"
            return 0
        fi
        mkdir -p "$out"
        env IMAGES_DIR="$image_dir" SCENE_NAME="$CASE" NUM_VIEWS="$nview" \
            TARGET_DIR="$target" NUM_TARGET=0 \
            OUT_DIR="$out" RESIZE="$RESIZE" \
            CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$CAM6" \
            STAGE1_ONLY=1 STAGE1_CKPT="$STAGE1_CKPT" \
            bash "$SCRIPT_DIR/02_run_inference.sh" \
            >"$OUT_ROOT/$CASE/logs_$arm.log" 2>&1
        local rc=$?
        if [ $rc -ne 0 ]; then
            echo "  ❌ [$CASE/$arm] 推理失败 rc=$rc，见 $OUT_ROOT/$CASE/logs_$arm.log" >&2
            return 1
        fi
        echo "  ✅ [$CASE/$arm] $(grep -E '^Average:' "$OUT_ROOT/$CASE/logs_$arm.log" | tail -1)"
    }
    mkdir -p "$OUT_ROOT/$CASE"

    # B 臂的相机 JSON 必须含 10 个 context：用原 cameras.json（context=10）
    # 但 target 只 6 个 → 需要一份「context 10 / target 6」的 JSON
    CAM106=$(python - "$CAM_JSON" "$CAM6" "$OUT_ROOT/$CASE/cam10_ctx6_tgt.json" <<'PY'
import json, sys
full = json.load(open(sys.argv[1], encoding="utf-8"))
sub = json.load(open(sys.argv[2], encoding="utf-8"))
out = {"convention": full.get("convention"), "image_size": full["image_size"],
       "context": full["context"], "target": sub["target"]}
out["context"] = {"c2w": full["context"]["c2w"], "fxfycxcy": full["context"]["fxfycxcy"]}
json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), indent=2)
print(sys.argv[3])
PY
)

    run_arm v6  "$IMGS6"                     "$N_SUB"  "$TGT6"
    # B 臂：context 10、target 6 → 用 cam10_ctx6_tgt.json
    B_OUT="$OUT_ROOT/$CASE/v10"
    if [ -f "$B_OUT/000001_$CASE/metrics.json" ] && [ "$FORCE" != "1" ]; then
        echo "  ⏭️  [$CASE/v10] 已有结果，跳过"
    else
        mkdir -p "$B_OUT"
        env IMAGES_DIR="$CASE_DIR/images" SCENE_NAME="$CASE" NUM_VIEWS=10 \
            TARGET_DIR="$TGT6" NUM_TARGET=0 \
            OUT_DIR="$B_OUT" RESIZE="$RESIZE" \
            CAMERA_MODE=gt_pose_gt_intr POSES_JSON="$CAM106" \
            STAGE1_ONLY=1 STAGE1_CKPT="$STAGE1_CKPT" \
            bash "$SCRIPT_DIR/02_run_inference.sh" \
            >"$OUT_ROOT/$CASE/logs_v10.log" 2>&1
        if [ $? -ne 0 ]; then
            echo "  ❌ [$CASE/v10] 推理失败，见 $OUT_ROOT/$CASE/logs_v10.log" >&2
        else
            echo "  ✅ [$CASE/v10] $(grep -E '^Average:' "$OUT_ROOT/$CASE/logs_v10.log" | tail -1)"
        fi
    fi
done

# 汇总
python - "$OUT_ROOT" "$CASES" <<'PY'
import json, os, sys
root, cases = sys.argv[1], sys.argv[2].split()
rows = []
for c in cases:
    rec = {"case": c}
    for arm in ("v6", "v10"):
        m = os.path.join(root, c, arm, f"000001_{c}", "metrics.json")
        if os.path.exists(m):
            d = json.load(open(m, encoding="utf-8"))
            rec[arm] = d
    if "v6" in rec or "v10" in rec:
        rows.append(rec)

def psnr(d):
    if d is None:
        return None
    if isinstance(d, dict):
        for k in ("psnr", "PSNR"):
            if k in d and isinstance(d[k], (int, float)):
                return float(d[k])
        s = d.get("summary")
        if isinstance(s, dict):
            for k in ("psnr", "PSNR"):
                if k in s:
                    return float(s[k])
    return None

lines = ["# 视角数消融：10 图 vs 6 图（同一批 6 个 GT 视角）", "",
         "| case | 6 图输入 | 10 图输入 | 差（6−10） |", "|---|---|---|---|"]
diffs = []
for r in rows:
    a, b = psnr(r.get("v6")), psnr(r.get("v10"))
    fa = "—" if a is None else f"{a:.3f}"
    fb = "—" if b is None else f"{b:.3f}"
    fd = "—" if (a is None or b is None) else f"{a-b:+.3f}"
    if a is not None and b is not None:
        diffs.append(a - b)
    lines.append(f"| {r['case']} | {fa} | {fb} | {fd} |")
if diffs:
    lines += ["", f"- 配对差均值 **{sum(diffs)/len(diffs):+.3f} dB**（n={len(diffs)}，正 = 6 图更好）",
              f"- 6 图胜 {sum(1 for d in diffs if d>0)}/{len(diffs)}"]
out = os.path.join(root, "vcount_summary.md")
open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
print()
print("\n".join(lines))
print(f"\n✅ 汇总写入 {out}")
PY

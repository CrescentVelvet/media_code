#!/usr/bin/env bash
# 25 号：E6-2-A4 UE 人脸掩码 + 鼻/眼/嘴/轮廓子区离线标注（登录节点 CPU）。
# 方案：finesplat/E6_2_A4_FACE_GEOMETRY.md §2.3 / §9。原始 RGB 上做，不用预测图。
# 用法：
#   bash dubai_h100/25_e6_2_a4_ue_face.sh run      # 24 分片并行；日志 $QC_DIR/logs/146b_s*.log
#   bash dubai_h100/25_e6_2_a4_ue_face.sh status
#   bash dubai_h100/25_e6_2_a4_ue_face.sh merge    # 等全部结束后聚合 CSV/summary + _UE_FACE_DONE
#   bash dubai_h100/25_e6_2_a4_ue_face.sh selfcheck
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
FS="$(dirname "$SCRIPT_DIR")/finesplat"
UE_FS="${UE_FS:-$DATASETS_DIR/ue_417_fs}"
QC_DIR="${QC_DIR:-$E6_2_BASE/a4_data/ue_face_qc}"
FACE_LIBS="${A4_FACE_ANNOT_LIBS:-$SHARE_ROOT/envs/face_annot_libs}"
FACE_MODELS="${A4_FACE_MODELS:-$SHARE_ROOT/model/face_models}"
HF_HOME="${HF_HOME:-$SHARE_ROOT/model/hf_cache}"
UE_SHARDS="${UE_SHARDS:-24}"
UE_LIMIT="${UE_LIMIT:-0}"
UE_SKIP_EXISTING="${UE_SKIP_EXISTING:-1}"
UE_LANDMARKS="${UE_LANDMARKS:-1}"
export HF_HOME A4_FACE_ANNOT_LIBS="$FACE_LIBS" A4_FACE_MODELS="$FACE_MODELS"
export A4_FACE_TORCH_THREADS="${A4_FACE_TORCH_THREADS:-8}"
export A4_FACE_CV_THREADS="${A4_FACE_CV_THREADS:-2}"
export A4_FACE_ORT_THREADS="${A4_FACE_ORT_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
if [ -f "$FACE_LIBS/_lib/libGLESv2.so.2" ]; then
    export LD_LIBRARY_PATH="$FACE_LIBS/_lib:${LD_LIBRARY_PATH:-}"
fi

cmd="${1:-run}"
running() { pgrep -fc "[1]46b_annotate_a4_ue_face.py" 2>/dev/null || true; }

if [ "$cmd" = "selfcheck" ]; then
    "$E6_2_PY" "$FS/146b_annotate_a4_ue_face.py" --selfcheck || exit 1
    exit 0
fi

if [ "$cmd" = "status" ]; then
    echo "🔍 [25] UE 人脸标注  进程：$(running)  日志目录：$QC_DIR/logs"
    for log in "$QC_DIR"/logs/146b_s*.log; do
        [ -f "$log" ] && echo "   $(basename "$log"): $(tail -1 "$log" | cut -c1-110)"
    done
    exit 0
fi

if [ "$cmd" = "merge" ]; then
    [ "$(running)" = "0" ] || die "146b 仍在运行，先等它结束"
    ok_cnt=$(grep -l "✅ 清单" "$QC_DIR"/logs/146b_s*.log 2>/dev/null | wc -l)
    want=$(ls "$QC_DIR"/logs/146b_s*.log 2>/dev/null | wc -l)
    [ "$want" -gt 0 ] || die "找不到 $QC_DIR/logs/146b_s*.log"
    [ "$ok_cnt" = "$want" ] || die "有分片未完成（含 ✅ 清单 $ok_cnt/$want）"
    "$E6_2_PY" "$FS/146b_annotate_a4_ue_face.py" --qc-dir "$QC_DIR" --merge-qc || die "merge 失败"
    exit 0
fi

[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | status | merge | selfcheck）"
[ -f "$FS/146b_annotate_a4_ue_face.py" ] || die "缺 $FS/146b_annotate_a4_ue_face.py"
[ -f "$UE_FS/lists/train.txt" ] || die "缺 UE 转换清单 $UE_FS/lists/train.txt"
[ -f "$FACE_MODELS/yunet.onnx" ] || die "缺 YuNet 模型 $FACE_MODELS/yunet.onnx"
[ -f "$FACE_MODELS/faceparser.onnx" ] || die "缺 BiSeNet ONNX 模型 $FACE_MODELS/faceparser.onnx"
[ -f "$FACE_MODELS/face_landmarks_detector.onnx" ] || die "缺 ONNX landmark 模型 $FACE_MODELS/face_landmarks_detector.onnx"
[ -d "$FACE_LIBS" ] || die "缺 face_annot_libs（mediapipe/opencv 5.1）: $FACE_LIBS"
mkdir -p "$QC_DIR/logs" "$QC_DIR/snapshot" "$QC_DIR/overlays"
SNAP="$QC_DIR/snapshot/146b_annotate_a4_ue_face.py"
cp "$FS/146b_annotate_a4_ue_face.py" "$SNAP" || die "脚本快照失败"
"$E6_2_PY" -m py_compile "$SNAP" || die "快照语法错误"
git -C "$REPO_DIR" rev-parse HEAD > "$QC_DIR/snapshot/version" 2>/dev/null || true
echo "🚀 [25] UE face annotate → $QC_DIR  shards=$UE_SHARDS  landmarks=$UE_LANDMARKS  version=$(cat "$QC_DIR/snapshot/version" 2>/dev/null)"
for ((k = 0; k < UE_SHARDS; k++)); do
    args=(--ue-fs "$UE_FS" --qc-dir "$QC_DIR" --models-dir "$FACE_MODELS" --shard "$k/$UE_SHARDS" --limit "$UE_LIMIT")
    [ "$UE_SKIP_EXISTING" = "1" ] && args+=(--skip-existing)
    [ "$UE_LANDMARKS" = "0" ] && args+=(--no-landmarks)
    nohup "$E6_2_PY" "$SNAP" "${args[@]}" > "$QC_DIR/logs/146b_s$k.log" 2>&1 &
done
echo "   ▶ $UE_SHARDS 份已启动；全 Done 后：bash $0 merge"

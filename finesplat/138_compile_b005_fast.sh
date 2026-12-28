#!/usr/bin/env bash
# 640² 快速档。默认十个输入视角（B005_FAST_VIEWS=4 可导出四视角版），Stage 2 每批 2 视角、Stage 3 每批 V/2，INT8 DPT，CPU 解码。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VIEWS="${B005_FAST_VIEWS:-10}"
ROOT="${B005_FAST_DIR:-$HOME/b005_fast640_v${VIEWS}}"
export B005_ONNX_DIR="${B005_ONNX_DIR:-$ROOT/onnx}"
export B005_OMC_DIR="${B005_OMC_DIR:-$ROOT/omc}"
export B005_DPT_OMC_DIR="${B005_DPT_OMC_DIR:-$ROOT/int8}"
CALIB="${B005_DPT_CALIB_DIR:-$ROOT/calib}"
export B005_CKPT="${B005_CKPT:?请设置 B005_CKPT}"
CASE="${B005_CALIB_CASE:?请设置 B005_CALIB_CASE}"
export B005_GPU_ATTN=1 B005_GPU_TOKEN_MAJOR=1 B005_CPU_PROJMATS=1 B005_DISABLE_PROPE=0
export B005_RES=640 B005_VIEWS="$VIEWS"
STEM="b005_k9050_v${VIEWS}_r640"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" || exit 1
conda activate finesplat || exit 1
mkdir -p "$ROOT" "$CALIB" "$B005_DPT_OMC_DIR" || exit 1
cd "$ROOT" || exit 1

echo "🚀 [138] 导出 B005 640²，校验 ${VIEWS} 视角拼接"
python "$SCRIPT_DIR/137_export_b005_batch.py" --res 640 --views "$VIEWS" --ckpt "$B005_CKPT" --out "$B005_ONNX_DIR" || exit 1
# DPT 段逐视角运行，与视角数无关：B005_FAST_REUSE_INT8=<已有 int8 目录> 时直接复用，跳过校准与量化。
if [ -n "${B005_FAST_REUSE_INT8:-}" ]; then
  [ -s "$B005_FAST_REUSE_INT8/p4_int8_omc.omc" ] && [ -s "$B005_FAST_REUSE_INT8/p5_int8_omc.omc" ] || {
    echo "❌ B005_FAST_REUSE_INT8 目录缺少 p4/p5 INT8 omc: $B005_FAST_REUSE_INT8" >&2; exit 1; }
  export B005_DPT_OMC_DIR="$B005_FAST_REUSE_INT8"
  echo "⏭️ [138] 复用已有 INT8 DPT: $B005_DPT_OMC_DIR"
else
python "$SCRIPT_DIR/133_prepare_b005_dpt_calib.py" --res 640 --views "$VIEWS" --ckpt "$B005_CKPT" --case "$CASE" --out "$CALIB" || exit 1
python "$SCRIPT_DIR/136_cut_b005_dpt_raw.py" --src "$B005_ONNX_DIR/${STEM}_p5_dpt_b_v1.onnx" \
  --calib "$CALIB/dpt_ref.npz" --out "$CALIB/p5_raw.onnx" || exit 1

echo "📦 [138] 量化 DPT，保留输出层精度"
conda activate mvp || exit 1
args=(--onnx-dir "$B005_ONNX_DIR" --stem "$STEM" --calib-dir "$CALIB" --out-dir "$B005_DPT_OMC_DIR")
python "$SCRIPT_DIR/135_run_b005_dpt_dopt.py" "${args[@]}" --part p4 || exit 1
python "$SCRIPT_DIR/135_run_b005_dpt_dopt.py" "${args[@]}" --part p5 --p5-raw --exclude /gaussian_decoder.1/MatMul || exit 1
cp "$B005_DPT_OMC_DIR/p5_int8.onnx" "$B005_DPT_OMC_DIR/p5_raw_int8.onnx" || exit 1
B005_DPT_CALIB_DIR="$B005_DPT_OMC_DIR" bash "$SCRIPT_DIR/134_compile_b005_dpt_int8.sh" || exit 1
fi
SKIP_EXPORT=1 B005_SKIP_DPT=1 bash "$SCRIPT_DIR/101_compile_b005_omc.sh" || exit 1
echo "🎉 [138] 快速档编译完成，装机使用 103 -Target B005_RECON_FAST"

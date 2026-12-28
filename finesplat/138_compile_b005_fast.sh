#!/usr/bin/env bash
# 640² 快速档。四个输入视角，两个两视角批次，INT8 DPT，CPU 解码。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${B005_FAST_DIR:-$HOME/b005_fast640}"
export B005_ONNX_DIR="${B005_ONNX_DIR:-$ROOT/onnx}"
export B005_OMC_DIR="${B005_OMC_DIR:-$ROOT/omc}"
export B005_DPT_OMC_DIR="${B005_DPT_OMC_DIR:-$ROOT/int8}"
CALIB="${B005_DPT_CALIB_DIR:-$ROOT/calib}"
export B005_CKPT="${B005_CKPT:?请设置 B005_CKPT}"
CASE="${B005_CALIB_CASE:?请设置 B005_CALIB_CASE}"
export B005_GPU_ATTN=1 B005_GPU_TOKEN_MAJOR=1 B005_CPU_PROJMATS=1 B005_DISABLE_PROPE=0
export B005_RES=640 B005_VIEWS=4
STEM=b005_k9050_v4_r640
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" || exit 1
conda activate finesplat || exit 1
mkdir -p "$ROOT" "$CALIB" "$B005_DPT_OMC_DIR" || exit 1
cd "$ROOT" || exit 1

echo "🚀 [138] 导出 B005 640²，校验四视角拼接"
python "$SCRIPT_DIR/137_export_b005_batch.py" --res 640 --views 4 --ckpt "$B005_CKPT" --out "$B005_ONNX_DIR" || exit 1
python "$SCRIPT_DIR/133_prepare_b005_dpt_calib.py" --res 640 --views 4 --ckpt "$B005_CKPT" --case "$CASE" --out "$CALIB" || exit 1
python "$SCRIPT_DIR/136_cut_b005_dpt_raw.py" --src "$B005_ONNX_DIR/${STEM}_p5_dpt_b_v1.onnx" \
  --calib "$CALIB/dpt_ref.npz" --out "$CALIB/p5_raw.onnx" || exit 1

echo "📦 [138] 量化 DPT，保留输出层精度"
conda activate mvp || exit 1
args=(--onnx-dir "$B005_ONNX_DIR" --stem "$STEM" --calib-dir "$CALIB" --out-dir "$B005_DPT_OMC_DIR")
python "$SCRIPT_DIR/135_run_b005_dpt_dopt.py" "${args[@]}" --part p4 || exit 1
python "$SCRIPT_DIR/135_run_b005_dpt_dopt.py" "${args[@]}" --part p5 --p5-raw --exclude /gaussian_decoder.1/MatMul || exit 1
cp "$B005_DPT_OMC_DIR/p5_int8.onnx" "$B005_DPT_OMC_DIR/p5_raw_int8.onnx" || exit 1
B005_DPT_CALIB_DIR="$B005_DPT_OMC_DIR" bash "$SCRIPT_DIR/134_compile_b005_dpt_int8.sh" || exit 1
SKIP_EXPORT=1 B005_SKIP_DPT=1 bash "$SCRIPT_DIR/101_compile_b005_omc.sh" || exit 1
echo "🎉 [138] 快速档编译完成，装机使用 103 -Target B005_RECON_FAST"

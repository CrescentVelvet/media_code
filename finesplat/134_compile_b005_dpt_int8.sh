#!/usr/bin/env bash
# 134 号（WSL）：用 DOPT Quant_INT8-8 产物编译 B005 DPT 的 p4/p5 两段。
#
# 前置：133 号已生成 p4_int8.onnx / p5_int8.onnx 及 p4_conf / p5_conf。
# 说明：atc_ext.bin 需要 devlib 里的 libascend_hal.so；只把 devlib 追加到
# LD_LIBRARY_PATH 末尾，保持 omg_env.sh 设置的 master/lib64 头置，且不加入
# CANN glibc 目录或系统目录。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${B005_APP_DIR:-/mnt/c/code/LoopGS-BA-ondevice-harmonyos}"
CANN_ROOT="${CANN_HOME:-$HOME/Ascend/cann-9.2.0}"
CALIB_DIR="${B005_DPT_CALIB_DIR:-$HOME/b005_dpt_calib}"
OMC_DIR="${B005_DPT_OMC_DIR:-$CALIB_DIR}"
OMG_ENV="${B005_OMG_ENV:-$APP_DIR/tools/omc_toolchain/omg_env.sh}"

export CANN_HOME="$CANN_ROOT"
[ -f "$OMG_ENV" ] || { echo "❌ ERROR: 找不到 $OMG_ENV" >&2; exit 1; }
[ -f "$CALIB_DIR/p4_int8.onnx" ] && [ -f "$CALIB_DIR/p5_raw_int8.onnx" ] || {
  echo "❌ ERROR: 缺少 $CALIB_DIR/p4_int8.onnx 或 p5_raw_int8.onnx" >&2
  exit 1
}
[ -f "$CALIB_DIR/p4_conf" ] && [ -f "$CALIB_DIR/p5_conf" ] || {
  echo "❌ ERROR: 缺少 DOPT compress_conf 文件（p4_conf / p5_conf）" >&2
  exit 1
}

set +u
source "$OMG_ENV" >/dev/null 2>&1
set -u

# omg_env 会改 HOME；CANN_ROOT 已提前保存，避免路径漂移。
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$CANN_ROOT/x86_64-linux/devlib:$CANN_ROOT/x86_64-linux/devlib/linux/x86_64:$CANN_ROOT/x86_64-linux/lib64"
export PYTHONPATH="$CANN_ROOT/python/site-packages:$CANN_ROOT/omg/tools/tools_ascendc/package/python:${PYTHONPATH:-}"

mkdir -p "$OMC_DIR"
cd "$OMC_DIR" || exit 1

compile_one() {
  local part="$1"
  local onnx_name="$2"
  local input_types="$3"
  local out="$OMC_DIR/${part}_int8_omc"
  local log="$OMC_DIR/${part}_int8_compile.log"
  echo "🚀 [134] 编译 $part ($onnx_name) → $out.omc"
  timeout 1800 atc \
    --framework=5 \
    --model="$CALIB_DIR/${onnx_name}" \
    --output="$out" \
    --soc_version=Kirin9050 \
    --target=omc \
    --use_origin_format=true \
    --weight_data_type=FP16 \
    --compress_conf="$CALIB_DIR/${part}_conf" \
    --input_type="$input_types" \
    --output_type=FP32 > "$log" 2>&1
  local rc=$?
  local sz=0
  [ -f "$out.omc" ] && sz="$(stat -c %s "$out.omc")"
  echo "  $part rc=$rc size=$sz log=$log"
  [ "$rc" -eq 0 ] && [ "$sz" -gt 0 ] || {
    tail -n 80 "$log" >&2
    return 1
  }
  return 0
}

compile_one p4 "p4_int8.onnx" "s2:FP32;s3:FP32" || exit 1
# p5 用 136 号截断后的纯 DPT raw 图：只保留 r2out/s1 两个输入，输出 g_raw，相机/解码在 CPU
compile_one p5 "p5_raw_int8.onnx" "r2out:FP32;s1:FP32" || exit 1
echo "🎉 [134] DPT INT8 编译完成"

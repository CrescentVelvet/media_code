#!/usr/bin/env bash
# 101 号（WSL）：B005 → Kirin 9050 端侧产物。98/137 导出 ONNX → omg 编译 .omc → 拷进 App bundle + 写 manifest.tsv。
#
# 用法（WSL Ubuntu2404，需 conda env finesplat + CANN Kit omg，见 README_k9050_deploy.md）：
#   bash finesplat/101_compile_b005_omc.sh                 # 导出 + 编译 + 入 bundle
#   SKIP_EXPORT=1 bash finesplat/101_compile_b005_omc.sh   # 只重新编译已有 ONNX
#   B005_DISABLE_PROPE=1 bash finesplat/101_compile_b005_omc.sh   # 退化为纯 RoPE（排错用）
#
# 环境变量：
#   B005_CKPT          checkpoint（默认 B005 6k_20）
#   B005_RES           分辨率，默认 256
#   B005_DISABLE_PROPE 1=绕开 PRoPE 退化为纯 RoPE（默认 0；仅排错用）
#   B005_VIEWS         视角数，默认 10
#   B005_ONNX_DIR      ONNX 输出目录，默认 ~/b005_onnx（omg 不接受中文路径，必须在 Linux fs）
#   B005_OMC_DIR       omc 输出目录，默认 ~/b005_omc_parts
#   B005_APP_DIR       App 工程根（ASCII 路径），默认 /mnt/c/code/LoopGS-BA-ondevice-harmonyos
#   B005_OMG_ENV       omg 环境脚本，默认 $B005_APP_DIR/tools/omc_toolchain/omg_env.sh
#   B005_SUFFIX        omc 文件名后缀，默认 _rope / _prope
#   B005_COMPILE_ATC    1 = 走同事的 atc 入口（--use_origin_format=true），默认 0 = omg 直编；两者图审计一致
#   B005_SKIP_DPT      GPU 模式 R>=768 默认 1：沿用 bundle 里已有的 INT8 p4/p5，不重导/不覆盖
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export B005_CKPT="${B005_CKPT:-$(ls /mnt/d/dataset/测试数据/前馈重建训练结果/*/stage1_768b_p8g16_step_0020000_6k_20.pt 2>/dev/null | head -1)}"
export B005_RES="${B005_RES:-256}"
export B005_VIEWS="${B005_VIEWS:-10}"
export B005_DISABLE_PROPE="${B005_DISABLE_PROPE:-0}"
export B005_CPU_PROJMATS="${B005_CPU_PROJMATS:-1}"   # 1 = PRoPE 相机矩阵由 CPU 算（NPU 上算会错），分段 IO 随之变化
export B005_GPU_ATTN="${B005_GPU_ATTN:-0}"
B005_ONNX_DIR="${B005_ONNX_DIR:-$HOME/b005_onnx}"
B005_OMC_DIR="${B005_OMC_DIR:-$HOME/b005_omc_parts}"
B005_APP_DIR="${B005_APP_DIR:-/mnt/c/code/LoopGS-BA-ondevice-harmonyos}"
B005_OMG_ENV="${B005_OMG_ENV:-$B005_APP_DIR/tools/omc_toolchain/omg_env.sh}"
B005_SUFFIX="${B005_SUFFIX:-$([ "$B005_DISABLE_PROPE" = "1" ] && echo _rope || echo _prope)}"
[ "${B005_GPU_ATTN:-0}" = "1" ] && B005_SUFFIX="${B005_SUFFIX}_gpu"
B005_SKIP_DPT="${B005_SKIP_DPT:-$([ "${B005_GPU_ATTN:-0}" = "1" ] && [ "${B005_RES:-256}" -ge 768 ] && echo 1 || echo 0)}"
export TWOXPLAT_REPO="${TWOXPLAT_REPO:-/mnt/c/code/2Xplat}"

REPO_DIR="$(dirname "$SCRIPT_DIR")"
# ≥384² 时 stage2 拆成 p1a/p1b/p1c（与 98 号一致）
if [ "${B005_GPU_ATTN:-0}" = "1" ]; then
  # GPU 注意力模式（137 号）：相邻 post(i-1)+pre(i) 合并为 mid 段，Stage-2 每批 2 视角、Stage-3 每批 V/2 视角
  # 19 段 = stage1 3 + stage2 5 + stage3 9 + DPT 2；链上另有 14 个 GPU 注意力步 + 1 个 CPU 解码步
  G_PARTS="g_s1_tok_pre0 g_s1_mid1 g_s1_end g_s2b_pre0 g_s2b_mid1 g_s2b_mid2 g_s2b_mid3 g_s2b_end g_s3b_pre0 g_s3b_mid1 g_s3b_mid2 g_s3b_mid3 g_s3b_mid4 g_s3b_mid5 g_s3b_mid6 g_s3b_mid7 g_s3b_end"
  if [ "$B005_RES" = 640 ]; then
    { [ "$B005_VIEWS" = 4 ] || [ "$B005_VIEWS" = 10 ]; } && [ "$B005_SKIP_DPT" = 1 ] && [ -n "$B005_DPT_OMC_DIR" ] || {
      echo "❌ 640² 快速档请运行 138_compile_b005_fast.sh" >&2
      exit 1
    }
  elif [ "$B005_VIEWS" != 10 ]; then
    echo "❌ 640² 快速档仅支持 4 / 10 视角，其它分辨率固定 10 视角" >&2
    exit 1
  fi
  if [ "$B005_RES" = 640 ] || [ "$B005_RES" -ge 768 ]; then DPT_PARTS="p4_dpt_a_v1 p5_dpt_raw_v1"; else DPT_PARTS="p4_dpt_a_v1 p5_dpt_b_v1"; fi
  PARTS="$G_PARTS $DPT_PARTS"
  if [ "$B005_SKIP_DPT" = "1" ]; then COMPILE_PARTS="$G_PARTS"; else COMPILE_PARTS="$PARTS"; fi
elif [ "${B005_RES:-256}" -ge 384 ]; then PARTS="p0_tok_s1_v1 p1a_s2 p1b_s2 p1c_s2 p1d_s2 p2_s3a p3_s3b p3b_s3c p3c_s3d p4_dpt_a_v1 p5_dpt_b_v1"; COMPILE_PARTS="$PARTS";
else PARTS="p0_tok_s1_v1 p1_s2 p2_s3a p3_s3b p3b_s3c p3c_s3d p4_dpt_a_v1 p5_dpt_b_v1"; COMPILE_PARTS="$PARTS"; fi
STEM="b005_k9050_v${B005_VIEWS}_r${B005_RES}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate finesplat || { echo "❌ ERROR: conda env finesplat 不存在" >&2; exit 1; }
[ -f "$B005_CKPT" ] || { echo "❌ ERROR: ckpt 不存在 $B005_CKPT" >&2; exit 1; }
[ -f "$B005_OMG_ENV" ] || { echo "❌ ERROR: omg 环境脚本不存在 $B005_OMG_ENV" >&2; exit 1; }
mkdir -p "$B005_ONNX_DIR" "$B005_OMC_DIR"
# IO 类型参数必须用 finesplat 环境的 python 算（下面 source omg_env 后 python 会变成 omg 自带环境，没有 onnx）
PY="$(command -v python)"

# ── 1) 导出 ONNX（GPU 模式走 137 批量导出；普通模式走 98）──
if [ "${SKIP_EXPORT:-0}" != "1" ]; then
  echo "🚀 [101] 导出 ONNX res=${B005_RES} views=${B005_VIEWS} gpu_attn=${B005_GPU_ATTN} skip_dpt=${B005_SKIP_DPT}"
  echo "  🏋️ ckpt: $B005_CKPT"
  echo "  💾 onnx: $B005_ONNX_DIR"
  if [ "${B005_GPU_ATTN:-0}" = "1" ]; then
    _skip_dpt_arg=""; [ "$B005_SKIP_DPT" = "1" ] && _skip_dpt_arg="--skip-dpt"
    ( cd "$REPO_DIR" && B005_GPU_ATTN=1 B005_CPU_PROJMATS="$B005_CPU_PROJMATS" B005_DISABLE_PROPE="$B005_DISABLE_PROPE" \
        python "$SCRIPT_DIR/137_export_b005_batch.py" --res "$B005_RES" --ckpt "$B005_CKPT" \
        --views "$B005_VIEWS" --out "$B005_ONNX_DIR" $_skip_dpt_arg ) > "$B005_ONNX_DIR/k9050_r${B005_RES}_batch.log" 2>&1
    rc=$?
    _log="$B005_ONNX_DIR/k9050_r${B005_RES}_batch.log"; _tag='^\[137\]'
  else
    ( cd "$REPO_DIR" && python "$SCRIPT_DIR/98_export_b005_k9050.py" --res "$B005_RES" --ckpt "$B005_CKPT" \
        --views "$B005_VIEWS" --out "$B005_ONNX_DIR" ) > "$B005_ONNX_DIR/k9050_r${B005_RES}.log" 2>&1
    rc=$?
    _log="$B005_ONNX_DIR/k9050_r${B005_RES}.log"; _tag='^\[98\]'
  fi
  grep -nE "${_tag}|Error|error:|Traceback" "$_log" | grep -v "site-packages/torch/onnx" | tail -40
  [ $rc -eq 0 ] || { echo "❌ FAILED: ONNX 导出 rc=$rc，日志 $_log" >&2; exit 1; }
fi

# ── 2) omg 编译（IO 显式 FP32/FP16；priority 保持 5，15 会编出坏核）──
echo "🚀 [101] omg 编译 → $B005_OMC_DIR"
# 编译环境未修复（omg 包装脚本无补丁）时先跑 105 号：否则 ascendC 内核库的进程内 Python 起不来
_omg_wrap="${CANN_HOME:-$HOME/Ascend/cann-9.2.0}/omg/tools/tools_omg/omg"
[ -f "$_omg_wrap" ] && ! grep -q OMG_FORCE_CANN_LOADER "$_omg_wrap" && bash "$SCRIPT_DIR/105_setup_omg_env.sh"
unset _omg_wrap
declare -A IO_ARGS
for n in $COMPILE_PARTS; do
  f="$B005_ONNX_DIR/${STEM}_${n}.onnx"
  [ -f "$f" ] || { echo "❌ ERROR: 缺 ONNX $f" >&2; exit 1; }
  # GPU 链 g_* 段的中间 I/O 用 FP16：768² 下 q/k/v/x 各 47 MB（FP32），加输入近 300 MB ION，真机「Output tensor alloc failed」；
  # FP16 减半且省掉 CPU 侧 fp32↔fp16 转换。相机矩阵 P/P_inv（每段最后两个输入 in2/in3）与 raymap 保持 FP32；DPT p4/p5 保持 FP32
  IO_ARGS[$n]="$("$PY" - "$f" "$n" <<'PYEOF'
import onnx, os, sys
m = onnx.load(sys.argv[1]); n = sys.argv[2]
atc = os.environ.get("B005_COMPILE_ATC", "0") == "1"   # atc 的 --output_type 只接受单一类型（不能按输出名指定）
g = n.startswith("g_")
def ti(i):
    # 相机矩阵 P / P_inv 是 [.., 4, 4] 的 FP32 输入；按形状判断（单视角 post 段的 Pinv 会被裁掉，按「最后两个输入」会把 x 误判成 FP32）
    def is_mat(x):
        d = [dd.dim_value if dd.HasField("dim_value") else -1 for dd in x.type.tensor_type.shape.dim]
        return len(d) == 4 and d[-1] == 4 and d[-2] == 4
    last2 = {x.name for x in m.graph.input if is_mat(x)}
    if not g or n == "g_s1_tok_pre0" or i.name in last2:
        return "FP32"
    return "FP16"
print("--input_type=" + ";".join(i.name + ":" + ti(i) for i in m.graph.input),
      "--output_type=" + (("FP16" if g else "FP32") if atc else ";".join(o.name + (":FP16" if g else ":FP32") for o in m.graph.output)))
PYEOF
)"
  [ -n "${IO_ARGS[$n]}" ] || { echo "❌ ERROR: 读取 $n 的 IO 失败" >&2; exit 1; }
done
export PY
(
  set +e +u
  source "$B005_OMG_ENV" >/dev/null 2>&1
  cd "$B005_OMC_DIR" || exit 1  # omg 会在 cwd 留 kernel_meta_temp_，别污染仓库
  for n in $COMPILE_PARTS; do
    f="$B005_ONNX_DIR/${STEM}_${n}.onnx"
    output="$B005_OMC_DIR/${STEM}_${n}_omc${B005_SUFFIX}"
    # B005_COMPILE_ONLY：只编译名字匹配（grep -E）的段，其余沿用 B005_OMC_DIR 里已有的 omc（增量编译用）
    if [ -n "${B005_COMPILE_ONLY:-}" ] && ! echo "$n" | grep -Eq "${B005_COMPILE_ONLY}"; then
      [ -s "$output.omc" ] && [ ! -e "$output.pending" ] || { echo "❌ 增量编译缺少成功产物：$n" >&2; exit 1; }
      echo "  ⏭️  $n（沿用已有 omc）"; continue
    fi
    T0=$(date +%s)
    # omg 偶尔在写出文件后崩溃。标记未完成段，防止增量编译误用残留文件。
    touch "$output.pending" || exit 1
    if [ "${B005_COMPILE_ATC:-0}" = "1" ]; then
      # 同事的编译路径：atc 入口（内部 atc_ext.bin → main_graph.air → omg --framework=1 --use_origin_format=true）。
      # atc_ext.bin 需要 x86_64-linux/devlib（omg_env 把 LD_LIBRARY_PATH 过滤成只剩 master/lib64）和 CANN 自带的 tbe Python 包
      _C="${CANN_HOME:-$HOME/Ascend/cann-9.2.0}"
      export LD_LIBRARY_PATH="$_C/x86_64-linux/devlib:$_C/x86_64-linux/devlib/linux/x86_64:$_C/x86_64-linux/lib64:$_C/lib64:${LD_LIBRARY_PATH:-}"
      export PYTHONPATH="$_C/python/site-packages:$_C/omg/tools/tools_ascendc/package/python:${PYTHONPATH:-}"
      timeout 1800 atc --framework=5 --model="$f" --output="$B005_OMC_DIR/${STEM}_${n}_omc${B005_SUFFIX}" --soc_version=Kirin9050 --target=omc \
        --use_origin_format=true --weight_data_type=FP16 ${IO_ARGS[$n]} > "$B005_OMC_DIR/${n}${B005_SUFFIX}.log" 2>&1
      rc=$?
    else
      log="$B005_OMC_DIR/${n}${B005_SUFFIX}.log"
      for attempt in 1 2; do
        timeout 1800 "$OMG_BIN" --model="$f" --framework=5 --platform=kirin9050 --target=omc \
          --weight_data_type=FP16 --enable_multi_core=true ${IO_ARGS[$n]} --output="$output" > "$log" 2>&1
        rc=$?
        if [ "$rc" != 139 ] || [ "$attempt" = 2 ]; then break; fi
        echo "⚠️ omg 编译 $n 返回 139，保留日志并重试一次" >&2
        cp "$log" "$log.first" || exit 1
      done
    fi
    part=$(grep -oE 'partition type [NPU]+:[0-9]+, CPU:[0-9]+' "$B005_OMC_DIR/${n}${B005_SUFFIX}.log" | sort | uniq -c | tr '\n' ';')
    sz=$(stat -c %s "$B005_OMC_DIR/${STEM}_${n}_omc${B005_SUFFIX}.omc" 2>/dev/null || echo 0)
    # 单个 .omc 鉴权上限 ≈192 MiB，超过在真机加载阶段才失败，这里提前拦
    if [ "$rc" != 0 ] || [ "$sz" -le 0 ] || [ "$sz" -gt $((192 * 1048576)) ]; then
      echo "❌ 编译失败或大小异常 $n rc=$rc size=$sz" >&2
      exit 1
    fi
    rm -f "$output.pending" || exit 1
    echo "  ✅ $n rc=$rc $(( $(date +%s) - T0 ))s omc=$((sz / 1048576))MiB partitions=[$part]"
  done
) || exit 1

# ── 3) 入 bundle + manifest.tsv（src 相对 rawfile/，dst 相对 files/，第三列字节数只做校验）──
echo "🚀 [101] 拷进 App bundle $B005_APP_DIR"
BUNDLE="$B005_APP_DIR/entry/src/main/resources/rawfile/bundle"
MANIFEST="$BUNDLE/manifest.tsv"
for n in $PARTS; do
  src="$B005_OMC_DIR/${STEM}_${n}_omc${B005_SUFFIX}.omc"
  dst="$BUNDLE/models/${STEM}_${n}_omc.omc"
  if [ "$B005_SKIP_DPT" = "1" ] && { [ "$n" = "p4_dpt_a_v1" ] || [ "$n" = "p5_dpt_raw_v1" ]; }; then
    if [ "$B005_RES" = 640 ]; then
      src="$B005_DPT_OMC_DIR/${n%%_*}_int8_omc.omc"
      [ -s "$src" ] && cp "$src" "$dst" || { echo "❌ 缺少或无法复制 $src" >&2; exit 1; }
      continue
    fi
    [ -f "$dst" ] || { echo "❌ ERROR: B005_SKIP_DPT=1 但 bundle 缺已有 INT8 $dst" >&2; exit 1; }
    echo "  ⏭️  models/${STEM}_${n}_omc.omc（沿用已有 INT8，$(stat -c %s "$dst")）"
    continue
  fi
  cp "$src" "$dst" || { echo "❌ FAILED: 拷贝 $n" >&2; exit 1; }
  [ "$(stat -c %s "$src")" = "$(stat -c %s "$dst")" ] || { echo "❌ FAILED: 大小不一致 $n" >&2; exit 1; }
  echo "  ✅ models/${STEM}_${n}_omc.omc $(stat -c %s "$dst")"
done
if [ "${B005_GPU_ATTN:-0}" = "1" ]; then
  # 合并 post+pre 后旧段不再使用；清掉 bundle 里不在 G_PARTS 中的 g_* omc（含历史 g_s2v/g_s3v/g_s2_mid 等）
  for f in "$BUNDLE/models/${STEM}_g_"*_omc.omc; do
    [ -e "$f" ] || continue
    base="$(basename "$f")"
    name="${base#${STEM}_}"; name="${name%_omc.omc}"
    keep=0
    for n in $G_PARTS; do
      if [ "$n" = "$name" ]; then keep=1; break; fi
    done
    if [ "$keep" != "1" ]; then
      rm -f "$f"
      echo "  🧹 清理旧段 $base"
    fi
  done
fi
# manifest 必须在拷贝之后写（字节数取自拷好的文件）；保持原顺序：表头 → 8 段模型 → 其它行（探针/测试向量）
VER="${STEM}${B005_SUFFIX}_$(date +%m%d%H%M)"
{
  echo "# bundleVersion=$VER"
  for n in $PARTS; do
    printf 'bundle/models/%s\tmodels/%s\t%s\n' "${STEM}_${n}_omc.omc" "${STEM}_${n}_omc.omc" "$(stat -c %s "$BUNDLE/models/${STEM}_${n}_omc.omc")"
  done
  # 去掉旧的模型行（含历史重复行），保留其它行；字节数按 bundle 里的实际文件重算
  # （踩坑：探针/输入文件被别的脚本改了而 manifest 字节数没更新 → 真机解压报 Rawfile size mismatch，整条基准跑不起来）
  [ -f "$MANIFEST" ] && grep -vE "^#|^bundle/models/${STEM}_" "$MANIFEST" | while IFS=$'\t' read -r src dst _sz; do
    [ -f "$BUNDLE/$dst" ] && printf '%s\t%s\t%s\n' "$src" "$dst" "$(stat -c %s "$BUNDLE/$dst")"
  done || true
} > "$MANIFEST.tmp"
mv "$MANIFEST.tmp" "$MANIFEST" || exit 1
echo "  ✅ manifest: $MANIFEST (bundleVersion=$VER)"
target=B005_BENCH
if [ "$B005_RES" = 640 ]; then target=B005_RECON_FAST; fi
echo "🎉 Done. 下一步：Windows 侧 pwsh finesplat/103_deploy_b005_hap.ps1 -Target $target"

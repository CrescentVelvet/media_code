#!/usr/bin/env bash
# 107 号：omg 编译探针 + 入 bundle + manifest（在 WSL 跑；先跑 107_probe_gpu_post.py 导出 ONNX）
set -o pipefail
APP=/mnt/c/code/LoopGS-BA-ondevice-harmonyos
OUT=/home/velvet/b005_probe_gpu
NAMES="${*:-gpu_post_rope gpu_out_tf gpu_post_prope}"
EXTRA=""
[ "$1" = "--bisect" ] && { NAMES="gpu_bis_ln1 gpu_fix_outsum gpu_fix_outsum_full"; EXTRA="--bisect"; }
BUNDLE=$APP/entry/src/main/resources/rawfile/bundle
source ~/miniconda3/etc/profile.d/conda.sh; conda activate finesplat
cd /mnt/c/code/media_code || exit 1
export TWOXPLAT_REPO=/mnt/c/code/2Xplat
python finesplat/107_probe_gpu_post.py --dump-dir "/mnt/d/dataset/测试数据/前馈重建训练结果/B005-ABLATION_768_P8_GPP16_E8-1-A1_6k_20k/k9050_deploy_r256/device_dump" \
  --bundle-b005 $BUNDLE/b005 --ckpt '/mnt/d/dataset/测试数据/前馈重建训练结果/B005-ABLATION_768_P8_GPP16_E8-1-A1_6k_20k/stage1_768b_p8g16_step_0020000_6k_20.pt' --out $OUT $EXTRA || exit 1
PY="$(command -v python)"
(
  set +e +u
  source $APP/tools/omc_toolchain/omg_env.sh >/dev/null 2>&1
  cd $OUT || exit 1
  for n in $NAMES; do
    it=$("$PY" -c "import onnx; m=onnx.load('$OUT/b005probe_$n.onnx'); print(';'.join(i.name+':FP32' for i in m.graph.input))")
    "$OMG_BIN" --model="$OUT/b005probe_$n.onnx" --framework=5 --platform=kirin9050 --target=omc --weight_data_type=FP16 --enable_multi_core=true \
      --input_type="$it" --output_type="out:FP32" --output="$n" > "$n.log" 2>&1
    echo "  ✅ $n rc=$? part=$(grep -oE 'partition type [NPU]+:[0-9]+, CPU:[0-9]+' "$n.log" | sort -u | tr '\n' ';')"
    cp "$n.omc" "$BUNDLE/models/b005probe_${n}_omc.omc"
  done
)
# manifest：探针模型 + 输入文件（先删旧行再追加，字节数取实际文件）
grep -vE "b005probe_(gpu_post|gpu_out|gpu_bis)|probe_(gpu_post|gpu_out|gpu_bis)_|b005/probe_list.txt" "$BUNDLE/manifest.tsv" > "$BUNDLE/manifest.tmp"
for n in $NAMES; do
  printf 'bundle/models/b005probe_%s_omc.omc\tmodels/b005probe_%s_omc.omc\t%s\n' "$n" "$n" "$(stat -c %s "$BUNDLE/models/b005probe_${n}_omc.omc")" >> "$BUNDLE/manifest.tmp"
done
for f in "$BUNDLE"/b005/probe_gpu_*_in*.f32; do  # 两种前缀都在（gpu_post_rope / gpu_bis_*）
  b=$(basename "$f"); printf 'bundle/b005/%s\tb005/%s\t%s\n' "$b" "$b" "$(stat -c %s "$f")" >> "$BUNDLE/manifest.tmp"
done
for f in "$BUNDLE"/b005/probe_gpu_*.csv "$BUNDLE/b005/probe_list.txt"; do
  b=$(basename "$f"); printf 'bundle/b005/%s\tb005/%s\t%s\n' "$b" "$b" "$(stat -c %s "$f")" >> "$BUNDLE/manifest.tmp"
done
mv "$BUNDLE/manifest.tmp" "$BUNDLE/manifest.tsv"
echo "🎉 探针入 bundle。下一步：pwsh finesplat/103_deploy_b005_hap.ps1 -Target PROBE -Times 1"
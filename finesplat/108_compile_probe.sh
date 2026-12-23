#!/usr/bin/env bash
# 108 号：导出 DPT 探针 ONNX → atc 编译 → 入 bundle（WSL）。探针 I/O 用 FP32（App 探针运行器按文件直喂）
set -o pipefail
APP=/mnt/c/code/LoopGS-BA-ondevice-harmonyos; BUNDLE=$APP/entry/src/main/resources/rawfile/bundle; OUT=/home/velvet/b005_probe_dpt
source ~/miniconda3/etc/profile.d/conda.sh; conda activate finesplat
cd /mnt/c/code/media_code || exit 1
export TWOXPLAT_REPO=/mnt/c/code/2Xplat
python finesplat/108_probe_dpt.py --bundle-b005 $BUNDLE/b005 --ckpt '/mnt/d/dataset/测试数据/前馈重建训练结果/B005-ABLATION_768_P8_GPP16_E8-1-A1_6k_20k/stage1_768b_p8g16_step_0020000_6k_20.pt' --out $OUT $1 2>&1 | grep -E '^\[108\]|Error|Traceback' || exit 1
PY=/home/velvet/miniconda3/envs/finesplat/bin/python
NAMES="dpt_conv1k dpt_rfu dpt_tok_ln dpt_tok_ln17"; [ "$1" = "--pieces" ] && NAMES="dptC_ray dptC3_ray_rowmajor"
( set +e +u; source $APP/tools/omc_toolchain/omg_env.sh >/dev/null 2>&1
  C="${CANN_HOME:-$HOME/Ascend/cann-9.2.0}"
  export LD_LIBRARY_PATH="$C/x86_64-linux/devlib:$C/x86_64-linux/devlib/linux/x86_64:$C/x86_64-linux/lib64:$C/lib64:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$C/python/site-packages:$C/omg/tools/tools_ascendc/package/python:${PYTHONPATH:-}"
  cd $OUT
  for n in $NAMES; do
    atc --framework=5 --model=$OUT/b005probe_$n.onnx --output=$n --soc_version=Kirin9050 --target=omc --use_origin_format=true \
      --input_type=in0:FP32 --output_type=FP32 --weight_data_type=FP16 > $n.log 2>&1
    echo "  ✅ $n rc=$? $(grep -oE 'partition type [NPU]+:[0-9]+, CPU:[0-9]+' $n.log | sort -u | tr '\n' ';') LayerNorm=$(grep -c 'LayerNorm' $n.log)"
    cp $n.omc $BUNDLE/models/b005probe_${n}_omc.omc
  done )
grep -vE "b005probe_dpt|probe_dpt|b005/probe_list.txt" $BUNDLE/manifest.tsv > $BUNDLE/manifest.tmp
for n in $NAMES; do printf 'bundle/models/b005probe_%s_omc.omc\tmodels/b005probe_%s_omc.omc\t%s\n' "$n" "$n" "$(stat -c %s $BUNDLE/models/b005probe_${n}_omc.omc)" >> $BUNDLE/manifest.tmp; done
for f in $BUNDLE/b005/probe_dpt_*; do b=$(basename $f); printf 'bundle/b005/%s\tb005/%s\t%s\n' "$b" "$b" "$(stat -c %s $f)" >> $BUNDLE/manifest.tmp; done
printf 'bundle/b005/probe_list.txt\tb005/probe_list.txt\t%s\n' "$(stat -c %s $BUNDLE/b005/probe_list.txt)" >> $BUNDLE/manifest.tmp
mv $BUNDLE/manifest.tmp $BUNDLE/manifest.tsv
echo "🎉 探针入 bundle"
#!/usr/bin/env bash
# 装「评测最小集合」——只装 evaluate_stage1_native.py 真正 import 到的包。
#
# 为什么不照 requirements.txt 全装：那份是训练/数据准备用的，会连带拉
# datasets → pyarrow(26MB) + transformers + tokenizers + wandb + opencv(47MB)
# 等一大堆，在 33% 丢包链路上要跑数小时。评测实际只需要下面这些。
#
# 对照来源：evaluate_stage1_native.py 的 import + MVP model/mvp.py 的 import。
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PIP=/home/velvet/miniconda3/envs/mvp/bin/pip
PY=/home/velvet/miniconda3/envs/mvp/bin/python

echo "=== 评测最小依赖"
$PIP install --no-cache-dir \
  "omegaconf==2.1.1" \
  "easydict==1.13" \
  "einops>=0.4.1" \
  "numpy==1.26.4" \
  "Pillow==10.0.1" \
  "imageio==2.33.0" \
  "imageio-ffmpeg==0.5.0" \
  "lpips==0.1.4" \
  "scikit-image==0.23.2" \
  "scikit-learn" \
  "torchmetrics>=0.11.0" \
  "jaxtyping==0.3.1" \
  "rich>=13.3.2" \
  "opencv-python-headless==4.7.0.72" \
  "tqdm" 2>&1 | tail -20
echo "PIP_EXIT=${PIPESTATUS[0]}"

echo ""
echo "=== 逐项 import 验证"
$PY - <<'PYEOF'
mods = ["torch","torchvision","gsplat","sh_cuda","omegaconf","easydict","einops",
        "numpy","PIL","imageio","lpips","skimage","torchmetrics","jaxtyping","rich","cv2"]
bad = []
for m in mods:
    try:
        __import__(m)
        print("  ok  ", m)
    except Exception as e:
        print("  FAIL", m, type(e).__name__, e)
        bad.append(m)
print("MISSING:", bad if bad else "none")
PYEOF

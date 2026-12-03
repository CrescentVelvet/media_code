#!/usr/bin/env bash
# 用国内镜像装评测最小依赖（避开 pypi.org 跨境慢速）。
#
# 依据：同一台机器从 h100 拉 50MB 只需 3s（~17MB/s），但 pip 从 pypi.org 下载
# 只有 10~40KB/s —— 不是本地带宽问题，是 pypi.org 跨境链路差。换清华源实测
# 通常 1~5MB/s。
set -o pipefail
PIP=/home/velvet/miniconda3/envs/mvp/bin/pip
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

echo "=== 换源：$MIRROR"
"$PIP" install --no-cache-dir -i "$MIRROR" \
  "omegaconf==2.1.1" \
  "easydict==1.13" \
  "einops>=0.4.1" \
  "imageio==2.33.0" \
  "imageio-ffmpeg==0.5.0" \
  "lpips==0.1.4" \
  "scikit-image==0.23.2" \
  "torchmetrics>=0.11.0" \
  "tqdm" 2>&1 | tail -22
echo "PIP_EXIT=${PIPESTATUS[0]}"

echo ""
echo "=== 验证"
"$PY" - <<'PYEOF'
mods = ["torch","torchvision","gsplat","omegaconf","easydict","einops","numpy",
        "PIL","imageio","lpips","skimage","torchmetrics","jaxtyping","rich"]
bad=[]
for m in mods:
    try:
        __import__(m); print("  ok  ", m)
    except Exception as e:
        print("  FAIL", m, type(e).__name__, str(e)[:50]); bad.append(m)
print("MISSING:", bad if bad else "none")
PYEOF

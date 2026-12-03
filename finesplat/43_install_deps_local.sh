#!/usr/bin/env bash
# 装 MVP 剩余 Python 依赖（torch 已单独装好）
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp

REQ=/tmp/mvp_req_local.txt
# 从官方 requirements 去掉 torch/torchvision（已按 cu121 装好，重装会拉 cu124 覆盖）
grep -vE "^(torch|torchvision)==" /mnt/c/code/MVP/requirements.txt > "$REQ"
# 去掉 opencv-python（与 headless 冲突），保留 headless
grep -v "^opencv-python==" "$REQ" > "$REQ.2" && mv "$REQ.2" "$REQ"

echo "=== 依赖清单"
cat "$REQ"
echo ""

# omegaconf 官方钉 2.1.1，但 2.1.1 在 py3.11 上 import 会因 collections.abc 变更告警；
# 服务器实测用的是 2.1.1，保持一致优先。（若失败再看）
pip install --no-cache-dir -r "$REQ" 2>&1 | tail -25
echo "REQ_EXIT=${PIPESTATUS[0]}"

echo ""
echo "=== numpy 必须是 1.26.4（torch 装成了 2.4.6，requirements 会降到 1.26.4）"
/home/velvet/miniconda3/envs/mvp/bin/python -c "import numpy;print('numpy', numpy.__version__)"

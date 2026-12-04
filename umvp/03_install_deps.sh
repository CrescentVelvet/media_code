#!/usr/bin/env bash
# 03_install_deps.sh — 安装官方 requirements.txt（torch 之外的部分）
#
# 单独拆出来，因为本机装 torch（612MB wheel）与其余小包的网络通道不同：
# torch 走 download.pytorch.org 直连，其余走清华 pypi + D:\wheel 本地 wheel。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

PYPI_INDEX="${PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

[ -f "$UMVP_REPO/requirements.txt" ] || { echo "❌ 缺 $UMVP_REPO/requirements.txt" >&2; exit 1; }

echo "🚀 [03] 安装 requirements（torch/torchvision 已在 00a 装好，pip 会跳过）"
pip install --no-cache-dir --timeout 600 --retries 5 \
    --index-url "$PYPI_INDEX" --find-links "$WHEEL_DIR" \
    -r "$UMVP_REPO/requirements.txt" 2>&1 | tail -25
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "❌ 安装失败" >&2; exit 1; }

echo "🔍 校验关键包"
python - <<'PY'
import importlib
need = ["torch", "torchvision", "cv2", "einops", "omegaconf", "transformers",
        "torchmetrics", "lpips", "jaxtyping", "easydict", "skimage", "wandb"]
bad = []
for m in need:
    try:
        importlib.import_module(m)
        print(f"  ✅ {m}")
    except Exception as e:
        print(f"  ❌ {m}: {e}")
        bad.append(m)
import torch, numpy
print(f"  torch {torch.__version__}, numpy {numpy.__version__}")
if numpy.__version__.startswith("2."):
    print("  ⚠️  numpy 2.x：官方钉 1.26.4，部分扩展（如旧 gsplat）不兼容")
raise SystemExit(1 if bad else 0)
PY
echo "🎉 Done. 下一步: bash umvp/02_build_kernels.sh"

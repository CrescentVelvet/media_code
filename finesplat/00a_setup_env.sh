#!/usr/bin/env bash
# 00a_setup_env.sh — WSL：clone 官方 FineSplat + 建独立 env
#
# 官方 README 标的是 Python 3.12 / torch 2.10.0+cu130 / gsplat 从 QitaoZhao fork 源码装。
# 本机已有 zipsplat env（torch 2.8.0+cu128 + gsplat 1.5.3），clone 它省掉重新编译 gsplat；
# 版本差写进 EXPERIMENTS.md，实测数字只作「本机版本下」的口径，不冒充官方复现基准。
# 若 gsplat 缺少官方要用的 API（render_mode / rasterize_mode），脚本自动改装 QitaoZhao fork。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

BASE_ENV="${BASE_ENV:-zipsplat}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"
PYPI_INDEX="${PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

echo "🚀 [00a] FineSplat WSL 环境: $CONDA_ENV (base=$BASE_ENV)"
if [ ! -f "$FINESPLAT_REPO/src/model/stage1.py" ]; then
    mkdir -p "$(dirname "$FINESPLAT_REPO")"
    # 实测（2026-11-30）：git clone 走 GitHub 的 git 协议在本机会挂住（5 分钟只拉到 124K），
    # 而 codeload 的 tarball 十几秒就完，所以 tarball 优先，git 只作为回退。
    if ! curl -sL --max-time 300 \
        "https://codeload.github.com/hyebinny/FineSplat/tar.gz/refs/heads/main" -o /tmp/FineSplat.tar.gz; then
        echo "⚠️  tarball 下载失败，回退 git clone"
        LD_LIBRARY_PATH= git clone --depth 1 https://github.com/hyebinny/FineSplat.git "$FINESPLAT_REPO" || exit 1
    else
        tar xzf /tmp/FineSplat.tar.gz -C "$(dirname "$FINESPLAT_REPO")" || exit 1
        mv "$(dirname "$FINESPLAT_REPO")/FineSplat-main" "$FINESPLAT_REPO" || exit 1
        rm -f /tmp/FineSplat.tar.gz
        echo "✅ tarball 解压到 $FINESPLAT_REPO（无 .git，未钉 commit）"
    fi
fi
mkdir -p "$PRETRAINED_DIR"

if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    if [ "$CONDA_ENV" = "$BASE_ENV" ]; then echo "❌ 不允许原地修改 BASE_ENV" >&2; exit 1; fi
    if [ -d "$HOME/miniconda3/envs/$BASE_ENV" ]; then
        echo "📦 创建独立 env（clone $BASE_ENV）"
        conda create -n "$CONDA_ENV" --clone "$BASE_ENV" -y || exit 1
    else
        echo "📦 无 BASE_ENV，从零创建 Python 3.12 + torch 2.10.0+cu130"
        conda create -n "$CONDA_ENV" python=3.12 -y || exit 1
        conda activate "$CONDA_ENV" || exit 1
        pip install --index-url https://download.pytorch.org/whl/cu130 \
            torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 || exit 1
    fi
fi
conda activate "$CONDA_ENV" || exit 1

if [ "$INSTALL_DEPS" = "1" ]; then
    # 官方 requirements 钉死 numpy==1.26.4 / Pillow==10.0.1 等；torch 不在其中，不会被替换。
    pip install --index-url "$PYPI_INDEX" --find-links "$WHEEL_DIR" --timeout 600 \
        -r "$FINESPLAT_REPO/requirements.txt" || exit 1
    # pyyaml/plyfile/timm 是官方代码实际 import 但 requirements 漏列的
    # （ptv3.py:24 `from timm.layers import DropPath`；audit 脚本也要 pyyaml）。
    pip install --index-url "$PYPI_INDEX" --find-links "$WHEEL_DIR" --timeout 600 \
        pyyaml plyfile timm || exit 1
    # 官方 requirements 还漏了 spconv：ptv3.py:14 是硬 import（xCPE 的 SubMConv3d 默认关闭，
    # 但 import 必须成功）。没有 cu128 轮子，cu126 用在 cu128 torch 上仅 import 与关闭态可用。
    python -c 'import spconv.pytorch' 2>/dev/null || \
        pip install --index-url https://pypi.org/simple --timeout 600 spconv-cu126 || exit 1
fi

export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
echo "🔍 验证 gsplat API（官方用到 render_mode / rasterize_mode / sh_degree=None）"
python - <<'PY'
import inspect
from gsplat.rendering import rasterization
params = set(inspect.signature(rasterization).parameters)
need = {"render_mode", "rasterize_mode", "sh_degree", "channel_chunk"}
missing = need - params
print("gsplat rasterization 缺失参数:", sorted(missing) if missing else "无")
raise SystemExit(1 if missing else 0)
PY
if [ $? -ne 0 ]; then
    echo "📦 当前 gsplat 缺官方所需 API，改装 QitaoZhao fork"
    pip install --index-url "$PYPI_INDEX" --no-build-isolation \
        "git+https://github.com/QitaoZhao/gsplat.git" || exit 1
fi

echo "🔍 验证官方包与 GPU"
python - <<PY
import platform, pathlib, torch
repo = pathlib.Path("$FINESPLAT_REPO")
import sys; sys.path.insert(0, str(repo))
import gsplat
from src.model import stage1, stage2
print("Python :", platform.python_version())
print("Torch  :", torch.__version__, "CUDA:", torch.version.cuda)
print("gsplat :", getattr(gsplat, "__version__", "?"), gsplat.__file__)
print("GPU    :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
assert torch.cuda.is_available(), "需要 CUDA GPU"
assert stage1.__file__.startswith(str(repo)), stage1.__file__
PY
if [ $? -ne 0 ]; then echo "❌ 环境自检失败" >&2; exit 1; fi
echo "🎉 Done. 下一步: bash finesplat/01_download_models.sh"

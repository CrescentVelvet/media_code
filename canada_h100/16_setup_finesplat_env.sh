#!/usr/bin/env bash
# 16_setup_finesplat_env.sh — 蓝区 H100 建 FineSplat 训练环境。
#
# 集群事实（canada_h100/README 实测）：
#   * /data/conda 共享只读 → 必须 conda create -p 建到 /data/00950754/envs/finesplat
#   * 迪拜机房：pypi.org / download.pytorch.org / GitHub / HF 直连都很快，
#     国内镜像反而超时 → 一律官方源，不用 proxy
#   * 系统盘/家目录只剩 ~51G → env、pip 缓存、repo 全部落 /data
#
# 版本口径（与 WSL 实测 env 对齐，见 finesplat/EXPERIMENTS.md）：
#   python 3.11 / torch 2.8.0 —— WSL 是 cu128，服务器钉 **cu126**：
#   SA env 已验证 conda cuda-nvcc 12.6 + gxx 12 可编 gsplat（H100 sm90），
#   torch cu126 与 nvcc 12.6 同档最稳；gsplat 1.5.3 API 不足时改装 QitaoZhao fork。
#
# 用法（登录节点，tmux 里跑，约 15~30 分钟）：
#   bash 16_setup_finesplat_env.sh
#   FORCE_RECREATE=1 bash 16_setup_finesplat_env.sh   # 删掉重建
set -o pipefail   # ⚠️ 不要 -u：conda activate-gcc 脚本引用未定义 SYS_SYSROOT 会崩

MY_ROOT="${MY_ROOT:-/data/00950754}"
ENV_NAME="${ENV_NAME:-finesplat}"
ENV_PREFIX="$MY_ROOT/envs/$ENV_NAME"
CONDA_ROOT="${CONDA_ROOT:-/data/conda}"
PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
PY_VER="${PY_VER:-3.11}"
REPO_DIR="$MY_ROOT/repos/FineSplat"
GLM_SRC="$MY_ROOT/repos/glm_src"   # SA 环境同款：gsplat 缺 glm 头

echo "============================================================"
echo "🚀 FineSplat env: $ENV_PREFIX (python $PY_VER + torch cu126)"
echo "============================================================"

if ! command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$CONDA_ROOT/etc/profile.d/conda.sh" || { echo "❌ 无 $CONDA_ROOT/etc/profile.d/conda.sh"; exit 1; }
fi
mkdir -p "$MY_ROOT/envs" "$MY_ROOT/conda_pkgs" "$MY_ROOT/.pip_cache" "$MY_ROOT/repos"
export PIP_CACHE_DIR="$MY_ROOT/.pip_cache"

if [ "${FORCE_RECREATE:-0}" = "1" ] && [ -d "$ENV_PREFIX" ]; then
    echo "🗑️  FORCE_RECREATE → 删除 $ENV_PREFIX"; conda deactivate 2>/dev/null || true; rm -rf "$ENV_PREFIX"
fi
if [ ! -d "$ENV_PREFIX" ]; then
    echo "📦 conda create -p $ENV_PREFIX python=$PY_VER"
    conda create -p "$ENV_PREFIX" "python=$PY_VER" -y \
        --override-channels -c conda-forge --no-default-packages 2>&1 | tail -8 || exit 1
else
    echo "⏭️  env 已存在"
fi
conda activate "$ENV_PREFIX" || exit 1
export PATH="$ENV_PREFIX/bin:$PATH"
echo "✅ $(python -V 2>&1) @ $(which python)"

# ---------- 1) CUDA 工具链（gsplat JIT + spconv 需要）：nvcc 12.6 + host gcc 12 ----------
if [ ! -x "$ENV_PREFIX/bin/nvcc" ]; then
    echo "📦 conda install cuda-nvcc=12.6 + gxx 12"
    # ⚠️ --override-channels 必加：不加会去解析 defaults（repo.anaconda.com），
    #    服务器 conda 未接受其 ToS → CondaToSNonInteractiveError 直接退出
    conda install -p "$ENV_PREFIX" -y --override-channels -c nvidia -c conda-forge \
        "cuda-nvcc=12.6" "cuda-cudart-dev=12.6" "gxx_linux-64=12" 2>&1 | tail -6 || exit 1
else
    echo "⏭️  nvcc 已在：$($ENV_PREFIX/bin/nvcc --version | tail -1)"
fi

# ---------- 2) torch 2.8.0+cu126（与 WSL 2.8.0 同版本，仅 CUDA 档位差）----------
if ! python -c "import torch; assert torch.__version__.startswith('2.8.0')" 2>/dev/null; then
    echo "📦 pip torch==2.8.0 torchvision==0.23.0 (cu126)"
    python -m pip install --no-cache-dir -i "$PIP_INDEX" --extra-index-url "$TORCH_INDEX" \
        torch==2.8.0 torchvision==0.23.0 2>&1 | tail -4 || exit 1
fi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" || exit 1

# ---------- 3) 官方仓（tarball 优先：README 实测 git 协议会挂，codeload 快）----------
if [ ! -f "$REPO_DIR/src/model/stage1.py" ]; then
    echo "📦 clone FineSplat → $REPO_DIR"
    if curl -sL --max-time 300 "https://codeload.github.com/hyebinny/FineSplat/tar.gz/refs/heads/main" -o /tmp/FineSplat.tar.gz; then
        tar xzf /tmp/FineSplat.tar.gz -C "$MY_ROOT/repos" && mv "$MY_ROOT/repos/FineSplat-main" "$REPO_DIR" && rm -f /tmp/FineSplat.tar.gz
    else
        git clone --depth 1 https://github.com/hyebinny/FineSplat.git "$REPO_DIR" || exit 1
    fi
    [ -f "$REPO_DIR/src/model/stage1.py" ] || { echo "❌ clone 后找不到 src/model/stage1.py"; exit 1; }
    # 官方 commit 钉档（推理复现用 886513c；tarball 是 main HEAD，记录一下即可）
    echo "ℹ️ 官方仓落点 $REPO_DIR（tarball=main HEAD，非 git 仓库）"
else
    echo "⏭️ 官方仓已存在"
fi

# ---------- 4) python 依赖 ----------
echo "📦 pip install -r requirements.txt + 漏项"
python -m pip install --no-cache-dir -i "$PIP_INDEX" \
    -r "$REPO_DIR/requirements.txt" pyyaml plyfile timm || exit 1
# spconv：ptv3.py:14 硬 import；torch cu126 → spconv-cu126（与 WSL 同版）
python -m pip install --no-cache-dir -i "$PIP_INDEX" "spconv-cu126==2.3.8" || exit 1

# ---------- 5) gsplat：先 1.5.3（WSL 实测可用版），API 缺 → QitaoZhao fork ----------
python -m pip install --no-cache-dir -i "$PIP_INDEX" "gsplat==1.5.3" 2>&1 | tail -2
NEED_FORK=$(python - <<'PY'
import inspect
from gsplat.rendering import rasterization
sig = set(inspect.signature(rasterization).parameters)
need = {"render_mode", "rasterize_mode", "sh_degree"}
print("fork" if need - sig else "ok")
PY
) || NEED_FORK=fork
if [ "$NEED_FORK" = "fork" ]; then
    echo "📦 gsplat API 不足，改装 QitaoZhao fork（--no-build-isolation）"
    export CUDA_HOME="$ENV_PREFIX"
    export PATH="$ENV_PREFIX/bin:$PATH"
    # conda 只带 x86_64-conda-linux-gnu-gcc，nvcc 找 `gcc` → 补别名（SA env 同款）
    for _pair in "gcc:gcc" "g++:g++" "cc:gcc" "c++:g++"; do
        _n="${_pair%%:*}"; _s="${_pair##*:}"
        [ ! -e "$ENV_PREFIX/bin/$_n" ] && [ -e "$ENV_PREFIX/bin/x86_64-conda-linux-gnu-$_s" ] \
            && ln -sf "x86_64-conda-linux-gnu-$_s" "$ENV_PREFIX/bin/$_n"
    done
    export CC="$ENV_PREFIX/bin/gcc" CXX="$ENV_PREFIX/bin/g++"
    export TORCH_CUDA_ARCH_LIST=9.0   # 登录节点无 GPU：不钉 sm90 会编全部架构
    [ -d "$GLM_SRC" ] && export CPATH="$GLM_SRC:$CPATH"
    python -m pip install --no-build-isolation -i "$PIP_INDEX" \
        "git+https://github.com/QitaoZhao/gsplat.git" || exit 1
fi
# fork 是 JIT 模式时才需要 glm 头（SA env 已下过 glm_src，直接复用）
[ ! -d "$GLM_SRC" ] && { echo "📦 补 glm 头文件（gsplat JIT 需要）"; git clone --depth 1 https://github.com/g-truc/glm.git "$GLM_SRC" || true; }

# ---------- 6) 冒烟 import（不碰 GPU；登录节点无卡）----------
python - <<'PY' || exit 1
import sys, torch, numpy, gsplat, spconv, omegaconf, einops, lpips, imageio, plyfile, timm, transformers, scipy
print("py", sys.version.split()[0], "| torch", torch.__version__, "| numpy", numpy.__version__)
print("gsplat", getattr(gsplat, "__version__", "?"))
print("✅ import 全通过")
PY

# ---------- 7) 训练资源下载入口（幂等，18 号脚本在 finesplat/ 目录）----------
FS_DIR="$MY_ROOT/code/media_code/finesplat"
if [ -d "$FS_DIR" ]; then
    cat > "$MY_ROOT/envs/activate_finesplat.sh" <<EOF
# 用法: source /data/00950754/envs/activate_finesplat.sh
source /data/conda/etc/profile.d/conda.sh
conda activate $ENV_PREFIX
export PIP_CACHE_DIR="$MY_ROOT/.pip_cache"
export CUDA_HOME="$ENV_PREFIX"
export PATH="\$CUDA_HOME/bin:\$PATH"
_GCC_DIR="\$CUDA_HOME/bin"
for _pair in "gcc:gcc" "g++:g++" "cc:gcc" "c++:g++" "ld:ld"; do
    _name="\${_pair%%:*}"; _src="\${_pair##*:}"
    if [ ! -e "\$_GCC_DIR/\$_name" ] && [ -e "\$_GCC_DIR/x86_64-conda-linux-gnu-\$_src" ]; then
        ln -sf "x86_64-conda-linux-gnu-\$_src" "\$_GCC_DIR/\$_name" 2>/dev/null
    fi
done
unset _pair _name _src _GCC_DIR
export CC="\$CUDA_HOME/bin/x86_64-conda-linux-gnu-gcc"
export CXX="\$CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
[ -d "$GLM_SRC" ] && export CPATH="$GLM_SRC:\$CUDA_HOME/targets/x86_64-linux/include:\${CPATH:-}"
export LIBRARY_PATH="\$CUDA_HOME/targets/x86_64-linux/lib:\$CUDA_HOME/lib64:\${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="\$CUDA_HOME/targets/x86_64-linux/lib:\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}"
if [ -z "\${TORCH_CUDA_ARCH_LIST:-}" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    export TORCH_CUDA_ARCH_LIST="9.0"
fi
export TORCH_EXTENSIONS_DIR="$MY_ROOT/.torch_extensions_fs"
mkdir -p "\$TORCH_EXTENSIONS_DIR"
# FineSplat 编排脚本用的路径（覆盖 _env.sh 默认值）
export FINESPLAT_REPO="$REPO_DIR"
export FINESPLAT_MODEL_DIR="$MY_ROOT/model/finesplat"
export FINESPLAT_RESULTS_DIR="$MY_ROOT/output/finesplat_results"
export FINESPLAT_TRAIN_DATA="/data/sata/00950754/dl3dv/dl3dv_480_fs"
EOF
    echo "✅ 写 $MY_ROOT/envs/activate_finesplat.sh"
    echo ""
    echo "下一步（登录节点 tmux 内，按顺序）："
    echo "  source $MY_ROOT/envs/activate_finesplat.sh"
    echo "  cd $FS_DIR && bash 18_prepare_train_assets.sh   # train 权重 + VGG19 .mat（迪拜直连）"
    echo "  python 23_prepare_dl3dv.py --verify             # 转换脚本对拍自测"
    echo "  python 23_prepare_dl3dv.py --workers 12         # 2916 场景全量转换（后台/低并发）"
    echo "  cd ../canada_h100 && ./17_finesplat_train.sh smoke   # 2 卡 200 步冒烟（sbatch）"
else
    echo "⚠️  未找到 $FS_DIR（media_code 仓库未 pull？），activate 脚本未写"
fi
echo "🎉 env 就绪：$ENV_PREFIX"

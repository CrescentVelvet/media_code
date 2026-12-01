# 共享环境设置：WSL，conda env = vggt_human
# （gsplat 1.5.3 在此 env JIT 编译通过且已缓存；splatanything/zipsplat 等 env 的
#  gsplat 与 torch 签名不兼容或缺 CUDA headers，勿换）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v conda >/dev/null 2>&1; then
    for _cb in "$HOME/miniconda3" "$HOME/anaconda3" "/opt/conda"; do
        if [ -f "$_cb/etc/profile.d/conda.sh" ]; then
            source "$_cb/etc/profile.d/conda.sh"
            break
        fi
    done
    unset _cb
fi
if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda not found on PATH." >&2
    exit 1
fi
CONDA_ENV="${CONDA_ENV:-vggt_human}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV" || { echo "ERROR: env $CONDA_ENV missing" >&2; exit 1; }

if [ -n "${GPU:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
fi

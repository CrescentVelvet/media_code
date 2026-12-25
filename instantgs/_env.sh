# instantgs/_env.sh — 共享环境设置（被本目录所有 .sh 脚本 source）
#
# 官方代码不复制进本仓：本机 clone 在 ~/repos/InstantGS（WSL 内 /home/velvet/repos/InstantGS）。
# 本目录只放编排、数据下载、训练与评测脚本。
#
# InstantGS 是**逐场景优化**的 3DGS 加速（arXiv 2612.29510, SNU），**不是前馈方法**，
# 无预训练权重；输入需 COLMAP sparse（images.bin/cameras.bin/points3D.bin）。
# 官方 environment.yml 自带 CUDA 12.9 + PyTorch 2.8 + gcc_11，**不需要系统 CUDA toolkit**，
# 建 env 时会编译 CUDA 扩展与 Vulkan viewer（编译按 MemAvailable 定 MAX_JOBS）。
# env 独立：cuda-12.9 + torch 2.8 与仓内其它 env（finesplat/mvp/umvp 等）ABI 不兼容，
# 不要 clone 复用。

SCRIPT_DIR_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEDIA_CODE_ROOT="$(cd "$SCRIPT_DIR_ENV/.." && pwd)"
REPO_DIR="$MEDIA_CODE_ROOT"
export REPO_DIR MEDIA_CODE_ROOT

# 代理 / CA bundle；国内镜像必须由 proxy.env 的 no_proxy 排除。
# 实测（2026-12-25）直连全部可用：github 200 / conda 302 / pypi 200 / inria 403(可达)。
# 10808 代理端口 OPEN 但国内源直连更快，故默认不走代理，仅在境外站抽风时手动 export。
if [ -f "$MEDIA_CODE_ROOT/proxy.env" ]; then
    declare -A _proxy_values=()
    while IFS='=' read -r _key _value; do
        _key="${_key//[[:space:]]/}"
        [[ "$_key" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]] || continue
        _value="${_value//$'\r'/}"
        _value="${_value#"${_value%%[![:space:]]*}"}"
        case "$_key" in
            http_proxy|https_proxy|HTTP_PROXY|HTTPS_PROXY)
                [[ "$_value" =~ ^(https?|socks5h?)://[^[:space:]]+$ ]] || continue
                _proxy_values["$_key"]="$_value" ;;
            no_proxy|NO_PROXY)
                [[ "$_value" =~ ^[a-zA-Z0-9.,:*_-]+$ ]] || continue
                _proxy_values["$_key"]="$_value" ;;
        esac
    done < "$MEDIA_CODE_ROOT/proxy.env"
    for _key in "${!_proxy_values[@]}"; do export "$_key=${_proxy_values[$_key]}"; done
    unset _key _value _proxy_values
fi
[ -n "${http_proxy:-}" ]  && export HTTP_PROXY="$http_proxy"
[ -n "${https_proxy:-}" ] && export HTTPS_PROXY="$https_proxy"

SYS_CA=/etc/ssl/certs/ca-certificates.crt
USER_CA="$HOME/.ca-bundle.crt"
if [ -f "$USER_CA" ]; then CA_FILE="$USER_CA"
elif [ -f "$SYS_CA" ]; then CA_FILE="$SYS_CA"
else CA_FILE=""; fi
if [ -n "$CA_FILE" ]; then
    : "${REQUESTS_CA_BUNDLE:=$CA_FILE}"
    : "${SSL_CERT_FILE:=$CA_FILE}"
    : "${GIT_SSL_CAINFO:=$CA_FILE}"
    : "${PIP_CERT:=$CA_FILE}"
    export REQUESTS_CA_BUNDLE SSL_CERT_FILE GIT_SSL_CAINFO PIP_CERT
fi
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

# conda env（官方 environment.yml 名字就叫 instantgs）
CONDA_ENV="${CONDA_ENV:-instantgs}"
export CONDA_ENV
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
    echo "ERROR: conda not found on PATH (need env '$CONDA_ENV')." >&2
    echo "       Install miniconda or run: source ~/miniconda3/etc/profile.d/conda.sh" >&2
    exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV" 2>/dev/null || true  # env 可能还没建

# GPU 选卡
if [ -n "${GPU:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
fi

# 路径（都用 ${VAR:-default} 允许外部覆盖）
# 官方仓必须在 Linux fs（编译 CUDA 扩展，Windows 挂载盘会慢且权限怪）
INSTANTGS_DIR="${INSTANTGS_DIR:-$HOME/repos/InstantGS}"
# 数据集放 Linux fs（随机读多，/mnt/d 会明显拖慢 dataloader）
INSTANTGS_DATA_DIR="${INSTANTGS_DATA_DIR:-$HOME/data/instantgs}"
# 输出（训练产物；08 搬到 /mnt/d/output/results/instantgs_results/）
INSTANTGS_RESULTS_DIR="${INSTANTGS_RESULTS_DIR:-$HOME/output/instantgs_results}"
export INSTANTGS_DIR INSTANTGS_DATA_DIR INSTANTGS_RESULTS_DIR

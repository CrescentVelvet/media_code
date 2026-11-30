# finesplat/_env.sh — 共享环境设置（被本目录所有 .sh 脚本 source）
#
# 约定：官方代码不复制进本仓，clone 到 sibling（服务器 ../FineSplat / WSL ~/repos/FineSplat）；
# 本目录只放编排、自建数据集适配、审计与评测脚本。
SCRIPT_DIR_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEDIA_CODE_ROOT="$(cd "$SCRIPT_DIR_ENV/.." && pwd)"
REPO_DIR="$MEDIA_CODE_ROOT"
export REPO_DIR MEDIA_CODE_ROOT

# 代理 / CA bundle；国内镜像必须由 proxy.env 的 no_proxy 排除。
if [ -f "$MEDIA_CODE_ROOT/proxy.env" ]; then
    # 不 source 可能含 Windows 凭据/CRLF 的共享配置，只挑代理 URL 与 no_proxy。
    declare -A _proxy_values=()
    while IFS='=' read -r _key _value; do
        _key="${_key//[[:space:]]/}"
        [[ "$_key" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]] || continue
        _value="${_value//$'\r'/}"
        _value="${_value#"${_value%%[![:space:]]*}"}"
        _value="${_value%"${_value##*[![:space:]]}"}"
        case "$_key" in
            http_proxy|https_proxy|HTTP_PROXY|HTTPS_PROXY)
                [[ "$_value" =~ ^(https?|socks5h?)://[^[:space:]]+$ ]] || continue
                _proxy_values["$_key"]="$_value"
                ;;
            no_proxy|NO_PROXY)
                [[ "$_value" =~ ^[a-zA-Z0-9.,:*_-]+$ ]] || continue
                _proxy_values["$_key"]="$_value"
                ;;
        esac
    done < "$MEDIA_CODE_ROOT/proxy.env"
    for _key in "${!_proxy_values[@]}"; do export "$_key=${_proxy_values[$_key]}"; done
    unset _key _value _proxy_values
fi
[ -n "${http_proxy:-}" ] && export HTTP_PROXY="$http_proxy"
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

CONDA_ENV="${CONDA_ENV:-finesplat}"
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
conda activate "$CONDA_ENV" 2>/dev/null || true

if [ -n "${GPU:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
fi

# 路径（全部允许外部覆盖）
export FINESPLAT_REPO="${FINESPLAT_REPO:-$HOME/repos/FineSplat}"
export MODEL_DIR="${FINESPLAT_MODEL_DIR:-$HOME/model/finesplat}"
export WEIGHT_PATH="${WEIGHT_PATH:-$MODEL_DIR/finesplat_224res.pt}"
export RESULTS_DIR="${FINESPLAT_RESULTS_DIR:-$HOME/output/finesplat_results}"
export WHEEL_DIR="${WHEEL_DIR:-/mnt/d/wheel}"
export WHEEL_FINESPLAT_DIR="${WHEEL_FINESPLAT_DIR:-$WHEEL_DIR/finesplat}"
# 官方权重目录（相对官方仓根，脚本与官方 README 都用这个相对路径）
export PRETRAINED_DIR="${PRETRAINED_DIR:-$FINESPLAT_REPO/pretrained_weights}"
# 本仓自建扩展（自定义数据集类）的 import 根
export FINESPLAT_EXT_DIR="$SCRIPT_DIR_ENV"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"

# gsplat JIT/构建需要 CUDA toolkit 头；clone env 后优先用同机已有的完整 toolkit。
if [ -n "${CONDA_PREFIX:-}" ]; then
    export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
    for _inc in "$CUDA_HOME/targets/x86_64-linux/include" \
        "$HOME/miniconda3/envs/zipsplat/targets/x86_64-linux/include"; do
        if [ -f "$_inc/crt/host_defines.h" ]; then
            export CPATH="$_inc${CPATH:+:$CPATH}"
            export CPLUS_INCLUDE_PATH="$_inc${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
            break
        fi
    done
    _lib="$CUDA_HOME/targets/x86_64-linux/lib"
    [ -d "$_lib" ] && export LIBRARY_PATH="$_lib:$_lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
    [ -d "$_lib" ] && export LD_LIBRARY_PATH="$_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset _inc _lib
fi

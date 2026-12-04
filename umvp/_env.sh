# umvp/_env.sh — 共享环境设置（被本目录所有 .sh 脚本 source）
#
# 官方代码不复制进本仓：本机 clone 在 ~/repos/UMVP（WSL 内 /home/velvet/repos/UMVP）。
# 本目录只放编排、数据适配、推理与评测脚本。
#
# UMVP 与 MVP 是同一 lab 的先后工作，共用同一个定制 gsplat fork（版本号都是 1.5.3+hb，
# 带 sh_degree_opacity 参数）。但 torch 版本不同（UMVP 要 2.9.1+cu130，MVP 是 2.4.1+cu121），
# CUDA 扩展必须按各自 torch ABI 重编，所以 umvp 是独立 conda env，不能 clone mvp。
SCRIPT_DIR_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEDIA_CODE_ROOT="$(cd "$SCRIPT_DIR_ENV/.." && pwd)"
REPO_DIR="$MEDIA_CODE_ROOT"
export REPO_DIR MEDIA_CODE_ROOT

# 代理 / CA bundle；国内镜像必须由 proxy.env 的 no_proxy 排除。
if [ -f "$MEDIA_CODE_ROOT/proxy.env" ]; then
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
                _proxy_values["$_key"]="$_value" ;;
            no_proxy|NO_PROXY)
                [[ "$_value" =~ ^[a-zA-Z0-9.,:*_-]+$ ]] || continue
                _proxy_values["$_key"]="$_value" ;;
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

# umvp env 独立于 mvp/finesplat：torch 2.9.1+cu130 + conda CUDA 13.0 nvcc
CONDA_ENV="${CONDA_ENV:-umvp}"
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
export UMVP_REPO="${UMVP_REPO:-$HOME/repos/UMVP}"
export MODEL_DIR="${MODEL_DIR:-$HOME/model/umvp}"
# 权重落点默认 D:\wheel\umvp（按用户要求），可用 UMVP_WEIGHT 覆盖
export WHEEL_DIR="${WHEEL_DIR:-/mnt/d/wheel}"
export UMVP_WEIGHT="${UMVP_WEIGHT:-$WHEEL_DIR/umvp/umvp_960x540.pt}"
export UMVP_RESULTS="${UMVP_RESULTS:-$HOME/output/umvp_results}"
# 海思端侧 34 case 数据集（只读）
export CASES_ROOT="${CASES_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
# 出图/PPT 素材落点（按 D:\ppt\README.md）
export FIG_ROOT="${FIG_ROOT:-/mnt/d/output/results/hisilicon_bench}"

# 官方推理配置里固定 960x540；PROPE/DPT 网格对 token 布局有硬约束，改动前先看 NOTES.md
export UMVP_INPUT_H="${UMVP_INPUT_H:-540}"
export UMVP_INPUT_W="${UMVP_INPUT_W:-960}"
# 评测渲染边长，与海思主榜一致
export RENDER_SIZE="${RENDER_SIZE:-704}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"

# CUDA 编译器来自 conda env（本机 WSL 无系统级 nvcc/gcc）
export CUDA_HOME="${CUDA_HOME:-$HOME/miniconda3/envs/umvp}"

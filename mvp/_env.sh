# mvp/_env.sh — 共享环境设置（被本目录所有 .sh 脚本 source）
#
# 官方代码不复制进本仓：本机 clone 在 C:\code\MVP（WSL 路径 /mnt/c/code/MVP）。
# 本目录只放编排、数据适配、推理与评测脚本。
#
# 注意：MVP 必须用**它自己那份 gsplat**（`MVP/rendering_cuda` 装出来也叫 gsplat 1.5.3+hb，
# 比 PyPI 版多一个 `sh_degree_opacity` 参数）。本机只有 `mvp` env 满足这一点，
# 所以 CONDA_ENV 默认固定 mvp，不要被其它算法目录带跑。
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

# mvp env 是唯一带 sh_degree_opacity 的环境，别改默认值
CONDA_ENV="${CONDA_ENV:-mvp}"
export CONDA_ENV
# MVP_SKIP_CONDA=1：调用方自带绝对路径解释器（如蓝区 H100 的 envs/mvp/bin/python，
# 那台机器没有 conda），跳过 conda 激活。默认不设置 -> 行为与以前完全一致。
if [ "${MVP_SKIP_CONDA:-0}" != "1" ]; then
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
    echo "       若用绝对路径解释器（无 conda 的机器），设 MVP_SKIP_CONDA=1 并传 PYBIN" >&2
    exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV" 2>/dev/null || true
fi

if [ -n "${GPU:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
fi

# 路径（全部允许外部覆盖）
export MVP_REPO="${MVP_REPO:-/mnt/c/code/MVP}"
export MVP_WEIGHT="${MVP_WEIGHT:-$HOME/model/mvp/mvp.pt}"
export MOCA_ROOT="${MOCA_ROOT:-$HOME/output/mvp_results}"
# 海思端侧 34 case 数据集（只读）
export CASES_ROOT="${CASES_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
# 出图/PPT 素材落点（按 D:\ppt\README.md）
export FIG_ROOT="${FIG_ROOT:-/mnt/d/output/results/hisilicon_bench}"
# MVP 前向分辨率：PROPE 在 inference_mode 下把网格硬编码成 patches 34x60，
# 只有 544x960 的 token 布局能过 assert（见 model/mvp.py:244-254、prope_custom.py:223）。
export MVP_INPUT_H="${MVP_INPUT_H:-544}"
export MVP_INPUT_W="${MVP_INPUT_W:-960}"
# 评测渲染边长，与海思主榜一致
export RENDER_SIZE="${RENDER_SIZE:-704}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"

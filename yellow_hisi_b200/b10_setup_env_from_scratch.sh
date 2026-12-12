#!/usr/bin/env bash
# 10b_setup_env_from_scratch.sh —— 黄区 B200：建 2Xplat 训练环境（sm_100 编译）
#
# ╔══════════════════════════════════════════════════════════════╗
# ║  ⛔ **已废弃（2026-12-11）—— 不要用这个脚本**                  ║
# ╚══════════════════════════════════════════════════════════════╝
#
#   **改用 `10_setup_env_2xplat.sh`（复用已有 finesplat env，只补依赖）**
#
#   废弃原因（08_p_env_probe.sh 实测）：
#     黄区已有 `finesplat` conda env，里面是
#       torch 2.10.0+cu128 / gsplat 1.4.0 **QitaoZhao fork**
#       SRC=local(file:///tmp/gsplat_fork) / SIGMISS=none
#       **GPU=ok（sm_100 真渲通过）/ IGRAD=ok（内参梯度 5.205e-04）**
#     只缺 3 个依赖（datasets / cv2 / plyfile）。
#
#   🔴 **本脚本会毁掉那个 gsplat**：`:340-342` 无条件执行
#       pip install torch==2.10.0 torchvision==0.25.0
#     若 env 里 torchvision 版本不同 → pip 替换它会**连带拉新 torch**
#     → gsplat 的 .so 链着 torch ABI，**torch 一换就崩**。
#
#   本脚本保留**仅作参考**（记录从零建环境的完整流程与踩坑）：
#     · conda create 的 channel 组合（nvidia 直连 + 清华 conda-forge）
#     · CUDA Toolkit 装法与 nvcc ≥ 12.8 的判定
#     · gsplat 编译时 TORCH_CUDA_ARCH_LIST=10.0 必须显式钉
#   **若将来必须从零建**（比如 fork 不可用、或 arch 不匹配），可参考本文件。
#
#   处置：`08_p_env_probe.sh` 判 `V=REBUILD` 时才需要从零建。
#
# ════════════════════════════════════════════════════════════════
# 以下为原始内容（未改动，仅供查阅）
# ════════════════════════════════════════════════════════════════
#
# 🔒 AI 无法接触这台机器。本脚本由峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# 覆盖：conda env + CUDA Toolkit（编 sm_100）+ 2Xplat 仓 + python 依赖 + gsplat fork。
# 不覆盖：权重下载（见 02）、2Xplat 补丁（见 02）、数据转换（见 finesplat/23c）。
#
# ════════════════════════════════════════════════════════════════
# 为什么必须现场编译（不能照搬蓝区 H100）
# ════════════════════════════════════════════════════════════════
#   B200 是 Blackwell **sm_100**（compute_cap 10.0），H100 是 sm_90。
#   2Xplat README 要求 `pip install git+https://github.com/QitaoZhao/gsplat.git`
#   ——**源码编译**，没有预编译 wheel 可用。所以：
#     * nvcc 必须 **>= 12.8**（12.8 是首个完整支持 Blackwell 的版本；
#       12.4~12.7 识别但编不出 sm_100 kernel）。README §1.1 已把
#       「编译门槛」与「运行门槛」分开写，别再混成一句「CUDA ≥ 12.4」。
#     * `TORCH_CUDA_ARCH_LIST=10.0` 必须显式钉。不钉会按 torch 默认架构集编，
#       登录/无卡环境下还可能编全部架构、耗时数小时。
#     * gsplat 的 glm 头缺失时要补（蓝区 16 号踩过）。
#
# ════════════════════════════════════════════════════════════════
# ⚠️ 本脚本**不 source** finesplat/_env.sh
# ════════════════════════════════════════════════════════════════
#   那个文件第 84 行是 `TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"`
#   ——在 B200 上会把 gsplat 编成 sm_86，跑起来直接 kernel 不匹配。
#   这正是 yellow_hisi_b200/README.md §4.1 禁止的「复制改路径」错误。
#
# 用法（在服务器上，仓库任意位置）：
#   HISI_B200_CONDA_ENV=2xplat HISI_B200_CODE_ROOT=/path/parent \
#   HISI_B200_GSPLAT_SRC=/你的/gsplat_fork \     # 黄区 github 不通时，从本地装 fork
#   HISI_B200_PIP_INDEX=https://pypi.org/simple \
#     bash yellow_hisi_b200/10b_setup_env_from_scratch.sh 2>&1 | tee ~/setup_$(date +%Y%m%d_%H%M).log
#
#   FORCE_RECREATE=1 可删掉 env 重建（会删整个 env 目录，先确认里面没别的东西）。
#   SKIP_GSPLAT=1 只建 env 不编 gsplat（想先验证 import 链时用）。
set -o pipefail
# ⚠️ 不要 set -e / set -u：conda activate 的钩子会引用未定义变量导致静默退出。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 黄区本机默认路径（已设的变量不覆盖）；必须在 : "${VAR:?}" 校验之前
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"

# ── conda solver（2026-12-11 两轮实测踩坑，务必看完）─────────────────────
# 轮1：conda create 失败，贴回输出里有
#        Example: conda --no-plugins install <package>
#        Alternatively, you can set the CONDA_NO_PLUGINS environment variable ...
#      我据此设了 CONDA_NO_PLUGINS=true（**这是错的**，见轮2）。
# 轮2：设了之后报
#        CondaValueError: You have chosen a non-default solver backend (libmamba)
#        but it was not recognized. Choose one of: classic
#      → 根因：conda 26.9.4 **默认 solver 就是 libmamba**，而 libmamba 是**插件**提供的；
#        关掉插件 → libmamba 不可用 → 只剩 classic → 报错。
#      ⚠️ 轮1 的 no-plugins 提示只是**警告性输出**，不是失败真因；
#        我当时用 fake conda 验证「退出码 1→0」是**无效验证**（假 conda 不会真依赖插件）。
#
# 正解：**不碰插件开关**，改为显式指定 solver。
#   - 默认用 classic（不依赖插件，最稳）
#   - 想要 libmamba 的速度就显式写 `--solver=libmamba`（此时插件必须是开着的）
CONDA_SOLVER="${CONDA_SOLVER:-classic}"
case "$CONDA_SOLVER" in
  libmamba|classic) : ;;
  *) echo "  ⚠️  CONDA_SOLVER=$CONDA_SOLVER 无效（只能是 classic 或 libmamba），回退 classic"
     CONDA_SOLVER=classic ;;
esac
echo "  conda solver  : $CONDA_SOLVER"
# 若外部把 CONDA_NO_PLUGINS 设成 true 且想要 libmamba，会冲突 → 明确提示
if [ "$CONDA_SOLVER" = "libmamba" ] && [ "${CONDA_NO_PLUGINS:-}" = "true" ]; then
  echo "  ⚠️  libmamba 依赖插件，但 CONDA_NO_PLUGINS=true —— 改用 classic"
  CONDA_SOLVER=classic
fi

# conda 子命令完整输出落这里（避免 `| tail` 截断真实错误、且吞退出码）
_cclog="${PROBE_LOG:-/tmp/hisi_b200_10_setup.log}"

# ── conda create 的 channel（2026-12-11 定）─────────────────────────────
# 黄区实测：**defaults（repo.anaconda.com）被拦** →
#   CondaHTTPError: HTTP 000 CONNECTION FAILED for url
#   https://repo.anaconda.com/pkgs/main/linux-64/current_repodata.json
# 而 python 3.12 来自 **conda-forge**：04_p_gaps.sh:197 用
#   `conda search -c conda-forge --override-channels "python=3.12"`
# 实测拿到 PY312=3.12.9 → **conda-forge 可用**（03_p 那轮没测出来，以 04_p 为准）。
# 所以 create 必须 `--override-channels -c <channel>`，绕开 defaults。
# （install 步也复用这个变量装 gxx_linux-64，命名沿用但语义是「conda-forge 镜像」）
# ⚠️ nvidia channel 不提供 python，别拿它建 env。
#
# 峰哥的 conda config（2026-12-11 贴回）实测为：
#   channels:
#     https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
#     https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
#     https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
#     defaults                      ← 就是它导致 HTTP 000
# → **清华 conda-forge 镜像是峰哥自己配的**，境内更快更稳，默认用它。
# ⚠️ 注意 `-c conda-forge`（标签）会经 channel_alias 解析到
#    conda.anaconda.org，**不是**清华镜像；`--override-channels` 也不会用上面配的 URL。
#    要用清华必须写**完整 URL**。
CONDA_CREATE_CH="${CONDA_CREATE_CH:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
MC_DIR="$(dirname "$SCRIPT_DIR")"          # media_code 根
FS_DIR="$MC_DIR/finesplat"

hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }
ok()  { echo "  ✅ $*"; }
warn(){ echo "  ⚠️  $*"; }
bad() { echo "  ❌ $*"; }
die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }

echo "🚀 [01] 黄区 B200 建 2Xplat 环境  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  代码版本（贴日志必须带）:"
echo "    HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo 'FAILED（非 git 仓库？）')"
echo "    commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
_dirty=$(git -C "$MC_DIR" status --porcelain 2>/dev/null | wc -l)
[ "${_dirty:-0}" -gt 0 ] && warn "工作区有 $_dirty 处未提交改动 —— 跑的不是干净版本，结论不可归因"
hr

# ════════════════════════════════════════════════════════════
echo
echo "## 0. 必填变量（不猜，缺了就停）"
# README §4.2：路径一律显式传入，缺失立刻停，不用 :-default。
: "${HISI_B200_CONDA_ENV:?❌ 请设置 HISI_B200_CONDA_ENV（conda 环境名，例：2xplat）}"
: "${HISI_B200_CODE_ROOT:?❌ 请设置 HISI_B200_CODE_ROOT（repos 的父目录，官方仓会 clone 到 \$HISI_B200_CODE_ROOT/2Xplat）}"

ENV_NAME="$HISI_B200_CONDA_ENV"
CODE_ROOT="$HISI_B200_CODE_ROOT"
REPO_2X="$CODE_ROOT/2Xplat"
GLM_SRC="$CODE_ROOT/glm_src"
PY_VER="${PY_VER:-3.12}"          # 2Xplat README 写 python 3.12
TORCH_VER="${TORCH_VER:-2.10.0}"
TORCHVISION_VER="${TORCHVISION_VER:-0.25.0}"

# ── ⚠️ nvcc 与 torch 的 CUDA 必须同档（2026-12-11 定，蓝区踩过）─────────
#   蓝区 16 号明确记着「torch cu126 与 nvcc 12.6 同档最稳」：nvcc 大版本高于
#   torch 的 CUDA 时，gsplat 等扩展编译会报
#   `The detected CUDA version (x) mismatches the version that was used to compile PyTorch (y)`。
#   原默认值 torch=cu130 + nvcc=12.8 就是跨大版本，会撞这个错。
#   实测 nvidia channel 同时有 12.8.61/12.8.93 与 13.1+（03_p 的 FOUND 只显示
#   尾部 6 个版本，所以看不到 12.8，但它确实可装）。
#
#   默认改为 **torch cu128 + nvcc 12.8**（同档，且 12.8 是首个完整支持
#   Blackwell sm_100 的版本）。若要改用 cu130，务必同时设 CUDA_NVCC_VER=13.x。
CUDA_NVCC_VER="${CUDA_NVCC_VER:-12.8}"
_TORCH_CU="cu$(echo "$CUDA_NVCC_VER" | cut -d. -f1)$(echo "$CUDA_NVCC_VER" | cut -d. -f2)"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/${_TORCH_CU}}"
# pypi 在黄区实测**不通**（01_p: N=net=hf,pt），默认改用可配置镜像；不设则回退官方源
# ⚠️ pypi.org 在黄区**实测不通**（04_p: PYPI=tuna,huawei,files），默认改清华源。
#    仍可用 HISI_B200_PIP_INDEX 覆盖（想走官方源就设成 https://pypi.org/simple）。
PIP_INDEX="${HISI_B200_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
GXX_VER="${GXX_VER:-12}"

echo "  ENV_NAME      : $ENV_NAME"
echo "  CODE_ROOT     : $CODE_ROOT"
echo "  REPO_2X       : $REPO_2X"
echo "  python        : $PY_VER"
echo "  torch         : $TORCH_VER  ($TORCH_INDEX)"
echo "  pip 源        : $PIP_INDEX"
echo "  cuda-nvcc     : $CUDA_NVCC_VER  （编 sm_100 需 >= 12.8）"
echo "  gxx           : $GXX_VER"
echo "  FORCE_RECREATE: ${FORCE_RECREATE:-0}   SKIP_GSPLAT: ${SKIP_GSPLAT:-0}"

# ── conda 可用性：统一走 _conda.sh（免手动 source；覆盖候选比原来更全）
source "$SCRIPT_DIR/_conda.sh"
if ! hq_conda_ensure; then
    die "找不到 conda。设 HISI_B200_CONDA_HOME=/你的conda前缀 后重跑，
     或先跑 00_p_precheck.sh 第 5 节把 conda 前缀贴回来再定 HISI_B200_CONDA_ENV"
fi
ok "conda: $(conda --version 2>/dev/null)  base=$(conda info --base 2>/dev/null)"

# ── 磁盘：先看 CODE_ROOT 在哪个盘、有多少空间（README §4.3：先检查后建）
if [ ! -d "$CODE_ROOT" ]; then
    bad "HISI_B200_CODE_ROOT 不存在: $CODE_ROOT"
    echo "     → 先建目录并确认它在有大空间的盘上（env + 官方仓 + gsplat 编译产物约需 30~40 GB）"
    die "CODE_ROOT 不存在（不自动建，避免建到错误的盘上）"
fi
[ -w "$CODE_ROOT" ] || die "CODE_ROOT 不可写: $CODE_ROOT"
echo "  CODE_ROOT 容量: $(df -h "$CODE_ROOT" 2>/dev/null | awk 'NR==2{print $4" 可用 / "$2" 总 ("$5" 已用)"}')"
ok "CODE_ROOT 可写"

# ════════════════════════════════════════════════════════════
echo
echo "## 1. GPU / 驱动前置（本脚本会编译 sm_100 kernel）"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap \
               --format=csv,noheader 2>/dev/null | sed 's/^/    /'
    _cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
    case "$_cap" in
        10.0) ok "compute_cap=$_cap  Blackwell，符合预期" ;;
        9.0)  bad "compute_cap=$_cap —— 这是 Hopper，不是 B200。确认拿没拿错机器" ;;
        "")   warn "取不到 compute_cap（驱动可能 < 550）" ;;
        *)    warn "compute_cap=$_cap 与预期 10.0 不符" ;;
    esac
else
    warn "没有 nvidia-smi —— 编译不受影响（登录/无卡环境可编），但后面 03 验证会失败"
fi
# 驱动只需支持 CUDA 运行时；编译门槛是 nvcc，与驱动无关（README §1.1）
echo "  注：驱动侧 CUDA 版本只影响「能不能跑」，不影响「能不能编 sm_100」。"

# ════════════════════════════════════════════════════════════
echo
echo "## 2. conda env（python $PY_VER）"
if [ "${FORCE_RECREATE:-0}" = "1" ] && conda env list 2>/dev/null | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "  🗑️  FORCE_RECREATE=1 → 删除 env $ENV_NAME"
    conda deactivate 2>/dev/null || true
    conda env remove -n "$ENV_NAME" -y 2>&1 | tail -3 || die "删 env 失败"
fi
if ! conda env list 2>/dev/null | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    # ⚠️ 必须 --override-channels（2026-12-11 峰哥踩到）：
    #    不加会解析 defaults（repo.anaconda.com），黄区实测**被拦**：
    #      CondaHTTPError: HTTP 000 CONNECTION FAILED for url
    #      https://repo.anaconda.com/pkgs/main/linux-64/current_repodata.json
    #    探针实测 CH=nvidia（只有 nvidia 通；conda-forge/清华/阿里当时未通）。
    #    ⚠️ 注意：这**不是代理问题** —— 上一轮输出里已有 proxyhk.huawei.com 的
    #    InsecureRequestWarning，说明代理是通的；是 defaults 这个 host 不通。
    echo "  📦 conda create -n $ENV_NAME python=$PY_VER  （channel: $CONDA_CREATE_CH）"
    # ⚠️ 两个坑（2026-12-11 峰哥踩到）：
    #   ① `2>&1 | tail -8` 会**截断真实错误**（贴回来的只是尾部，看不到根因）
    #   ② `| tail` **吞掉 conda 的退出码**，$? 恒为 tail 的 0 → 失败也可能被当成功
    #   改为：完整输出落日志，终端只回尾部；退出码用 PIPESTATUS[0] 取。
    conda create -n "$ENV_NAME" "python=$PY_VER" -y --solver="$CONDA_SOLVER" \
        --override-channels -c "$CONDA_CREATE_CH" > "$_cclog" 2>&1
    _ccrc=$?
    tail -12 "$_cclog"
    if [ "$_ccrc" -ne 0 ]; then
        echo "     ── conda create 完整输出见 $_cclog（退出码 $_ccrc）──"
        echo "     ── 若报 repo.anaconda.com CONNECTION FAILED：那是 defaults 被拦，"
        echo "        已改用 -c <清华 conda-forge 镜像> --override-channels。"
        echo "     ── 仍失败可换（直连，04_p 用它成功查到 PY312=3.12.9）："
        echo "        CONDA_CREATE_CH=conda-forge bash 10b_setup_env_from_scratch.sh"
        echo "     ── 其它可能：ToS 未接受（蓝区踩过 CondaToSNonInteractiveError）──"
        echo "     ── ⚠️ 一般不是代理问题：代理已生效（输出里有 proxyhk 的 InsecureRequestWarning）──"
        die "conda create 失败（退出码 $_ccrc）"
    fi
else
    echo "  ⏭️  env $ENV_NAME 已存在（如需重装依赖用 FORCE_RECREATE=1）"
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME" || die "conda activate $ENV_NAME 失败"
# 🔴 2026-12-11 实测纠正：`conda info --prefix` **不是有效参数**！
#    WSL 实测报 `conda: error: unrecognized arguments: --prefix`（`--base` 才是对的）。
#    原写法 `2>/dev/null` 把错误吞掉 → ENV_PREFIX 为空 → 后续检查的是 `/bin/nvcc`，
#    安装参数、CUDA_HOME、编译器路径全部出错。
#    正确做法：activate 成功后直接读 conda 设好的 $CONDA_PREFIX，并校验非空。
ENV_PREFIX="${CONDA_PREFIX:-}"
if [ -z "$ENV_PREFIX" ] || [ ! -d "$ENV_PREFIX" ]; then
    die "ENV_PREFIX 为空或不存在（CONDA_PREFIX=${CONDA_PREFIX:-未设置}）—— activate 未生效？"
fi
export PATH="$ENV_PREFIX/bin:$PATH"
ok "python: $(python -V 2>&1) @ $(command -v python)"

# ════════════════════════════════════════════════════════════
echo
echo "## 3. CUDA Toolkit（cuda-nvcc $CUDA_NVCC_VER + gxx $GXX_VER）"
# 为什么不直接用系统 nvcc：系统可能没有、或版本 < 12.8。conda 装到 env 内最可控，
# 且与 torch 的 CUDA 头同处一个 prefix，gsplat --no-build-isolation 能直接找到。
if [ -x "$ENV_PREFIX/bin/nvcc" ]; then
    _have="$("$ENV_PREFIX/bin/nvcc" --version 2>/dev/null | grep -o 'release [0-9.]*' | head -1 | awk '{print $2}')"
    ok "env 内已有 nvcc release ${_have:-?}"
else
    echo "  📦 conda install cuda-nvcc=$CUDA_NVCC_VER cuda-cudart-dev=$CUDA_NVCC_VER gxx_linux-64=$GXX_VER"
    # --override-channels：不加会解析 defaults（repo.anaconda.com），
    # 未接受 ToS 的机器会 CondaToSNonInteractiveError 直接退出（蓝区 16 号踩过）。
    # 同 conda create：完整输出落日志，退出码别被 `| tail` 吞（否则失败也看不出原因）
    # ⚠️ channel 组合（2026-12-11 实测核实，**不是照搬 create 的做法**）：
    #   · cuda-nvcc / cuda-cudart-dev → **nvidia 官方**（`-c nvidia` 标签走 conda.anaconda.org）
    #     清华**没有** nvidia 镜像（实测 404，试过 cloud/nvidia、pkgs/nvidia、cloud/nvidia-cuda）
    #     → 只能直连；03_p 实测 CH=nvidia 通，本机 HTTP 206 复核过。
    #   · gxx_linux-64 → **conda-forge**，用清华镜像完整 URL（比直连快）
    #   ⚠️ 不要把 nvidia 也换成清华 URL —— 会 404。
    conda install -p "$ENV_PREFIX" -y --solver="$CONDA_SOLVER" --override-channels \
        -c nvidia -c "$CONDA_CREATE_CH" \
        "cuda-nvcc=$CUDA_NVCC_VER" "cuda-cudart-dev=$CUDA_NVCC_VER" \
        "gxx_linux-64=$GXX_VER" > "$_cclog" 2>&1
    _cci=$?
    tail -12 "$_cclog"
    if [ "$_cci" -ne 0 ]; then
        echo "     ── conda install 完整输出见 $_cclog（退出码 $_cci）──"
        die "conda install CUDA 工具链失败（退出码 $_cci）"
    fi
fi
[ -x "$ENV_PREFIX/bin/nvcc" ] || die "装完仍没有 $ENV_PREFIX/bin/nvcc"
_nvcc="$("$ENV_PREFIX/bin/nvcc" --version 2>/dev/null | grep -o 'release [0-9.]*' | head -1 | awk '{print $2}')"
_maj=$(echo "$_nvcc" | cut -d. -f1); _min=$(echo "$_nvcc" | cut -d. -f2)
if [ "$_maj" -gt 12 ] || { [ "$_maj" -eq 12 ] && [ "$_min" -ge 8 ]; }; then
    ok "nvcc release $_nvcc >= 12.8，可以编 sm_100"
else
    bad "nvcc release $_nvcc < 12.8 —— **编不出 sm_100 kernel**"
    echo "     → 调大 CUDA_NVCC_VER（需 >= 12.8）后重跑，或确认有带 sm_100 的预编译 wheel"
    die "nvcc 版本不足"
fi
# conda 只带 x86_64-conda-linux-gnu-gcc，nvcc 找的是裸 `gcc` → 补别名（蓝区 16 号同款）
for _pair in "gcc:gcc" "g++:g++" "cc:gcc" "c++:g++"; do
    _n="${_pair%%:*}"; _s="${_pair##*:}"
    if [ ! -e "$ENV_PREFIX/bin/$_n" ] && [ -e "$ENV_PREFIX/bin/x86_64-conda-linux-gnu-$_s" ]; then
        ln -sf "x86_64-conda-linux-gnu-$_s" "$ENV_PREFIX/bin/$_n"
        echo "  🔗 补别名 $_n -> x86_64-conda-linux-gnu-$_s"
    fi
done
unset _pair _n _s

# ════════════════════════════════════════════════════════════
echo
echo "## 4. 2Xplat 官方仓（训练入口在这边，不在 FineSplat）"
# 依据：FineSplat stage1.yaml 头部写明 "Run from the 2Xplat repository"，
# 且 FineSplat src/commands/ 只有 train_finesplat.py(Stage-2)/inference/eval_prune，无 Stage-1 训练。
if [ -f "$REPO_2X/src/model/model.py" ]; then
    echo "  ⏭️  已存在 $REPO_2X"
    echo "     HEAD: $(git -C "$REPO_2X" rev-parse HEAD 2>/dev/null || echo '非 git 仓（tarball？）')"
else
    echo "  📦 clone 2Xplat → $REPO_2X"
    if git clone --depth 1 https://github.com/HwasikJeong/2Xplat.git "$REPO_2X" 2>&1 | tail -4; then
        :
    else
        warn "git clone 失败，改试 codeload tarball（README §1.2.3：先分清没权限还是超时）"
        mkdir -p "$CODE_ROOT" || die "建目录失败"
        if curl -sL --max-time 600 \
            "https://codeload.github.com/HwasikJeong/2Xplat/tar.gz/refs/heads/main" \
            -o "$CODE_ROOT/2Xplat.tar.gz"; then
            tar xzf "$CODE_ROOT/2Xplat.tar.gz" -C "$CODE_ROOT" || die "解压失败"
            mv "$CODE_ROOT/2Xplat-main" "$REPO_2X" || die "改名失败"
            rm -f "$CODE_ROOT/2Xplat.tar.gz"
            warn "tarball 落地：**无 .git**，后续贴日志无法对应 commit（记录 main HEAD 即可）"
        else
            die "git clone 与 tarball 都失败 —— 先跑 00_p_precheck.sh 第 8 节看 github.com 通不通"
        fi
    fi
fi
for _f in src/model/model.py src/commands/train.py src/datasets/dynamic_dataset.py \
          src/utils/training_utils.py src/model/loss.py requirements.txt; do
    [ -f "$REPO_2X/$_f" ] || die "2Xplat 仓缺 $_f（clone 不完整？）"
done
ok "2Xplat 关键文件齐"
echo "     ⚠️ 补丁（offset 布局 / stop_steps / 10 视角窗口 / EMA 恢复）由 02 号打，本脚本不碰。"

# ════════════════════════════════════════════════════════════
echo
echo "## 5. python 依赖"
echo "  📦 torch==$TORCH_VER torchvision==$TORCHVISION_VER ($TORCH_INDEX)"
python -m pip install --no-cache-dir --index-url "$TORCH_INDEX" \
    "torch==$TORCH_VER" "torchvision==$TORCHVISION_VER" 2>&1 | tail -4 \
    || die "torch 安装失败（若超时，先看是不是有别的下载在抢带宽）"
python -c "import torch; print('  torch', torch.__version__, '| cuda', torch.version.cuda)" || die "torch import 失败"

echo "  📦 requirements.txt + 官方漏项"
# 官方 requirements 钉死 numpy==1.26.4 / Pillow==10.0.1；torch 不在其中，不会被替换。
python -m pip install --no-cache-dir -i "$PIP_INDEX" -r "$REPO_2X/requirements.txt" 2>&1 | tail -4 \
    || die "requirements 安装失败"
# 官方 requirements 漏了 pyyaml / plyfile：
#   pyyaml  —— init_utils.py::init_wandb_and_backup 用 yaml.safe_load 读 api_keys.yaml
#   plyfile —— 评测/导出脚本用（训练不 import，但装上省得后面缺）
python -m pip install --no-cache-dir -i "$PIP_INDEX" pyyaml plyfile 2>&1 | tail -2 \
    || die "补装 pyyaml/plyfile 失败"
# ⚠️ 2Xplat **不需要** spconv / timm / ptv3 —— 那是 FineSplat 侧（src/model/ptv3.py）才 import。
#    2Xplat model.py 的 import 链是：sh_eval / transformer / dpt_head / prope_custom /
#    depth_anything.da_model.da3 / gaussians / utils.camera_utils。
#    但 da3.py 硬依赖 addict + huggingface_hub（requirements 已含 addict，
#    huggingface_hub 是 transformers 的依赖会被带上）—— 即使薄壳把 pose_regressor 置 None，
#    import 链仍会拉 da3.py，所以这两个不能省。

# ════════════════════════════════════════════════════════════
echo
echo "## 6. gsplat（QitaoZhao fork，源码编译 sm_100）"
if [ "${SKIP_GSPLAT:-0}" = "1" ]; then
    warn "SKIP_GSPLAT=1 → 跳过 gsplat 编译（03 验证会失败，仅用于先查 import 链）"
else
    export CUDA_HOME="$ENV_PREFIX"
    export PATH="$ENV_PREFIX/bin:$PATH"
    export CC="$ENV_PREFIX/bin/gcc"
    export CXX="$ENV_PREFIX/bin/g++"
    # ⚠️ 必须钉 10.0。不钉会按 torch 默认架构集编（可能含 sm_90 等一堆），
    #    登录/无卡环境下尤其慢，且可能编不出 sm_100。
    export TORCH_CUDA_ARCH_LIST="10.0"
    # glm 头：gsplat fork 的 JIT/构建需要（蓝区 16 号踩过）
    if [ ! -d "$GLM_SRC" ]; then
        echo "  📦 补 glm 头 → $GLM_SRC"
        git clone --depth 1 https://github.com/g-truc/glm.git "$GLM_SRC" 2>&1 | tail -2 \
            || warn "glm clone 失败（若 gsplat 构建不报缺 glm 头，可忽略）"
    fi
    [ -d "$GLM_SRC" ] && export CPATH="$GLM_SRC${CPATH:+:$CPATH}"

    # ⚠️ env 里若已有 gsplat（finesplat 那种 PyPI 版 1.4.0），**必须先卸**：
    #    原逻辑只 warn 不卸，pip 可能因版本号更高而跳过覆盖 → fork 没装上，
    #    到 12 号真跑才报 no kernel image（2026-12-11 查出）。
    if python -c "import gsplat" 2>/dev/null; then
        _oldv=$(python -c 'import gsplat;print(getattr(gsplat,"__version__","?"))' 2>/dev/null)
        warn "env 内已有 gsplat $_oldv —— 先卸载，避免 pip 因版本号跳过覆盖 fork"
        python -m pip uninstall -y gsplat 2>&1 | tail -3 || warn "卸载失败，继续尝试安装"
    fi

    # 安装来源：黄区 github 不通时用本地目录（手动下载的 fork，见 README §6.6）
    _GSPLAT_SRC="${HISI_B200_GSPLAT_SRC:-}"
    if [ -n "$_GSPLAT_SRC" ]; then
        [ -d "$_GSPLAT_SRC" ] || die "HISI_B200_GSPLAT_SRC 指向的目录不存在：$_GSPLAT_SRC"
        echo "  📦 从本地装 gsplat fork：$_GSPLAT_SRC"
        python -m pip install --no-build-isolation -i "$PIP_INDEX" "$_GSPLAT_SRC" 2>&1 | tail -15 \
            || die "gsplat 编译失败 —— 把上面 15 行贴回来（重点看 nvcc 报错与 arch）"
    else
        echo "  📦 pip install git+https://github.com/QitaoZhao/gsplat.git --no-build-isolation"
        echo "     （编译耗时可能 10~40 分钟；--no-build-isolation 让构建期能看到 torch 的 CUDA 头）"
        echo "     ⚠️ 黄区 github 实测不通（04_p: GH=ssh-*:NET）→ 建议手动下载 fork 后设："
        echo "        export HISI_B200_GSPLAT_SRC=/你的/gsplat_fork  （README §6.6 B）"
        python -m pip install --no-build-isolation -i "$PIP_INDEX" \
            "git+https://github.com/QitaoZhao/gsplat.git" 2>&1 | tail -15 \
            || die "gsplat 编译失败。若是网络问题，按上面提示手动下 fork 再设 HISI_B200_GSPLAT_SRC 重跑"
    fi
fi

# ════════════════════════════════════════════════════════════
echo
echo "## 7. 冒烟 import（不碰 GPU，只验依赖链完整）"
python - <<'PY' || die "import 自检失败"
import sys, torch
print(f"  python  {sys.version.split()[0]}")
print(f"  torch   {torch.__version__}  cuda={torch.version.cuda}")
for m in ("omegaconf", "easydict", "einops", "addict", "yaml", "transformers",
          "huggingface_hub", "lpips", "wandb", "rich", "plyfile"):
    try:
        __import__(m)
        print(f"  ✅ {m}")
    except Exception as e:
        print(f"  ❌ {m}: {type(e).__name__}: {e}")
        raise SystemExit(1)
try:
    import gsplat
    print(f"  ✅ gsplat {getattr(gsplat, '__version__', '?')}")
except Exception as e:
    print(f"  ❌ gsplat: {type(e).__name__}: {e}")
    raise SystemExit(1)
PY

# ════════════════════════════════════════════════════════════
echo
hr
echo "🎉 HISI_B200_SETUP_ENV_DONE"
echo
echo "下一步："
echo "  bash yellow_hisi_b200/11_fetch_repos_weights.sh   # 打补丁 + 下 stage1_224res.pt"
echo "  bash yellow_hisi_b200/12_verify_env.sh            # 真跑 sm_100 kernel"
echo
echo "⚠️ 贴回日志时请带上本脚本开头的 HEAD，否则我无法对应代码版本。"

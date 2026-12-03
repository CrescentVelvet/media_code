#!/usr/bin/env bash
# 06 号：本机（WSL2 / RTX 3090）建 mvp 评测环境。
#
# 为什么单独建 mvp env 而不是复用 finesplat env：
#   1. 官方 requirements 钉 torch==2.4.1+cu121，finesplat env 是 2.8.0+cu128，
#      两者 CUDA ABI 与 torch C++ ABI 不同，混装会让已编译的 kernel 直接段错。
#   2. MVP 要装 rendering_cuda（= Gynjn/gsplat fork，包名 gsplat），会覆盖 PyPI
#      的 gsplat 1.5.3；finesplat env 正依赖那个 PyPI 版本跑 Stage-2/e2e 推理，
#      覆盖掉会静默破坏另一个可用环境。
#
# 与服务端 mvp env 的对齐目标（实测 2026-12-03）：
#   python 3.11.18 / torch 2.4.1+cu121 / torchvision 0.19.1+cu121
#   gsplat 1.5.3+hb  ← MVP/rendering_cuda（fork commit f4c0fab）
#   mvp_cuda 0.1.0   ← MVP/sh_cuda
#
# 用法：
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/finesplat/setup_local_eval_env.sh
#   wsl -d Ubuntu2404 -- bash .../setup_local_eval_env.sh --stage deps
#
# 阶段（可单独重跑，全部幂等）：
#   env    建 conda env + gcc 工具链
#   deps   装 requirements（torch 单独走 cu121 index）
#   kernel 编译 rendering_cuda + sh_cuda
#   verify 符号探针 + GPU smoke + 评测器负例回归
set -o pipefail

MVP_REPO="${MVP_REPO:-/mnt/c/code/MVP}"
MC_DIR="${MC_DIR:-/mnt/c/code/media_code}"
ENV_NAME="${ENV_NAME:-mvp}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
STAGE="${1:-all}"
[ "$1" = "--stage" ] && STAGE="${2:-all}"

PY="$CONDA_ROOT/envs/$ENV_NAME/bin/python"
PIP="$CONDA_ROOT/envs/$ENV_NAME/bin/pip"

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "❌ $*" >&2; exit 1; }

# 本机没有系统 gcc（实测 /usr/bin 无 gcc/cc/make），conda 的 gcc 12.4 是唯一可用
# 工具链。CUDAExtension 默认找 $CC/gcc，必须显式指过去。
setup_cc() {
  export CC="$CONDA_ROOT/envs/$ENV_NAME/bin/x86_64-conda-linux-gnu-gcc"
  export CXX="$CONDA_ROOT/envs/$ENV_NAME/bin/x86_64-conda-linux-gnu-g++"
  export CUDAHOSTCXX="$CXX"
  export MAX_JOBS="${MAX_JOBS:-6}"
  [ -x "$CC" ] || die "找不到 conda gcc: $CC"
}

do_env() {
  log "===== [env] 建 conda env $ENV_NAME ====="
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  if [ -d "$CONDA_ROOT/envs/$ENV_NAME" ]; then
    log "⏭️ env 已存在，跳过创建"
  else
    conda create -n "$ENV_NAME" python=3.11 -y 2>&1 | tail -5
  fi
  [ -x "$PY" ] || die "env 创建失败，$PY 不存在"
  "$PY" -V

  log "===== [env] 装编译工具链（系统无 gcc，必须 conda）====="
  conda install -n "$ENV_NAME" -c conda-forge \
    "gcc_linux-64=12" "gxx_linux-64=12" make cmake ninja -y 2>&1 | tail -6
  "$CONDA_ROOT/envs/$ENV_NAME/bin/x86_64-conda-linux-gnu-gcc" --version | head -1

  log "===== [env] CUDA toolkit（nvcc）====="
  # torch 2.4.1+cu121 的扩展要用 nvcc 编译；用 nvidia channel 的 12.1 与 torch
  # 的 CUDA 版本严格同档，避免 3090 sm_86 上出现 unsupported gpu architecture。
  if [ -x "$CONDA_ROOT/envs/$ENV_NAME/bin/nvcc" ]; then
    log "⏭️ nvcc 已存在"
  else
    conda install -n "$ENV_NAME" -c "nvidia/label/cuda-12.1.0" cuda-toolkit=12.1 -y 2>&1 | tail -6
  fi
  "$CONDA_ROOT/envs/$ENV_NAME/bin/nvcc" --version | tail -2
}

do_deps() {
  log "===== [deps] torch 2.4.1+cu121 ====="
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
  # 先装 torch：requirements.txt 里 torch==2.4.1 会走 PyPI 拿 cu124/默认轮子，
  # 显式先用 cu121 index 装好，后面 requirements 就会认为已满足。
  "$PIP" install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu121 \
    "torch==2.4.1" "torchvision==0.19.1+cu121" 2>&1 | tail -8
  "$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)"

  log "===== [deps] requirements（去掉已装 torch 行）====="
  REQ=/tmp/mvp_req_$$.txt
  grep -vE "^(torch|torchvision)==" "$MVP_REPO/requirements.txt" > "$REQ"
  # opencv-python 与 headless 同时装会互相卸载；本机无显示需求，只留 headless。
  sed -i 's/^opencv-python==/opencv-python-headless==/' "$REQ"
  grep -v "^opencv-python==" "$REQ" > "$REQ.2" && mv "$REQ.2" "$REQ"
  log "依赖清单："; cat "$REQ"
  "$PIP" install --no-cache-dir -r "$REQ" 2>&1 | tail -12
  rm -f "$REQ"
}

do_kernel() {
  log "===== [kernel] rendering_cuda（Gynjn/gsplat fork → 包名 gsplat）====="
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
  setup_cc
  [ -f "$MVP_REPO/rendering_cuda/setup.py" ] \
    || die "rendering_cuda 是空目录，先跑 git submodule update --init --recursive"
  [ -f "$MVP_REPO/rendering_cuda/gsplat/cuda/csrc/third_party/glm/glm/glm.hpp" ] \
    || die "rendering_cuda 的 glm 子模块缺失"
  cd "$MVP_REPO/rendering_cuda" || die "cd 失败"
  log "fork commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  "$PIP" install . --no-build-isolation --no-cache-dir 2>&1 | tail -15
  log "PIP_EXIT=$?"

  log "===== [kernel] sh_cuda（mvp_cuda.spherical_harmonics_opacity）====="
  cd "$MVP_REPO/sh_cuda" || die "cd 失败"
  [ -f csrc/third_party/glm/glm/glm.hpp ] || die "sh_cuda 的 glm 子模块缺失"
  "$PIP" install . --no-build-isolation --no-cache-dir 2>&1 | tail -15
  log "PIP_EXIT=$?"
}

do_verify() {
  log "===== [verify] 符号与 API 探针 ====="
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
  "$PY" - <<'PYEOF'
import inspect, torch, gsplat
from gsplat import rasterization
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("gsplat", gsplat.__version__, "from", gsplat.__file__)
sig = inspect.signature(rasterization).parameters
ok = "sh_degree_opacity" in sig
print("sh_degree_opacity in rasterization:", ok)
assert ok, "fork 未生效：rasterization 缺 sh_degree_opacity（装的不是 MVP/rendering_cuda）"
from sh_cuda.mvp_cuda import spherical_harmonics_opacity
print("sh_cuda ok:", spherical_harmonics_opacity)
c = torch.cuda.get_device_capability()
print("device:", torch.cuda.get_device_name(0), "capability", c)
PYEOF
  local rc=$?
  log "PROBE_EXIT=$rc"

  log "===== [verify] GPU smoke（render + backward）====="
  local smoke="$MC_DIR/canada_h100/27_gsplat_gpu_smoke.py"
  if [ -f "$smoke" ]; then
    "$PY" "$smoke" 2>&1 | tail -12
    log "SMOKE_EXIT=${PIPESTATUS[0]}"
  else
    log "⚠️ 缺 $smoke，跳过 GPU smoke（缺少渲染可用性证据）"
  fi

  log "===== [verify] 评测器负例回归（49 项）====="
  cd "$MC_DIR/finesplat" || die "cd 失败"
  "$PY" test_eval_native.py evaluate_stage1_native.py /tmp/ev_native_local 2>&1 | tail -6
  log "REGRESS_EXIT=${PIPESTATUS[0]}"
}

case "$STAGE" in
  all)    do_env; do_deps; do_kernel; do_verify ;;
  env)    do_env ;;
  deps)   do_deps ;;
  kernel) do_kernel ;;
  verify) do_verify ;;
  *)      die "未知阶段 '$STAGE'（all|env|deps|kernel|verify）" ;;
esac
log "🎉 stage=$STAGE 结束"

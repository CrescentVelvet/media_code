#!/usr/bin/env bash
# instantgs/00a_setup_env.sh — WSL 本机从零建 instantgs env（无服务器依赖）
#
# 官方 environment.yml 自带 CUDA 12.9 + PyTorch 2.8 + gcc_linux-64=11 + vulkan/glfw，
# 所以**不需要系统 CUDA toolkit**。建 env 过程会编译 CUDA 扩展与 viewer。
#
# 硬约束（官方 README）：Linux + compute capability ≥ 8.0 + 驱动 ≥ 575。
#   本机实测：RTX 3090 = 8.6 / 驱动 595.95  → 满足
#
# 用法：bash instantgs/00a_setup_env.sh
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

echo "=============================================================="
echo " InstantGS env setup (WSL)"
echo " repo: $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "=============================================================="

# ── 0. 硬约束自检 ────────────────────────────────────────────────
echo ""
echo "[0/4] 硬件与驱动自检"
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi 不可用，WSL 里没有 GPU。" >&2
    exit 1
fi
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
DRIVER_MAJOR=${DRIVER%%.*}
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
CC_MAJOR=${CC%%.*}
if [ "$DRIVER_MAJOR" -lt 575 ]; then
    echo "ERROR: 驱动 $DRIVER < 575（官方要求）。请在 Windows 侧升级 NVIDIA 驱动。" >&2
    exit 1
fi
if [ "$CC_MAJOR" -lt 8 ]; then
    echo "ERROR: compute capability $CC < 8.0（官方要求 Ampere+）。" >&2
    exit 1
fi
echo "  ✅ 驱动 $DRIVER ≥ 575, 算力 $CC ≥ 8.0"

# ── 1. clone 官方仓（Linux fs）────────────────────────────────────
echo ""
echo "[1/4] 官方仓"
mkdir -p "$(dirname "$INSTANTGS_DIR")"
if [ -d "$INSTANTGS_DIR/.git" ]; then
    echo "  已存在: $INSTANTGS_DIR"
    git -C "$INSTANTGS_DIR" log --oneline -1
else
    git clone https://github.com/jonggul2/InstantGS.git "$INSTANTGS_DIR"
    git -C "$INSTANTGS_DIR" log --oneline -1
fi
echo "  官方 HEAD: $(git -C "$INSTANTGS_DIR" rev-parse HEAD)"

# ── 2. 建 conda env ─────────────────────────────────────────────
echo ""
echo "[2/4] conda env: $CONDA_ENV"
if conda env list | grep -qE "^${CONDA_ENV}[[:space:]]"; then
    echo "  env 已存在，跳过创建（如需重建：conda env remove -n $CONDA_ENV）"
else
    echo "  创建中（含 CUDA 12.9 + PyTorch 2.8，体积较大，耐心等）..."
    conda env create --file "$INSTANTGS_DIR/environment.yml"
fi
conda activate "$CONDA_ENV"
python -c "import torch; print('  torch', torch.__version__, '| cuda', torch.version.cuda, '| avail', torch.cuda.is_available())"

# ── 3. 编译 CUDA 扩展 + viewer ───────────────────────────────────
echo ""
echo "[3/4] 编译 CUDA 扩展与 viewer（setup.py 按 MemAvailable 自动定 MAX_JOBS）"
cd "$INSTANTGS_DIR" || exit 1
echo "  MemAvailable: $(awk '/MemAvailable/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo)"
echo "  CPU: $(nproc) 核"

# 官方仓极新（2026-12-22 initial commit，3 个 commit），编译失败概率不低。
# 失败要显式报错，不能靠后续 import 报错才发现。
if ! pip install -v --no-build-isolation . 2>&1 | tee /tmp/instantgs_build.log | tail -40; then
    echo ""
    echo "❌ 编译失败。完整日志: /tmp/instantgs_build.log" >&2
    echo "   常见原因：驱动/算力不满足、glfw/vulkan 头缺失、内存不足。" >&2
    exit 1
fi

# ── 4. 验证 ─────────────────────────────────────────────────────
echo ""
echo "[4/4] 验证扩展可导入"
python - <<'PY'
import sys
ok = True
try:
    import _instantgs
    print("  ✅ _instantgs 导入成功")
except Exception as e:
    print(f"  ❌ _instantgs 导入失败: {e}"); ok = False
try:
    import instantgs
    print("  ✅ instantgs 导入成功")
except Exception as e:
    print(f"  ❌ instantgs 导入失败: {e}"); ok = False
sys.exit(0 if ok else 1)
PY
RC=$?

echo ""
if [ $RC -eq 0 ]; then
    echo "🎉 instantgs env 就绪"
    echo "   下一步: bash instantgs/01_download_data.sh"
else
    echo "❌ 扩展导入失败，见上方报错"
fi
exit $RC

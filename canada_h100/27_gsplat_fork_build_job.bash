#!/bin/bash
#SBATCH --job-name=gsplat_build
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/data/00950754/logs/gsplat_build_%j.out
# 27 号：修 finesplat env 的 gsplat——README 要求装 QitaoZhao/gsplat fork，
#   现装的是 PyPI 1.5.3（fork 基于 1.4.0，Python API 与官方调用参数不匹配，
#   且 rasterization 内部依赖的 C 符号家族不同：fork 1.4.0 = fully_fused_*，
#   PyPI 1.5.x 才有 projection_ewa_3dgs_*——探针断言必须对准 fork 的真实符号，
#   断 PyPI 侧符号会「构建成功却假失败」，2026-12-02 再审 P2 实证）。
#   步骤：备份现 gsplat -> 卸 -> clone fork -> pip install --no-build-isolation
#   -> 符号检查 + 导入冒烟（真正的 GPU render/backward 在 26 号作业前置门验证）
#   v2：计算节点无系统 CUDA，metadata 阶段 CUDAExtension 因 CUDA_HOME 未设直接抛错
#   （setup.py:94 -> _join_cuda_home）。finesplat env 自带 conda-cuda-toolkit 12.6
#   （bin/nvcc + targets/x86_64-linux），设 CUDA_HOME=env 根、PATH 前置 env/bin。
set -u -o pipefail
export CUDA_HOME=/data/00950754/envs/finesplat
export PATH="$CUDA_HOME/bin:$PATH"
# conda cuda-toolkit 解包后 CUDA 头只在 targets/x86_64-linux/include，
# env 根 include 是别包的实体目录 -> torch CUDAExtension 找不到 cuda_runtime.h。
# 不覆盖实体目录：建合并视图目录（软链 env 原 include 各项 + targets 头），
# 用环境变量 CUDA/include 指向它。
MERGE=/data/00950754/output/gsplat_build/cuda_merge
if [ ! -e "$MERGE/include/cuda_runtime.h" ]; then
  mkdir -p "$MERGE/include" "$MERGE/lib"
  ln -sfn /data/00950754/envs/finesplat/bin "$MERGE/bin"
  for d in /data/00950754/envs/finesplat/include /data/00950754/envs/finesplat/targets/x86_64-linux/include; do
    find "$d" -maxdepth 1 -mindepth 1 | while read -r x; do
      ln -sfn "$x" "$MERGE/include/$(basename "$x")"
    done
  done
  find /data/00950754/envs/finesplat/lib /data/00950754/envs/finesplat/targets/x86_64-linux/lib \
    -maxdepth 1 -mindepth 1 2>/dev/null | while read -r x; do
      ln -sfn "$x" "$MERGE/lib/$(basename "$x")"
    done
  echo "merged cuda view -> $MERGE"
fi
export CUDA_HOME="$MERGE"
CMAKE_PREFIX_PATH="$MERGE"
export CMAKE_PREFIX_PATH
PYP=/data/00950754/envs/finesplat/bin/python
PIPV=/data/00950754/envs/finesplat/bin/pip
WORK=/data/00950754/output/gsplat_build
BAK=/data/00950754/output/gsplat_build/pypi_gsplat_153_backup
mkdir -p "$WORK"

SP=$("$PYP" -c "import gsplat,os;print(os.path.dirname(gsplat.__file__))")
echo "current gsplat: $SP"
if [ ! -d "$BAK" ]; then
  cp -r "$SP" "$BAK" && echo "backup ok -> $BAK"
fi

"$PIPV" uninstall -y gsplat || { echo UNINSTALL_FAIL; exit 3; }
cd "$WORK"
[ -d gsplat_fork ] || git clone --depth 1 https://github.com/QitaoZhao/gsplat.git gsplat_fork
cd gsplat_fork
# v3：--depth 1 clone 不带 submodule，glm 头缺失致 nvcc fatal error；补拉 glm
if [ ! -f gsplat/cuda/csrc/third_party/glm/glm/glm.hpp ]; then
  git submodule update --init --depth 1 gsplat/cuda/csrc/third_party/glm \
    || git -c submodule.recurse=true submodule update --init --depth 1 --recursive
fi
ls gsplat/cuda/csrc/third_party/glm/glm/glm.hpp || { echo GLM_MISSING; exit 4; }
echo "fork commit: $(git rev-parse HEAD) branch: $(git rev-parse --abbrev-ref HEAD)"
# fork 1.4.0 commit daad91d 的 CUDA 入口是 fully_fused_projection（ext.cpp 25 个 m.def），
# projection_ewa_3dgs 是 PyPI 1.5.x 的符号家族，fork 里没有——断言用它会假失败。
grep -n "fully_fused_projection_fwd" gsplat/cuda/csrc/ext.cpp 2>/dev/null | head -2
set -o pipefail
"$PIPV" install . --no-build-isolation -v 2>&1 | tail -15
echo "PIP_EXIT=${PIPESTATUS[0]}"
[ "${PIPESTATUS[0]}" = "0" ] || { echo "PIP_INSTALL_FAIL"; exit 5; }

"$PYP" - <<'PYEOF'
import torch
from gsplat.cuda._backend import _C
assert _C is not None, "backend None"
print("loaded:", _C)
assert hasattr(_C, "fully_fused_projection_fwd"), "missing fork symbol fully_fused_projection_fwd"
assert hasattr(_C, "fully_fused_projection_bwd"), "missing fork symbol fully_fused_projection_bwd"
assert hasattr(_C, "rasterize_to_pixels_fwd"), "missing rasterize_to_pixels_fwd"
import gsplat
print("gsplat", gsplat.__version__, "from", gsplat.__file__)
print("symbol ok (fork 1.4.0 exports)")
PYEOF
rc=$?
echo "SYMBOL_EXIT=$rc"
[ "$rc" = "0" ] || { echo "SYMBOL_PROBE_FAIL"; exit "$rc"; }

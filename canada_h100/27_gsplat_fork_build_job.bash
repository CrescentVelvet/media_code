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
#   现装的是 PyPI 1.5.3（API 不同：projection_ewa_3dgs_fused_fwd vs 旧符号）。
#   步骤：备份现 gsplat -> 卸 -> clone fork(main) -> pip install --no-build-isolation
#   -> 符号检查 + 无 GPU 断言的导入冒烟（真正渲染在 26 号评测作业复跑）
#   v2：计算节点无系统 CUDA，metadata 阶段 CUDAExtension 因 CUDA_HOME 未设直接抛错
#   （setup.py:94 -> _join_cuda_home）。finesplat env 自带 conda-cuda-toolkit 12.6
#   （bin/nvcc + targets/x86_64-linux），设 CUDA_HOME=env 根、PATH 前置 env/bin。
set -u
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
grep -rn "projection_ewa_3dgs_fused_fwd" cpp_extension/src gsplat 2>/dev/null | head -3
"$PIPV" install . --no-build-isolation -v 2>&1 | tail -15
echo "PIP_EXIT=$?"

"$PYP" - <<'PYEOF'
import torch
from gsplat.cuda._backend import _C
assert _C is not None, "backend None"
print("loaded:", _C)
assert hasattr(_C, "projection_ewa_3dgs_fused_fwd"), "missing fork symbol"
print("symbol ok")
PYEOF
echo "SYMBOL_EXIT=$?"

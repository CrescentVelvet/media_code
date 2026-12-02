#!/usr/bin/env python3
"""查 gsplat CUDA 编译扩展是否在位（_C=None → 延迟编译失败/未装 nvcc 等）。"""
import os
import sys

import gsplat
from gsplat.cuda import _wrapper

print("python:", sys.executable)
print("gsplat:", gsplat.__version__, "file:", gsplat.__file__)
print("_C:", _wrapper._C)
try:
    import gsplat.cuda._C as ext
    print("compiled ext:", ext.__file__)
except Exception as e:
    print("import gsplat.cuda._C failed:", type(e).__name__, e)
# 编译模式：0=JIT延迟 1=预编译
try:
    from gsplat.cuda import _backend
    print("backend:", {k: v for k, v in vars(_backend).items()
                        if k in ("COMPILED_CUDA_OPS", "BUILD_NO_CUDA_OPS")})
except Exception as e:
    print("no _backend:", e)
print("GSPLAT_BUILD_NO_CUDA_OPS=", os.environ.get("GSPLAT_BUILD_NO_CUDA_OPS"))
print("nvcc:", os.popen("which nvcc && nvcc --version | tail -1").read().strip() or "NOT FOUND")

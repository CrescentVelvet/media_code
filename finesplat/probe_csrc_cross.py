#!/usr/bin/env python3
"""测试 twoxplat(gsplat1.4.0) 的 csrc.so 能否被 finesplat(gsplat1.5.3) 加载使用。"""
import importlib.util as u
import sys

import torch  # noqa: F401  必须先加载 libtorch 符号表
so = sys.argv[1]
spec = u.spec_from_file_location("csrc", so)
m = u.module_from_spec(spec)
spec.loader.exec_module(m)
names = [n for n in dir(m) if not n.startswith("__")]
print("loaded attrs:", len(names))
print("CameraModelType:", hasattr(m, "CameraModelType"))
print("isect related:", [n for n in names if "sect" in n][:8])
print("project related:", [n for n in names if "roject" in n][:8])
print("rasterize:", [n for n in names if "aster" in n][:8])

# gsplat 1.5.3 wrapper 需要的符号
need = ["CameraModelType", "fully_fused_projection", "isect_tiles",
        "isect_offset_encode", "rasterize_to_pixels", "sh2rgb", "rgb2sh"]
import gsplat.cuda._wrapper as w
req = set(dir(w._C)) if hasattr(w, "_C") else set()
# 1.5.3 走 _backend，直接看 _backend 里 load 后期望调用
import subprocess
r = subprocess.run(["grep", "-rhoE", "_C\\.[a-z_0-9]+", "-r",
                    "/data/00950754/envs/finesplat/lib/python3.11/site-packages/gsplat/cuda/"],
                   capture_output=True, text=True)
syms = {s.split(".", 1)[1] for s in r.stdout.splitlines() if "." in s}
have = set(names)
missing = sorted(s for s in syms if s not in have and not s[0].isupper())
print("wrapper needs:", len(syms), "missing in 1.4.0 so:", missing[:20])

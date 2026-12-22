#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""102 号（WSL）：用真机各段输出（B005_DUMP 落盘的 dump_*.f32）逐段定位 NPU 算错的段。

做法：把手机上第 k 段的输出喂给 FP32 的第 k+1 段，比较「FP32(手机上游) vs 手机下游」的 cos。
哪一段 cos 掉了，就是哪一段在 NPU 上算错（上游误差不会被累积进来）。

用法:
    python 102_localize_b005_device.py --dump-dir <device_dump 目录> --bundle-b005 <App bundle 的 b005/ 目录> \
        --ckpt <B005 ckpt> [--res 256] [--views 10]
dump_*.f32 用 `hdc file recv .../files/b005/dump_x1.f32` 从手机取回（103 号 -FetchDump 自动做）。
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def _report(name: str, dev: torch.Tensor, fp32: torch.Tensor) -> None:
    print(f"[102] {name:12s} cos={_cos(dev, fp32):.5f}  dev[{dev.min():.3f},{dev.max():.3f}]  "
          f"fp32[{fp32.min():.3f},{fp32.max():.3f}]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--bundle-b005", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--disable-prope", type=int, default=int(os.environ.get("B005_DISABLE_PROPE", "0") == "1"),
                    help="1 = RoPE-only 版分段（旧），0 = PRoPE 版（相机矩阵由 CPU 算，对应 98 号 B005_CPU_PROJMATS=1）")
    args = ap.parse_args()

    # 必须在 import 98 之前设置：98 在 import 时读取该开关
    os.environ["B005_DISABLE_PROPE"] = str(args.disable_prope)
    os.environ["B005_CPU_PROJMATS"] = "0" if args.disable_prope else "1"
    sys.path.insert(0, args.repo)
    m98 = _load("98_export_b005_k9050")
    m96 = _load("96_export_b005_onnx")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = m96.build_model(args.repo, args.cfg, args.ckpt, args.res, dev)
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh  # 2Xplat 官方仓
    dh.custom_interpolate = m98.matmul_interpolate
    m98.patch_rmsnorm_fp16_safe()
    m98.patch_layernorm_fp16_safe()
    wrap = m98.K9050Appearance(model, args.res, args.res, args.views).to(dev)
    n = (args.res // 2) ** 2  # 每视角高斯数（256² → 16384）
    t1 = (args.res // 16) ** 2 + 4  # stage1 token 数（256² → 260）
    t2 = (args.res // 32) ** 2      # stage2/3 token 数（256² → 64，stage2 另加 4 个相机 token）
    dpt = args.res // 8             # DPT 特征图边长（256² → 32）

    d = np.load(os.path.join(args.bundle_b005, "b005_ref.npz"))
    fx = torch.from_numpy(d["fxfycxcy"]).to(dev)
    c2w = torch.from_numpy(d["c2w"]).to(dev)
    cam2, cam3 = (fx, c2w), (fx, c2w)
    if not args.disable_prope:
        (P2, Pi2), (P3, Pi3) = wrap.proj_inputs(fx, c2w)
        cam2, cam3 = (P2, Pi2), (P3, Pi3)

    def ld(name: str, shape) -> torch.Tensor:
        return torch.from_numpy(np.fromfile(os.path.join(args.dump_dir, f"dump_{name}.f32"), np.float32).reshape(shape)).to(dev)

    with torch.no_grad():
        x1d, s1d = ld("x1", (args.views, t1, 512)), ld("s1", (args.views, 1024, args.res))
        x2d, s2d = ld("x2", (args.views, t2 + 4, 1024)), ld("s2", (args.views, args.res, 512))
        x3ad, x3d, x3bd = (ld(k, (args.views, t2 + 4, 1024)) for k in ("x3a", "x3", "x3b"))
        s3d = ld("s3", (args.views, t2, 1024))
        r2d = ld("r2out", (args.views, 1024, dpt, dpt))
        x2, s2 = wrap.p1_stage2(x1d, *cam2); _report("p1.s2", s2d, s2); _report("p1.x2", x2d, x2)
        _report("p2.x3a", x3ad, wrap.p2_stage3a(x2d, *cam3)[0])
        _report("p3.x3", x3d, wrap.p3_stage3b(x3ad, *cam3)[0])
        _report("p3b.x3b", x3bd, wrap.p3b_stage3c(x3d, *cam3)[0])
        _report("p3c.s3", s3d, wrap.p3c_stage3d(x3bd, *cam3)[0])
        _report("p4.r2out", r2d, wrap.p4_dpt_a(s2d, s3d)[0])
        out = wrap.p5_dpt_b_decode(r2d, s1d, fx, c2w)
        shapes = [(args.views, n, 3), (args.views, n, 4, 3), (args.views, n, 3), (args.views, n, 4), (args.views, n, 1, 1)]
        for name, t, shp in zip(("xyz", "feature", "scale", "rotation", "opacity"), out, shapes):
            _report("p5." + name, ld(name, shp), t)


if __name__ == "__main__":
    main()

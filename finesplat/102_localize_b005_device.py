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
    ap.add_argument("--gpu", action="store_true", help="GPU 注意力链（B005_DUMP_GPU）：PC 用 gpu_emulate 模拟 Vulkan FA2")
    args = ap.parse_args()

    # 必须在 import 98 之前设置：98 在 import 时读取该开关
    os.environ["B005_DISABLE_PROPE"] = str(args.disable_prope)
    os.environ["B005_CPU_PROJMATS"] = "0" if args.disable_prope else "1"
    os.environ["B005_GPU_ATTN"] = "1" if args.gpu else "0"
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

    if args.gpu:
        # GPU 链按段号落盘（与 MakeChainGpu 的顺序一致）：用手机的上一级输出喂 PC 的下一级，哪一级 cos 掉了就是哪一级错。
        # GPU 步额外对拍：设备 ctx vs FP32 模拟（设备 q/k/v 喂入）；再 vs FP16 舍入输入的模拟，区分「输入量化误差」和「核算错」
        wrap1 = m98.K9050Appearance(model, args.res, args.res, 1).to(dev)
        V, R = args.views, args.res
        emu = m98.gpu_emulate
        l1 = 4 + (R // 8) ** 2
        l2, l3 = t1, t2 + 4   # stage2 序列长 = 4 reg + (R/16)² 个 token；stage3 = 4 reg + (R/32)²

        ld0 = ld

        def ld(k: int, name: str, shape) -> torch.Tensor:
            return ld0(f"{k}_{name}", shape)

        def gpu_step(kq: int, heads: int, L: int, views: int, tag: str) -> torch.Tensor:
            C = heads * 64
            q, k, v = (ld(kq, n, (views, C, L)) for n in ("q", "k", "v"))
            ctx_d = ld(kq + 1, "ctx", (views, L, C))
            _report(f"{tag} ctx(f32)", ctx_d, emu(q, k, v))
            _report(f"{tag} ctx(f16in)", ctx_d, emu(q.half().float(), k.half().float(), v.half().float()))
            return ctx_d

        with torch.no_grad():
            x0d = ld(0, "x0", (V, l1, 256))
            img = torch.from_numpy(np.fromfile(os.path.join(args.bundle_b005, "b005_in_image.f32"), np.float32).reshape(V, 3, R, R)).to(dev)
            x0 = torch.cat([wrap1.g_s1_tok(m98.plucker_raymap(img[v:v + 1], fx[v:v + 1], c2w[v:v + 1], wrap1.pix_x, wrap1.pix_y, 1))[0] for v in range(V)])
            _report("g_s1_tok.x0", x0d, x0)
            x1d, s1d = ld(5, "x1", (V, t1, 512)), ld(5, "s1", (V, (R // 8) ** 2, 256))
            outs = []
            for v in range(V):
                xv = x0d[v:v + 1]
                q, k, vv = wrap1.g_s1_pre(0)(xv); ctx = emu(q, k, vv)
                q, k, vv, x = wrap1.g_s1_mid(1)(ctx, xv); ctx = emu(q, k, vv)
                outs.append(wrap1.g_s1_end(ctx, x))
            _report("g_s1.x1", x1d, torch.cat([o[0] for o in outs]))
            _report("g_s1.s1", s1d, torch.cat([o[1] for o in outs]))
            (P2, Pi2), (P3, Pi3) = wrap.proj_inputs(fx, c2w)
            # stage2：pre0(6) gpu(7) mid1(8) gpu(9) mid2(10) gpu(11) mid3(12) gpu(13) end(14)
            gpu_step(6, 8, l2, V, "s2 blk0 RoPE")
            q, k, vv = wrap.g_s2_pre0(x1d, P2, Pi2); ctx = emu(q, k, vv); x = x1d
            for i in range(1, len(model.stage2)):
                xprev = x; ctxprev = ctx
                q, k, vv, x = wrap.g_s2_mid(i)(ctx, x, P2, Pi2); ctx = emu(q, k, vv)
                gpu_step(6 + 2 * i, 8, 2 * l2 if i % 2 else l2, V // 2 if i % 2 else V, f"s2 blk{i} {'PRoPE' if i % 2 else 'RoPE'}")
                xd = ld(6 + 2 * i, "x", (V, l2, 512))
                _report(f"s2 mid{i}.x(post{i-1})", xd, x)
                _report(f"s2 mid{i}.x reg[:4]", xd[:, :4], x[:, :4]); _report(f"s2 mid{i}.x tok[4:]", xd[:, 4:], x[:, 4:])
                _report(f"s2 mid{i}.q(pre{i}) [B,C,L]", ld(6 + 2 * i, "q", q.shape), q)
                # post{i-1} 的拆解：注意力分支 a = c_proj(out_transform(ctx)) 与残差+MLP，看错在哪一半
                a = model.stage2[i - 1].attn
                xp = xprev if (i - 1) % 2 == 0 else xprev.reshape(V // 2, 2, -1, 512).reshape(V // 2, 2 * l2, 512)
                o = ctxprev.reshape(ctxprev.shape[0], -1, a.dim // a.head_dim, a.head_dim).transpose(1, 2)
                oo = wrap.p2.out_transform(o, P2) if (i - 1) % 2 else o
                br = a.c_proj(oo.transpose(1, 2).reshape(oo.shape[0], -1, a.dim))
                # FP16 复算：把 post 用到的模块转 half，看能否复现真机结果（区分「FP16 精度」与「图编译错」）
                mods = [model.stage2[i - 1], wrap.p2]
                sds = [m.state_dict() for m in mods]
                for m in mods: m.half()
                with torch.no_grad():
                    x16 = wrap._s2_post(i - 1, xprev.half(), ctxprev.half(), (P2.half(), Pi2.half())).float()
                for m, sd in zip(mods, sds): m.float(); m.load_state_dict(sd)
                if i == 2:
                    # 二分：哪一部分在 FP16 下坏（其余保持 FP32）
                    blk = model.stage2[i - 1]; att = blk.attn
                    xpg = xprev.reshape(V // 2, 2, -1, 512).reshape(V // 2, 2 * l2, 512)
                    o32 = ctxprev.reshape(ctxprev.shape[0], -1, att.dim // att.head_dim, att.head_dim).transpose(1, 2)
                    for tag, oo in (("out_transform FP16", wrap.p2.out_transform(o32.half(), P2.half()).float()),
                                    ("out_transform FP32", wrap.p2.out_transform(o32, P2))):
                        br = att.c_proj(oo.transpose(1, 2).reshape(oo.shape[0], -1, att.dim))
                        xr = xpg + br
                        xf = xr + blk.mlp(blk.ln2(xr))
                        print(f"[102]   bisect {tag}: cos(dev)={_cos(xd, xf):.4f}  |oo| max={oo.abs().max():.1f}  |P| max={P2.abs().max():.1f}")
                    oo16 = wrap.p2.out_transform(o32.half(), P2.half()).float(); oo32 = wrap.p2.out_transform(o32, P2)
                    hd = att.head_dim
                    parts = [(0, hd // 2, "proj"), (hd // 2, hd // 2 + hd // 4, "rope_x"), (hd // 2 + hd // 4, hd, "rope_y")]
                    for a0, a1, nm in parts:
                        print(f"[102]   out_transform 分段 {nm}: cos(fp16,fp32)={_cos(oo16[..., a0:a1], oo32[..., a0:a1]):.4f} fp32 max={oo32[..., a0:a1].abs().max():.1f}")
                _report(f"s2 mid{i}.x FP16复算", xd, x16)
                print(f"[102]   attn-branch |br| max={br.abs().max():.2f}; x_prev max={xp.abs().max():.2f}; mlp max={model.stage2[i-1].mlp(model.stage2[i-1].ln2(xp + br)).abs().max():.2f}")
            x2, s2 = wrap.g_s2_end(ctx, x, P2, Pi2)
            _report("g_s2.x2", ld(14, "x2", (V, l3, 1024)), x2); _report("g_s2.s2", ld(14, "s2", (V, (R // 16) ** 2, 512)), s2)
            x2d = ld(14, "x2", (V, l3, 1024))
            q, k, vv = wrap.g_s3_pre0(x2d, P3, Pi3); ctx = emu(q, k, vv); x = x2d
            gpu_step(15, 16, l3, V, "s3 blk0 RoPE")
            for i in range(1, len(model.stage3)):
                q, k, vv, x = wrap.g_s3_mid(i)(ctx, x, P3, Pi3); ctx = emu(q, k, vv)
                gpu_step(15 + 2 * i, 16, l3 * V if i % 2 else l3, 1 if i % 2 else V, f"s3 blk{i} {'PRoPE' if i % 2 else 'RoPE'}")
                _report(f"s3 mid{i}.x(post{i-1})", ld(15 + 2 * i, "x", (V, l3, 1024)), x)
            s3d = ld(31, "s3", (V, t2, 1024))
            _report("g_s3.s3", s3d, wrap.g_s3_end(ctx, x, P3, Pi3)[0])
            r2d = ld(32, "r2out", (V, 1024, dpt, dpt))
            _report("p4.r2out", r2d, wrap.p4_dpt_a(ld(14, "s2", (V, (R // 16) ** 2, 512)), s3d)[0])
            out = wrap.p5_dpt_b_decode(r2d, s1d, fx, c2w)
            n = (R // 2) ** 2
            shapes = [(V, n, 3), (V, n, 4, 3), (V, n, 3), (V, n, 4), (V, n, 1, 1)]
            for name, t, shp in zip(("xyz", "feature", "scale", "rotation", "opacity"), out, shapes):
                _report("p5." + name, ld(33, name, shp), t)
        return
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

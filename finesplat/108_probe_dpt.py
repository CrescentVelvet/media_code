#!/usr/bin/env python3
"""108 号（WSL）：DPT 头算力探针——在真机上测 NPU FP16 卷积的实际速率，并对比清单项（原生 LayerNorm / 去 0213）。

背景：768² 下 p5（DPT refinenet1：1024→1024 3×3 卷积 @96×96，10 视角）每轮约 9.6 s，p4 约 3.3 s。
本脚本导出三个最小模型（随机权重/随机输入，只为测速）：
  dpt_conv1k   : 单层 Conv2d(1024,1024,3,pad=1) @ [1,1024,96,96]
  dpt_rfu      : 真实模型 refinenet1.resConfUnit1（conv-relu-conv + 残差）
  dpt_tok_ln   : 真实模型 _dpt_tokens(s1)（norm1 + 1×1 conv + pos embed；LayerNorm 为碎算子版）
  dpt_tok_ln17 : 同上，但 LayerNorm 走 opset-17 原生 LayerNormalization
输出 files/b005/probe_out/<name>/，耗时看 App 的 bench 日志；`--compare` 比 out_0 与 ORT 参考。

用法:
  python 108_probe_dpt.py --ckpt <ckpt> --bundle-b005 <bundle/b005> --out ~/b005_probe_dpt
  bash finesplat/108_compile_probe.sh   # atc 编译 + 入 bundle
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NAMES = ["dpt_conv1k", "dpt_rfu", "dpt_tok_ln", "dpt_tok_ln17"]
PIECES = ["dptC3_ray_rowmajor", "dptC_ray"]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cos(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-b005", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--pieces", action="store_true", help="导出 p5 的三块（A 解码头 / B 高斯解码 / C 射线）测速")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = PIECES if args.pieces else NAMES
    if args.compare:
        for n in names:
            rf, df = os.path.join(args.out, f"ref_{n}.f32"), os.path.join(args.out, f"dev_{n}.f32")
            if not (os.path.isfile(rf) and os.path.isfile(df)):
                print(f"[108] {n}: 缺真机输出"); continue
            r, d = np.fromfile(rf, np.float32), np.fromfile(df, np.float32)
            print(f"[108] {n:14s} 真机 vs ORT cos={_cos(d, r):.5f}" + ("" if d.size == r.size else f"  (size {d.size} vs {r.size})"))
        return

    os.environ.setdefault("B005_GPU_ATTN", "1")
    os.environ.setdefault("B005_CPU_PROJMATS", "1")
    sys.path.insert(0, args.repo)
    m98 = _load("98_export_b005_k9050")
    m96 = _load("96_export_b005_onnx")
    m97 = _load("97_legalize_b005_onnx")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = args.res
    model = m96.build_model(args.repo, args.cfg, args.ckpt, R, dev)
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh
    dh.custom_interpolate = m98.matmul_interpolate
    m98.patch_rmsnorm_fp16_safe()
    m98.patch_layernorm_fp16_safe()
    wrap = m98.K9050Appearance(model, R, R, 1).to(dev)
    for _p in model.parameters():
        _p.requires_grad_(False)
    d = model.dpt_head
    h1 = R // 8
    torch.manual_seed(0)

    # 清单项 1：原生 LayerNorm（opset 17 LayerNormalization）。96 号的 patch_layernorm_fp16_safe 把 nn.LayerNorm 换成了
    # 碎算子前向；这里对 norm1 临时还原成 F.layer_norm（导出器在 opset≥17 下会出原生 LayerNormalization）
    class TokLN(nn.Module):
        def __init__(self, native):
            super().__init__()
            self.native = native
            self.norm1 = d.norm1
            self.l1rn = d.scratch.layer1_rn
        def forward(self, s1):
            norm = self.norm1
            if self.native:
                x = nn.functional.layer_norm(s1, norm.normalized_shape, norm.weight, norm.bias, norm.eps)
            else:
                x = norm(s1)
            x = x.permute(0, 2, 1).reshape(1, -1, h1, h1)
            return self.l1rn(d._apply_pos_embed(x, R, R))

    conv = nn.Conv2d(1024, 1024, 3, padding=1).to(dev)
    with torch.no_grad():
        conv.weight.normal_(0, 0.02); conv.bias.zero_()
    rfu = d.scratch.refinenet1.resConfUnit1
    x96 = torch.rand(1, 1024, h1, h1, device=dev)
    s1 = torch.randn(1, h1 * h1, model.dim1, device=dev)   # stage1 输出：[V, (R/8)², 256]
    if args.pieces:
        ae = model.appearance_expert
        h1sq = h1 * h1
        fx = torch.tensor([[1000.0, 1000.0, 384.0, 384.0]], device=dev)
        c2w = torch.eye(4, device=dev)[None]
        s1p = torch.randn(1, h1sq, model.dim1, device=dev) * 5
        r2 = torch.randn(1, 1024, h1, h1, device=dev) * 5

        def piece_a(s1_, r2_):
            l1 = d.scratch.layer1_rn(wrap._dpt_tokens(s1_, h1, h1, d.norm1))
            out = d.scratch.refinenet1(r2_, l1)
            out = d.scratch.output_conv1(out)
            out = d._apply_pos_embed(out, R, R)
            return out.permute(0, 2, 3, 1).reshape(1, h1sq, model.dim3)

        def shuffle_split(g_out):
            gs = ae.gaussian_side
            dd = g_out.shape[-1] // (gs * gs)
            g_out = g_out.reshape(h1, h1, gs, gs * dd).transpose(1, 2).reshape(h1 * gs, h1, gs * dd)
            g_out = g_out.reshape(1, h1 * gs * h1 * gs, dd)
            return torch.split(g_out, [1, 2, ae.color_dim, 3, 4, ae.opacity_dim], dim=-1)

        def piece_b(tok):                       # 现状：gaussian_decoder 自带的碎算子 LayerNorm
            return shuffle_split(model.gaussian_decoder(tok))

        def piece_b2(tok):                      # 清单项 1：decoder 开头的 LayerNorm 走 opset-17 原生
            dec = model.gaussian_decoder
            x = nn.functional.layer_norm(tok, dec[0].normalized_shape, dec[0].weight, dec[0].bias, dec[0].eps)
            return shuffle_split(dec[1:](x))

        def ray_terms(off, fx_):
            gs = ae.gaussian_stride
            gh, gw = R // gs, R // gs
            off_px = (0.5 * gs * m98.tanh_(off)).reshape(1, gh * gw, 2)
            ix = wrap.gix.reshape(1, gh * gw)
            iy = wrap.giy.reshape(1, gh * gw)
            rx = ((ix + off_px[..., 0] - fx_[:, 2:3]) / fx_[:, 0:1])[..., None]
            ry = ((iy + off_px[..., 1] - fx_[:, 3:4]) / fx_[:, 1:2])[..., None]
            return rx, ry, gh, gw

        def piece_c(depth, off, fx_, c2w_):     # 现状：按列展开的 Mul+Add（两个 Mul 双广播落 CPU）
            rx, ry, gh, gw = ray_terms(off, fx_)
            Rm = c2w_[:, None, :3, :3]
            ray_d = rx[..., None] * Rm[:, :, :, 0:1] + ry[..., None] * Rm[:, :, :, 1:2] + Rm[:, :, :, 2:3]
            ray_d = m98.l2_normalize(ray_d.squeeze(-1), dim=-1)
            ray_o = c2w_[:, None, :3, 3].repeat(1, gh * gw, 1)
            return depth.sigmoid() * ae.max_dist * ray_d + ray_o

        def piece_c2(depth, off, fx_, c2w_):    # 清单项 13 的替代：[rx,ry,1] 拼成 [V,3,N] 与 R[V,3,3] 做 BatchMatMul
            rx, ry, gh, gw = ray_terms(off, fx_)
            uv1 = torch.stack([rx[..., 0], ry[..., 0], torch.ones_like(rx[..., 0])], dim=1)   # [V,3,N]
            ray_d = m98.l2_normalize(torch.matmul(c2w_[:, :3, :3], uv1).transpose(1, 2), dim=-1)
            ray_o = c2w_[:, None, :3, 3].repeat(1, gh * gw, 1)
            return depth.sigmoid() * ae.max_dist * ray_d + ray_o

        def piece_c3(depth, off, fx_, c2w_):    # 所有逐元素运算放在 [3,N] 的长行上；正交旋转不改变模长，归一化提前到 MatMul 前
            gs = ae.gaussian_stride
            gh, gw = R // gs, R // gs
            off_px = 0.5 * gs * m98.tanh_(off[:, :, 0]), 0.5 * gs * m98.tanh_(off[:, :, 1])      # 各 [V,N]
            ix = wrap.gix.reshape(1, gh * gw)
            iy = wrap.giy.reshape(1, gh * gw)
            rx = (ix + off_px[0] - fx_[:, 2:3]) / fx_[:, 0:1]
            ry = (iy + off_px[1] - fx_[:, 3:4]) / fx_[:, 1:2]
            nrm = torch.sqrt(rx * rx + ry * ry + 1.0)
            uv = torch.stack([rx / nrm, ry / nrm, 1.0 / nrm], dim=1)                              # [V,3,N]
            ray_d = torch.matmul(c2w_[:, :3, :3], uv)                                             # [V,3,N]
            xyz = depth[..., 0].sigmoid()[None] * ae.max_dist * ray_d + c2w_[:, :3, 3][:, :, None]       # [V,3,N]
            return xyz.transpose(1, 2)
        class A(nn.Module):
            def forward(self, s1_, r2_): return piece_a(s1_, r2_)
        class B(nn.Module):
            def forward(self, tok): return piece_b(tok)
        class B2(nn.Module):
            def forward(self, tok): return piece_b2(tok)
        class C(nn.Module):
            def forward(self, depth_, off_, fx_, c2w_): return piece_c(depth_, off_, fx_, c2w_)
        class C3(nn.Module):
            def forward(self, depth_, off_, fx_, c2w_): return piece_c3(depth_, off_, fx_, c2w_)
        class C2(nn.Module):
            def forward(self, depth_, off_, fx_, c2w_): return piece_c2(depth_, off_, fx_, c2w_)
        with torch.no_grad():
            tok_ref = piece_a(s1p, r2)
            dec_ref = piece_b(tok_ref)
        probes = [
            ("dptC_ray", C(), (dec_ref[0], dec_ref[1], fx, c2w)),
            ("dptC3_ray_rowmajor", C3(), (dec_ref[0], dec_ref[1], fx, c2w)),
        ]
    else:
        probes = [
        ("dpt_conv1k", conv, (x96,)),
        ("dpt_rfu", rfu, (x96,)),
        ("dpt_tok_ln", TokLN(False), (s1,)),
        ("dpt_tok_ln17", TokLN(True), (s1,)),
        ]
    import onnx
    from onnx import shape_inference
    sys.path.insert(0, os.environ.get("LOOPGS_TOOLCHAIN", "/mnt/d/dataset/测试数据/前馈重建训练结果/端侧部署/LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain"))
    import k9050_legalize as L
    import onnxruntime as ort
    with open(os.path.join(args.bundle_b005, "probe_list.txt"), "w") as f:
        f.write("\n".join(n for n, *_ in probes) + "\n")
    for name, mod, ins in probes:
        for p in mod.parameters():
            p.requires_grad_(False)
        mod.eval()
        for i, t in enumerate(ins):
            t.detach().cpu().numpy().astype(np.float32).tofile(os.path.join(args.bundle_b005, f"probe_{name}_in{i}.f32"))
        with open(os.path.join(args.bundle_b005, f"probe_{name}.csv"), "w") as f:
            f.write(",".join(f"/data/storage/el2/base/haps/entry/files/b005/probe_{name}_in{i}.f32" for i in range(len(ins))))
        with torch.no_grad():
            ref = mod(*ins)
        ref = ref if isinstance(ref, tuple) else (ref,)
        ref[0].detach().float().cpu().numpy().astype(np.float32).tofile(os.path.join(args.out, f"ref_{name}.f32"))
        path = os.path.join(args.out, f"b005probe_{name}.onnx")
        torch.onnx.export(mod, tuple(ins), path, input_names=[f"in{i}" for i in range(len(ins))], output_names=["out"],
                          opset_version=18, dynamo=False, do_constant_folding=True)
        om = onnx.load(path)
        L.smart_fold_constants(om, tmp_dir=args.out)
        L.prune_dead(om)
        m98.expand_to_tile(om)
        m97.rewrite(om.graph)
        m98.rewrite_reciprocal(om.graph)
        om = shape_inference.infer_shapes(om, check_type=False, strict_mode=False)
        onnx.save(om, path)
        ops = {}
        for n in om.graph.node:
            ops[n.op_type] = ops.get(n.op_type, 0) + 1
        o = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
            None, {f"in{i}": t.detach().cpu().numpy() for i, t in enumerate(ins)})[0]
        print(f"[108] {name}: in={[list(t.shape) for t in ins]} out={list(o.shape)} ops={ops} ort_cos={_cos(ref[0].cpu().numpy(), o):.5f}", flush=True)


if __name__ == "__main__":
    main()

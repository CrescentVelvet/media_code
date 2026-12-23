#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""99 号：B005 真机运行失败（rtModelExecute 0x56060020）的算子级探针。

从 98 号的 K9050Appearance 上切出 4 个最小子图，各自导出 ONNX + omg 编译，随 HAP 上机用 ALL 目标逐个运行：
  t0_s3l0_rope   : stage3 第 0 层（RoPE-only 注意力，seq=680，dim=1024）
  t1_s3l1_prope  : stage3 第 1 层（PRoPE：逐相机投影 + RoPE + SDPA）
  t2_projmat     : 仅 tiled_projmat（[B,L,H·F/4,4]@[B,L,4,4] 批量小矩阵乘）
  t3_attn680     : 仅 SDPA（q,k,v [1,16,680,64]，softmax 680×680）
用法: python 99_probe_b005_npu.py --ckpt <ckpt> --out ~/b005_probe
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--views", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    m98 = m97 = None
    import importlib.util
    spec = importlib.util.spec_from_file_location("m98", os.path.join(SCRIPT_DIR, "98_export_b005_k9050.py"))
    m98 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m98)
    spec = importlib.util.spec_from_file_location("m97", os.path.join(SCRIPT_DIR, "97_legalize_b005_onnx.py"))
    m97 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m97)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = m98._load("96_export_b005_onnx").build_model(args.repo, args.cfg, args.ckpt, args.res, dev)
    V, R = args.views, args.res
    fx, c2w = m98._load("96_export_b005_onnx").synthetic_cameras(V, R, dev)
    wrap = m98.K9050Appearance(model, R, R, V).to(dev)
    m98.patch_rmsnorm_fp16_safe()
    m98.patch_layernorm_fp16_safe()  # 与 98 号一致：否则 x² 在 FP16 下溢出，探针输出全是垃圾
    for p in wrap.parameters():
        p.requires_grad_(False)
    m = model
    torch.manual_seed(0)
    image = torch.rand(1, V, 3, R, R, device=dev)
    # 优先用真实场景输入（100 号写出的 b005_ref.npz），与 App 链路同一组数据
    real = "/mnt/c/code/LoopGS-BA-ondevice-harmonyos/entry/src/main/resources/rawfile/bundle/b005/b005_ref.npz"
    if os.path.isfile(real):
        d = np.load(real)
        image = torch.from_numpy(d["image"])[None].to(dev)
        fx = torch.from_numpy(d["fxfycxcy"])[None].to(dev)
        c2w = torch.from_numpy(d["c2w"])[None].to(dev)
        print("[99] 使用真实场景输入", flush=True)
    with torch.no_grad():
        x1, s1 = wrap.p0_tokenize_stage1(image[0], fx[0], c2w[0])
        x2, s2 = wrap.p1_stage2(x1, fx[0], c2w[0])
    Ks, i_w2c = wrap._cameras(fx[0], c2w[0])
    info3 = {"num_input_views": V, "attn3": wrap.p3, "w2c": i_w2c[None], "Ks": Ks[None]}
    blk0, blk1 = m.stage3[0], m.stage3[1]

    class T0(nn.Module):  # 第 0 层 RoPE-only
        def forward(self, x):
            return (wrap.block(blk0, x, 3, False, info3),)

    class T1(nn.Module):  # 第 1 层 PRoPE
        def forward(self, x, fxfycxcy, c2w_):
            K_, w_ = wrap._cameras(fxfycxcy, c2w_)
            inf = {"num_input_views": V, "attn3": wrap.p3, "w2c": w_[None], "Ks": K_[None]}
            return (wrap.block(blk1, x.reshape(1, V * x.shape[1], m.dim3), 3, True, inf).reshape(V, -1, m.dim3),)

    class T2(nn.Module):  # 仅逐相机投影矩阵乘
        def __init__(self):
            super().__init__()
            self.register_buffer("q", torch.randn(1, 16, V * 68, 64, device=dev) * 0.1)
        def forward(self, fxfycxcy, c2w_):
            K_ = m98.build_K(fxfycxcy[:, 0], fxfycxcy[:, 1], fxfycxcy[:, 2], fxfycxcy[:, 3])
            P = torch.matmul(m98.lift_K(K_[None]), c2w_[None])
            return (m98.tiled_projmat(self.q, P.transpose(-1, -2)),)

    class T3(nn.Module):  # 仅 SDPA 680×680
        def __init__(self):
            super().__init__()
            self.register_buffer("q", torch.randn(1, 16, V * 68, 64, device=dev) * 0.1)
            self.register_buffer("k", torch.randn(1, 16, V * 68, 64, device=dev) * 0.1)
            self.register_buffer("v", torch.randn(1, 16, V * 68, 64, device=dev) * 0.1)
        def forward(self):
            return (F.scaled_dot_product_attention(self.q, self.k, self.v),)

    a = blk0.attn
    nh = a.dim // a.head_dim

    def qkv(x):
        B, L, _ = x.shape
        q, k, v = (t.view(B, L, nh, a.head_dim).transpose(1, 2) for t in a.to_qkv(x).view(B, L, 3, nh * a.head_dim).unbind(2))
        return a.q_norm(q), a.k_norm(k), v

    class U0(nn.Module):  # 无 RoPE、无 PRoPE：纯 SDPA
        def forward(self, x):
            q, k, v = qkv(x)
            return (a.c_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape[0], x.shape[1], nh * a.head_dim)),)

    class U1(nn.Module):  # RoPE-only 变换后的 q（不含 SDPA）
        def forward(self, x):
            q, k, v = qkv(x)
            return (wrap.p3(q, k, v, viewmats=None, Ks=None)[0][:, :, :64],)  # 只取一个头的 q' 省输出

    class U2(nn.Module):  # RoPE-only + SDPA（attention 子层完整，不含 MLP）
        def forward(self, x):
            return (wrap.attn(blk0, blk0.ln1(x), 3, False, info3),)

    class U3(nn.Module):  # 完整第 0 层，但注意力换成纯 SDPA
        def forward(self, x):
            h = U0()(blk0.ln1(x))[0]
            return (x + h + blk0.mlp(blk0.ln2(x + h)),)

    class R2(nn.Module):  # RoPE-only 注意力 + 残差（无 MLP）
        def forward(self, x):
            return (x + U2()(x)[0],)

    class R3(nn.Module):  # 仅 MLP 分支 + 残差（无注意力）
        def forward(self, x):
            return (x + blk0.mlp(blk0.ln2(x)),)

    class Layers(nn.Module):  # stage3 任意层组合（含真实相机）
        def __init__(self, idx):
            super().__init__()
            self.idx = idx
        def forward(self, x, fxfycxcy, c2w_):
            return (wrap._stage3(x, fxfycxcy, c2w_, self.idx, strip_reg=False),)

    blk = blk1
    a1 = blk.attn
    nh1 = a1.dim // a1.head_dim

    def qkv1(x):
        x = x.reshape(1, V * x.shape[1], x.shape[-1])  # PRoPE 层按 [1, V·L, d] 跑（与 _stage3 一致）
        B, L, _ = x.shape
        q, k, v = (t.view(B, L, nh1, a1.head_dim).transpose(1, 2) for t in a1.to_qkv(x).view(B, L, 3, nh1 * a1.head_dim).unbind(2))
        return a1.q_norm(q), a1.k_norm(k), v

    K_, w_ = wrap._cameras(fx[0], c2w[0])
    P = torch.matmul(m98.lift_K(K_[None]), w_[None])
    P_inv = torch.matmul(m98.invert_SE3(w_[None]), m98.lift_K(m98.invert_K(K_[None])))
    P_T = P.transpose(-1, -2)
    attn3 = wrap.p3.attn  # 官方 PropeDotProductAttention（持有 coeffs 缓冲区）
    rope_fns = wrap.p3._rope_fns  # 系数 → _rope_apply_coeffs 闭包（K9050Prope 的方法）
    cx = attn3.coeffs_x_0, attn3.coeffs_x_1  # 原始系数；_rope_apply_coeffs 会按序列长度自动重复
    cy = attn3.coeffs_y_0, attn3.coeffs_y_1
    hd = attn3.head_dim
    tq = [(lambda t: m98.tiled_projmat(t, P_T), hd // 2), (rope_fns(cx), hd // 4), (rope_fns(cy), hd // 4)]
    tkv = [(lambda t: m98.tiled_projmat(t, P_inv), hd // 2), (rope_fns(cx), hd // 4), (rope_fns(cy), hd // 4)]
    to = [(lambda t: m98.tiled_projmat(t, P), hd // 2), (rope_fns(cx, True), hd // 4), (rope_fns(cy, True), hd // 4)]

    class S0(nn.Module):  # 只做 q 的 PRoPE 变换
        def forward(self, x):
            q, k, v = qkv1(x)
            return (m98.block_diag(q, tq),)
    class S1(nn.Module):  # 只做 k 的变换
        def forward(self, x):
            q, k, v = qkv1(x)
            return (m98.block_diag(k, tkv),)
    class S2(nn.Module):  # 只做 v 的变换
        def forward(self, x):
            q, k, v = qkv1(x)
            return (m98.block_diag(v, tkv),)
    class S3(nn.Module):  # 变换后的 SDPA，不做输出变换
        def forward(self, x):
            q, k, v = qkv1(x)
            return (F.scaled_dot_product_attention(m98.block_diag(q, tq), m98.block_diag(k, tkv), m98.block_diag(v, tkv)),)
    class S4(nn.Module):  # 完整 PRoPE 注意力子层（含输出变换与 c_proj）
        def forward(self, x):
            return (wrap.attn(blk, blk.ln1(x), 3, True, info3),)

    class S2L(nn.Module):  # stage2 前 k 层（含分组跨视角注意力的 RoPE 路径）
        def __init__(self, k):
            super().__init__()
            self.k = k
        def forward(self, x, fxfycxcy, c2w_):
            m = model; V = 10; nr = 4; g = 2
            x = x + c2w_[:, :1, :1].sum() * 0.0 + fxfycxcy[:, :1].sum() * 0.0  # 保留输入签名
            K_, w_ = wrap._cameras(fxfycxcy, c2w_)
            gN = V // g
            info2 = {"num_input_views": V, "attn2": wrap.p2, "w2c": w_.reshape(gN, g, 4, 4), "Ks": K_.reshape(gN, g, 3, 3)}
            for i in range(self.k):
                blk = m.stage2[i]
                if i % 2 == 1:
                    xg = x.reshape(gN, g, -1, m.dim2).reshape(gN, g * x.shape[1], m.dim2)
                    xg = wrap.block(blk, xg, 2, True, info2)
                    x = xg.reshape(gN, g, -1, m.dim2).reshape(gN * g, -1, m.dim2)
                else:
                    x = wrap.block(blk, x, 2, False, info2)
            return (x[:, nr:],)  # 只看 patch token

    class P0Ray(nn.Module):  # 仅 Plücker raymap
        def forward(self, image, fxfycxcy, c2w_):
            return (m98.plucker_raymap(image, fxfycxcy, c2w_, wrap.pix_x, wrap.pix_y, V),)

    class P0Tok(nn.Module):  # raymap → tokenizer → stage1（输出 patch token）
        def forward(self, raymap):
            m = model; p = 8; nr = 4; h1 = R // p
            x = F.conv2d(raymap, wrap.tok_w, stride=p)
            x = m.image_tokenizer[2](x.permute(0, 2, 3, 1)).reshape(V, h1 * h1, m.dim1)
            reg = m.register_token_init.reshape(nr, m.dim1)[None].expand(V, nr, m.dim1)
            x = torch.cat([reg, x], dim=1)
            for blk in m.stage1:
                x = wrap.block(blk, x, 1, False, None)
            return (x[:, nr:],)

    bdir = "/mnt/c/code/LoopGS-BA-ondevice-harmonyos/entry/src/main/resources/rawfile/bundle/b005"
    IMG_F, FX_F, C2W_F = "b005_in_image.f32", "b005_in_fxfycxcy.f32", "b005_in_c2w.f32"
    raymap = m98.plucker_raymap(image[0], fx[0], c2w[0], wrap.pix_x, wrap.pix_y, V).detach()
    raymap.cpu().numpy().astype(np.float32).tofile(f"{bdir}/probe_raymap.f32")
    class P0TokOnly(nn.Module):  # 卷积 tokenizer + LN（输出 patch token，不含 stage1）
        def forward(self, raymap):
            m = model; p = 8; h1 = R // p
            x = F.conv2d(raymap, wrap.tok_w, stride=p)
            x = m.image_tokenizer[2](x.permute(0, 2, 3, 1)).reshape(V, h1 * h1, m.dim1)
            return (x,)

    class P0Stage1(nn.Module):  # 仅 stage1（输入 patch token，补 register token）
        def forward(self, tok):
            m = model; nr = 4
            reg = m.register_token_init.reshape(nr, m.dim1)[None].expand(V, nr, m.dim1)
            x = torch.cat([reg, tok], dim=1)
            for blk in m.stage1:
                x = wrap.block(blk, x, 1, False, None)
            return (x[:, nr:],)

    tok = P0TokOnly()(raymap)[0].detach()
    tok.cpu().numpy().astype(np.float32).tofile(f"{bdir}/probe_tok.f32")
    probes = [
        ("p0_full", m98.Part(wrap, wrap.p0_tokenize_stage1), (image[0], fx[0], c2w[0]), [IMG_F, FX_F, C2W_F]),
        ("p0a_raymap", P0Ray(), (image[0], fx[0], c2w[0]), [IMG_F, FX_F, C2W_F]),
        ("p0b_tok", P0TokOnly(), (raymap,), ["probe_raymap.f32"]),
        ("p0c_stage1", P0Stage1(), (tok,), ["probe_tok.f32"]),
    ]
    with open(f"{bdir}/probe_list.txt", "w") as f:  # App 只跑清单里的探针（先写，避免导出中途失败时跑到旧探针）
        f.write("\n".join(p[0] for p in probes) + "\n")
    # 真实输入文件 + csv（供 App 的 PROBE 目标按名读取）
    x2.detach().cpu().numpy().astype(np.float32).tofile(f"{bdir}/probe_x2.f32")
    x1.detach().cpu().numpy().astype(np.float32).tofile(f"{bdir}/probe_x1.f32")
    fx[0].cpu().numpy().astype(np.float32).tofile(f"{bdir}/probe_fx.f32")
    c2w[0].cpu().numpy().astype(np.float32).tofile(f"{bdir}/probe_c2w.f32")
    for name, mod, ins, files in probes:
        with open(f"{bdir}/probe_{name}.csv", "w") as f:
            f.write(",".join(f"/data/storage/el2/base/haps/entry/files/b005/{p}" for p in files))
    import onnx
    from onnx import shape_inference
    sys.path.insert(0, os.environ.get("LOOPGS_TOOLCHAIN", "/mnt/d/dataset/测试数据/前馈重建训练结果/端侧部署/LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain"))
    import k9050_legalize as L
    import onnxruntime as ort
    meta = {}
    for name, mod, ins, files in probes:
        mod = mod.to(dev).eval()
        path = os.path.join(args.out, f"b005probe_{name}.onnx")
        torch.onnx.export(mod, tuple(ins), path, opset_version=18, dynamo=False, do_constant_folding=True,
                          input_names=[f"in{i}" for i in range(len(ins))], output_names=["out"])
        om = onnx.load(path)
        L.smart_fold_constants(om, tmp_dir=args.out)
        L.prune_dead(om)
        m98.expand_to_tile(om)
        m97.rewrite(om.graph)
        m98.rewrite_reciprocal(om.graph)
        om = shape_inference.infer_shapes(om, check_type=False, strict_mode=False)
        onnx.save(om, path)
        g_in = [i.name for i in om.graph.input]  # 导出器可能剪掉未用输入，按实际图输入喂
        o = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {n: t.cpu().numpy() for n, t in zip(g_in, ins)})
        with torch.no_grad():
            ref = mod(*ins)[0].float().cpu().numpy().ravel()
        ref.astype(np.float32).tofile(f"/home/velvet/b005_probe/ref_{name}.f32")  # 供与真机 out_0.bin 比 cos
        ov = o[0].ravel()
        cos = float((ref @ ov) / (np.linalg.norm(ref) * np.linalg.norm(ov) + 1e-12))
        meta[name] = {"in": [list(t.shape) for t in ins], "out": list(o[0].shape), "nodes": len(om.graph.node), "ort_cos": cos}
        print(f"[99] {name}: in={meta[name]['in']} out={meta[name]['out']} nodes={len(om.graph.node)} ort_cos={cos:.6f} fp32_max={np.abs(ref).max():.3f}", flush=True)
    import json
    with open(os.path.join(args.out, "probes.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(f"{bdir}/probe_list.txt", "w") as f:  # App 只跑清单里的探针（沙盒里残留的旧探针不跑）
        f.write("\n".join(p[0] for p in probes) + "\n")


if __name__ == "__main__":
    main()

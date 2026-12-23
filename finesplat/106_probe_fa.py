#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""106 号：原生 FlashAttention 探针——把 omg 的融合 SDPA 核按同事的布局（(N,H)→(1,N·H) 折叠、MatMul→Softmax→MatMul 不带 Clip）
重新试一遍，看是否落成 LmFlashAttentionFp16 且真机数值正确。

从真实前向截下三处注意力的 q/k/v（进 SDPA 之前）：
  s1  stage1（10 视角整批，取第 0 个视角 → [1,4,1028,64]）
  s2  stage2 分组 PRoPE（[5,8,520,64]，PRoPE 变换后）
  s3  stage3 PRoPE（[1,16,680,64]）
每处两种写法：
  manual : 现有 manual_sdpa（MatMul→Clip→Softmax→MatMul）
  fa     : 折叠 (N,H)→(1,N·H)，q*scale @ kᵀ → Softmax → @ v，无 Clip（让 omg 融合成 FA）
用法:
    B005_DISABLE_PROPE=0 B005_CPU_PROJMATS=1 python 106_probe_fa.py --ckpt <ckpt> --out ~/b005_probe_fa
随后用 104 号的同一套 omg 编译/上机流程（探针名 fa_*）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch
from torch import nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE = "/mnt/c/code/LoopGS-BA-ondevice-harmonyos/entry/src/main/resources/rawfile/bundle/b005"
DEV = "/data/storage/el2/base/haps/entry/files/b005/"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Manual(nn.Module):
    """与 98 号 manual_sdpa 相同（无分块）。"""
    def __init__(self, hd):
        super().__init__()
        self.scale = hd ** -0.5

    def forward(self, q, k, v):
        s = torch.matmul(q * self.scale, k.transpose(-1, -2))
        return torch.matmul(torch.softmax(s.clamp(-60000.0, 60000.0), dim=-1), v)


class FA(nn.Module):
    """(N,H)→(1,N·H) 折叠 + 无 Clip 的 MatMul→Softmax→MatMul。"""
    def __init__(self, hd):
        super().__init__()
        self.scale = hd ** -0.5

    def forward(self, q, k, v):
        N, H, L, D = q.shape
        qf = (q * self.scale).reshape(1, N * H, L, D)
        kf = k.reshape(1, N * H, L, D)
        vf = v.reshape(1, N * H, L, D)
        s = torch.matmul(qf, kf.transpose(-1, -2))
        o = torch.matmul(torch.softmax(s, dim=-1), vf)
        return o.reshape(N, H, L, D)


class FA2(nn.Module):
    """缩放预折进 q 输入（图里无 Mul）：MatMul(q, kᵀ) → Softmax → MatMul(v)，(1,N·H) 折叠。"""
    def forward(self, q, k, v):
        N, H, L, D = q.shape
        qf = q.reshape(1, N * H, L, D)
        s = torch.matmul(qf, k.reshape(1, N * H, L, D).transpose(-1, -2))
        return torch.matmul(torch.softmax(s, dim=-1), v.reshape(1, N * H, L, D)).reshape(N, H, L, D)


class FA3(nn.Module):
    """FA2 再去掉 Transpose：k 以 [N,H,D,L] 预转置输入。"""
    def forward(self, q, kT, v):
        N, H, L, D = q.shape
        s = torch.matmul(q.reshape(1, N * H, L, D), kT.reshape(1, N * H, D, L))
        return torch.matmul(torch.softmax(s, dim=-1), v.reshape(1, N * H, L, D)).reshape(N, H, L, D)


class FA4(nn.Module):
    """SdAttentionBmmFusionPass 的图案：bmm0 → Mul(标量 1/√d) → Softmax → bmm1；(1,N·H) 折叠。"""
    def forward(self, q, k, v):
        N, H, L, D = q.shape
        s = torch.matmul(q.reshape(1, N * H, L, D), k.reshape(1, N * H, L, D).transpose(-1, -2))
        s = s * (D ** -0.5)
        return torch.matmul(torch.softmax(s, dim=-1), v.reshape(1, N * H, L, D)).reshape(N, H, L, D)


class FA5(FA4):
    """同 FA4 但不折叠（4 维 [N,H,L,D]），对照。"""
    def forward(self, q, k, v):
        N, H, L, D = q.shape
        s = torch.matmul(q, k.transpose(-1, -2)) * (D ** -0.5)
        return torch.matmul(torch.softmax(s, dim=-1), v)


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
    m98, m97 = _load("98_export_b005_k9050"), _load("97_legalize_b005_onnx")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    V, R = args.views, args.res
    model = m98._load("96_export_b005_onnx").build_model(args.repo, args.cfg, args.ckpt, R, dev)
    wrap = m98.K9050Appearance(model, R, R, V).to(dev)
    m98.patch_rmsnorm_fp16_safe()
    m98.patch_layernorm_fp16_safe()
    for p in wrap.parameters():
        p.requires_grad_(False)
    d = np.load(os.path.join(BUNDLE, "b005_ref.npz"))
    image = torch.from_numpy(d["image"])[None].to(dev)
    fx = torch.from_numpy(d["fxfycxcy"])[None].to(dev)
    c2w = torch.from_numpy(d["c2w"])[None].to(dev)

    # 截获三处 SDPA 的输入：按调用顺序 第1次=stage1（整批）、之后第1次=stage2 分组 PRoPE、再之后第1次=stage3 PRoPE
    cap = {"calls": [], "prope": False}
    orig_sdpa = m98.manual_sdpa
    orig_fwd = m98.K9050Prope.forward

    def spy(q, k, v, q_chunk=0):
        cap["calls"].append((cap["prope"], q.detach().clone(), k.detach().clone(), v.detach().clone()))
        return orig_sdpa(q, k, v, q_chunk)

    def spy_fwd(self, q, k, v, viewmats=None, Ks=None, **kw):
        cap["prope"] = viewmats is not None
        out = orig_fwd(self, q, k, v, viewmats, Ks, **kw)
        cap["prope"] = False
        return out

    m98.manual_sdpa = spy
    m98.K9050Prope.forward = spy_fwd
    with torch.no_grad():
        x1, s1 = wrap.p0_tokenize_stage1(image[0], fx[0], c2w[0])
        wrap.p1_stage2(x1, fx[0], c2w[0])
        wrap.p2_stage3a(x2 := wrap.p1_stage2(x1, fx[0], c2w[0])[0], fx[0], c2w[0])
    m98.manual_sdpa = orig_sdpa
    m98.K9050Prope.forward = orig_fwd
    calls = cap["calls"]
    # stage1: 1 次整批；stage2/stage3 各取首个 PRoPE 层（flag prope=True）的调用
    sites = {"s1": (calls[0][1][:1], calls[0][2][:1], calls[0][3][:1])}   # 第 0 个视角 → [1,4,1028,64]
    for prope, q, k, v in calls[1:]:
        if prope and q.shape[0] == 5 and "s2" not in sites:
            sites["s2"] = (q, k, v)
        if prope and q.shape[0] == 1 and q.shape[1] == 16 and "s3" not in sites:
            sites["s3"] = (q, k, v)
    for n, (q, k, v) in sites.items():
        print(f"[106] {n}: q={tuple(q.shape)} |q|max={q.abs().max():.1f} |k|max={k.abs().max():.1f} "
              f"|q·k/√d|max≈{float(((q[:, :, :4] * k[:, :, :4]).sum(-1)).abs().max()) * q.shape[-1] ** -0.5 * q.shape[-1] / 4:.0f}", flush=True)

    probes = []
    with open(os.path.join(BUNDLE, "probe_list.txt"), "w") as fp:
        for n, (q, k, v) in sites.items():
            q.cpu().numpy().astype(np.float32).tofile(os.path.join(BUNDLE, f"fa_{n}_q.f32"))
            k.cpu().numpy().astype(np.float32).tofile(os.path.join(BUNDLE, f"fa_{n}_k.f32"))
            v.cpu().numpy().astype(np.float32).tofile(os.path.join(BUNDLE, f"fa_{n}_v.f32"))
            csv = ",".join(DEV + f"fa_{n}_{t}.f32" for t in "qkv")
            for var, mod in (("manual", Manual(q.shape[-1])), ("fa", FA(q.shape[-1])),
                             ("fa2", FA2()), ("fa3", FA3()), ("fa4", FA4()), ("fa5", FA5())):
                name = f"fa_{n}_{var}"
                ins = (q * q.shape[-1] ** -0.5, k, v) if var in ("fa2", "fa3") else (q, k, v)
                if var == "fa3":
                    ins = (ins[0], k.transpose(-1, -2).contiguous(), v)
                with open(os.path.join(BUNDLE, f"probe_{name}.csv"), "w") as fp2:
                    files = {"manual": ["q", "k", "v"], "fa": ["q", "k", "v"], "fa2": ["qs", "k", "v"], "fa3": ["qs", "kT", "v"],
                             "fa4": ["q", "k", "v"], "fa5": ["q", "k", "v"]}[var]
                    fp2.write(",".join(DEV + f"fa_{n}_{t}.f32" for t in files))
                if var in ("fa2", "fa3"):
                    ins[0].cpu().numpy().astype(np.float32).tofile(os.path.join(BUNDLE, f"fa_{n}_qs.f32"))
                if var == "fa3":
                    ins[1].cpu().numpy().astype(np.float32).tofile(os.path.join(BUNDLE, f"fa_{n}_kT.f32"))
                probes.append((name, mod, ins))
                fp.write(name + "\n")

    import onnx
    from onnx import shape_inference
    sys.path.insert(0, os.environ.get("LOOPGS_TOOLCHAIN", "/mnt/d/dataset/测试数据/前馈重建训练结果/端侧部署/LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain"))
    import k9050_legalize as L
    import onnxruntime as ort
    meta = {}
    # 参考：float64 的标准注意力（无 Clip）
    for name, mod, ins in probes:
        q, k, v = ins[0], ins[1], ins[2]
        with torch.no_grad():
            kk = k.double() if name.endswith("_fa3") else k.double().transpose(-1, -2)
            s = torch.matmul(q.double() if name.endswith(("_fa2", "_fa3")) else q.double() * q.shape[-1] ** -0.5, kk)
            ref = torch.matmul(torch.softmax(s, dim=-1), v.double()).float().cpu().numpy()
            to = mod(*ins).float()
        cos_t = float((to.reshape(-1).cpu().double() @ torch.from_numpy(ref.ravel()).double()) / (to.norm().cpu().item() * np.linalg.norm(ref.ravel()) + 1e-12))
        mod = mod.to(dev).eval()
        path = os.path.join(args.out, f"b005probe_{name}.onnx")
        torch.onnx.export(mod, tuple(ins), path, opset_version=18, dynamo=False, do_constant_folding=True,
                          input_names=["q", "kT" if name.endswith("_fa3") else "k", "v"], output_names=["out"])
        om = onnx.load(path)
        L.smart_fold_constants(om, tmp_dir=args.out)
        L.prune_dead(om)
        m98.expand_to_tile(om)
        m97.rewrite(om.graph)
        m98.rewrite_reciprocal(om.graph)
        om = shape_inference.infer_shapes(om, check_type=False, strict_mode=False)
        onnx.save(om, path)
        o = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {t: x.cpu().numpy() for t, x in zip(["q", "kT" if name.endswith("_fa3") else "k", "v"], ins)})[0]
        cos_o = float((ref.ravel() @ o.ravel()) / (np.linalg.norm(ref.ravel()) * np.linalg.norm(o.ravel()) + 1e-12))
        ref.astype(np.float32).tofile(os.path.join(args.out, f"ref_{name}.f32"))
        ops = sorted({n.op_type for n in om.graph.node})
        meta[name] = {"shape": list(q.shape), "torch_cos": cos_t, "ort_cos": cos_o, "ops": ops}
        print(f"[106] {name}: q={list(q.shape)} torch_cos={cos_t:.6f} ort_cos={cos_o:.6f} ops={ops}", flush=True)
    with open(os.path.join(args.out, "probes_fa.json"), "w") as fp:
        json.dump(meta, fp, indent=1)


if __name__ == "__main__":
    main()

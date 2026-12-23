#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""104 号：PRoPE 在 Kirin 9050 上的逐算子探针——把"哪一步算错"拆到最小图。

从 stage2 分组 PRoPE 层的真实前向里截下中间量，导出几个最小 ONNX，各自 omg 编译后随 HAP 上机
（App 的 PROBE 目标），与 FP32 参考（float64 逐元素公式）比 cos。结论（2026-12-22）：
  投影 tiled_projmat 的 4 种写法（4D BatchMatMul / Mul+Add / 3D 合并 batch / 转置相乘）真机全部正确；
  PRoPE 变换后的 SDPA 正确；**相机矩阵 P / P_inv（fx、c2w → 3×3/4×4 小矩阵运算）在 NPU 上算错**
  （cos 0.70 / 0.26）；把 PC 算好的 P / P_inv 作为输入喂给整层注意力则 cos=0.999996。
  → 98 号据此加 B005_CPU_PROJMATS：P / P_inv 改由 C++ 在 CPU 上算。
当前探针：pm_attnp（整层注意力，P/P_inv 为输入）pm_attn（整层，含 NPU 算矩阵）pm_cam（仅矩阵）pm_sdpa（仅 SDPA）。
用法:
    B005_DISABLE_PROPE=0 python 104_probe_projmat.py --ckpt <ckpt> --out ~/b005_probe_pm
随后 omg 编译 <out>/b005probe_pm*_omc.onnx → bundle/models，输入 f32 已写到 bundle/b005/，manifest 行需追加。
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


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def muladd(f, m):
    """与 98 号 tiled_projmat 的逐元素写法相同：out[...,i] = Σ_j m[...,i,j]·f[...,j]。"""
    out = None
    for j in range(4):
        term = m[:, :, None, :, j] * f[:, :, :, None, j]
        out = term if out is None else out + term
    return out


class BM4D(nn.Module):
    def forward(self, f, m):
        return torch.matmul(f, m.transpose(-1, -2))


class MulAdd(nn.Module):
    def forward(self, f, m):
        return muladd(f, m)


class BM3D(nn.Module):
    def forward(self, f, m):
        B, L = f.shape[0], f.shape[1]
        o = torch.matmul(f.reshape(B * L, f.shape[2], 4), m.reshape(B * L, 4, 4).transpose(-1, -2))
        return o.reshape(B, L, f.shape[2], 4)


class BM3DT(nn.Module):
    def forward(self, f, m):
        B, L = f.shape[0], f.shape[1]
        o = torch.matmul(m.reshape(B * L, 4, 4), f.reshape(B * L, f.shape[2], 4).transpose(-1, -2))
        return o.transpose(-1, -2).reshape(B, L, f.shape[2], 4)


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
    assert os.environ.get("B005_DISABLE_PROPE", "0") == "0", "需要 B005_DISABLE_PROPE=0 才能截到 PRoPE 的真实输入"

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

    # ---- 截获 stage3 第 1 层（PRoPE）真实前向里的中间量 ----
    cap = {}
    orig_pm, orig_sdpa = m98.tiled_projmat, m98.manual_sdpa
    orig_fwd = m98.K9050Prope.forward

    def spy_pm(feats, matrix):
        if cap.get("prope_active") and "f" not in cap:
            B, H, L, Fd = feats.shape
            C = matrix.shape[1]
            print(f"[104] spy_pm feats={tuple(feats.shape)} matrix={tuple(matrix.shape)}", flush=True)
            cap["f"] = feats.permute(0, 2, 1, 3).reshape(B, L, H * (Fd // 4), 4).detach().clone()
            cap["m"] = matrix.reshape(matrix.shape[0], C, 1, 16).repeat(1, 1, L // C, 1).reshape(B, L, 4, 4).detach().clone()
        return orig_pm(feats, matrix)

    def spy_sdpa(q, k, v, q_chunk=0):
        if cap.get("prope_active") and "q" not in cap:
            cap["q"], cap["k"], cap["v"] = q.detach().clone(), k.detach().clone(), v.detach().clone()
            cap["qk_max"] = float((q[:, :, :8] * k[:, :, :8]).sum(-1).abs().max())
        return orig_sdpa(q, k, v, q_chunk)

    def spy_fwd(self, q, k, v, viewmats=None, Ks=None, **kw):
        # stage3 第 0 层是纯 RoPE（viewmats=None），只在带相机的 PRoPE 层期间截获
        cap["prope_active"] = viewmats is not None
        if "aq" not in cap and viewmats is not None:
            cap["aq"], cap["ak"], cap["av"] = q.detach().clone(), k.detach().clone(), v.detach().clone()
            cap["vm"], cap["Ks"] = viewmats.detach().clone(), Ks.detach().clone()
            cap["attn"] = self.attn
        out = orig_fwd(self, q, k, v, viewmats, Ks, **kw)
        cap["prope_active"] = False
        return out

    m98.tiled_projmat, m98.manual_sdpa, m98.K9050Prope.forward = spy_pm, spy_sdpa, spy_fwd
    with torch.no_grad():
        x1, s1 = wrap.p0_tokenize_stage1(image[0], fx[0], c2w[0])
        x2, s2 = wrap.p1_stage2(x1, fx[0], c2w[0])
        x3a_ref = wrap.p2_stage3a(x2, fx[0], c2w[0])[0]
    m98.tiled_projmat, m98.manual_sdpa, m98.K9050Prope.forward = orig_pm, orig_sdpa, orig_fwd
    assert {"f", "q", "aq"} <= set(cap), f"截获不全: {list(cap)}"
    f, m = cap["f"].float(), cap["m"].float()
    print(f"[104] projmat 输入 f={tuple(f.shape)} m={tuple(m.shape)} |f|max={f.abs().max():.3f} |m|max={m.abs().max():.3f}", flush=True)
    print(f"[104] SDPA 输入 q={tuple(cap['q'].shape)} |q|max={cap['q'].abs().max():.1f} |k|max={cap['k'].abs().max():.1f} "
          f"|v|max={cap['v'].abs().max():.1f} q·k(前8维)max={cap['qk_max']:.0f}", flush=True)
    print(f"[104] 注意力输入 aq={tuple(cap['aq'].shape)} |aq|max={cap['aq'].abs().max():.2f} vm={tuple(cap['vm'].shape)} Ks={tuple(cap['Ks'].shape)}", flush=True)

    DEV = "/data/storage/el2/base/haps/entry/files/b005/"

    def dump(name, t):
        t.detach().cpu().numpy().astype(np.float32).tofile(os.path.join(BUNDLE, name))
        return DEV + name

    # 相机矩阵（P / P_inv）单独成图：输入 fx、c2w，和 K9050Prope.forward 里的算法逐行一致
    attn = cap["attn"]

    class Cam(nn.Module):
        def forward(self, fxfycxcy, c2w_):
            Ks_, w_ = wrap._cameras(fxfycxcy, c2w_)
            Ks_, vm = Ks_[None], w_[None]
            K = m98.build_K(Ks_[..., 0, 0] / attn.image_width, Ks_[..., 1, 1] / attn.image_height,
                            Ks_[..., 0, 2] / attn.image_width - 0.5, Ks_[..., 1, 2] / attn.image_height - 0.5)
            P = torch.matmul(m98.lift_K(K), vm)
            P_inv = torch.matmul(m98.invert_SE3(vm), m98.lift_K(m98.invert_K(K)))
            return P, P_inv

    class Attn(nn.Module):  # 整个 PRoPE 注意力（含相机矩阵 + 投影 + RoPE + SDPA）
        def forward(self, q, k, v, vm, Ks_):
            return orig_fwd(m98.K9050Prope(attn), q, k, v, viewmats=vm, Ks=Ks_)

    # 在 PC 上按同一公式算 P / P_inv（等价于"CPU 侧算好再喂 NPU"的方案）；stage2 是分组注意力，矩阵形状 [G,2,4,4]
    with torch.no_grad():
        Ks_, vm_ = cap["Ks"].double(), cap["vm"].double()
        Kd = m98.build_K(Ks_[..., 0, 0] / attn.image_width, Ks_[..., 1, 1] / attn.image_height,
                         Ks_[..., 0, 2] / attn.image_width - 0.5, Ks_[..., 1, 2] / attn.image_height - 0.5)
        P_d = torch.matmul(m98.lift_K(Kd), vm_)
        Pinv_d = torch.matmul(m98.invert_SE3(vm_), m98.lift_K(m98.invert_K(Kd)))

    class AttnP(nn.Module):  # PRoPE 注意力，但相机矩阵作为输入（CPU 侧预算方案的验证）
        def forward(self, q, k, v, P, P_inv):
            return m98.K9050Prope(attn).forward_with_P(q, k, v, P, P_inv)

    class Sdpa(nn.Module):  # 仅 SDPA，输入是 PRoPE 变换后的 q/k/v（幅值大）
        def forward(self, q, k, v):
            return orig_sdpa(q, k, v)

    probes = [
        ("pm_attnp", AttnP(), (cap["aq"], cap["ak"], cap["av"], P_d.float(), Pinv_d.float()),
         [dump("pm_aq.f32", cap["aq"]), dump("pm_ak.f32", cap["ak"]), dump("pm_av.f32", cap["av"]),
          dump("pm_P.f32", P_d.float()), dump("pm_Pinv.f32", Pinv_d.float())]),
        ("pm_attn", Attn(), (cap["aq"], cap["ak"], cap["av"], cap["vm"], cap["Ks"]),
         [dump("pm_aq.f32", cap["aq"]), dump("pm_ak.f32", cap["ak"]), dump("pm_av.f32", cap["av"]),
          dump("pm_vm.f32", cap["vm"]), dump("pm_Ks.f32", cap["Ks"])]),
        ("pm_cam", Cam(), (fx[0], c2w[0]), [dump("pm_fx.f32", fx[0]), dump("pm_c2w.f32", c2w[0])]),
        ("pm_sdpa", Sdpa(), (cap["q"], cap["k"], cap["v"]),
         [dump("pm_q.f32", cap["q"]), dump("pm_k.f32", cap["k"]), dump("pm_v.f32", cap["v"])]),
    ]
    with open(os.path.join(BUNDLE, "probe_list.txt"), "w") as fp:
        fp.write("\n".join(p[0] for p in probes) + "\n")

    import onnx
    from onnx import shape_inference
    sys.path.insert(0, os.environ.get("LOOPGS_TOOLCHAIN", "/mnt/d/dataset/测试数据/前馈重建训练结果/端侧部署/LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain"))
    import k9050_legalize as L
    import onnxruntime as ort
    meta = {}
    for name, mod, ins, files in probes:
        mod = mod.to(dev).eval()
        with torch.no_grad():
            ro = mod(*ins)
            ref = [t.float().cpu().numpy() for t in (ro if isinstance(ro, (tuple, list)) else [ro])]
        path = os.path.join(args.out, f"b005probe_{name}.onnx")
        in_names = [f"in{i}" for i in range(len(ins))]
        torch.onnx.export(mod, tuple(ins), path, opset_version=18, dynamo=False, do_constant_folding=True,
                          input_names=in_names, output_names=[f"out{i}" for i in range(len(ref))])
        om = onnx.load(path)
        L.smart_fold_constants(om, tmp_dir=args.out)
        L.prune_dead(om)
        m98.expand_to_tile(om)
        m97.rewrite(om.graph)
        m98.rewrite_reciprocal(om.graph)
        om = shape_inference.infer_shapes(om, check_type=False, strict_mode=False)
        onnx.save(om, path)
        g_in = [i.name for i in om.graph.input]
        o = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {n: t.cpu().numpy() for n, t in zip(g_in, ins)})
        cos, outs = [], []
        for i, (r, ov) in enumerate(zip(ref, o)):
            cos.append(float((r.ravel() @ ov.ravel()) / (np.linalg.norm(r.ravel()) * np.linalg.norm(ov.ravel()) + 1e-12)))
            r.astype(np.float32).tofile(os.path.join(args.out, f"ref_{name}_{i}.f32"))
            outs.append({"shape": list(ov.shape), "ref_max": float(np.abs(r).max())})
        ops = sorted({n.op_type for n in om.graph.node})
        meta[name] = {"in": [list(t.shape) for t in ins], "out": outs, "ort_cos": cos, "ops": ops}
        print(f"[104] {name}: out={[x['shape'] for x in outs]} ref_max={[round(x['ref_max'], 3) for x in outs]} ort_cos={[round(c, 6) for c in cos]} ops={ops}", flush=True)
        with open(os.path.join(BUNDLE, f"probe_{name}.csv"), "w") as fp:
            fp.write(",".join(files))
    with open(os.path.join(args.out, "probes_cam.json"), "w") as fp:
        json.dump(meta, fp, indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""137 号：B005 GPU 注意力链的 Stage-2 2 视角 / Stage-3 5 视角批量导出。

背景：单视角 NPU 段（g_s2v_*/g_s3v_*）每段要 RunSync 10 次，768² 下仅 Stage-2/3 就有
240 次调用。Stage-2 的奇数 PRoPE 块本来就按 2 视角分组；Stage-3 的 NPU pre/post 全是
逐 token 运算，按 5 视角拆成 2 批数学等价，GPU 注意力仍按原来的 10 视角/分组做。

段名与 IO 约定（App 侧 napi_b005_bench.cpp 的 MakeChainGpu 同步）：
  Stage-2 batch=2（5 批）：
    g_s2b_pre0, g_s2b_post1, g_s2b_pre1, g_s2b_post2, g_s2b_pre2,
    g_s2b_post3, g_s2b_pre3, g_s2b_end
  Stage-3 batch=5（2 批）：
    g_s3b_pre0, g_s3b_post1, g_s3b_pre1, ..., g_s3b_post7, g_s3b_pre7, g_s3b_end
  - RoPE 块 q/k/v 为 [B, C, L]，PRoPE 块为 [1, C, B·L]（保持序列布局，避免 transpose）
  - ctx 统一为 [Vw, L, C]：RoPE [10, L, C]，Stage-2 PRoPE [5, 2L, C]，Stage-3 PRoPE [1, 10L, C]
  - x / x2 / s2 / s3 为每视角布局 [B, ...]，5 批/2 批拼起来即 [10, ...]

用法（WSL finesplat env）：
  python finesplat/137_export_b005_batch.py \
      --ckpt /mnt/d/.../stage1_768b_p8g16_step_0020000_6k_20.pt \
      --res 768 --out ~/b005_onnx --skip-dpt
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

# 98 号在 import 时读取这些开关；必须在 _load("98_export_b005_k9050") 之前设置。
os.environ.setdefault("B005_GPU_ATTN", "1")
os.environ.setdefault("B005_CPU_PROJMATS", "1")
os.environ.setdefault("B005_DISABLE_PROPE", "0")

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg: str) -> None:
    print(f"[137] {msg}", flush=True)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cos_sim(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--skip-dpt", action="store_true", help="不重导 p4/p5（768 已用 INT8 产物时跳过）")
    ap.add_argument("--skip-stage1", action="store_true", help="不重导 g_s1_*（沿用已有 ONNX 时跳过）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    V, R = args.views, args.res
    assert V % 2 == 0 and V % 5 == 0, "views 必须同时能被 2 和 5 整除"

    m98 = _load("98_export_b005_k9050")
    m96 = m98._load("96_export_b005_onnx")
    m97 = m98._load("97_legalize_b005_onnx")

    log(f"加载模型 res={R} views={V} dev={dev}")
    model = m96.build_model(args.repo, args.cfg, args.ckpt, R, dev)
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh
    dh.custom_interpolate = m98.matmul_interpolate
    m98.patch_rmsnorm_fp16_safe()
    m98.patch_layernorm_fp16_safe()
    fxfycxcy, c2w = m96.synthetic_cameras(V, R, dev)  # [1,V,4] / [1,V,4,4]
    torch.manual_seed(0)
    image = torch.rand(1, V, 3, R, R, device=dev)

    wraps = {}
    for v in (V, 2, 5, 1):
        if v in wraps:
            continue
        w = m98.K9050Appearance(model, R, R, v).to(dev)
        for p in w.parameters():
            p.requires_grad_(False)
        w.eval()
        wraps[v] = w
    w10, w2, w5, w1 = wraps[V], wraps[2], wraps[5], wraps[1]
    nblk2, nblk3 = len(model.stage2), len(model.stage3)
    nr = w10.nreg
    dim2, dim3 = model.dim2, model.dim3

    # ---------------- 10 视角参考链（与 App 链同口径：NPU pre/post + FP32 模拟 GPU 注意力） ----------------
    t0 = time.time()
    with torch.no_grad():
        x1, s1 = w10.p0_tokenize_stage1(image[0], fxfycxcy[0], c2w[0])
        (P2, Pi2), (P3, Pi3) = w10.proj_inputs(fxfycxcy[0], c2w[0])

        s2_ref = {"x_in": [], "qkv": [], "ctx": [], "x_out": []}
        x = x1
        for i in range(nblk2):
            x_in = x
            q, k, v = w10._s2_pre(i, x, (P2, Pi2))
            ctx = m98.gpu_emulate(q, k, v)
            x = w10._s2_post(i, x, ctx, (P2, Pi2))
            s2_ref["x_in"].append(x_in)
            s2_ref["qkv"].append((q, k, v))
            s2_ref["ctx"].append(ctx)
            s2_ref["x_out"].append(x)
        x2_ref, s2_ref_out = w10._s2_tail(x)

        s3_ref = {"x_in": [], "qkv": [], "ctx": [], "x_out": []}
        x = x2_ref
        for i in range(nblk3):
            x_in = x
            q, k, v = w10._s3_pre(i, x, (P3, Pi3))
            ctx = m98.gpu_emulate(q, k, v)
            x = w10._s3_post(i, x, ctx, (P3, Pi3))
            s3_ref["x_in"].append(x_in)
            s3_ref["qkv"].append((q, k, v))
            s3_ref["ctx"].append(ctx)
            s3_ref["x_out"].append(x)
        s3_ref_out = x[:, nr:]
    log(f"10 视角参考链完成 {time.time() - t0:.1f}s: x1{tuple(x1.shape)} x2{tuple(x2_ref.shape)} s2{tuple(s2_ref_out.shape)} s3{tuple(s3_ref_out.shape)}")

    import onnx
    from onnx import shape_inference
    import onnxruntime as ort
    sys.path.insert(0, os.environ.get(
        "LOOPGS_TOOLCHAIN",
        "/mnt/d/dataset/测试数据/前馈重建训练结果/端侧部署/LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain"))
    import k9050_legalize as L  # noqa: E402

    part_meta = []

    def export_seg(name: str, parent, fn, ins, in_names, out_names, ref_outs, check_chain: bool = True):
        """导出单段：PyTorch 对拍参考 → ONNX 合法化 → ORT 对拍。"""
        part = m98.Part(parent, fn)
        for p in part.parameters():
            p.requires_grad_(False)
        part.eval()
        with torch.no_grad():
            t_out = part(*ins)
        worst = 1.0
        for r, t in zip(ref_outs, t_out):
            if tuple(r.shape) != tuple(t.shape):
                sys.exit(f"❌ {name} 形状不一致 ref={tuple(r.shape)} got={tuple(t.shape)}")
            c = cos_sim(r.detach().float().cpu().numpy(), t.detach().float().cpu().numpy())
            worst = min(worst, c)
        if check_chain and worst < 0.9999:
            sys.exit(f"❌ {name} 与 10 视角参考链不一致 min cos={worst}")
        path = os.path.join(args.out, f"b005_k9050_v{V}_r{R}_{name}.onnx")
        torch.onnx.export(part, tuple(ins), path,
                          input_names=[f"in{i}" for i in range(len(ins))],
                          output_names=list(out_names),
                          opset_version=args.opset, dynamo=False, do_constant_folding=True)
        om = onnx.load(path)
        n_before = len(om.graph.node)
        folded, _ = L.smart_fold_constants(om, tmp_dir=args.out)
        L.prune_dead(om)
        n_tile = m98.expand_to_tile(om)
        st = m97.rewrite(om.graph)
        n_rec = m98.rewrite_reciprocal(om.graph)
        om = shape_inference.infer_shapes(om, check_type=False, strict_mode=False)
        onnx.save(om, path)
        g_in = [i.name for i in om.graph.input]
        if len(g_in) > len(ins):
            sys.exit(f"❌ {name} 图输入多于导出输入: {g_in}")
        feed = {n: t.detach().cpu().numpy() for n, t in zip(g_in, ins[:len(g_in)])}
        o2 = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, feed)
        worst_ort = 1.0
        for t, o in zip(t_out, o2):
            worst_ort = min(worst_ort, cos_sim(t.detach().float().cpu().numpy(), o))
        if worst_ort < 0.9999:
            sys.exit(f"❌ {name} ORT 对拍不一致 min cos={worst_ort}")
        ranks = [len(v.type.tensor_type.shape.dim) for v in list(om.graph.value_info) + list(om.graph.input) + list(om.graph.output)]
        ranks += [len(i.dims) for i in om.graph.initializer]
        mx = max(ranks) if ranks else 0
        size_mib = os.path.getsize(path) / 2**20
        log(f"  {name}: in={[list(t.shape) for t in ins]} out={[list(t.shape) for t in t_out]} "
            f"ref cos>={worst:.6f} ORT cos>={worst_ort:.6f} max_rank={mx} fp32={size_mib:.1f}MiB "
            f"nodes {n_before}->{len(om.graph.node)} fold={folded} tile={n_tile} einsum={dict(st)} rec={n_rec}")
        part_meta.append({
            "name": name, "inputs": in_names, "outputs": list(out_names),
            "in_shapes": [list(t.shape) for t in ins], "out_shapes": [list(t.shape) for t in t_out],
            "onnx": os.path.basename(path), "ref_cos": worst, "ort_cos": worst_ort,
            "max_rank": mx, "fp32_mib": size_mib,
        })

    # ---------------- Stage-1 单视角（4 段，与现有 App 链一致） ----------------
    if not args.skip_stage1:
        log("导出 Stage-1 单视角段（g_s1_*）")
        with torch.no_grad():
            rm0 = m98.plucker_raymap(image[0][0:1], fxfycxcy[0][0:1], c2w[0][0:1], w1.pix_x, w1.pix_y, 1)
            x0 = w1.g_s1_tok(rm0)[0]
            q0, k0, v0 = w1.g_s1_pre(0)(x0)
            ctx0 = m98.gpu_emulate(q0, k0, v0)
            q1, k1, v1, x1s = w1.g_s1_mid(1)(ctx0, x0)
            ctx1 = m98.gpu_emulate(q1, k1, v1)
            x1v, s1v = w1.g_s1_end(ctx1, x1s)
        if cos_sim(x1v.cpu().numpy(), x1[0:1].cpu().numpy()) < 0.9999 or \
           cos_sim(s1v.cpu().numpy(), s1[0:1].cpu().numpy()) < 0.9999:
            sys.exit("❌ Stage-1 单视角链与 10 视角参考不一致")
        export_seg("g_s1_tok", w1, w1.g_s1_tok, [rm0], ["raymap"], ["x0"], [x0], check_chain=False)
        export_seg("g_s1_pre0", w1, w1.g_s1_pre(0), [x0], ["x0"], ["q", "k", "v"], [q0, k0, v0], check_chain=False)
        export_seg("g_s1_mid1", w1, w1.g_s1_mid(1), [ctx0, x0], ["ctx", "x"], ["q", "k", "v", "x"],
                   [q1, k1, v1, x1s], check_chain=False)
        export_seg("g_s1_end", w1, w1.g_s1_end, [ctx1, x1s], ["ctx", "x"], ["x1", "s1"],
                   [x1v, s1v], check_chain=False)

    # ---------------- Stage-2：batch=2（5 批） ----------------
    log("导出 Stage-2 batch=2 段（g_s2b_*，5 批 × 2 视角）")
    B2 = 2
    nb2 = V // B2
    L2v = x1.shape[1]

    def s2_batch_view(b):
        return slice(b * B2, (b + 1) * B2)

    def s2_batch_group(b):
        return slice(b, b + 1)

    # pre0（block 0 偶数 RoPE）
    ins_pre0 = [x1[s2_batch_view(b)] for b in range(nb2)]
    ins_p = [P2[b:b + 1] for b in range(nb2)]
    ins_pi = [Pi2[b:b + 1] for b in range(nb2)]
    refs = []
    for b in range(nb2):
        q, k, v = s2_ref["qkv"][0]
        refs.append([q[s2_batch_view(b)], k[s2_batch_view(b)], v[s2_batch_view(b)]])
    export_seg("g_s2b_pre0", w2, w2.g_s2b_pre0, [ins_pre0[0], ins_p[0], ins_pi[0]],
               ["x", "P2", "Pinv2"], ["q", "k", "v"], refs[0])
    # 检查其余 4 批与参考一致
    with torch.no_grad():
        for b in range(1, nb2):
            out = m98.Part(w2, w2.g_s2b_pre0)(ins_pre0[b], ins_p[b], ins_pi[b])
            for r, t in zip(refs[b], out):
                if cos_sim(r.cpu().numpy(), t.cpu().numpy()) < 0.9999:
                    sys.exit(f"❌ g_s2b_pre0 batch {b} 不一致")

    for i in range(1, nblk2):
        bi = i - 1
        odd_post = (bi % 2 == 1)
        # post{i} = block bi 的 post
        ctx_full = s2_ref["ctx"][bi]
        xin_full = s2_ref["x_in"][bi]
        xout_full = s2_ref["x_out"][bi]
        ins_list = []
        refs = []
        for b in range(nb2):
            ctx_b = ctx_full[s2_batch_group(b)] if odd_post else ctx_full[s2_batch_view(b)]
            ins_list.append([ctx_b, xin_full[s2_batch_view(b)], P2[b:b + 1], Pi2[b:b + 1]])
            refs.append([xout_full[s2_batch_view(b)]])
        export_seg(f"g_s2b_post{i}", w2, w2.g_s2b_post(i), ins_list[0],
                   ["ctx", "x", "P2", "Pinv2"], ["x"], refs[0])
        with torch.no_grad():
            for b in range(1, nb2):
                out = m98.Part(w2, w2.g_s2b_post(i))(*ins_list[b])
                if cos_sim(refs[b][0].cpu().numpy(), out[0].cpu().numpy()) < 0.9999:
                    sys.exit(f"❌ g_s2b_post{i} batch {b} 不一致")

        # pre{i} = block i 的 pre
        odd_pre = (i % 2 == 1)
        xin_full = s2_ref["x_in"][i]
        q_full, k_full, v_full = s2_ref["qkv"][i]
        ins_list = []
        refs = []
        for b in range(nb2):
            ins_list.append([xin_full[s2_batch_view(b)], P2[b:b + 1], Pi2[b:b + 1]])
            if odd_pre:
                refs.append([q_full[s2_batch_group(b)], k_full[s2_batch_group(b)], v_full[s2_batch_group(b)]])
            else:
                refs.append([q_full[s2_batch_view(b)], k_full[s2_batch_view(b)], v_full[s2_batch_view(b)]])
        export_seg(f"g_s2b_pre{i}", w2, w2.g_s2b_pre(i), ins_list[0],
                   ["x", "P2", "Pinv2"], ["q", "k", "v"], refs[0])
        with torch.no_grad():
            for b in range(1, nb2):
                out = m98.Part(w2, w2.g_s2b_pre(i))(*ins_list[b])
                for r, t in zip(refs[b], out):
                    if cos_sim(r.cpu().numpy(), t.cpu().numpy()) < 0.9999:
                        sys.exit(f"❌ g_s2b_pre{i} batch {b} 不一致")

    # end（block 3 奇数 PRoPE + tail）
    bi = nblk2 - 1
    ctx_full = s2_ref["ctx"][bi]
    xin_full = s2_ref["x_in"][bi]
    ins_list, refs = [], []
    for b in range(nb2):
        ins_list.append([ctx_full[s2_batch_group(b)], xin_full[s2_batch_view(b)], P2[b:b + 1], Pi2[b:b + 1]])
        refs.append([x2_ref[s2_batch_view(b)], s2_ref_out[s2_batch_view(b)]])
    export_seg("g_s2b_end", w2, w2.g_s2b_end, ins_list[0],
               ["ctx", "x", "P2", "Pinv2"], ["x2", "s2"], refs[0])
    with torch.no_grad():
        for b in range(1, nb2):
            out = m98.Part(w2, w2.g_s2b_end)(*ins_list[b])
            for r, t in zip(refs[b], out):
                if cos_sim(r.cpu().numpy(), t.cpu().numpy()) < 0.9999:
                    sys.exit(f"❌ g_s2b_end batch {b} 不一致")

    # ---------------- Stage-3：batch=5（2 批） ----------------
    log("导出 Stage-3 batch=5 段（g_s3b_*，2 批 × 5 视角）")
    B5 = 5
    nb5 = V // B5
    L3v = x2_ref.shape[1]

    def s3_batch_view(b):
        return slice(b * B5, (b + 1) * B5)

    def s3_odd_qkv(t_full, b):
        # q/k/v: [1, C, V*Lv] → 第 b 批 [1, C, 5Lv]
        return t_full[:, :, b * B5 * L3v:(b + 1) * B5 * L3v]

    def s3_odd_ctx(t_full, b):
        # ctx: [1, V*Lv, C] → 第 b 批 [1, 5Lv, C]
        return t_full[:, b * B5 * L3v:(b + 1) * B5 * L3v, :]

    # pre0（block 0 偶数 RoPE）
    ins_list, p3_list, pi3_list, refs = [], [], [], []
    q_full, k_full, v_full = s3_ref["qkv"][0]
    for b in range(nb5):
        ins_list.append(x2_ref[s3_batch_view(b)])
        p3_list.append(P3[:, s3_batch_view(b)])
        pi3_list.append(Pi3[:, s3_batch_view(b)])
        refs.append([q_full[s3_batch_view(b)], k_full[s3_batch_view(b)], v_full[s3_batch_view(b)]])
    export_seg("g_s3b_pre0", w5, w5.g_s3b_pre0, [ins_list[0], p3_list[0], pi3_list[0]],
               ["x", "P3", "Pinv3"], ["q", "k", "v"], refs[0])
    with torch.no_grad():
        for b in range(1, nb5):
            out = m98.Part(w5, w5.g_s3b_pre0)(ins_list[b], p3_list[b], pi3_list[b])
            for r, t in zip(refs[b], out):
                if cos_sim(r.cpu().numpy(), t.cpu().numpy()) < 0.9999:
                    sys.exit(f"❌ g_s3b_pre0 batch {b} 不一致")

    for i in range(1, nblk3):
        bi = i - 1
        odd_post = (bi % 2 == 1)
        ctx_full = s3_ref["ctx"][bi]
        xin_full = s3_ref["x_in"][bi]
        xout_full = s3_ref["x_out"][bi]
        ins_list, refs = [], []
        for b in range(nb5):
            ctx_b = s3_odd_ctx(ctx_full, b) if odd_post else ctx_full[s3_batch_view(b)]
            ins_list.append([ctx_b, xin_full[s3_batch_view(b)], P3[:, s3_batch_view(b)], Pi3[:, s3_batch_view(b)]])
            refs.append([xout_full[s3_batch_view(b)]])
        export_seg(f"g_s3b_post{i}", w5, w5.g_s3b_post(i), ins_list[0],
                   ["ctx", "x", "P3", "Pinv3"], ["x"], refs[0])
        with torch.no_grad():
            for b in range(1, nb5):
                out = m98.Part(w5, w5.g_s3b_post(i))(*ins_list[b])
                if cos_sim(refs[b][0].cpu().numpy(), out[0].cpu().numpy()) < 0.9999:
                    sys.exit(f"❌ g_s3b_post{i} batch {b} 不一致")

        odd_pre = (i % 2 == 1)
        xin_full = s3_ref["x_in"][i]
        q_full, k_full, v_full = s3_ref["qkv"][i]
        ins_list, refs = [], []
        for b in range(nb5):
            ins_list.append([xin_full[s3_batch_view(b)], P3[:, s3_batch_view(b)], Pi3[:, s3_batch_view(b)]])
            if odd_pre:
                refs.append([s3_odd_qkv(q_full, b), s3_odd_qkv(k_full, b), s3_odd_qkv(v_full, b)])
            else:
                refs.append([q_full[s3_batch_view(b)], k_full[s3_batch_view(b)], v_full[s3_batch_view(b)]])
        export_seg(f"g_s3b_pre{i}", w5, w5.g_s3b_pre(i), ins_list[0],
                   ["x", "P3", "Pinv3"], ["q", "k", "v"], refs[0])
        with torch.no_grad():
            for b in range(1, nb5):
                out = m98.Part(w5, w5.g_s3b_pre(i))(*ins_list[b])
                for r, t in zip(refs[b], out):
                    if cos_sim(r.cpu().numpy(), t.cpu().numpy()) < 0.9999:
                        sys.exit(f"❌ g_s3b_pre{i} batch {b} 不一致")

    bi = nblk3 - 1
    ctx_full = s3_ref["ctx"][bi]
    xin_full = s3_ref["x_in"][bi]
    ins_list, refs = [], []
    for b in range(nb5):
        ins_list.append([s3_odd_ctx(ctx_full, b), xin_full[s3_batch_view(b)], P3[:, s3_batch_view(b)], Pi3[:, s3_batch_view(b)]])
        refs.append([s3_ref_out[s3_batch_view(b)]])
    export_seg("g_s3b_end", w5, w5.g_s3b_end, ins_list[0],
               ["ctx", "x", "P3", "Pinv3"], ["s3"], refs[0])
    with torch.no_grad():
        for b in range(1, nb5):
            out = m98.Part(w5, w5.g_s3b_end)(*ins_list[b])
            if cos_sim(refs[b][0].cpu().numpy(), out[0].cpu().numpy()) < 0.9999:
                sys.exit(f"❌ g_s3b_end batch {b} 不一致")

    # ---------------- 用 batch 段完整重放 App 链，确认拼起来等于 10 视角参考 ----------------
    log("重放 batch 链（NPU batch 段 + GPU 注意力）与 10 视角参考对拍")
    with torch.no_grad():
        # Stage-2
        x = x1
        qs, ks, vs = [], [], []
        for b in range(nb2):
            q, k, v = m98.Part(w2, w2.g_s2b_pre0)(x[s2_batch_view(b)], P2[b:b + 1], Pi2[b:b + 1])
            qs.append(q); ks.append(k); vs.append(v)
        q_cat, k_cat, v_cat = torch.cat(qs), torch.cat(ks), torch.cat(vs)  # [10,C,L]
        ctx = m98.gpu_emulate(q_cat, k_cat, v_cat)                        # [10,L,C]
        for i in range(1, nblk2):
            bi = i - 1
            odd_post = (bi % 2 == 1)
            x_outs = []
            for b in range(nb2):
                ctx_b = ctx[s2_batch_group(b)] if odd_post else ctx[s2_batch_view(b)]
                x_outs.append(m98.Part(w2, w2.g_s2b_post(i))(ctx_b, x[s2_batch_view(b)], P2[b:b + 1], Pi2[b:b + 1])[0])
            x = torch.cat(x_outs)  # [10,L,C]
            qs, ks, vs = [], [], []
            for b in range(nb2):
                q, k, v = m98.Part(w2, w2.g_s2b_pre(i))(x[s2_batch_view(b)], P2[b:b + 1], Pi2[b:b + 1])
                qs.append(q); ks.append(k); vs.append(v)
            if i % 2 == 1:
                q_cat, k_cat, v_cat = torch.cat(qs), torch.cat(ks), torch.cat(vs)  # [5,C,2L]
                ctx = m98.gpu_emulate(q_cat, k_cat, v_cat)                         # [5,2L,C]
            else:
                q_cat, k_cat, v_cat = torch.cat(qs), torch.cat(ks), torch.cat(vs)  # [10,C,L]
                ctx = m98.gpu_emulate(q_cat, k_cat, v_cat)                         # [10,L,C]
        x2_outs, s2_outs = [], []
        for b in range(nb2):
            ctx_b = ctx[b:b + 1] if (nblk2 - 1) % 2 == 1 else ctx[s2_batch_view(b)]
            ox, os2 = m98.Part(w2, w2.g_s2b_end)(ctx_b, x[s2_batch_view(b)], P2[b:b + 1], Pi2[b:b + 1])
            x2_outs.append(ox); s2_outs.append(os2)
        x2_b, s2_b = torch.cat(x2_outs), torch.cat(s2_outs)

        # Stage-3
        x = x2_b
        qs, ks, vs = [], [], []
        for b in range(nb5):
            q, k, v = m98.Part(w5, w5.g_s3b_pre0)(x[s3_batch_view(b)], P3[:, s3_batch_view(b)], Pi3[:, s3_batch_view(b)])
            qs.append(q); ks.append(k); vs.append(v)
        q_cat, k_cat, v_cat = torch.cat(qs), torch.cat(ks), torch.cat(vs)  # [10,C,L]
        ctx = m98.gpu_emulate(q_cat, k_cat, v_cat)                         # [10,L,C]
        for i in range(1, nblk3):
            bi = i - 1
            odd_post = (bi % 2 == 1)
            x_outs = []
            for b in range(nb5):
                if odd_post:
                    Ltot = ctx.shape[1]
                    ctx_b = ctx[:, b * B5 * L3v:(b + 1) * B5 * L3v, :]
                else:
                    ctx_b = ctx[s3_batch_view(b)]
                x_outs.append(m98.Part(w5, w5.g_s3b_post(i))(ctx_b, x[s3_batch_view(b)],
                                                             P3[:, s3_batch_view(b)], Pi3[:, s3_batch_view(b)])[0])
            x = torch.cat(x_outs)  # [10,L,C]
            qs, ks, vs = [], [], []
            for b in range(nb5):
                q, k, v = m98.Part(w5, w5.g_s3b_pre(i))(x[s3_batch_view(b)], P3[:, s3_batch_view(b)], Pi3[:, s3_batch_view(b)])
                qs.append(q); ks.append(k); vs.append(v)
            if i % 2 == 1:
                # 每个 batch [1,C,5L]；按通道拼成 [1,C,10L]
                q_cat = torch.cat(qs, dim=2); k_cat = torch.cat(ks, dim=2); v_cat = torch.cat(vs, dim=2)
                ctx = m98.gpu_emulate(q_cat, k_cat, v_cat)  # [1,10L,C]
            else:
                q_cat, k_cat, v_cat = torch.cat(qs), torch.cat(ks), torch.cat(vs)
                ctx = m98.gpu_emulate(q_cat, k_cat, v_cat)  # [10,L,C]
        s3_outs = []
        for b in range(nb5):
            ctx_b = ctx[:, b * B5 * L3v:(b + 1) * B5 * L3v, :]
            s3_outs.append(m98.Part(w5, w5.g_s3b_end)(ctx_b, x[s3_batch_view(b)],
                                                      P3[:, s3_batch_view(b)], Pi3[:, s3_batch_view(b)])[0])
        s3_b = torch.cat(s3_outs)
    worst = 1.0
    for nm, a, b in [("x2", x2_b, x2_ref), ("s2", s2_b, s2_ref_out), ("s3", s3_b, s3_ref_out)]:
        c = cos_sim(a.cpu().numpy(), b.cpu().numpy())
        worst = min(worst, c)
        log(f"  batch 链 {nm}: cos={c:.7f} max|Δ|={float((a - b).abs().max()):.3e}")
    if worst < 0.9999:
        sys.exit(f"❌ batch 链与 10 视角参考不一致 min cos={worst}")
    log("✅ Stage-2 batch2 / Stage-3 batch5 全链与 10 视角参考一致")

    # ---------------- DPT p4/p5（默认导出；768 已用 INT8 产物时可 --skip-dpt） ----------------
    if not args.skip_dpt:
        log("导出 DPT 单视角段（p4_dpt_a_v1 / p5_dpt_b_v1）")
        with torch.no_grad():
            r2_10 = w10.p4_dpt_a(s2_ref_out, s3_ref_out)[0]
            out10 = w10.p5_dpt_b_decode(r2_10, s1, fxfycxcy[0], c2w[0])
        vv = 0
        with torch.no_grad():
            r2_v = w1.p4_dpt_a(s2_ref_out[vv:vv + 1], s3_ref_out[vv:vv + 1])[0]
        export_seg("p4_dpt_a_v1", w1, w1.p4_dpt_a,
                   [s2_ref_out[vv:vv + 1], s3_ref_out[vv:vv + 1]], ["s2", "s3"], ["r2out"],
                   [r2_10[vv:vv + 1]], check_chain=False)
        with torch.no_grad():
            out_v = w1.p5_dpt_b_decode(r2_10[vv:vv + 1], s1[vv:vv + 1], fxfycxcy[0][vv:vv + 1], c2w[0][vv:vv + 1])
        export_seg("p5_dpt_b_v1", w1, w1.p5_dpt_b_decode,
                   [r2_10[vv:vv + 1], s1[vv:vv + 1], fxfycxcy[0][vv:vv + 1], c2w[0][vv:vv + 1]],
                   ["r2out", "s1", "fxfycxcy", "c2w"], ["xyz", "feature", "scale", "rotation", "opacity"],
                   [t[vv:vv + 1] for t in out10], check_chain=False)

    # 保存参考向量（不存大中间量，避免 npz 过大）
    np.savez(os.path.join(args.out, f"b005_k9050_v{V}_r{R}_batch_ref.npz"),
             x1=x1.cpu().numpy(), s1=s1.cpu().numpy(),
             x2=x2_ref.cpu().numpy(), s2=s2_ref_out.cpu().numpy(), s3=s3_ref_out.cpu().numpy(),
             P2=P2.cpu().numpy(), Pi2=Pi2.cpu().numpy(), P3=P3.cpu().numpy(), Pi3=Pi3.cpu().numpy())
    with open(os.path.join(args.out, f"k9050_v{V}_r{R}_batch_parts.json"), "w", encoding="utf-8") as f:
        json.dump({"res": R, "views": V, "stage2_batch": 2, "stage3_batch": 5,
                   "parts": part_meta}, f, indent=2, ensure_ascii=False)
    log(f"🎉 Done. 段清单 → k9050_v{V}_r{R}_batch_parts.json")


if __name__ == "__main__":
    main()

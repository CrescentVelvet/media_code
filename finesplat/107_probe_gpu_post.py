#!/usr/bin/env python3
"""107 号（WSL）：GPU 注意力链里 PRoPE post 段（g_s2_mid*）真机算错的算子级探针。

背景：102 号 --gpu 定位到「RoPE 块的 post 对、PRoPE 块的 post（out_transform 乘 P）错」，而 PC 上 FP32/FP16
复算都复现不了真机结果 → 用真机自己的中间量（dump_<段号>_ctx / _x）当输入，把 post 拆成最小模型上机跑：
  gpu_post_rope  : stage2 blk0 的 post（纯 RoPE，对照组，预期正确）
  gpu_out_tf     : 仅 out_transform（ctx → 乘 P + 逆 RoPE）
  gpu_post_prope : stage2 blk1 的完整 post（out_transform → c_proj → 残差 → ln2 → MLP → 残差）
输入落在 bundle/b005/probe_<name>_in<i>.f32，csv 给 App 的 PROBE 目标；输出 files/b005/probe_out/<name>/out_0.bin，
`--compare` 模式取回后与 PC 参考比 cos。

用法:
  python 107_probe_gpu_post.py --dump-dir <device_dump> --bundle-b005 <bundle/b005> --ckpt <ckpt> --out ~/b005_probe_gpu
  bash finesplat/107_compile_probe.sh     # omg 编译 + 入 bundle（见脚本）
  pwsh finesplat/103_deploy_b005_hap.ps1 -Target PROBE ; python 107... --compare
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


def _cos(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir")
    ap.add_argument("--bundle-b005", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--compare", action="store_true", help="取回 probe_out 后与 ref_*.f32 比 cos")
    ap.add_argument("--matrix", action="store_true", help="真机 g_s2_mid2 的 4 个输出 dump_10_* 与 PC 的 x/q/k/v 做 4×4 cos 矩阵（查输出顺序是否被打乱）")
    ap.add_argument("--bisect", action="store_true", help="post1 后接 pre2 的前半部分（ln1 / to_qkv / RoPE / 完整），定位从哪一步开始把 x 输出带坏")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = ["gpu_post_rope", "gpu_out_tf", "gpu_post_prope"]
    if args.bisect:
        names = ["gpu_bis_ln1", "gpu_fix_outsum", "gpu_fix_outsum_full"]
    if args.compare and not args.matrix:
        import subprocess
        hdc = r"D:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe"
        for n in names:
            for oi in range(6):
                rf = os.path.join(args.out, f"ref_{n}_{oi}.f32")
                df = os.path.join(args.out, f"dev_{n}_{oi}.f32")
                if not os.path.isfile(rf):
                    break
                if not os.path.isfile(df):
                    print(f"[107] {n} out_{oi}: 没取到真机输出"); continue
                ref = np.fromfile(rf, np.float32); dev = np.fromfile(df, np.float32)
                if dev.size != ref.size:
                    print(f"[107] {n} out_{oi}: 设备输出大小 {dev.size} != 参考 {ref.size}"); continue
                print(f"[107] {n:20s} out_{oi} 真机 vs PC cos={_cos(dev, ref):.5f}  dev[{dev.min():.3f},{dev.max():.3f}] ref[{ref.min():.3f},{ref.max():.3f}]")
        return

    os.environ.setdefault("B005_GPU_ATTN", "1")
    os.environ.setdefault("B005_CPU_PROJMATS", "1")
    os.environ.setdefault("B005_DISABLE_PROPE", "0")
    sys.path.insert(0, args.repo)
    m98 = _load("98_export_b005_k9050")
    m96 = _load("96_export_b005_onnx")
    m97 = _load("97_legalize_b005_onnx")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    V, R = args.views, args.res
    model = m96.build_model(args.repo, args.cfg, args.ckpt, R, dev)
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh
    dh.custom_interpolate = m98.matmul_interpolate
    m98.patch_rmsnorm_fp16_safe()
    m98.patch_layernorm_fp16_safe()
    wrap = m98.K9050Appearance(model, R, R, V).to(dev)
    d = np.load(os.path.join(args.bundle_b005, "b005_ref.npz"))
    fx = torch.from_numpy(d["fxfycxcy"]).to(dev)
    c2w = torch.from_numpy(d["c2w"]).to(dev)
    l2 = (R // 16) ** 2 + 4

    def ld(k: int, name: str, shape):
        return torch.from_numpy(np.fromfile(os.path.join(args.dump_dir, f"dump_{k}_{name}.f32"), np.float32).reshape(shape)).to(dev)

    (P2, Pi2), _ = wrap.proj_inputs(fx, c2w)
    x1 = ld(5, "x1", (V, l2, 512))                  # post0 的残差输入
    ctx0 = ld(7, "ctx", (V, l2, 512))               # blk0（RoPE）的 GPU 注意力输出
    ctx1 = ld(9, "ctx", (V // 2, 2 * l2, 512))      # blk1（PRoPE）的 GPU 注意力输出
    xg = ld(8, "x", (V, l2, 512)).reshape(V // 2, 2, -1, 512).reshape(V // 2, 2 * l2, 512)   # post1 的残差输入（分组）
    blk0, blk1 = model.stage2[0], model.stage2[1]
    info = wrap._s2_info(P2, Pi2)
    if args.matrix:
        with torch.no_grad():
            xpost = wrap._s2_post(1, ld(8, "x", (V, l2, 512)), ctx1, (P2, Pi2))      # 正确的 post1 输出（与探针一致）
            q2, k2, v2 = wrap._s2_pre(2, xpost, (P2, Pi2))                     # pre2 的 q/k/v
        pc = {"x": xpost, "q": q2, "k": k2, "v": v2}
        dv = {n: ld(10, n, pc[n].shape) for n in pc}
        print("[107] 真机 g_s2_mid2 输出(行) × PC(列) cos：")
        print("        " + "".join(f"{c:>9s}" for c in pc))
        for r in dv:
            print(f"  {r:6s} " + "".join(f"{_cos(dv[r].cpu().numpy(), pc[c].cpu().numpy()):9.4f}" for c in pc))
        return

    def out_tf(ctx, P):
        a = blk1.attn
        o = ctx.reshape(ctx.shape[0], -1, a.dim // a.head_dim, a.head_dim).transpose(1, 2)
        return wrap.p2.out_transform(o, P).transpose(1, 2).reshape(ctx.shape)

    def post1(ctx, x, P):
        return wrap._attn_post(blk1, x, ctx, {"attn2": wrap.p2, "P": P, "Pinv": Pi2})

    if args.bisect:
        # 四个变体都用同样的 post1；pre 部分逐级加长（stage2 blk2 是 RoPE 块）
        blk2 = model.stage2[2]
        def post1_parts(ctx, x, P):
            a = blk1.attn
            o = ctx.reshape(ctx.shape[0], -1, a.dim // a.head_dim, a.head_dim).transpose(1, 2)
            oo = wrap.p2.out_transform(o, P)
            x1 = x + a.c_proj(oo.transpose(1, 2).reshape(x.shape[0], -1, a.dim))
            return x1 + blk1.mlp(blk1.ln2(x1))
        probes = [
            ("gpu_bis_ln1", m98.Part(wrap, lambda ctx, x, P: (post1(ctx, x, P), blk2.ln1(post1(ctx, x, P)))), (ctx1, xg, P2)),
            # 绕法 A：输出 x 与喂给 ln1 的 x 用两个独立 Add 节点（打破 Add→LN 融合对输出的旁路）
            ("gpu_fix_sepadd", m98.Part(wrap, lambda ctx, x, P: (post1_parts(ctx, x, P), blk2.ln1(post1_parts(ctx, x, P)))), (ctx1, xg, P2)),
            # 绕法 B：ln1 前乘一个不可折叠的 1.0000001
            ("gpu_fix_scale", m98.Part(wrap, lambda ctx, x, P: (post1(ctx, x, P), blk2.ln1(post1(ctx, x, P) * 1.0000001))), (ctx1, xg, P2)),
            # 对照：完整 mid2（post1 + pre2）用绕法 A
            ("gpu_fix_sepadd_full", m98.Part(wrap, lambda ctx, x, P: (post1_parts(ctx, x, P),) + wrap._s2_pre(2, post1_parts(ctx, x, P), (P, Pi2))), (ctx1, xg, P2)),
            # 绕法 C：输出 x 走独立节点 x + 0·sum(x)（不可折叠），与喂给 ln1 的 x 在图里分离
            ("gpu_fix_outsum", m98.Part(wrap, lambda ctx, x, P: (lambda y: (y + y.sum() * 0.0, blk2.ln1(y)))(post1(ctx, x, P))), (ctx1, xg, P2)),
            # 绕法 D：完整 mid2 用绕法 C
            ("gpu_fix_outsum_full", m98.Part(wrap, lambda ctx, x, P: (lambda y: (y + y.sum() * 0.0,) + wrap._s2_pre(2, y, (P, Pi2)))(post1(ctx, x, P))), (ctx1, xg, P2)),
        ]
    else:
        probes = [
        ("gpu_post_rope", m98.Part(wrap, lambda ctx, x: wrap._attn_post(blk0, x, ctx, None)), (ctx0, x1)),
        ("gpu_out_tf", m98.Part(wrap, out_tf), (ctx1, P2)),
        ("gpu_post_prope", m98.Part(wrap, post1), (ctx1, xg, P2)),
        ]
    import onnx
    from onnx import shape_inference
    sys.path.insert(0, os.environ.get("LOOPGS_TOOLCHAIN", "/mnt/d/dataset/测试数据/前馈重建训练结果/端侧部署/LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain"))
    import k9050_legalize as L
    import onnxruntime as ort
    with open(os.path.join(args.bundle_b005, "probe_list.txt"), "w") as f:
        f.write("\n".join(n for n, *_ in probes) + "\n")
    for name, mod, ins in probes:
        for i, t in enumerate(ins):
            t.detach().cpu().numpy().astype(np.float32).tofile(os.path.join(args.bundle_b005, f"probe_{name}_in{i}.f32"))
        with open(os.path.join(args.bundle_b005, f"probe_{name}.csv"), "w") as f:
            f.write(",".join(f"/data/storage/el2/base/haps/entry/files/b005/probe_{name}_in{i}.f32" for i in range(len(ins))))
        with torch.no_grad():
            outs = mod(*ins)
        outs = outs if isinstance(outs, tuple) else (outs,)
        for oi, t in enumerate(outs):
            t.detach().float().cpu().numpy().astype(np.float32).tofile(os.path.join(args.out, f"ref_{name}_{oi}.f32"))
        outs[0].detach().float().cpu().numpy().astype(np.float32).tofile(os.path.join(args.out, f"ref_{name}.f32"))
        ref = outs[0]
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
        g_in = [i.name for i in om.graph.input]
        o = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
            None, {n: t.detach().cpu().numpy() for n, t in zip(g_in, ins)})[0]
        print(f"[107] {name}: in={[list(t.shape) for t in ins]} out={list(o.shape)} 图输入={len(g_in)} ort_cos={_cos(ref.cpu().numpy(), o):.6f}", flush=True)


if __name__ == "__main__":
    main()

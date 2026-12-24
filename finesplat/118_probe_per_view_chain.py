#!/usr/bin/env python3
"""118 号（WSL）：GPU 链 stage2/3 单视角 NPU 段（g_s2v_*/g_s3v_*）的逐段定位。

真机 B005_DUMP_GPU 落盘的 dump_<段号>_<名>.f32 里，stage2/3 的 q/k/v/x/ctx 都是「10 个视角连续存放」
（每个视角 [C,L] 或 [L,C]）。这里把每个视角的设备输出拼回整批/分组布局，与 PC FP32 整批段
（输入用设备的上一级输出）逐段比 cos；哪一段先掉，就是哪一段（NPU 段或 GPU 步的重排）出错。

用法:
  python 118_probe_per_view_chain.py --dump-dir <dump_*.f32 目录> --bundle-b005 <bundle/b005_r768> --ckpt <ckpt> --res 768
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--bundle-b005", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--raw-dir", default="")
    ap.add_argument("--src-idx", type=int, nargs="*", default=[])
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    args = ap.parse_args()
    os.environ.update(B005_DISABLE_PROPE="0", B005_CPU_PROJMATS="1", B005_GPU_ATTN="1")
    sys.path.insert(0, args.repo)
    m98 = _load("98_export_b005_k9050")
    m96 = _load("96_export_b005_onnx")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = m96.build_model(args.repo, args.cfg, args.ckpt, args.res, dev)
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh
    dh.custom_interpolate = m98.matmul_interpolate
    m98.patch_rmsnorm_fp16_safe()
    m98.patch_layernorm_fp16_safe()
    wrap = m98.K9050Appearance(model, args.res, args.res, args.views).to(dev)
    V = args.views

    def ld(k: int, name: str, shape) -> torch.Tensor:
        p = os.path.join(args.dump_dir, f"dump_{k}_{name}.f32")
        return torch.from_numpy(np.fromfile(p, np.float32).reshape(shape)).to(dev)

    def report(tag: str, a: torch.Tensor, b: torch.Tensor) -> None:
        print(f"[118] {tag:34s} cos={_cos(a, b):.5f}  dev[{a.min():.3f},{a.max():.3f}] pc[{b.min():.3f},{b.max():.3f}]", flush=True)

    def to_batch_qkv(t: torch.Tensor, g: int) -> torch.Tensor:
        """设备 q/k/v：[V, C, Lv] → 整批/分组 [V/g, C, g·Lv]（组内按视角顺序拼接）。"""
        if g == 1:
            return t
        return t.reshape(V // g, g, t.shape[1], t.shape[2]).permute(0, 2, 1, 3).reshape(V // g, t.shape[1], g * t.shape[2])

    def ctx_in(ctx: torch.Tensor, g: int) -> torch.Tensor:
        """设备 ctx（[V, Lv, C]）作为下一段输入：分组块拼成 [V/g, g·Lv, C]。"""
        return ctx if g == 1 else ctx.reshape(V // g, g * ctx.shape[1], ctx.shape[2])

    def ctx_views(ctx: torch.Tensor, odd: bool) -> torch.Tensor:
        """PC 注意力输出 → [V, Lv, C]（与设备落盘布局一致）。"""
        return ctx.reshape(V, -1, ctx.shape[-1]) if odd else ctx

    d = np.load(os.path.join(args.bundle_b005, "b005_ref.npz"))
    fx = torch.from_numpy(d["fxfycxcy"]).to(dev)
    c2w = torch.from_numpy(d["c2w"]).to(dev)
    (P2, Pi2), (P3, Pi3) = wrap.proj_inputs(fx, c2w)
    R = args.res
    C2, C3 = 512, 1024
    # 段内 token 数 = 4 个相机 token + 图像 token（stage2 的 end 段才把相机 token 去掉）
    Lv2, Lv3 = (R // 16) ** 2 + 4, (R // 32) ** 2 + 4
    x1d = ld(5, "x1", (V, Lv2, C2))
    emu = m98.gpu_emulate
    wrap1p = m98.K9050Appearance(model, args.res, args.res, 1).to(dev)
    x2d = ld(17, "x2", (V, Lv3, C3))

    def run_stage(stage: int, k_pre: int, k_end: int, x_in: torch.Tensor) -> None:
        """链路（2026-12-24 起）：pre0=k_pre，gpu=k_pre+1；第 i 块 post_i = k_pre+3i-1，pre_i = post+1，gpu = post+2；end = k_end。
        RoPE 块落盘的 q/k/v 行序与 PC 不同（注意力结果一致），所以只比 x / ctx / 段末输出。"""
        blocks = wrap.m.stage2 if stage == 2 else wrap.m.stage3
        C, Lv = (C2, Lv2) if stage == 2 else (C3, Lv3)
        g = wrap.gsize if stage == 2 else V
        P, Pi = (P2, Pi2) if stage == 2 else (P3, Pi3)
        mid = wrap.g_s2_mid if stage == 2 else wrap.g_s3_mid
        end = wrap.g_s2_end if stage == 2 else wrap.g_s3_end
        with torch.no_grad():
            ctx_d = ld(k_pre + 1, "ctx", (V, Lv, C))
            x_prev, ctx_prev = x_in, ctx_d
            for i in range(1, len(blocks)):
                k_post = k_pre + 3 * i - 1
                xname = "xa" if i % 2 == 1 else "xb"   # App 里 post 段的输出键按奇偶交替（避免逐视角循环里与输入同名）
                odd_prev = (i - 1) % 2 == 1
                out = mid(i)(ctx_in(ctx_prev, g if odd_prev else 1), x_prev, P, Pi)
                xd = ld(k_post, xname, (V, Lv, C))
                report(f"s{stage} post{i}.x (post {i - 1})", xd, out[3])
                if stage == 2 and i == 2:
                    a_, b_ = xd.float(), out[3].float()
                    tok = (a_ * b_).sum(-1) / (a_.norm(dim=-1) * b_.norm(dim=-1) + 1e-9)          # [V, Lv] 每个 token 的 cos
                    for v in range(V):
                        bad = (tok[v] < 0.9).nonzero().flatten()
                        print(f"[118]   post2 视角{v}: cos<0.9 的 token 数 {bad.numel()}  前8个 {bad[:8].tolist()}  整体 {float(tok[v].mean()):.3f}", flush=True)
                    ch = (a_.reshape(-1, C) * b_.reshape(-1, C)).sum(0) / (a_.reshape(-1, C).norm(dim=0) * b_.reshape(-1, C).norm(dim=0) + 1e-9)
                    print(f"[118]   按通道 cos: 最低 {float(ch.min()):.3f}  <0.9 的通道数 {int((ch < 0.9).sum())}  前16个 {(ch < 0.9).nonzero().flatten()[:16].tolist()}", flush=True)
                    # 设备视角 1 的输出与 PC 的 (ctx 视角 a, x 视角 b, P 视角 c) 各种组合比，定位是哪一路输入取错了视角
                    ctx_v, x_v = ctx_prev, x_prev
                    dev1 = ld(k_post, xname, (V, Lv, C))[1:2]
                    Pv, Piv = P.reshape(V, 4, 4), Pi.reshape(V, 4, 4)
                    best = []
                    for a in range(3):
                        for b in range(3):
                            for c in range(3):
                                o = wrap1p.g_s2v_post(2)(ctx_v[a:a + 1], x_v[b:b + 1], Pv[c:c + 1][:, None], Piv[c:c + 1][:, None])
                                best.append((round(_cos(dev1, o[0]), 3), a, b, c))
                    best.sort(reverse=True)
                    print(f"[118]   设备 post2 视角1 vs PC(ctx视角,x视角,P视角) 最像的 5 个: {best[:5]}", flush=True)
                ctx_d = ld(k_post + 2, "ctx", (V, Lv, C))
                report(f"s{stage} pre{i} -> GPU ctx", ctx_d, ctx_views(emu(*out[:3]), i % 2 == 1))
                x_prev, ctx_prev = ld(k_post, xname, (V, Lv, C)), ctx_d
            out = end(ctx_in(ctx_prev, g if (len(blocks) - 1) % 2 == 1 else 1), x_prev, P, Pi)
            for n, t_pc in zip(("x2", "s2") if stage == 2 else ("s3",), out):
                report(f"s{stage} end.{n}", ld(k_end, n, tuple(t_pc.shape)), t_pc)

    def run_stage1() -> None:
        """stage1（段号与链路无关）：x0(0) → pre0(1) → gpu(2) → mid1(3) → gpu(4) → end(5: x1,s1)。输入用设备的上一级输出。"""
        L1, C1 = 4 + (R // 8) ** 2, 256
        wrap1s = m98.K9050Appearance(model, args.res, args.res, 1).to(dev)
        with torch.no_grad():
            x0 = ld(0, "x0", (V, L1, C1))
            q, k, v = wrap1s.g_s1_pre(0)(x0[0:1])
            for n, t_pc in zip("qkv", (q, k, v)):
                report(f"s1 pre0.{n}", ld(1, n, (V, C1, L1)), torch.cat([wrap1s.g_s1_pre(0)(x0[i:i + 1])[ "qkv".index(n)] for i in range(V)], 0))
            ctx_d = ld(2, "ctx", (V, L1, C1))
            qkv = [torch.cat([wrap1s.g_s1_pre(0)(x0[i:i + 1])[j] for i in range(V)], 0) for j in range(3)]
            report("s1 pre0 -> GPU ctx", ctx_d, emu(*qkv))
            out = [torch.cat([wrap1s.g_s1_mid(1)(ctx_d[i:i + 1], x0[i:i + 1])[j] for i in range(V)], 0) for j in range(4)]
            report("s1 mid1.x", ld(3, "x", (V, L1, C1)), out[3])
            report("s1 mid1 -> GPU ctx", ld(4, "ctx", (V, L1, C1)), emu(*out[:3]))
            ctx2 = ld(4, "ctx", (V, L1, C1))
            e = [torch.cat([wrap1s.g_s1_end(ctx2[i:i + 1], ld(3, "x", (V, L1, C1))[i:i + 1])[j] for i in range(V)], 0) for j in range(2)]
            report("s1 end.x1", ld(5, "x1", (V, Lv2, C2)), e[0])
            report("s1 end.s1", ld(5, "s1", (V, (R // 8) ** 2, 256)), e[1])

    def run_dpt(wrap1s) -> None:
        """p4(42)=DPT-a：[s2, s3] → r2out；p5(43)=DPT-b+高斯头：[r2out, s1, fx, c2w] → xyz/feature/scale/rotation/opacity。逐视角。"""
        D = R // 8
        with torch.no_grad():
            s2d, s3d, s1d = ld(17, "s2", (V, (R // 16) ** 2, C2)), ld(41, "s3", (V, Lv3 - 4, C3)), ld(5, "s1", (V, D * D, 256))
            r2_pc = torch.cat([wrap1s.p4_dpt_a(s2d[v:v + 1], s3d[v:v + 1])[0] for v in range(V)], 0)
            r2_d = ld(42, "r2out", tuple(r2_pc.shape))
            report("p4 r2out", r2_d, r2_pc)
            out_pc = [torch.cat([wrap1s.p5_dpt_b_decode(r2_d[v:v + 1], s1d[v:v + 1], fx[v:v + 1], c2w[v:v + 1])[j] for v in range(V)], 0) for j in range(5)]
            for j, n in enumerate(("xyz", "feature")):
                report(f"p5 {n}", ld(43, n, tuple(out_pc[j].shape)), out_pc[j])

    def run_x0(wrap1s) -> None:
        """x0(0) = tokenizer(raymap)。raymap 由 App 在 CPU 上用「面积滤波后的图像 + fx + c2w」算出；这里用手机落盘的原始帧
        （work/raw/raw_XXXX.rgb，16 字节头 + RGB）按同样的盒式平均重算，再过 PC 的 tokenizer 与设备 x0 比。
        --raw-dir 给原始帧目录，--src-idx 给 10 个视角的帧号（与 frontend_poses.bin 的 srcIndices 一致）。"""
        if not args.raw_dir:
            return
        raw = {}
        for fn in os.listdir(args.raw_dir):
            if fn.startswith("raw_") and fn.endswith(".rgb"):
                a = np.fromfile(os.path.join(args.raw_dir, fn), np.uint8)
                w, h = int(a[4]) | (int(a[5]) << 8) | (int(a[6]) << 16) | (int(a[7]) << 24), int(a[8]) | (int(a[9]) << 8) | (int(a[10]) << 16) | (int(a[11]) << 24)
                raw[int(fn[4:8])] = a[16:].reshape(h, w, 3)
        Rr = args.res
        img = torch.zeros(V, 3, Rr, Rr, device=dev)
        for v, si in enumerate(args.src_idx):
            rgb = torch.from_numpy(raw[si].astype(np.float32) / 255.0)
            H, W = rgb.shape[:2]
            img[v] = torch.nn.functional.interpolate(rgb.permute(2, 0, 1)[None], size=(Rr, Rr), mode="area")[0]   # 面积加权平均，与 App 的盒式平均同口径
        with torch.no_grad():
            x0_pc = torch.cat([wrap1s.g_s1_tok(m98.plucker_raymap(img[v:v + 1], fx[v:v + 1], c2w[v:v + 1], wrap1s.pix_x, wrap1s.pix_y, 1))[0] for v in range(V)], 0)
        x0_d = ld(0, "x0", tuple(x0_pc.shape))
        report("x0 (tokenizer of PC raymap)", x0_d, x0_pc)
        print("[118]   x0 逐视角 cos: " + " ".join(f"{_cos(x0_d[v], x0_pc[v]):.3f}" for v in range(V)), flush=True)

    run_x0(wrap1p)
    run_stage1()
    run_dpt(wrap1p)
    run_stage(2, 6, 17, x1d)
    run_stage(3, 18, 41, x2d)

if __name__ == "__main__":
    main()

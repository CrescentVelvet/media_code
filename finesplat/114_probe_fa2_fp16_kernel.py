"""114 号（WSL）：模拟 Vulkan FA2 核内部的 FP16 计算，判断「手机比 PC FP32 糊」是否来自注意力核的精度。

FA2 核（同事 flash_attn_d64_fp16_v2.comp）：QKᵀ 用 f16vec4 FMA 在 FP16 里累加，softmax 的 exp2 分摊，
P@V 用 FP32 累加器。PRoPE 变换后 |q| 可达 ~3258，q·kᵀ·scale 可达 3e5 > FP16 上限 65504。
这里把 98 号的 manual_sdpa 换成「核口径」：s = (q_h @ k_hᵀ) 在 half 里算出（溢出→inf/精度丢失），
softmax 在 float 里做，p 转回 half 后 @ v_h。对比 xyz 逐点误差与渲染 PSNR。
用法: python 114_probe_fa2_fp16_kernel.py --ckpt <ckpt> --case <case> --out <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="fp32,kernel_f16,scores_f32_pv_f16,residual_f16,ln_f16,all_half,s1_half,s2_half,s3_half,dpt_half")
    ap.add_argument("--repo", default="/mnt/c/code/2Xplat")
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.environ.update(B005_GPU_ATTN="1", B005_CPU_PROJMATS="1", B005_DISABLE_PROPE="0")   # GPU 链口径：pre/GPU/post 拆分，post 走 _attn_post
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, args.repo)
    m96, m98 = _load("96_export_b005_onnx"), _load("98_export_b005_k9050")
    dev = "cuda"
    model = m96.build_model(args.repo, args.cfg, args.ckpt, 768, dev)
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh
    dh.custom_interpolate = m98.matmul_interpolate
    m98.patch_rmsnorm_fp16_safe()
    m98.patch_layernorm_fp16_safe()
    wrap = m98.K9050Appearance(model, 768, 768, 10).to(dev).eval()
    from src.utils.dataset_utils import _load_frame_image_and_intrinsics, _w2c_stack_to_c2w, _normalize_poses_to_input_frame
    cam = json.load(open(os.path.join(args.case, "cameras_mvp.json"), encoding="utf-8"))
    frames = cam["frames"]
    imgs, intr = [], []
    for fr in frames:
        t, k = _load_frame_image_and_intrinsics(fr, args.case, 768, 768, True)
        imgs.append(t)
        intr.append(k)
    im = torch.stack(imgs).to(dev)
    kk = torch.from_numpy(np.array(intr, np.float32)).to(dev)
    c2w = _w2c_stack_to_c2w(frames)
    cn, _ = _normalize_poses_to_input_frame(c2w.clone(), c2w.clone(), 1.0)
    cn = cn.to(dev)
    orig = m98.manual_sdpa

    def sdpa_kernel(q, k, v, q_chunk=0):
        """核口径：QKᵀ 在 FP16 累加（结果保持 half），softmax 在 FP32，P@V 的 P 为 half、累加 FP32。"""
        qh, kh, vh = q.half(), k.half(), v.half()
        s = torch.matmul(qh * 0.125, kh.transpose(-1, -2))          # half，溢出→inf
        p = torch.softmax(s.float(), dim=-1).half()
        return torch.matmul(p, vh).float()

    def sdpa_scores_f32(q, k, v, q_chunk=0):
        """对照：打分在 FP32 算，只有 P@V 的 P 是 half。"""
        s = torch.matmul(q * 0.125, k.transpose(-1, -2))
        p = torch.softmax(s, dim=-1).half()
        return torch.matmul(p, v.half()).float()

    orig_post = wrap._attn_post

    def post_residual_f16(blk, x, ctx, info):
        """残差加法按真机 FP16：x（幅值可达 ±1300）与更新量（±10）都在 FP16 里相加。"""
        a = blk.attn
        B, L, _ = x.shape
        nh, hd = a.dim // a.head_dim, a.head_dim
        o = ctx.reshape(B, L, nh, hd).transpose(1, 2)
        if info is not None:
            fn = info["attn2"] if "attn2" in info else info["attn3"]
            o = fn.out_transform(o, info["P"])
        o = o.transpose(1, 2).reshape(B, L, nh * hd)
        x = (x.half() + a.c_proj(o).half()).float()
        return (x.half() + blk.mlp(blk.ln2(x)).half()).float()

    def post_ln_f16(blk, x, ctx, info):
        """LayerNorm 的输入按 FP16（碎算子 LN 的均值/方差在 FP16 下精度损失），其余同 FP32 路径。"""
        a = blk.attn
        B, L, _ = x.shape
        nh, hd = a.dim // a.head_dim, a.head_dim
        o = ctx.reshape(B, L, nh, hd).transpose(1, 2)
        if info is not None:
            fn = info["attn2"] if "attn2" in info else info["attn3"]
            o = fn.out_transform(o, info["P"])
        o = o.transpose(1, 2).reshape(B, L, nh * hd)
        x = x + a.c_proj(o)
        return x + blk.mlp(blk.ln2(x).half().float())


    def run_chain(wrap_, im_, kk_, cn_, half_stages=()):
        """按真机 GPU 链的顺序跑（与 102 --gpu 相同）：pre → gpu_emulate → post 合并段；stage1 逐视角。"""
        emu = m98.gpu_emulate
        # half_stages：把对应 stage 的所有函数放到 FP16 里跑（权重 .half()，输入 half，输出转回 float），模拟 omg 段内全 FP16
        def hs(tag, f):
            if tag not in half_stages:
                return f
            f16 = None
            def call(*a):
                nonlocal f16
                if f16 is None:
                    import copy
                    f16 = copy.deepcopy(f).half() if hasattr(f, "parameters") else f
                out = f16(*[t.half() for t in a])
                return tuple(t.float() for t in out) if isinstance(out, tuple) else out.float()
            return call
        import copy
        # FP16 副本必须深拷贝模型：直接 .half() 会把共享的 model 参数原地改成 half，污染 FP32 路径
        modelH = copy.deepcopy(model).half() if half_stages else None
        wH = m98.K9050Appearance(modelH, 768, 768, 10).to(dev).eval().half() if half_stages else None
        w1H = m98.K9050Appearance(modelH, 768, 768, 1).to(dev).eval().half() if "s1" in half_stages else None
        if modelH is not None:   # pos-embed 补丁按 float32 算正弦编码，half 模型里包一层 dtype 转换（ONNX 导出里有对应的 Cast）
            _ape = modelH.dpt_head._apply_pos_embed
            modelH.dpt_head._apply_pos_embed = lambda x, W, H, ratio=0.1: _ape(x.float(), W, H, ratio).to(x.dtype)
        w1 = m98.K9050Appearance(model, 768, 768, 1).to(dev).eval()
        W = wH if wH is not None else wrap_
        (P2, Pi2), (P3, Pi3) = wrap_.proj_inputs(kk_, cn_)
        outs = []
        for v in range(10):
            if w1H is not None:
                xv = w1H.g_s1_tok(m98.plucker_raymap(im_[v:v + 1].half(), kk_[v:v + 1].half(), cn_[v:v + 1].half(), w1H.pix_x, w1H.pix_y, 1))[0].float()
                q, k, vv = (t.float() for t in w1H.g_s1_pre(0)(xv.half())); ctx = emu(q, k, vv)
                q, k, vv, x = (t.float() for t in w1H.g_s1_mid(1)(ctx.half(), xv.half())); ctx = emu(q, k, vv)
                outs.append(tuple(t.float() for t in w1H.g_s1_end(ctx.half(), x.half())))
            else:
                xv = w1.g_s1_tok(m98.plucker_raymap(im_[v:v + 1], kk_[v:v + 1], cn_[v:v + 1], w1.pix_x, w1.pix_y, 1))[0]
                q, k, vv = w1.g_s1_pre(0)(xv); ctx = emu(q, k, vv)
                q, k, vv, x = w1.g_s1_mid(1)(ctx, xv); ctx = emu(q, k, vv)
                outs.append(w1.g_s1_end(ctx, x))
        x1 = torch.cat([o[0] for o in outs]); s1 = torch.cat([o[1] for o in outs])
        s2h = "s2" in half_stages
        q, k, vv = (W.g_s2_pre0(x1.half(), P2.half(), Pi2.half()) if s2h else wrap_.g_s2_pre0(x1, P2, Pi2)); q, k, vv = (t.float() for t in (q, k, vv)); ctx = emu(q, k, vv); x = x1
        for i in range(1, len(model.stage2)):
            r = W.g_s2_mid(i)(ctx.half(), x.half(), P2.half(), Pi2.half()) if s2h else wrap_.g_s2_mid(i)(ctx, x, P2, Pi2)
            q, k, vv, x = (t.float() for t in r) if s2h else r; ctx = emu(q, k, vv)
        x2, s2 = (tuple(t.float() for t in W.g_s2_end(ctx.half(), x.half(), P2.half(), Pi2.half())) if s2h else wrap_.g_s2_end(ctx, x, P2, Pi2))
        s3h = "s3" in half_stages
        r = W.g_s3_pre0(x2.half(), P3.half(), Pi3.half()) if s3h else wrap_.g_s3_pre0(x2, P3, Pi3)
        q, k, vv = (t.float() for t in r) if s3h else r; ctx = emu(q, k, vv); x = x2
        for i in range(1, len(model.stage3)):
            r = W.g_s3_mid(i)(ctx.half(), x.half(), P3.half(), Pi3.half()) if s3h else wrap_.g_s3_mid(i)(ctx, x, P3, Pi3)
            q, k, vv, x = (t.float() for t in r) if s3h else r; ctx = emu(q, k, vv)
        s3 = (W.g_s3_end(ctx.half(), x.half(), P3.half(), Pi3.half())[0].float() if s3h else wrap_.g_s3_end(ctx, x, P3, Pi3)[0])
        dph = "dpt" in half_stages
        r2 = W.p4_dpt_a(s2.half(), s3.half())[0].float() if dph else wrap_.p4_dpt_a(s2, s3)[0]
        out = W.p5_dpt_b_decode(r2.half(), s1.half(), kk_.half(), cn_.half()) if dph else wrap_.p5_dpt_b_decode(r2, s1, kk_, cn_)
        return tuple(t.float() for t in out) if dph else out

    ref = None
    for tag in args.variants.split(","):
        m98.manual_sdpa = {"fp32": orig, "kernel_f16": sdpa_kernel, "scores_f32_pv_f16": sdpa_scores_f32}.get(tag, orig)
        wrap._attn_post = {"residual_f16": post_residual_f16, "ln_f16": post_ln_f16}.get(tag, orig_post)
        with torch.no_grad():
            hs_ = {"all_half": ("s1", "s2", "s3", "dpt"), "s1_half": ("s1",), "s2_half": ("s2",), "s3_half": ("s3",), "dpt_half": ("dpt",)}.get(tag, ())
            out = run_chain(wrap, im, kk, cn, hs_)
        m98.manual_sdpa = orig
        wrap._attn_post = orig_post
        o = [t.float().cpu().numpy() for t in out]
        np.savez(os.path.join(args.out, f"{tag}.npz"), xyz=o[0], feature=o[1], scale=o[2], rotation=o[3], opacity=o[4],
                 fxfycxcy=kk.cpu().numpy(), c2w=cn.cpu().numpy())
        if ref is None:
            ref = o[0].reshape(-1, 3)
        err = np.linalg.norm(o[0].reshape(-1, 3) - ref, axis=1)
        sc = np.exp(o[2].reshape(-1, 3)).max(1)
        print(f"[114] {tag:18s} 逐点xyz误差 median={np.median(err):.5f} p90={np.percentile(err, 90):.5f}  误差/尺度>0.5 占比={(err > 0.5 * sc).mean():.3f}  "
              f"scale median={np.median(o[2]):.4f} opacity median={np.median(o[4]):.2f}")


if __name__ == "__main__":
    main()

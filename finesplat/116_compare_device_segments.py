#!/usr/bin/env python3
"""116 号（WSL）：真机逐段 vs PC 的逐点误差对比（比 102 号的全局 cos 更敏感）。
`n把 B005_DUMP_GPU（768）落盘的每段输出与「用真机上游输出喂 PC FP32 下一段」的结果逐元素比，
报告 |Δ| 的 median/p99/max 和相对量级。用于定位「全局 cos 0.9998 但渲染糊」这类逐点小误差。
`n用法: CK=<ckpt> D=<device_dump 目录> python 116_compare_device_segments.py
"""
 2>&1 | grep -E '^\[116\]|Error|line '
import sys, os, json, importlib.util, numpy as np, torch
ckpt, D = os.environ["CK"], os.environ["D"]
sys.path.insert(0, "/mnt/c/code/2Xplat")
def L(n):
    s = importlib.util.spec_from_file_location(n, f"/mnt/c/code/media_code/finesplat/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
m96, m98 = L("96_export_b005_onnx"), L("98_export_b005_k9050")
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
model = m96.build_model("/mnt/c/code/2Xplat", "/mnt/c/code/media_code/finesplat/configs/stage1/exp768_p8_gpp16_b005_eval.yaml", ckpt, 768, dev)
m96.patch_dpt_pos_embed_float32()
import src.model.dpt_head as dh; dh.custom_interpolate = m98.matmul_interpolate
m98.patch_rmsnorm_fp16_safe(); m98.patch_layernorm_fp16_safe()
wrap = m98.K9050Appearance(model, 768, 768, 10).to(dev).eval()
b = np.load("/mnt/c/code/LoopGS-BA-ondevice-harmonyos/entry/src/main/resources/rawfile/bundle/b005_r768/b005_ref.npz")
im = torch.tensor(b["image"], device=dev); kk = torch.tensor(b["fxfycxcy"], device=dev); cn0 = torch.tensor(b["c2w"], device=dev)
cn, _ = __import__("src.utils.dataset_utils", fromlist=["x"])._normalize_poses_to_input_frame(cn0.cpu().clone(), cn0.cpu().clone(), 1.0); cn = cn.to(dev)
for _n in ("pix_x","pix_y","gix","giy","tok_w"):
    pass
def ld(k, n):
    return torch.tensor(np.fromfile(f"{D}/dump_{k}_{n}.f32", np.float32), device=dev)
def rep(tag, dev_t, pc_t):
    dv, pc = dev_t.float().flatten().cpu().numpy(), pc_t.float().flatten().cpu().numpy()
    if dv.size != pc.size:
        print(f"[116] {tag:12s} size mismatch dev {dv.size} pc {pc.size}"); return
    err = np.abs(dv - pc); scale = max(float(np.abs(pc).mean()), 1e-6)
    print(f"[116] {tag:12s} n={dv.size:>9}  |Δ| median={np.median(err):.5f} p99={np.percentile(err, 99):.4f} max={err.max():.3f}  mean|ref|={scale:.3f}  p99/|ref|={np.percentile(err, 99) / scale:.3f}")
with torch.no_grad():
    emu = m98.gpu_emulate
    w1 = m98.K9050Appearance(model, 768, 768, 1).to(dev).eval()
    x0 = torch.cat([w1.g_s1_tok(m98.plucker_raymap(im[v:v+1], kk[v:v+1], cn[v:v+1], w1.pix_x, w1.pix_y, 1))[0] for v in range(10)])
    rep("0_x0", ld(0, "x0").reshape(10, 9220, 256), x0)
    # 用手机的 x0 作为输入跑 PC 的后续，逐段比（手机上游 → PC 下一段 → 手机下一段）
    x0d = ld(0, "x0").reshape(10, 9220, 256)
    outs = []
    for v in range(10):
        xv = x0d[v:v+1]
        q, k, vv = w1.g_s1_pre(0)(xv); ctx = emu(q, k, vv)
        q, k, vv, x = w1.g_s1_mid(1)(ctx, xv); ctx = emu(q, k, vv)
        outs.append(w1.g_s1_end(ctx, x))
    x1 = torch.cat([o[0] for o in outs]); s1 = torch.cat([o[1] for o in outs])
    rep("5_x1", ld(5, "x1").reshape(10, 2308, 512), x1); rep("5_s1", ld(5, "s1").reshape(10, 9216, 256), s1)
    x1d = ld(5, "x1").reshape(10, 2308, 512); s1d = ld(5, "s1").reshape(10, 9216, 256)
    (P2, Pi2), (P3, Pi3) = wrap.proj_inputs(kk, cn)
    q, k, vv = wrap.g_s2_pre0(x1d, P2, Pi2); ctx = emu(q, k, vv); x = x1d
    for i in range(1, 4):
        q, k, vv, x = wrap.g_s2_mid(i)(ctx, x, P2, Pi2); ctx = emu(q, k, vv)
    x2, s2 = wrap.g_s2_end(ctx, x, P2, Pi2)
    rep("14_x2", ld(14, "x2").reshape(10, 580, 1024), x2); rep("14_s2", ld(14, "s2").reshape(10, 2304, 512), s2)
    x2d = ld(14, "x2").reshape(10, 580, 1024); s2d = ld(14, "s2").reshape(10, 2304, 512)
    q, k, vv = wrap.g_s3_pre0(x2d, P3, Pi3); ctx = emu(q, k, vv); x = x2d
    for i in range(1, 8):
        q, k, vv, x = wrap.g_s3_mid(i)(ctx, x, P3, Pi3); ctx = emu(q, k, vv)
    s3 = wrap.g_s3_end(ctx, x, P3, Pi3)[0]
    rep("31_s3", ld(31, "s3").reshape(10, 576, 1024), s3)
    s3d = ld(31, "s3").reshape(10, 576, 1024)
    r2 = wrap.p4_dpt_a(s2d, s3d)[0]
    rep("32_r2out", ld(32, "r2out").reshape(10, 1024, 96, 96), r2)
    r2d = ld(32, "r2out").reshape(10, 1024, 96, 96)
    out = wrap.p5_dpt_b_decode(r2d, s1d, kk, cn)
    for i, n in enumerate(("xyz", "feature", "scale", "rotation", "opacity")):
        shp = tuple(out[i].shape); rep("33_" + n, ld(33, n).reshape(shp), out[i])

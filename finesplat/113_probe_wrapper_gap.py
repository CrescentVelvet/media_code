"""113 号（WSL）：定位「wrapper 输出比官方前向糊」的来源。

同一权重、同一输入（官方 loader），依次开启 96/98 号相对官方前向的改动，各存一份 npz，再用 110 号渲染算 PSNR：
  A official      : 96 的 OnnxAppearance（直接调官方 appearance_expert.predict_gaussians），不打任何补丁
  B +interp       : A + dh.custom_interpolate = matmul_interpolate（DPT 上采样改常量矩阵 MatMul）
  C +ln           : B + patch_rmsnorm_fp16_safe + patch_layernorm_fp16_safe（LayerNorm 的 FP16 安全改写）
  D wrapper       : 98 的 K9050Appearance（全部改动 + 手写注意力/PRoPE）
用法: python 113_probe_wrapper_gap.py --ckpt <ckpt> --case <case> --out <目录>
     然后 conda activate mvp; python finesplat/110_render_ply_ref.py --npz <out>/<variant>.npz ... 逐个渲染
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
    ap.add_argument("--variants", default="official,interp,ln,wrapper")
    ap.add_argument("--repo", default="/mnt/c/code/2Xplat")
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.environ.update(B005_GPU_ATTN="0", B005_CPU_PROJMATS="1", B005_DISABLE_PROPE="0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, args.repo)
    m96, m98 = _load("96_export_b005_onnx"), _load("98_export_b005_k9050")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = m96.build_model(args.repo, args.cfg, args.ckpt, 768, dev)   # 内部已打 patch_dpt_pos_embed_float32
    import src.model.dpt_head as dh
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
    orig_interp = dh.custom_interpolate

    def save(tag, mod, batched=False):
        with torch.no_grad():
            out = mod(im[None], kk[None], cn[None]) if batched else mod(im, kk, cn)
        out = [t.float().cpu().numpy() for t in out]
        d = np.linalg.norm(out[0].reshape(-1, 3), axis=1)
        np.savez(os.path.join(args.out, f"{tag}.npz"), xyz=out[0], feature=out[1], scale=out[2], rotation=out[3], opacity=out[4],
                 fxfycxcy=kk.cpu().numpy(), c2w=cn.cpu().numpy())
        print(f"[113] {tag:9s} dist median={np.median(d):.3f}  scale median={np.median(out[2]):.4f}  -> {args.out}/{tag}.npz")

    for v in args.variants.split(","):
        dh.custom_interpolate = orig_interp
        if v == "official":
            save(v, m96.OnnxAppearance(model, args.repo).to(dev).eval(), batched=True)
        elif v == "interp":
            dh.custom_interpolate = m98.matmul_interpolate
            save(v, m96.OnnxAppearance(model, args.repo).to(dev).eval(), batched=True)
        elif v == "ln":
            dh.custom_interpolate = m98.matmul_interpolate
            m98.patch_rmsnorm_fp16_safe()
            m98.patch_layernorm_fp16_safe()
            save(v, m96.OnnxAppearance(model, args.repo).to(dev).eval(), batched=True)
        elif v == "wrapper":
            m98.patch_rmsnorm_fp16_safe()
            m98.patch_layernorm_fp16_safe()
            save(v, m98.K9050Appearance(model, 768, 768, 10).to(dev).eval())


if __name__ == "__main__":
    main()

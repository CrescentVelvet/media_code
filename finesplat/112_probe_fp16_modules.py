"""112 号（WSL）：按模块组模拟端侧 FP16——给每层输出加「舍入到 FP16」钩子（计算仍 FP32，对应 NPU 的 FP32 累加 + FP16 输出），
分别只在 stage1 / stage2 / stage3 / DPT / 解码器 一组内开启，看哪一组单独开启就复现「重建变糊」。

判据沿用 111 号：xyz 距离中位数（FP32 参考 ≈2.03，糊 ≈1.24）、尺度中位数。
用法: python 112_probe_fp16_modules.py --ckpt <ckpt> --case <case 目录（cameras_mvp.json）>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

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
    ap.add_argument("--repo", default="/mnt/c/code/2Xplat")
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--groups", default="none,all,stage1,stage2,stage3,dpt,decoder")
    ap.add_argument("--out", default="/tmp/fp16_probe")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.environ.update(B005_GPU_ATTN="0", B005_CPU_PROJMATS="1", B005_DISABLE_PROPE="0")
    sys.path.insert(0, args.repo)
    m96, m98 = _load("96_export_b005_onnx"), _load("98_export_b005_k9050")
    model = m96.build_model(args.repo, args.cfg, args.ckpt, 768, "cpu")
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh
    dh.custom_interpolate = m98.matmul_interpolate
    m98.patch_rmsnorm_fp16_safe()
    m98.patch_layernorm_fp16_safe()
    wrap = m98.K9050Appearance(model, 768, 768, 10).eval()
    from src.utils.dataset_utils import _load_frame_image_and_intrinsics, _w2c_stack_to_c2w, _normalize_poses_to_input_frame
    cam = json.load(open(os.path.join(args.case, "cameras_mvp.json"), encoding="utf-8"))
    frames = cam["frames"]
    imgs, intr = [], []
    for fr in frames:
        t, k = _load_frame_image_and_intrinsics(fr, args.case, 768, 768, True)
        imgs.append(t)
        intr.append(k)
    im = torch.stack(imgs)
    kk = torch.from_numpy(np.array(intr, np.float32))
    c2w = _w2c_stack_to_c2w(frames)
    cn, _ = _normalize_poses_to_input_frame(c2w.clone(), c2w.clone(), 1.0)

    def group_of(name: str) -> str:
        if "stage1" in name or "image_tokenizer" in name or "resize_block1" in name or "merge_block1" in name:
            return "stage1"
        if "stage2" in name or "resize_block2" in name or "merge_block2" in name:
            return "stage2"
        if "stage3" in name:
            return "stage3"
        if "gaussian_decoder" in name:
            return "decoder"
        if "dpt_head" in name:
            return "dpt"
        return "other"

    leaf = (nn.Conv2d, nn.ConvTranspose2d, nn.Linear, nn.LayerNorm, nn.GELU, nn.ReLU, nn.SiLU)
    hooks = []

    def add_hooks(groups):
        for n, mod in model.named_modules():
            if isinstance(mod, leaf) and not any(isinstance(c, leaf) for c in mod.children()):
                g = group_of(n)
                if g in groups:
                    hooks.append(mod.register_forward_hook(lambda m, i, o: tuple(x.half().float() for x in o) if isinstance(o, tuple) else o.half().float()))

    ref = None
    for g in args.groups.split(","):
        for h in hooks:
            h.remove()
        hooks.clear()
        if g == "all":
            add_hooks({"stage1", "stage2", "stage3", "dpt", "decoder", "other"})
        elif g != "none":
            add_hooks({g})
        with torch.no_grad():
            out = wrap(im, kk, cn)
        d = out[0].reshape(-1, 3).norm(dim=-1)
        np.savez(os.path.join(args.out, f"fp16_{g}.npz"), xyz=out[0].numpy(), feature=out[1].numpy(), scale=out[2].numpy(), rotation=out[3].numpy(), opacity=out[4].numpy(), fxfycxcy=kk.numpy(), c2w=cn.numpy())
        if ref is None:
            ref = out[0].reshape(-1, 3)
        err = (out[0].reshape(-1, 3) - ref).norm(dim=-1)
        sc = torch.exp(out[2].reshape(-1, 3)).amax(-1)
        print(f"[112] 钩子组={g:8s} ({len(hooks):3d} 层)  dist median={d.median():.3f}  逐点xyz误差 median={err.median():.5f} p90={err.quantile(0.9):.5f}  (高斯尺度 median={sc.median():.5f})  误差/尺度>0.5 占比={(err > 0.5 * sc).float().mean():.3f}")


if __name__ == "__main__":
    main()

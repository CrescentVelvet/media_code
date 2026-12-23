#!/usr/bin/env python3
"""111 号（WSL）：精度探针——在 PC 上模拟端侧的 FP16 注意力，判断「手机重建糊」是否来自注意力输入的 FP16 量化。

对同一组输入（官方 loader 口径）分别跑：FP32 全程 / q,k,v 舍入到 FP16 后再做 FP32 注意力 / 注意力输出 FP16。
比较 xyz 距离中位数、尺度中位数（糊 = 距离被压缩、尺度变大）。
用法: python 111_probe_fp16_attn.py --ckpt <ckpt> --case <case 目录（cameras_mvp.json）>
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
    ap.add_argument("--repo", default="/mnt/c/code/2Xplat")
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    args = ap.parse_args()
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
    orig = m98.manual_sdpa

    def run(tag, sdpa):
        m98.manual_sdpa = sdpa
        with torch.no_grad():
            out = wrap(im, kk, cn)
        m98.manual_sdpa = orig
        d = out[0].reshape(-1, 3).norm(dim=-1)
        print(f"[111] {tag:34s} dist median={d.median():.3f}  scale median={out[2].median():.4f}  opacity median={out[4].median():.2f}")
        return out

    def sdpa_qkv_f16(q, k, v, q_chunk=0):
        return orig(q.half().float(), k.half().float(), v.half().float(), q_chunk)

    def sdpa_all_f16(q, k, v, q_chunk=0):
        return orig(q, k, v, q_chunk).half().float()

    run("FP32 全程", orig)
    run("q,k,v 舍入 FP16（注意力 FP32）", sdpa_qkv_f16)
    run("注意力输出 FP16", sdpa_all_f16)
    # DPT 头（refinenet / output_conv / gaussian_decoder / norm1-3）整体 FP16，其余 FP32
    m98.manual_sdpa = orig
    model.dpt_head.half()
    model.gaussian_decoder.half()
    f_tok, f_p4, f_p5 = wrap._dpt_tokens, wrap.p4_dpt_a, wrap.p5_dpt_b_decode
    wrap._dpt_tokens = lambda s, h, w, norm: f_tok(s.half(), h, w, norm)   # DPT 内部全程 half
    wrap.p4_dpt_a = lambda s2, s3: f_p4(s2.half(), s3.half())
    wrap.p5_dpt_b_decode = lambda *a: tuple(t.float() for t in f_p5(*[t.half() for t in a]))
    run("DPT 头 + 解码器 FP16（其余 FP32）", orig)  # 报错时看 traceback 定位是哪个模块收到 float 输入


if __name__ == "__main__":
    main()

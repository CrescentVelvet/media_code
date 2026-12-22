#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""108 号（WSL）：把 107 号保存的 FP32 输出与手机 scene.ply 用 gsplat 渲染成对照图（输入 | FP32 | 手机）。
107 的模型前向依赖 finesplat env，而该 env 的 gsplat JIT 不可用；本脚本只依赖 gsplat，可在其它 env（如 vggt_human）运行。
用法: python 108_render_camera_recon.py --check_dir <107 的 --out 目录> --scene_root <含 scene/*/scene.ply 的目录>
"""
import argparse
import glob
import importlib.util
import os

import numpy as np
import PIL.Image as Image
import torch
import torch.nn.functional as F
from gsplat import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("--check_dir", required=True)
ap.add_argument("--scene_root", required=True)
ap.add_argument("--sh_degree", type=int, default=1)
args = ap.parse_args()
spec = importlib.util.spec_from_file_location("m107", os.path.join(os.path.dirname(os.path.abspath(__file__)), "107_check_camera_recon.py"))
m107 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m107)

d = np.load(os.path.join(args.check_dir, "inputs_256.npz"))
R = d["image"].shape[-1]
dev_name = "cuda" if torch.cuda.is_available() else "cpu"
ply_path = max(glob.glob(os.path.join(args.scene_root, "**", "scene.ply"), recursive=True), key=os.path.getmtime)
ply = m107.load_ply(ply_path)
N = ply["x"].shape[0]
dev_xyz = np.stack([ply["x"], ply["y"], ply["z"]], 1)
dev_feat = np.concatenate([np.stack([ply[f"f_dc_{i}"] for i in range(3)], 1)[:, None],
                           np.stack([ply[f"f_rest_{i}"] for i in (0, 1, 2, 15, 16, 17, 30, 31, 32)], 1).reshape(N, 3, 3)], 1)
dev = dict(xyz=dev_xyz, rot=np.stack([ply[f"rot_{i}"] for i in range(4)], 1),
           scale=np.stack([ply[f"scale_{i}"] for i in range(3)], 1), opa=ply["opacity"], feat=dev_feat)
ref = dict(xyz=d["ref_xyz"].reshape(N, 3), rot=d["ref_rotation"].reshape(N, 4), scale=d["ref_scale"].reshape(N, 3),
           opa=d["ref_opacity"].reshape(N), feat=d["ref_feature"].reshape(N, 4, 3))


def render(g, v):
    fx = d["fxfycxcy"][v]
    K = np.array([[fx[0], 0, fx[2]], [0, fx[1], fx[3]], [0, 0, 1]], np.float32)
    w2c = np.linalg.inv(d["c2w"][v]).astype(np.float32)
    with torch.no_grad():
        rgb, alpha, _ = rasterization(
            torch.from_numpy(g["xyz"]).to(dev_name), F.normalize(torch.from_numpy(g["rot"]).to(dev_name), dim=-1),
            torch.from_numpy(np.clip(g["scale"], -12, 8)).exp().to(dev_name), torch.from_numpy(g["opa"]).to(dev_name),
            torch.from_numpy(g["feat"]).to(dev_name), torch.from_numpy(w2c)[None].to(dev_name),
            torch.from_numpy(K)[None].to(dev_name), R, R, sh_degree=args.sh_degree,
            near_plane=0.01, far_plane=1e6, packed=False, absgrad=False, sparse_grad=False,
            render_mode="RGB", backgrounds=None, rasterize_mode="classic")
    rgb, alpha = rgb[0].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()
    return np.clip(rgb + (1 - alpha)[..., None], 0, 1), alpha


rows = []
for v in (0, 3, 6, 9):
    a = d["image"][v].transpose(1, 2, 0)
    b, ab = render(ref, v)
    c, ac = render(dev, v)
    rows.append(np.concatenate([a, b, c], 1))
    print(f"[108] view {v}: FP32 alpha {ab.mean():.3f} | 手机 alpha {ac.mean():.3f} | 渲染 PSNR(手机 vs FP32) "
          f"{10 * np.log10(1 / max(float(((b - c) ** 2).mean()), 1e-12)):.2f} dB")
out = os.path.join(args.check_dir, "compare_input_fp32_device.png")
Image.fromarray((np.concatenate(rows, 0) * 255).astype(np.uint8)).save(out)
print(f"[108] 🎉 {out}")

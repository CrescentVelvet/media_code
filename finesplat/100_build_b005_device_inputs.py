#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""100 号：用真实拍摄场景（海思 case，10 视角 + 内外参）生成 B005 端侧测试向量与 PyTorch 参考输出。

与训练预处理一致：图像 LANCZOS 缩到 res²，内参按 res/原图边长缩放，位姿走
`_normalize_poses_to_input_frame`（平均输入相机系 + 单位尺度）。相机约定沿用
`74_infer_1b_hisilicon.py`：json 的 rotation3x3（行主序）+ position 即 camera-to-world（OpenCV 手性）。

用法:
    python 100_build_b005_device_inputs.py --case <case_dir> --ckpt <ckpt> --out <bundle_b005_dir> [--res 256]
产物（直接写进 App bundle 的 b005/）：b005_in_image.f32 / b005_in_fxfycxcy.f32 / b005_in_c2w.f32 / b005_ref_outputs.f32
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import PIL.Image as Image
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cam_json = glob.glob(os.path.join(args.case, "*_stage1_cameras.json"))[0]
    cam = json.load(open(cam_json, encoding="utf-8"))
    views = cam["views"][: args.views]
    V, R = len(views), args.res
    src_w, src_h = int(cam["imageWidth"]), int(cam["imageHeight"])

    img_files = sorted(os.listdir(os.path.join(args.case, "images")))[:V]  # view_00..view_09 与 views[] 同序
    imgs, fx, c2w = [], [], []
    for v, fn in zip(views, img_files):
        p = os.path.join(args.case, "images", fn)
        im = Image.open(p).convert("RGB").resize((R, R), Image.LANCZOS)
        imgs.append(np.transpose(np.asarray(im, dtype=np.float32), (2, 0, 1)) / 255.0)  # HWC → CHW
        s = R / src_w
        fx.append([v["fx"] * s, v["fy"] * s, v["cx"] * s, v["cy"] * s])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array(v["rotation3x3"], dtype=np.float64).reshape(3, 3)
        T[:3, 3] = np.array(v["position"], dtype=np.float64)
        c2w.append(T)
    image = np.stack(imgs)                                               # [V,3,R,R] ∈[0,1]
    fxfycxcy = np.array(fx, dtype=np.float32)                            # [V,4]
    c2w = torch.tensor(np.stack(c2w), dtype=torch.float32)              # [V,4,4]

    if args.repo not in sys.path:
        sys.path.insert(0, args.repo)
    from src.utils.dataset_utils import _normalize_poses_to_input_frame
    c2w_n, _ = _normalize_poses_to_input_frame(c2w.clone(), c2w.clone(), 1.0)  # 与训练同口径（scene_scale=1.0）
    c2w_np = c2w_n.numpy().astype(np.float32)
    print(f"[100] {os.path.basename(args.case)}: V={V} R={R} fx≈{fxfycxcy[0,0]:.1f} t_norm_max={np.abs(c2w_np[:,:3,3]).max():.3f}")

    # PyTorch 参考（98 号 k9050 前向，已与原始前向对拍一致）
    spec = importlib.util.spec_from_file_location("m98", os.path.join(SCRIPT_DIR, "98_export_b005_k9050.py"))
    m98 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m98)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m96 = m98._load("96_export_b005_onnx")
    model = m96.build_model(args.repo, args.cfg, args.ckpt, R, dev)
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh
    dh.custom_interpolate = m98.matmul_interpolate
    wrap = m98.K9050Appearance(model, R, R, V).to(dev)
    with torch.no_grad():
        out = wrap(torch.from_numpy(image).to(dev), torch.from_numpy(fxfycxcy).to(dev), torch.from_numpy(c2w_np).to(dev))
    names = ["xyz", "feature", "scale", "rotation", "opacity"]
    for n, t in zip(names, out):
        print(f"[100]   ref {n}: mean={t.float().mean():.4f} std={t.float().std():.4f} min={t.float().min():.3f} max={t.float().max():.3f}")

    image.tofile(os.path.join(args.out, "b005_in_image.f32"))
    fxfycxcy.tofile(os.path.join(args.out, "b005_in_fxfycxcy.f32"))
    c2w_np.tofile(os.path.join(args.out, "b005_in_c2w.f32"))
    np.concatenate([t.float().cpu().numpy().ravel() for t in out]).astype(np.float32).tofile(
        os.path.join(args.out, "b005_ref_outputs.f32"))
    np.savez(os.path.join(args.out, "b005_ref.npz"), image=image, fxfycxcy=fxfycxcy, c2w=c2w_np,
             **{f"ref_{n}": t.float().cpu().numpy() for n, t in zip(names, out)})
    print(f"[100] 🎉 写入 {args.out}")


if __name__ == "__main__":
    main()

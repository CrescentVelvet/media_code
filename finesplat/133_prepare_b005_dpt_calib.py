#!/usr/bin/env python3
"""Prepare real-scene DPT calibration tensors for DOPT Quant_INT8-8.

The K9050 DPT head is exported as two single-view ONNX segments:
  p4_dpt_a_v1: [s2, s3] -> r2out
  p5_dpt_b_v1: [r2out, s1, fxfycxcy, c2w] -> 5 Gaussian outputs

DOPT BINARY calibration files use Huawei's small tensor container:
  4-D: magic 510 + 4 int32 dims + raw float32
  other ranks: magic 610 + rank + dims + raw float32

Usage:
  python 133_prepare_b005_dpt_calib.py --case <case_dir> --out ~/b005_dpt_calib
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import struct
import sys

import numpy as np
import PIL.Image as Image
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dump_bin(path: str, tensor: np.ndarray) -> None:
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        if arr.ndim == 4:
            f.write(struct.pack("<I", 510))
            for d in arr.shape:
                f.write(struct.pack("<I", int(d)))
        else:
            f.write(struct.pack("<I", 610))
            f.write(struct.pack("<I", int(arr.ndim)))
            for d in arr.shape:
                f.write(struct.pack("<I", int(d)))
        f.write(arr.tobytes())


def load_case(case_dir: str, res: int, views: int, repo: str):
    cam_json = glob.glob(os.path.join(case_dir, "*_stage1_cameras.json"))[0]
    cam = json.load(open(cam_json, encoding="utf-8"))
    vs = cam["views"][:views]
    src_w = int(cam["imageWidth"])
    img_files = sorted(os.listdir(os.path.join(case_dir, "images")))[:views]
    imgs, fx, c2w = [], [], []
    for v, fn in zip(vs, img_files):
        im = Image.open(os.path.join(case_dir, "images", fn)).convert("RGB").resize((res, res), Image.LANCZOS)
        imgs.append(np.transpose(np.asarray(im, dtype=np.float32), (2, 0, 1)) / 255.0)
        s = res / src_w
        fx.append([v["fx"] * s, v["fy"] * s, v["cx"] * s, v["cy"] * s])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array(v["rotation3x3"], dtype=np.float64).reshape(3, 3)
        T[:3, 3] = np.array(v["position"], dtype=np.float64)
        c2w.append(T)
    image = np.stack(imgs).astype(np.float32)
    fxfycxcy = np.array(fx, dtype=np.float32)
    c2w = torch.tensor(np.stack(c2w), dtype=torch.float32)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.utils.dataset_utils import _normalize_poses_to_input_frame
    c2w_n, _ = _normalize_poses_to_input_frame(c2w.clone(), c2w.clone(), 1.0)
    return image, fxfycxcy, c2w_n.numpy().astype(np.float32)


def write_config(path: str, input_files: list[str]) -> None:
    lines = ["strategy: 'Quant_INT8-8'", "device: USE_CPU"]
    for p in input_files:
        lines += [
            "preprocess_parameter: {",
            "  input_type: BINARY",
            f"  input_file_path: '{p}'",
            "  mean_value: 0",
            "  standard_deviation: 1",
            "}",
        ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered")
    ap.add_argument("--out", default=os.path.expanduser("~/b005_dpt_calib"))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--view", type=int, default=0, help="which view to write as DOPT BINARY calibration input")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ckpt = args.ckpt
    if not ckpt:
        cands = glob.glob("/mnt/d/dataset/测试数据/前馈重建训练结果/*/stage1_768b_p8g16_step_0020000_6k_20.pt")
        if not cands:
            sys.exit("❌ 找不到 B005 checkpoint，请传 --ckpt")
        ckpt = cands[0]

    image, fxfycxcy, c2w = load_case(args.case, args.res, args.views, args.repo)
    print(f"🚀 [133] case={args.case} views={args.views} res={args.res} calibration_view={args.view}")

    m98 = _load("98_export_b005_k9050")
    m96 = m98._load("96_export_b005_onnx")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = m96.build_model(args.repo, args.cfg, ckpt, args.res, dev)
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh
    dh.custom_interpolate = m98.matmul_interpolate
    wrap = m98.K9050Appearance(model, args.res, args.res, args.views).to(dev).eval()

    t_img = torch.from_numpy(image).to(dev)
    t_fx = torch.from_numpy(fxfycxcy).to(dev)
    t_c2w = torch.from_numpy(c2w).to(dev)
    with torch.no_grad():
        x1, s1 = wrap.p0_tokenize_stage1(t_img, t_fx, t_c2w)
        (P2, Pi2), (P3, Pi3) = wrap.proj_inputs(t_fx, t_c2w)
        x2, s2 = wrap.p1_stage2(x1, P2, Pi2)
        x3a = wrap.p2_stage3a(x2, P3, Pi3)[0]
        x3 = wrap.p3_stage3b(x3a, P3, Pi3)[0]
        x3b = wrap.p3b_stage3c(x3, P3, Pi3)[0]
        s3 = wrap.p3c_stage3d(x3b, P3, Pi3)[0]
        r2out = wrap.p4_dpt_a(s2, s3)[0]
        out = wrap.p5_dpt_b_decode(r2out, s1, t_fx, t_c2w)

    def np32(x):
        return x.detach().float().cpu().numpy()

    tensors = {
        "s2": np32(s2), "s3": np32(s3), "r2out": np32(r2out), "s1": np32(s1),
        "fxfycxcy": fxfycxcy, "c2w": c2w,
    }
    for name, arr in tensors.items():
        print(f"  {name}: {arr.shape} min={arr.min():.4g} max={arr.max():.4g} std={arr.std():.4g}")

    v = args.view
    p4_inputs = [os.path.join(args.out, f"p4_{v}_s2.bin"), os.path.join(args.out, f"p4_{v}_s3.bin")]
    p5_inputs = [
        os.path.join(args.out, f"p5_{v}_r2out.bin"), os.path.join(args.out, f"p5_{v}_s1.bin"),
        os.path.join(args.out, f"p5_{v}_fxfycxcy.bin"), os.path.join(args.out, f"p5_{v}_c2w.bin"),
    ]
    for p, arr in zip(p4_inputs, [tensors["s2"][v:v + 1], tensors["s3"][v:v + 1]]):
        dump_bin(p, arr)
    for p, arr in zip(p5_inputs, [
        tensors["r2out"][v:v + 1], tensors["s1"][v:v + 1],
        tensors["fxfycxcy"][v:v + 1], tensors["c2w"][v:v + 1],
    ]):
        dump_bin(p, arr)
    write_config(os.path.join(args.out, "p4_config.prototxt"), p4_inputs)
    write_config(os.path.join(args.out, "p5_config.prototxt"), p5_inputs)
    write_config(os.path.join(args.out, "p5_raw_config.prototxt"), p5_inputs[:2])
    np.savez(
        os.path.join(args.out, "dpt_ref.npz"), **tensors,
        **{f"ref_{n}": np32(t) for n, t in zip(["xyz", "feature", "scale", "rotation", "opacity"], out)},
    )
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"case": args.case, "res": args.res, "views": args.views, "view": v}, f, indent=2, ensure_ascii=False)
    print(f"🎉 [133] 写入 {args.out}")


if __name__ == "__main__":
    main()

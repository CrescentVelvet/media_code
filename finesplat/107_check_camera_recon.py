#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""107 号（WSL）：相机接入的端到端核对——用手机采集目录（work_tmp/<id>：frontend_poses.bin + raw/raw_XXXX.rgb）在 PC 上
复现 App 的预处理（面积滤波 1008→256、内参加缩放、位姿归一化），跑 FP32 的 B005（PRoPE），与手机写出的 scene.ply
逐字段比 cos，并用 gsplat 从输入相机渲染三方对照图：输入图 | FP32 渲染 | 手机 PLY 渲染。

用法:
    B005_DISABLE_PROPE=0 python 107_check_camera_recon.py --case <拉回来的目录（含 work/ 与 scene/）> --ckpt <ckpt> --out <输出目录>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import struct
import sys

import numpy as np
import PIL.Image as Image
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_frontend_poses(path: str) -> dict:
    # 与 gs_frontend.h FrontendPosesPayload（#pragma pack(1)，v3）一致
    with open(path, "rb") as f:
        b = f.read()
    magic, ver, nv, nposed, w, h, fscale, rms = struct.unpack_from("<IIiiiiff", b, 0)
    assert magic == 0x5046474C, f"magic {magic:#x}"
    off = 32
    mask = np.frombuffer(b, np.int32, 10, off); off += 40
    c2w = np.frombuffer(b, np.float32, 160, off).reshape(10, 16); off += 640
    K = np.frombuffer(b, np.float32, 90, off).reshape(10, 3, 3); off += 360
    src = np.frombuffer(b, np.int32, 10, off); off += 40
    kf = np.frombuffer(b, np.int32, 10, off); off += 40
    return {"version": ver, "numPosed": nposed, "width": w, "height": h, "poseMask": mask, "c2w": c2w, "K": K, "src": src, "kf": kf}


def read_raw_rgb(path: str):
    with open(path, "rb") as f:
        magic, w, h, ch = struct.unpack("<IIII", f.read(16))
        assert magic == 0x31424752 and ch == 3
        return np.frombuffer(f.read(w * h * 3), np.uint8).reshape(h, w, 3), w, h


def area_downsample(rgb: np.ndarray, R: int) -> np.ndarray:
    """与 App C++ DownsampleRgbAreaToPlanar 相同的盒式平均 → [3,R,R] float [0,1]。"""
    H, W, _ = rgb.shape
    img = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    return F.interpolate(img, size=(R, R), mode="area")[0].numpy()


def load_ply(path: str) -> dict:
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply"
        n = 0
        props = []
        while True:
            line = f.readline().strip().decode()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property float"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        data = np.frombuffer(f.read(n * len(props) * 4), np.float32).reshape(n, len(props))
    return {p: data[:, i] for i, p in enumerate(props)}


def cos(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--no_render", action="store_true", help="只做输入复现与字段对拍，不用 gsplat 渲染")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R, V = args.res, 10
    pl = read_frontend_poses(os.path.join(args.case, "work", "frontend_poses.bin"))
    print(f"[107] frontend v{pl['version']} posed={pl['numPosed']} {pl['width']}x{pl['height']} src={pl['src'].tolist()}")
    imgs = np.stack([area_downsample(read_raw_rgb(os.path.join(args.case, "work", "raw", f"raw_{s:04d}.rgb"))[0], R) for s in pl["src"]])
    ks = R / pl["width"]
    fx = np.stack([pl["K"][:, 0, 0] * ks, pl["K"][:, 1, 1] * ks, pl["K"][:, 0, 2] * ks, pl["K"][:, 1, 2] * ks], 1).astype(np.float32)
    c2w_np = pl["c2w"].astype(np.float32).reshape(V, 4, 4)
    # 位姿归一化（与 2Xplat _normalize_poses_to_input_frame 一致，scene_scale=1）
    sys.path.insert(0, args.repo)
    from src.utils.dataset_utils import _normalize_poses_to_input_frame
    c2w_t, _ = _normalize_poses_to_input_frame(torch.from_numpy(c2w_np).clone(), torch.from_numpy(c2w_np).clone(), 1.0)
    c2w_np = c2w_t.numpy()
    print(f"[107] 输入: image{imgs.shape} fx={fx[0, 0]:.1f} cx={fx[0, 2]:.1f} t_norm_max={np.abs(c2w_np[:, :3, 3]).max():.3f}")

    m98 = _load("98_export_b005_k9050")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m96 = m98._load("96_export_b005_onnx")
    model = m96.build_model(args.repo, args.cfg, args.ckpt, R, dev)
    m96.patch_dpt_pos_embed_float32()
    import src.model.dpt_head as dh
    dh.custom_interpolate = m98.matmul_interpolate
    wrap = m98.K9050Appearance(model, R, R, V).to(dev).eval()
    with torch.no_grad():
        out = wrap(torch.from_numpy(imgs).to(dev), torch.from_numpy(fx).to(dev), torch.from_numpy(c2w_np).to(dev))
    ref = dict(zip(["xyz", "feature", "scale", "rotation", "opacity"], [t.float().cpu().numpy() for t in out]))

    # 与手机 PLY 逐字段比
    import glob
    ply_path = os.path.join(args.case, "scene", "scene.ply")
    if not os.path.isfile(ply_path):
        cands = glob.glob(os.path.join(args.case, "scene", "**", "scene.ply"), recursive=True)
        assert cands, f"找不到 scene.ply（{args.case}/scene）"
        ply_path = max(cands, key=os.path.getmtime)
    ply = load_ply(ply_path)
    N = ref["xyz"].shape[0] * ref["xyz"].shape[1]
    dev_xyz = np.stack([ply["x"], ply["y"], ply["z"]], 1)
    dev_dc = np.stack([ply["f_dc_0"], ply["f_dc_1"], ply["f_dc_2"]], 1)
    # INRIA 62 维布局：R 的一阶 SH 在 f_rest_0..2，G 在 15..17，B 在 30..32（App 写入器按通道存放）
    dev_rest = np.stack([ply[f"f_rest_{i}"] for i in (0, 1, 2, 15, 16, 17, 30, 31, 32)], 1)
    dev_scale = np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]], 1)
    dev_rot = np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]], 1)
    ref_dc = ref["feature"].reshape(N, 4, 3)[:, 0]
    ref_rest = ref["feature"].reshape(N, 4, 3)[:, 1:].transpose(0, 2, 1).reshape(N, 9)   # 通道优先 [R1..R3,G1..G3,B1..B3]
    # f_rest 排列对拍：分别试 通道优先 / 系数优先 两种排列，取 cos 高者，避免排列约定误判
    ref_rest_cm = ref["feature"].reshape(N, 4, 3)[:, 1:].transpose(0, 2, 1).reshape(N, 9)   # [R1..R3,G1..G3,B1..B3]
    ref_rest_km = ref["feature"].reshape(N, 4, 3)[:, 1:].reshape(N, 9)                      # [R1,G1,B1,R2,G2,B2,...]
    rest_layout = "channel-major" if cos(dev_rest, ref_rest_cm) >= cos(dev_rest, ref_rest_km) else "coeff-major"
    ref_rest = ref_rest_cm if rest_layout == "channel-major" else ref_rest_km
    stats = {
        "rest_layout": rest_layout,
        "xyz": cos(dev_xyz, ref["xyz"].reshape(N, 3)), "f_dc": cos(dev_dc, ref_dc), "f_rest": cos(dev_rest, ref_rest),
        "log_scale": cos(dev_scale, np.clip(ref["scale"].reshape(N, 3), -12, 8)),
        "rot": cos(dev_rot, ref["rotation"].reshape(N, 4)), "opacity_logit": cos(ply["opacity"], ref["opacity"].reshape(N)),
        "numSplats": int(ply["x"].shape[0]), "alpha_mean": float((1 / (1 + np.exp(-np.clip(ply["opacity"], -30, 30)))).mean()),
    }
    print("[107] 手机 PLY vs FP32（同一组输入）:", json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in stats.items()}))

    # 渲染对照：输入 | FP32 | 手机 PLY（gsplat，SH 1 阶）
    from gsplat import rasterization
    import yaml
    with open(args.cfg) as f:
        gcfg = yaml.safe_load(f)["model"]["gaussians"]
    sh = int(gcfg["sh_degree"])
    np.savez(os.path.join(args.out, "inputs_256.npz"), image=imgs, fxfycxcy=fx, c2w=c2w_np,
             **{f"ref_{k}": v for k, v in ref.items()})
    with open(os.path.join(args.out, "check.json"), "w") as f:
        json.dump(stats, f, indent=1)
    if args.no_render:
        print(f"[107] 跳过渲染；写入 {args.out}")
        return

    def render(xyz, rot, scale_log, opa, feat, cam):
        w2c = np.linalg.inv(cam)
        K = np.array([[fx_v[0], 0, fx_v[2]], [0, fx_v[1], fx_v[3]], [0, 0, 1]], np.float32)
        with torch.no_grad():
            rgb, alpha, _ = rasterization(
                torch.from_numpy(xyz).to(dev), F.normalize(torch.from_numpy(rot).to(dev), dim=-1),
                torch.from_numpy(np.clip(scale_log, -12, 8)).exp().to(dev), torch.from_numpy(opa).to(dev),
                torch.from_numpy(feat).to(dev), torch.from_numpy(w2c[None].astype(np.float32)).to(dev),
                torch.from_numpy(K[None]).to(dev), R, R, sh_degree=sh,
                near_plane=float(gcfg["near_plane"]), far_plane=float(gcfg["far_plane"]), packed=False, absgrad=False, sparse_grad=False,
                render_mode="RGB", backgrounds=None, rasterize_mode="classic")
        rgb, alpha = rgb[0].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()
        return np.clip(rgb + (1 - alpha)[..., None], 0, 1)

    rows = []
    for v in [0, 3, 6, 9]:
        fx_v = fx[v]
        a = imgs[v].transpose(1, 2, 0)
        b = render(ref["xyz"].reshape(N, 3), ref["rotation"].reshape(N, 4), ref["scale"].reshape(N, 3), ref["opacity"].reshape(N),
                   ref["feature"].reshape(N, 4, 3), c2w_np[v])
        c = render(dev_xyz, dev_rot, dev_scale, ply["opacity"], np.concatenate([dev_dc[:, None], dev_rest.reshape(N, 3, 3).transpose(0, 2, 1)], 1),
                   c2w_np[v])
        rows.append(np.concatenate([a, b, c], 1))
        psnr = 10 * np.log10(1.0 / max(float(((b - c) ** 2).mean()), 1e-12))
        print(f"[107] view {v}: FP32 vs 手机 渲染 PSNR={psnr:.2f} dB")
    Image.fromarray((np.concatenate(rows, 0) * 255).astype(np.uint8)).save(os.path.join(args.out, "compare_input_fp32_device.png"))
    print(f"[107] 🎉 写入 {args.out}")


if __name__ == "__main__":
    main()

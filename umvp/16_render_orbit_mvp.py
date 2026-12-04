#!/usr/bin/env python3
"""MVP 按输入视角内插渲染的视频（不导 PLY，同一模型实例原地渲染）。

为什么不能像海思 / FineSplat 那样读 PLY：
  MVP 的 opacity 是**视角相关球谐**（`opacity_degree=2`，每高斯 9 个系数，
  渲染时 `sigmoid(sh_eval(dir))` 才是 alpha，见 `ProjectionEWA3DGSFused.cu:170-178`），
  不是标准 3DGS 的单 logit。压成标量存 PLY 会丢掉视角依赖，读回后视频里
  会出现不该有的糊/透。所以沿用 `mvp/11_infer_case.py` 的做法：
  取出高斯参数张量，用同一个 `rasterization(..., sh_degree_opacity=2)` 在新位姿渲染。

轨迹：与 PLY 类共用 `_orbit_traj`，但世界是 `normalize_c2w` 之后的网络坐标
（平移量级 O(1)），所以内参是 960x544 基准缩放到渲染边长。

Env vars（前缀 ORBIT_ 避免撞 conda 的 SIZE/FPS）：
  ORBIT_CASE_DIR  case 目录
  ORBIT_OUT_DIR   输出目录（默认 <case>/mvp/orbit）
  ORBIT_RENDER_SIZE  渲染边长（默认 448）
  ORBIT_FPS       默认 24
  ORBIT_FRAMES_PER_SEG 每段帧数（默认 12）
  ORBIT_PINGPONG  1 = 单程后倒放（默认 1）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MVP_REPO = os.environ.get("MVP_REPO", "/mnt/c/code/MVP")
WEIGHT = os.environ.get("MVP_WEIGHT", os.path.expanduser("~/model/mvp/mvp.pt"))
IN_H = int(os.environ.get("MVP_INPUT_H", "544"))
IN_W = int(os.environ.get("MVP_INPUT_W", "960"))
GROUP_SIZE = int(os.environ.get("MVP_GROUP_SIZE", "2"))
BG = float(os.environ.get("BG", "1.0"))
RESAMPLE = os.environ.get("RESAMPLE", "lanczos")

if MVP_REPO not in sys.path:
    sys.path.insert(0, MVP_REPO)

from _orbit_traj import build_path, order_cameras  # noqa: E402


def build_config(group_size: int):
    from easydict import EasyDict as edict
    return edict({
        "model": {
            "class_name": "model.mvp.MVPModel",
            "patch_factor": 2, "dim1": 256, "dim2": 512, "dim3": 1024,
            "num_register_tokens": 4, "head_dim": 64, "inter_multi": 4,
            "qk_norm": True, "stage1_nlayer": 2, "stage2_nlayer": 4, "stage3_nlayer": 8,
            "group_size": group_size, "patch_size": 8, "in_channels": 12,
            "gaussians": {
                "sh_degree": 1, "opacity_degree": 2,
                "near_plane": 0.01, "far_plane": 1000000.0,
                "scale_bias": -6.9, "scale_max": -1.2, "opacity_bias": -2.0,
                "align_to_pixel": True, "max_dist": 500.0,
            },
        },
        "data": {"num_input_frames": 10},
        "inference": {"chunk_size": 4},
    })


def load_case(src_dir: Path, cams_dir: Path, in_h: int, in_w: int):
    """读 cameras_mvp.json + 图片，复刻 data/dataset.py 的预处理与归一化。"""
    from PIL import Image
    import cv2

    with open(cams_dir / "cameras_mvp.json", encoding="utf-8") as f:
        blob = json.load(f)
    frames = blob["frames"]
    src_w, src_h = int(frames[0]["w"]), int(frames[0]["h"])
    imgs, intrs, c2ws, names = [], [], [], []
    for fr in frames:
        p = src_dir / fr["file_path"]
        raw = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        names.append(os.path.basename(fr["file_path"]))
        if RESAMPLE == "cv2":
            img = cv2.resize(raw, (in_w, in_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        else:
            img = np.asarray(Image.fromarray(raw).resize((in_w, in_h), Image.LANCZOS),
                             dtype=np.float32) / 255.0
        imgs.append(torch.from_numpy(img).permute(2, 0, 1))
        intrs.append([fr["fx"] * in_w / src_w, fr["fy"] * in_h / src_h,
                      fr["cx"] * in_w / src_w, fr["cy"] * in_h / src_h])
        c2ws.append(np.linalg.inv(np.asarray(fr["w2c"], dtype=np.float64)))  # 字段名 w2c，值是 c2w

    intr = torch.tensor(intrs, dtype=torch.float32)
    c2w = torch.tensor(np.stack(c2ws), dtype=torch.float32)

    # 复刻 dataset.py:203-224：平移到输入相机中心均值 + 平均朝向系 + 除 max|t|
    pos_avg = c2w[:, :3, 3].mean(0)
    fwd = F.normalize(c2w[:, :3, 2].mean(0), dim=0)
    down = c2w[:, :3, 1].mean(0)
    down = F.normalize(down - down.dot(fwd) * fwd, dim=0)
    right = torch.linalg.cross(down, fwd)
    mat = torch.eye(4)
    mat[:3, 0], mat[:3, 1], mat[:3, 2], mat[:3, 3] = right, down, fwd, pos_avg
    c2w = torch.linalg.inv(mat).unsqueeze(0) @ c2w
    c2w = c2w.clone()
    c2w[:, :3, 3] *= 1.0 / float(c2w[:, :3, 3].abs().max())
    return torch.stack(imgs, 0), intr, c2w, names, (src_w, src_h)


@torch.no_grad()
def extract_gaussians(model, batch):
    """复刻 model/mvp.py:347-467 到高斯参数为止（与 11_infer_case.py 同构）。"""
    from model.utils import compute_plucmap, compute_rays
    from einops import rearrange

    image, fxfycxcy, c2w = batch["image"], batch["fxfycxcy"], batch["c2w"]
    b, v, _, h, w = image.size()

    ray_o, ray_d = compute_plucmap(fxfycxcy, c2w, h, w)
    raymap = torch.concat([ray_o, ray_d, torch.cross(ray_o, ray_d, dim=2),
                           image * 2.0 - 1.0], dim=2)

    Ks = torch.eye(3, dtype=c2w.dtype, device=c2w.device).repeat(b, v, 1, 1).clone()
    Ks[:, :, 0, 0], Ks[:, :, 1, 1] = fxfycxcy[:, :, 0], fxfycxcy[:, :, 1]
    Ks[:, :, 0, 2], Ks[:, :, 1, 2] = fxfycxcy[:, :, 2], fxfycxcy[:, :, 3]
    i_w2c = torch.inverse(c2w)
    g = model.group_size
    assert v % g == 0, f"视角数 {v} 不能被 group_size {g} 整除"

    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = model.image_tokenizer(raymap)
        x = rearrange(x, "b (v l) d -> b v l d", v=v)
        x = torch.cat([model.register_token_init.repeat(b, v, 1, 1), x], dim=2)
        x = rearrange(x, "b v l d -> (b v) l d")
        x = model.run_stage1(x, None)

        r1, i1p = x[:, :model.num_register_tokens], x[:, model.num_register_tokens:]
        hh1, ww1 = h // model.patch_size, w // model.patch_size
        i1 = rearrange(i1p, "b (hh ww) d -> b d hh ww", hh=hh1, ww=ww1)
        i1 = rearrange(model.merge_block1(i1), "b d hh ww -> b (hh ww) d",
                       hh=hh1 // 2, ww=ww1 // 2)
        x = torch.cat([model.resize_block1(r1), i1], dim=1)

        x = rearrange(x, "(b g v) l d -> (b g) (v l) d", g=v // g, v=g)
        x = model.run_stage2(x, {
            "num_input_views": v,
            "w2c": rearrange(i_w2c, "b (g v) ... -> (b g) v ...", g=v // g, v=g),
            "Ks": rearrange(Ks, "b (g v) ... -> (b g) v ...", g=v // g, v=g),
            "attn2": model.attention2,
        })

        r2, i2p = x[:, :model.num_register_tokens], x[:, model.num_register_tokens:]
        hh2, ww2 = hh1 // 2, ww1 // 2
        i2 = rearrange(i2p, "b (hh ww) d -> b d hh ww", hh=hh2, ww=ww2)
        i2 = rearrange(model.merge_block2(i2), "b d hh ww -> b (hh ww) d",
                       hh=hh2 // 2, ww=ww2 // 2)
        x = rearrange(torch.cat([model.resize_block2(r2), i2], dim=1),
                      "(b v) l d -> b (v l) d", v=v)
        x = model.run_stage3(x, {"num_input_views": v, "attn3": model.attention3,
                                 "w2c": i_w2c, "Ks": Ks})

        out = model.dpt_head([i1p, i2p, x[:, model.num_register_tokens:]],
                             [h, w], model.patch_size)
    out = rearrange(out, "(b v) l d -> b (v l) d", v=v)

    with torch.autocast("cuda", enabled=False):
        gs = model.gaussian_decoder(out.float())
        ps = model.config.model.patch_size
        gs = rearrange(gs, "b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d",
                       v=v, hh=h // ps, ww=w // ps, ph=ps, pw=ps)
        xyz, feat, scale, rot, opac = torch.split(
            gs, [3, model.color_dim, 3, 4, model.opacity_dim], dim=-1)

        cfg = model.config.model.gaussians
        rayo_gs, rayd_gs = compute_rays(fxfycxcy, c2w, h, w)
        scale = (scale.float() + cfg.scale_bias).clamp(max=cfg.scale_max)
        opac = opac.float()
        opac[..., 0] = opac[..., 0] + cfg.opacity_bias
        dist = xyz.float().mean(dim=-1, keepdim=True).sigmoid() * cfg.max_dist
    return {
        "xyz": dist * rayd_gs + rayo_gs,
        "feature": rearrange(feat.float(), "b n (c d) -> b n d c", c=3).contiguous(),
        "scale": scale,
        "rotation": rot.float(),
        "opacity": rearrange(opac.float(), "b n (c d) -> b n d c", c=1).contiguous(),
    }


def ffmpeg_exe() -> str:
    from shutil import which
    p = which("ffmpeg")
    if p:
        return p
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", default=os.environ.get("ORBIT_CASE_DIR", ""))
    ap.add_argument("--out-dir", default=os.environ.get("ORBIT_OUT_DIR", ""))
    ap.add_argument("--size", type=int, default=int(os.environ.get("ORBIT_RENDER_SIZE", "448")))
    ap.add_argument("--fps", type=int, default=int(os.environ.get("ORBIT_FPS", "24")))
    ap.add_argument("--frames-per-seg", type=int,
                    default=int(os.environ.get("ORBIT_FRAMES_PER_SEG", "12")))
    ap.add_argument("--pingpong", type=int, default=int(os.environ.get("ORBIT_PINGPONG", "1")))
    ap.add_argument("--order", default=os.environ.get("ORBIT_ORDER", "pca"),
                    choices=["pca", "time"])
    ap.add_argument("--no-video", type=int, default=int(os.environ.get("ORBIT_NO_VIDEO", "0")))
    ap.add_argument("--no-frames", type=int, default=int(os.environ.get("ORBIT_NO_FRAMES", "0")))
    ap.add_argument("--crf", default=os.environ.get("ORBIT_CRF", "20"))
    ap.add_argument("--weight", default=WEIGHT)
    a = ap.parse_args()

    if not a.case_dir:
        sys.exit("❌ 需要 --case-dir")
    case_dir = Path(a.case_dir)
    case = case_dir.name
    # cameras_mvp.json 由 mvp/10_convert_hisilicon_cameras.py 生成，在 mvp_results 下
    cams_dir = Path(os.environ.get("ORBIT_CAMS_DIR",
                                   f"/mnt/d/output/results/mvp_results/mvp/{case}"))
    out_dir = Path(a.out_dir) if a.out_dir else (case_dir / "mvp" / "orbit")

    print(f"🚀 [16] MVP 内插渲染 {case}")
    print(f"  🏋️  {a.weight}")
    print(f"  📷 {cams_dir}")

    images, intr, c2w, names, (src_w, src_h) = load_case(
        case_dir, cams_dir, IN_H, IN_W)
    v = images.shape[0]
    print(f"  🔢 {v} 输入视角，前向 {IN_W}x{IN_H} → 渲染 {a.size}²")

    from model.mvp import MVPModel
    model = MVPModel(build_config(GROUP_SIZE)).cuda()
    ck = torch.load(a.weight, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(ck.get("ema", ck), strict=False)
    print(f"  🏋️  missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    batch = {"image": images.unsqueeze(0).cuda(),
             "fxfycxcy": intr.unsqueeze(0).cuda(),
             "c2w": c2w.unsqueeze(0).cuda()}
    gauss = extract_gaussians(model, batch)
    cfg = model.config.model.gaussians

    # ---- 轨迹（网络归一化坐标）----
    # load_case 返回的 c2w 是 (V,4,4)（不带 batch 维）
    c2w_np = c2w.cpu().numpy().astype(np.float64)
    C = c2w_np[:, :3, 3]
    order, axis = order_cameras(c2w_np, a.order)
    # 注视点：各输入相机 +z 方向的最小二乘交点（退化时退回主体质心）
    dirs = c2w_np[:, :3, 2]
    A = np.eye(3) * len(C) - dirs.T @ dirs
    b = (np.eye(3) - np.outer(dirs[0], dirs[0])) @ C[0]
    for i in range(1, len(C)):
        b += (np.eye(3) - np.outer(dirs[i], dirs[i])) @ C[i]
    try:
        target = np.linalg.solve(A + 1e-9 * np.eye(3), b)
    except np.linalg.LinAlgError:
        target = gauss["xyz"][0].mean(0).cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(target)) or np.linalg.norm(target - C.mean(0)) > 10:
        target = gauss["xyz"][0].mean(0).cpu().numpy().astype(np.float64)
    path = build_path(c2w_np, order, a.frames_per_seg, bool(a.pingpong),
                      target_fwd=target)
    print(f"  🧭 顺序 {order.tolist()}（{a.order}），注视点 {np.round(target, 3)}")
    print(f"  🎬 {len(path)} 帧 @ {a.fps} fps")

    # ---- 渲染 ----
    from gsplat import rasterization
    dev = "cuda"
    k0 = intr[0].cpu().numpy().astype(np.float64)
    # 内参基准是 IN_W x IN_H（960x544），渲染方图按宽高分别缩放
    K = np.array([[k0[0] * a.size / IN_W, 0, k0[2] * a.size / IN_W],
                  [0, k0[1] * a.size / IN_H, k0[3] * a.size / IN_H],
                  [0, 0, 1]], dtype=np.float64)
    Kt = torch.from_numpy(K).float().to(dev)[None]
    bg = torch.full((3,), BG, device=dev)

    tiles, covs = [], []
    with torch.no_grad():
        for i, (Cc, R, seg, u) in enumerate(path):
            c2w_i = np.eye(4)
            c2w_i[:3, :3] = R
            c2w_i[:3, 3] = Cc
            w2c = torch.from_numpy(np.linalg.inv(c2w_i)).float().to(dev)[None]
            img, alpha, _ = rasterization(
                gauss["xyz"][0], gauss["rotation"][0], gauss["scale"][0].exp(),
                gauss["opacity"][0], gauss["feature"][0],
                w2c, Kt, a.size, a.size,
                sh_degree=cfg.sh_degree, sh_degree_opacity=cfg.opacity_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                packed=False, absgrad=False, sparse_grad=False,
                render_mode="RGB", backgrounds=None, rasterize_mode="classic")
            # gsplat 在 backgrounds=None 时返回**未预乘**的 RGB，所以是
            # img + (1-alpha)*bg，不是 img*alpha + (1-alpha)*bg（后者会把
            # 半透明区域压暗，实测掉 0.13 dB）。与 mvp/11_infer_case.py:396 一致。
            rgb = img[0] + (1.0 - alpha[0, ..., :1]) * BG
            tiles.append(rgb.clamp(0, 1).mul(255).byte().cpu().numpy())
            covs.append(float((alpha[0, ..., 0] >= 0.5).float().mean()))
            if (i + 1) % 24 == 0 or i + 1 == len(path):
                print(f"      帧 {i + 1}/{len(path)}  覆盖率 {covs[-1]:.3f}")

    if not a.no_frames:
        from PIL import Image
        (out_dir / "frames").mkdir(parents=True, exist_ok=True)
        for f in (out_dir / "frames").glob("frame_*.png"):
            f.unlink()
        for i, rgb in enumerate(tiles):
            Image.fromarray(rgb).save(out_dir / "frames" / f"frame_{i:04d}.png")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    mp4 = out_dir / "orbit.mp4"
    if not a.no_video:
        proc = subprocess.Popen(
            [ffmpeg_exe(), "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{a.size}x{a.size}", "-r", str(a.fps), "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf),
             "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
        for rgb in tiles:
            proc.stdin.write(rgb.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            sys.exit("❌ ffmpeg 编码失败")
        print(f"  🎉 {mp4}（{mp4.stat().st_size / 1e6:.2f} MB）")

    meta = {
        "case": case, "model": "mvp", "weight": a.weight,
        "n_gaussians": int(gauss["xyz"].shape[1]),
        "sh_degree": cfg.sh_degree, "opacity_degree": cfg.opacity_degree,
        "group_size": GROUP_SIZE, "input_size": [IN_W, IN_H], "render_size": a.size,
        "fps": a.fps, "n_frames": len(path), "frames_per_seg": a.frames_per_seg,
        "pingpong": bool(a.pingpong), "order": a.order,
        "camera_order": [int(x) for x in order], "target": [float(x) for x in target],
        "coverage_mean": float(np.mean(covs)), "coverage_min": float(np.min(covs)),
        "intrinsics": K.tolist(),
        "note": "MVP 不导 PLY：opacity 是视角相关 SH，必须同一模型实例渲染",
    }
    with open(out_dir / "orbit.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  📄 {out_dir / 'orbit.json'}（覆盖率 mean={meta['coverage_mean']:.3f} "
          f"min={meta['coverage_min']:.3f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""73_interp_fourway_video.py — 四臂沿同一套开链内插轨迹渲染对比视频。

> 2026-12-13 立项。四臂：海思竞品 / FineSplat 官方 stage-1 输入位姿 / 5K / 10K。
> 轨迹与 `hisilicon_bench/26_render_threeway_video.py` 逐行等价
> （开链 Catmull-Rom + SLERP，端点复制自身外推，不闭环）。

═══════════════════════════════════════════════════════════════════
为什么内插视角能回答 self/official 回答不了的问题
═══════════════════════════════════════════════════════════════════
self/official 渲的是**输入视角**（10 个机位），高斯沿自己的射线自洽，
作弊几何（贴相机/错误深度）看不出来。内插轨迹在 10 个机位**之间**连续插值，
大量帧落在**非输入位置** —— 高斯若贴相机，插值帧会露馅（虚影/空洞/错位）。
这正是 10 帧数据下唯一可行的「真留出」替代方案。

═══════════════════════════════════════════════════════════════════
坐标系（每个 arm 用自己系里的相机建轨迹，视觉轨迹等价）
═══════════════════════════════════════════════════════════════════
  hisi  海思端侧坐标系（复用 01_render_case.hisi_cameras，勿自己推平移项）
  s1_p  FineSplat 归一化系（读它自己的 cameras.json）
  5k/10k **72 号导出的 PLY 活在 render_scene 的归一化系**
        （w2a = inv(_build_avg_camera_frame(c2w_in))，平移再乘 scene_scale）
        → 必须用同一归一化后的 c2w 建轨迹，**不能借 s1_p 的 cameras.json**

⚠️ 5K/10K 的 PLY 是 10 视角高斯全叠加（~200 万点），与 hisi/s1_p 单份 PLY
   口径不同 —— PPT 里必须标注。

用法：
  python finesplat/73_interp_fourway_video.py \\
      --case case1 --data-root <海思数据根> \\
      --ply-5k <5k.ply> --ply-10k <10k.ply> \\
      --cams-5k <cameras_mvp.json> \\
      --out <dir> [--size 704] [--fps 24] [--frames-per-seg 12]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MC_DIR = os.path.dirname(SCRIPT_DIR)
HB_DIR = os.path.join(MC_DIR, "hisilicon_bench")


def log(m):
    print(m, flush=True)


# ════════════════════════════════════════════════════════════════
# 轨迹（与 26 号逐行等价）
# ════════════════════════════════════════════════════════════════

def rotmat_to_quat(R):
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def slerp(q0, q1, t):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(theta)
    return (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / s


def catmull_rom(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def build_open_path(c2ws, frames_per_seg):
    """开链推进（照 26 号 build_open_path 逐行等价）。"""
    n = len(c2ws)
    centers = c2ws[:, :3, 3].astype(np.float64)
    quats = [rotmat_to_quat(c2ws[i, :3, :3]) for i in range(n)]
    for i in range(1, n):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]
    frames = []
    for i in range(n - 1):
        p0 = centers[i - 1] if i - 1 >= 0 else centers[i]
        p1, p2 = centers[i], centers[i + 1]
        p3 = centers[i + 2] if i + 2 < n else centers[i + 1]
        q1, q2 = quats[i], quats[i + 1]
        for k in range(frames_per_seg):
            t = k / frames_per_seg
            u = t * t * (3 - 2 * t)
            frames.append((catmull_rom(p0, p1, p2, p3, u),
                           quat_to_rotmat(slerp(q1, q2, u)), i))
    frames.append((centers[-1].copy(), quat_to_rotmat(quats[-1]), n - 2))
    return frames


# ════════════════════════════════════════════════════════════════
# 各 arm 的相机（c2w[N,4,4], intr[N,4], base_size, 来源）
# ════════════════════════════════════════════════════════════════

def cams_from_finesplat_json(cam_json):
    """s1_p 的 cameras.json：context.c2w / fxfycxcy / image_size。"""
    with open(cam_json, encoding="utf-8") as f:
        d = json.load(f)
    c2ws = np.asarray(d["context"]["c2w"], dtype=np.float64)
    return (c2ws, np.asarray(d["context"]["fxfycxcy"], dtype=np.float64),
            float(d["image_size"]), os.path.basename(cam_json))


def cams_from_mvp_json(cam_json, repo, cfg_path):
    """72 号口径：cameras_mvp.json 经 render_scene 同款归一化。

    🔴 5K/10K 的 PLY 活在 render_scene 的归一化系，必须用同一变换：
       w2a = inv(_build_avg_camera_frame(c2w_in))
       in_n = w2a @ c2w_in ；平移 × 1/(scene_scale × max|in_n 平移|)
    """
    import torch
    sys.path.insert(0, repo)
    from omegaconf import OmegaConf
    from src.utils.dataset_utils import _build_avg_camera_frame, _w2c_stack_to_c2w

    cfg = OmegaConf.load(cfg_path)
    with open(cam_json, encoding="utf-8") as f:
        frames = json.load(f)["frames"]
    c2w = _w2c_stack_to_c2w(frames)                 # (N,4,4)
    w2a = torch.inverse(_build_avg_camera_frame(c2w))
    in_n = torch.matmul(w2a.unsqueeze(0), c2w).clone()
    scale = 1.0 / (float(cfg.data.get("scene_scale", 1.0))
                   * in_n[:, :3, 3].abs().max())
    in_n[:, :3, 3] *= scale
    ks = np.array([[fr["fx"], fr["fy"], fr["cx"], fr["cy"]] for fr in frames],
                  dtype=np.float64)
    base = float(frames[0]["w"])
    return (in_n.numpy().astype(np.float64), ks, base,
            os.path.basename(cam_json) + "（render_scene 归一化）")


def cams_hisi(case_dir, S):
    """复用 01_render_case.hisi_cameras（勿自己推平移项）。"""
    sys.path.insert(0, HB_DIR)
    from importlib import import_module
    _r = import_module("01_render_case")
    vm, Ks, names, W, H = _r.hisi_cameras(case_dir, S)
    if vm is None:
        return None, None, None, "stage1_cameras.json"
    c2ws = np.stack([np.linalg.inv(m).astype(np.float64) for m in vm])
    ks = np.array([[K[0][0] * W / S, K[1][1] * W / S,
                    K[0][2] * W / S, K[1][2] * W / S] for K in Ks],
                  dtype=np.float64)
    return c2ws, ks, float(W), "stage1_cameras.json"


# ════════════════════════════════════════════════════════════════
# 渲染
# ════════════════════════════════════════════════════════════════

def render_arm(arm, ply, cams, frames_per_seg, S, frames_dir, device):
    import torch
    import imageio.v2 as imageio
    from gsplat import rasterization
    sys.path.insert(0, HB_DIR)
    from importlib import import_module
    load_ply = import_module("01_render_case").load_ply

    if not os.path.exists(ply):
        log(f"  ⚠️  {arm}: 缺 PLY {ply}")
        return 0, 0
    c2ws, ks, base, cam_src = cams
    if c2ws is None:
        log(f"  ⚠️  {arm}: 无相机来源")
        return 0, 0
    sc = S / float(base)
    fx, fy, cx, cy = (float(v) * sc for v in ks[0][:4])
    Kmat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                    dtype=np.float32)

    path = build_open_path(c2ws, frames_per_seg)
    os.makedirs(frames_dir, exist_ok=True)
    for f in os.listdir(frames_dir):
        if f.startswith("frame_") and f.endswith(".png"):
            os.remove(os.path.join(frames_dir, f))

    means, scales, quats, opacities, colors, deg = load_ply(ply)
    M = torch.from_numpy(means).to(device)
    Q = torch.from_numpy(quats).to(device)
    SC = torch.from_numpy(scales).to(device)
    OP = torch.from_numpy(opacities).to(device)
    CO = torch.from_numpy(colors).to(device)
    K = torch.from_numpy(Kmat).to(device)[None]

    n = 0
    with torch.no_grad():
        for idx, (center, R, seg) in enumerate(path):
            R_t = torch.from_numpy(R).float().to(device)
            C_t = torch.from_numpy(center).float().to(device)
            w2c = torch.eye(4, device=device)
            w2c[:3, :3] = R_t.T
            w2c[:3, 3] = -R_t.T @ C_t
            rc, ra, _ = rasterization(
                means=M, quats=Q, scales=SC, opacities=OP, colors=CO,
                viewmats=w2c[None], Ks=K, width=S, height=S,
                sh_degree=deg, render_mode="RGB", packed=False,
            )
            img = rc[0].clamp(0, 1)
            a = ra[0]
            img = (img + (1.0 - a) * 1.0).clamp(0, 1)   # 白底，与主榜口径一致
            arr = (img.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            imageio.imwrite(os.path.join(frames_dir, f"frame_{idx:04d}.png"), arr)
            n += 1
    log(f"  ✅ {arm}: {n} 帧 | gauss={len(means):,} | cam={cam_src}"
        f"（base {base:.0f}² → {S}²）")
    return n, len(path)


def write_video(frames_dir, mp4, fps, crf=20, preset="slow", pingpong=True):
    import imageio.v2 as imageio
    pngs = sorted(f for f in os.listdir(frames_dir)
                  if f.startswith("frame_") and f.endswith(".png"))
    if not pngs:
        return 0
    paths = [os.path.join(frames_dir, p) for p in pngs]
    seq = paths + (list(reversed(paths[:-1])) if pingpong else [])
    writer = imageio.get_writer(
        str(mp4), fps=fps, codec="libx264", quality=None,
        ffmpeg_params=["-crf", str(crf), "-preset", preset],
        ffmpeg_log_level="error", macro_block_size=1,
        output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    try:
        for p in seq:
            writer.append_data(imageio.imread(p))
    finally:
        writer.close()
    return len(seq)


def main():
    ap = argparse.ArgumentParser(description="四臂内插轨迹对比视频")
    ap.add_argument("--case", required=True, help="case 名（如 case1）")
    ap.add_argument("--data-root", required=True, help="海思数据根")
    ap.add_argument("--ply-5k", required=True)
    ap.add_argument("--ply-10k", required=True)
    ap.add_argument("--cams-5k", required=True, help="cameras_mvp.json（5k/10k 共用）")
    ap.add_argument("--repo", required=True, help="2Xplat 仓（归一化要用 dataset_utils）")
    ap.add_argument("--config", required=True, help="exp448 yaml（scene_scale）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=704)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--frames-per-seg", type=int, default=12)
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")

    case_dir = os.path.join(args.data_root, f"{args.case}_nopose_recentered")
    s1p_dir = os.path.join(case_dir, "finesplat", "s1_p", f"000001_{args.case}")
    hisi_ply = os.path.join(case_dir, f"{args.case}_nopose_stage1_recentered.ply")
    s1p_ply = os.path.join(s1p_dir, "point_cloud.ply")
    s1p_cam = os.path.join(s1p_dir, "cameras.json")

    log(f"🚀 [73] {args.case} 四臂内插轨迹对比")
    log(f"  轨迹: 开链 Catmull-Rom + SLERP（与 26 号逐行等价），"
        f"frames_per_seg={args.frames_per_seg}")
    log(f"  size={args.size} fps={args.fps} crf={args.crf}")

    out = args.out
    os.makedirs(out, exist_ok=True)

    # 5k/10k 共用同一归一化（同一 cameras_mvp.json + 同一 yaml）
    log("  🔧 归一化 5k/10k 相机（render_scene 同款）…")
    cams_5k = cams_from_mvp_json(args.cams_5k, args.repo, args.config)

    arms = [
        ("hisi", hisi_ply, cams_hisi(case_dir, args.size)),
        ("s1_p", s1p_ply, cams_from_finesplat_json(s1p_cam)),
        ("5k", args.ply_5k, cams_5k),
        ("10k", args.ply_10k, cams_5k),
    ]

    meta = {"case": args.case, "size": args.size, "fps": args.fps,
            "crf": args.crf, "frames_per_seg": args.frames_per_seg,
            "trajectory": "open-chain Catmull-Rom + SLERP (same as hisilicon_bench/26)",
            "arms": {}}

    for arm, ply, cams in arms:
        fd = os.path.join(out, f"frames_{arm}")
        n, n_path = render_arm(arm, ply, cams, args.frames_per_seg,
                               args.size, fd, dev)
        if n:
            mp4 = os.path.join(out, f"{arm}.mp4")
            nv = write_video(fd, mp4, args.fps, args.crf)
            sz = os.path.getsize(mp4) if os.path.exists(mp4) else 0
            log(f"  🎬 {mp4}  {nv} 帧  {sz/1e6:.2f} MB")
            meta["arms"][arm] = {"frames": n, "traj_frames": n_path,
                                 "mp4": mp4, "bytes": sz,
                                 "ply": ply}
        else:
            meta["arms"][arm] = {"frames": 0, "ply": ply}

    with open(os.path.join(out, "interp_meta.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    log(f"📄 {os.path.join(out, 'interp_meta.json')}")
    log("")
    log("⚠️ 判读提醒：内插帧落在**非输入位置**，高斯若贴输入相机（自重建作弊）"
        "会在这些帧露馅（虚影/空洞/错位）。")
    log("   5k/10k 的 PLY 是 10 视角高斯全叠加，与 hisi/s1_p 单份 PLY 口径不同。")


if __name__ == "__main__":
    main()

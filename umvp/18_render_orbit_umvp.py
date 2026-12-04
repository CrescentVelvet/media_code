#!/usr/bin/env python3
"""UMVP 按输入视角内插渲染的视频（不导 PLY，同一模型实例原地渲染）。

与 16_render_orbit_mvp.py 同构，差异只在模型接口：
  - MVP 用 `sh_degree_opacity` 参数；UMVP 走自己的 `GaussianRenderer`，
    签名是 `(xyz, feature, scale, rotation, opacity, c2w, fxfycxcy, W, H,
    sh_degree, near, far, sh_degree_opacity)`，**直接吃 c2w**（不是 w2c）。
  - UMVP 的 opac 也是视角相关 SH（opacity_degree=2），同样不能导 PLY。

硬约束（与官方实现一致，不是本脚本的假设）：
  - 输入视角数 v 必须能被 group_size*4=16 整除。海思每 case 10 帧，
    按官方 `all_dup` 语义补帧到 16，补帧数写进 orbit.json。
  - 分辨率必须 16 的倍数（本脚本沿用 960x544 letterbox 口径）。

Env vars（前缀 ORBIT_ 避免撞 conda 的 SIZE/FPS）：
  ORBIT_CASE_DIR / ORBIT_OUT_DIR / ORBIT_RENDER_SIZE / ORBIT_FPS / ORBIT_FRAMES_PER_SEG
  ORBIT_PINGPONG / ORBIT_ORDER / ORBIT_NO_VIDEO / ORBIT_NO_FRAMES / ORBIT_CRF
  UMVP_REPO / UMVP_WEIGHT / ORBIT_N_IN
"""
from __future__ import annotations

import argparse
import importlib.util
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
from _orbit_traj import build_path, order_cameras  # noqa: E402

UMVP_REPO = Path(os.environ.get("UMVP_REPO", str(Path.home() / "repos/UMVP")))
WEIGHT = os.environ.get("UMVP_WEIGHT", "/mnt/d/wheel/umvp/umvp_960x540.pt")
RW, RH = 960, 544
PATCH = 16


def load_prep():
    """复用 11_infer_case.py 的 prep_image / normalize_c2w / pick_input_frames。

    必须复用而不是重写：letterbox 的 patch 对齐（`nw = round(nw/PATCH)*PATCH`）
    是踩过坑的（不对齐会在 rearrange 除不尽时崩），且方向约定一处写错就全错。
    """
    spec = importlib.util.spec_from_file_location("u11", HERE / "11_infer_case.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", default=os.environ.get("ORBIT_CASE_DIR", ""))
    ap.add_argument("--frames-json", default=os.environ.get("ORBIT_FRAMES_JSON", ""))
    ap.add_argument("--out-dir", default=os.environ.get("ORBIT_OUT_DIR", ""))
    ap.add_argument("--n-in", type=int, default=int(os.environ.get("ORBIT_N_IN", "16")))
    ap.add_argument("--size", type=int, default=int(os.environ.get("ORBIT_RENDER_SIZE", "448")))
    ap.add_argument("--fps", type=int, default=int(os.environ.get("ORBIT_FPS", "24")))
    ap.add_argument("--frames-per-seg", type=int,
                    default=int(os.environ.get("ORBIT_FRAMES_PER_SEG", "12")))
    ap.add_argument("--pingpong", type=int, default=int(os.environ.get("ORBIT_PINGPONG", "1")))
    ap.add_argument("--order", default=os.environ.get("ORBIT_ORDER", "pca"),
                    choices=["pca", "time"])
    ap.add_argument("--prep", default=os.environ.get("ORBIT_PREP", "letterbox"),
                    choices=["letterbox", "stretch"])
    ap.add_argument("--no-video", type=int, default=int(os.environ.get("ORBIT_NO_VIDEO", "0")))
    ap.add_argument("--no-frames", type=int, default=int(os.environ.get("ORBIT_NO_FRAMES", "0")))
    ap.add_argument("--crf", default=os.environ.get("ORBIT_CRF", "20"))
    ap.add_argument("--repo", default=str(UMVP_REPO))
    ap.add_argument("--ckpt", default=WEIGHT)
    ap.add_argument("--config", default="configs/inference.yaml")
    a = ap.parse_args()

    if not a.case_dir:
        sys.exit("❌ 需要 --case-dir")
    case_dir = Path(a.case_dir)
    case = case_dir.name
    frames_json = Path(a.frames_json) if a.frames_json else \
        Path(f"/home/velvet/output/umvp_results/prepared/{case}.json")
    out_dir = Path(a.out_dir) if a.out_dir else (case_dir / "umvp" / "orbit")

    u11 = load_prep()
    repo = Path(a.repo).expanduser().resolve()
    print(f"🚀 [18] UMVP 内插渲染 {case}")
    print(f"  🏋️  {Path(a.ckpt).name}  📁 {repo}")

    model, cfg = u11.build_model(repo, repo / a.config, Path(a.ckpt), False)
    group = cfg.model.get("group_size", 4)

    # ---- 输入帧（含补帧，官方 all_dup 语义）----
    blob = json.loads(frames_json.read_text(encoding="utf-8"))
    frames = blob["frames"]
    n_avail = len(frames)
    in_idx, pad, n_used = u11.pick_input_frames(n_avail, a.n_in, group)
    print(f"  📌 输入 {n_used} 视角（真实 {n_avail} + 补 {pad}）")

    from PIL import Image
    imgs, intrs, c2ws, bounds = [], [], [], []
    for i in sorted(set(in_idx)):
        f = frames[i]
        arr = np.array(Image.open(case_dir / f["file_path"]).convert("RGB"))
        t, k, bd = u11.prep_image(arr, f["fx"], f["fy"], f["cx"], f["cy"], a.prep)
        imgs.append(t)
        intrs.append(k)
        bounds.append(bd)
        c2ws.append(np.asarray(f["w2c"], dtype=np.float64).copy())  # 字段名 w2c，值是 c2w
    uniq = len(imgs)
    if pad:
        imgs += [imgs[-1].clone() for _ in range(pad)]
        intrs += [intrs[-1]] * pad
        c2ws += [c2ws[-1].copy() for _ in range(pad)]
        bounds += [bounds[-1]] * pad

    I = torch.stack(imgs)
    KI = torch.tensor(intrs, dtype=torch.float32)
    CI = torch.from_numpy(np.stack(c2ws)).float()
    # normalize_c2w 需要 (i_c2w, t_c2w)；这里没有目标视角，传同一份做占位
    i_c2w, _ = u11.normalize_c2w(CI, CI.clone())

    inp = {"image": I.unsqueeze(0).cuda(), "fxfycxcy": KI.unsqueeze(0).cuda(),
           "c2w": i_c2w.unsqueeze(0).cuda()}
    tgt = {"image": I[:1].unsqueeze(0).cuda(), "fxfycxcy": KI[:1].unsqueeze(0).cuda(),
           "c2w": i_c2w[:1].unsqueeze(0).cuda(),
           "index": torch.zeros(1, 1, 1, dtype=torch.long).cuda()}

    print(f"  📐 {RW}x{RH}（{a.prep}）")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        gauss = model.predict_gaussians(inp["image"], inp["fxfycxcy"], inp["c2w"])
    print(f"  🏋️  {gauss['xyz'].shape[1]:,} 高斯，opacity_degree="
          f"{cfg.model.gaussians.opacity_degree}")

    # ---- 轨迹（UMVP 归一化坐标）----
    # **只用唯一的 10 个真实相机建轨迹**，不用补帧出来的 6 个副本：
    #   · 补帧是 all_dup 语义，位置与最后一帧完全相同，放进 PCA 排序会把链
    #     压出 6 个重复点，段数变 15，帧数 360 ≠ 其他方法 216，四宫格不同步。
    #   · 高斯仍然来自 16 视角前向（模型要求），只是轨迹不走重复点。
    c2w_all = i_c2w.cpu().numpy().astype(np.float64)
    c2w_np = c2w_all[:uniq]
    order, _ = order_cameras(c2w_np, a.order)
    dirs = c2w_np[:, :3, 2]
    C = c2w_np[:, :3, 3]
    # 注视点 = 各相机光轴的最小二乘交点（退化时退回高斯质心）
    A = np.eye(3) * len(C) - dirs.T @ dirs
    b = np.zeros(3)
    for i in range(len(C)):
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
    from model.umvp import GaussianRenderer
    gc = cfg.model.gaussians
    dev = "cuda"
    # 内参换算必须按**内容区**，不能按整个 960x544 画布：
    # letterbox 把 544x544 内容居中放进 960 宽画布（左右各 208px 灰条）。
    # 若要渲染 704² 方图，应把内容区放大到 704 填满——即用 s = size/内容宽，
    # 并把 cx 先减掉左 padding。按画布宽 960 换算会把内容压成 704*544/960=399px
    # 宽，横向压扁 57%，实测 PSNR 从 27 掉到 10.9 dB（本仓库踩过）。
    bd = bounds[0]
    pad_l, pad_r = int(bd[0]), int(bd[1])
    content_w = pad_r - pad_l
    k0 = np.asarray(intrs[0], dtype=np.float64)
    if a.prep == "letterbox":
        s = a.size / float(content_w)
        K = np.array([[k0[0] * s, 0, (k0[2] - pad_l) * s],
                      [0, k0[1] * s, k0[3] * s],
                      [0, 0, 1]], dtype=np.float64)
        print(f"  📐 内容区 {content_w}x{RH}（左右各 pad {pad_l}/{RW - pad_r}），"
              f"按内容区放大到 {a.size}²")
    else:
        # stretch：内容填满画布，按画布宽高分别缩放即精确逆变换
        K = np.array([[k0[0] * a.size / RW, 0, k0[2] * a.size / RW],
                      [0, k0[1] * a.size / RH, k0[3] * a.size / RH],
                      [0, 0, 1]], dtype=np.float64)

    xyz = gauss["xyz"].float()
    feat = gauss["feature"].float()
    scale = gauss["scale"].float()
    rot = gauss["rotation"].float()
    opac = gauss["opacity"].float()
    BG = 1.0

    tiles, covs = [], []
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        for i, (Cc, R, seg, u) in enumerate(path):
            c2w_i = torch.eye(4, device=dev)
            c2w_i[:3, :3] = torch.from_numpy(R).float().to(dev)
            c2w_i[:3, 3] = torch.from_numpy(Cc).float().to(dev)
            fxfycxcy = torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                                    dtype=torch.float32, device=dev)
            # GaussianRenderer 是 autograd.Function，render 是 staticmethod；
            # 签名吃 c2w（内部自己求逆），内参是 fxfycxcy 四元组。
            rgb = GaussianRenderer.render(
                xyz, feat, scale, rot, opac,
                c2w_i.unsqueeze(0).unsqueeze(0), fxfycxcy.unsqueeze(0).unsqueeze(0),
                a.size, a.size,
                gc.sh_degree, gc.near_plane, gc.far_plane, gc.opacity_degree)
            r = rgb[0, 0].clamp(0, 1)  # (H,W,3)，已由 renderer 用白底合成
            tiles.append(r.mul(255).byte().cpu().numpy())
            covs.append(1.0)  # renderer 不返回 alpha，覆盖率另行统计
            if (i + 1) % 24 == 0 or i + 1 == len(path):
                print(f"      帧 {i + 1}/{len(path)}")

    if not a.no_frames:
        (out_dir / "frames").mkdir(parents=True, exist_ok=True)
        for f in (out_dir / "frames").glob("frame_*.png"):
            f.unlink()
        from PIL import Image as I2
        for i, rgb in enumerate(tiles):
            I2.fromarray(rgb).save(out_dir / "frames" / f"frame_{i:04d}.png")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    mp4 = out_dir / "orbit.mp4"
    if not a.no_video:
        from shutil import which
        exe = which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()
        proc = subprocess.Popen(
            [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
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
        "case": case, "model": "umvp", "ckpt": str(a.ckpt),
        "n_gaussians": int(xyz.shape[1]), "n_in": int(I.shape[0]),
        "n_unique_in": uniq, "n_pad": int(pad), "prep": a.prep,
        "sh_degree": gc.sh_degree, "opacity_degree": gc.opacity_degree,
        "group_size": group, "input_size": [RW, RH], "render_size": a.size,
        "fps": a.fps, "n_frames": len(path), "frames_per_seg": a.frames_per_seg,
        "pingpong": bool(a.pingpong), "order": a.order,
        "camera_order": [int(x) for x in order], "target": [float(x) for x in target],
        "n_frames_source": "trajectory 只用唯一 %d 个真实相机（补帧副本不进轨迹）" % uniq,
        "intrinsics": K.tolist(),
        "note": "UMVP 不导 PLY：opacity 是视角相关 SH；10 帧按官方 all_dup 补到 16",
    }
    with open(out_dir / "orbit.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  📄 {out_dir / 'orbit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

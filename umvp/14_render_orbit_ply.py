#!/usr/bin/env python3
"""按输入视角内插渲染一段环绕视频（PLY 类：海思竞品 / FineSplat Stage-1）。

为什么只在「观测弧内」内插，而不是绕 360°：
  海思每 case 10 个输入视角，实测方位覆盖只有 211° 左右（case10=211.6°、
  case20=216.9°），背面有 143~148° 是没有任何观测的空洞。绕整圈的话视频里
  会有小半段纯糊/空洞，做对比会误导「方法很差」。所以轨迹严格落在
  10 个相机自己的方位弧内，走一趟再倒放回来（ping-pong），首尾自然衔接。

轨迹构造（与 finesplat/07_render_path.py 同一套数学）：
  1. 按方位角排序输入相机 → 得到沿弧的链（原始顺序是按拍摄时序，不是方位
     顺序，直接连会来回穿越主体）。
  2. 相邻相机之间用 Catmull-Rom 插位置（过每个控制点、C¹ 连续），
     朝向用四元数 SLERP。
  3. 每段 smoothstep 缓动，段两端速度为 0，避免镜头到点急停。

产出：
  <OUT_DIR>/frames/frame_0000.png ...
  <OUT_DIR>/orbit.mp4
  <OUT_DIR>/orbit.json      轨迹、内参、逐帧相机与覆盖率
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

D_FLIP = np.diag([1.0, -1.0, -1.0])


# ── PLY 读取 ──────────────────────────────────────────────────────
def load_ply(path: str):
    """读 3DGS PLY。f_dc/f_rest 存**原始 SH 系数**（不做 0.5+C0*x）。

    与 hisilicon_bench/01_render_case.py 同口径（已复现 FineSplat 官方 28.095 dB）。
    """
    from plyfile import PlyData

    v = PlyData.read(path)["vertex"]
    n = v.count
    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1)).astype(np.float32)
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12
    with np.errstate(over="ignore"):
        opac = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))

    n_rest = len([k for k in v.properties if k.name.startswith("f_rest_")])
    n_coef = n_rest // 3
    deg = int(round((n_coef + 1) ** 0.5)) - 1
    colors = np.zeros((n, (deg + 1) ** 2, 3), dtype=np.float32)
    colors[:, 0, :] = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
    if n_rest:
        rest = np.stack([v[f"f_rest_{i}"] for i in range(n_rest)], axis=1).astype(np.float32)
        for ch in range(3):
            colors[:, 1:, ch] = rest[:, ch * n_coef:(ch + 1) * n_coef]
    return means, scales, quats, opac, colors, deg


# ── 相机读取 ──────────────────────────────────────────────────────
def hisi_cameras(case_dir: str):
    """海思：stage1_cameras.json 的 rotation3x3/position → c2w（OpenCV）。"""
    p = glob.glob(os.path.join(case_dir, "*_stage1_cameras.json"))
    if not p:
        sys.exit(f"❌ 未找到 stage1_cameras.json: {case_dir}")
    with open(p[0], encoding="utf-8") as f:
        sc = json.load(f)
    W, H = sc["imageWidth"], sc["imageHeight"]
    c2ws, Ks, names = [], [], []
    for i, view in enumerate(sc["views"]):
        R = np.asarray(view["rotation3x3"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(view["position"], dtype=np.float64)
        w2c = np.eye(4)
        w2c[:3, :3] = D_FLIP @ R.T @ D_FLIP
        w2c[:3, 3] = -(D_FLIP @ R.T) @ t
        c2ws.append(np.linalg.inv(w2c))
        Ks.append([view["fx"], view["fy"], view["cx"], view["cy"]])
        names.append(f"view_{i:02d}_source_{view['sourceIndex']:03d}.png")
    return np.stack(c2ws), np.asarray(Ks), names, W, H


def fs_cameras(case_dir: str, pose_tag: str = "s1_p"):
    """FineSplat：context.c2w（OpenCV，场景归一化尺度），image_size 为内参基准。"""
    sub = glob.glob(os.path.join(case_dir, "finesplat", pose_tag, "*", "cameras.json"))
    if not sub:
        sys.exit(f"❌ 未找到 FineSplat cameras.json: {case_dir}/finesplat/{pose_tag}")
    with open(sub[0], encoding="utf-8") as f:
        d = json.load(f)
    base = int(d["image_size"])
    c2ws = np.asarray(d["context"]["c2w"], dtype=np.float64)
    Ks = np.asarray(d["context"]["fxfycxcy"], dtype=np.float64)
    names = sorted(os.path.basename(p)
                   for p in glob.glob(os.path.join(case_dir, "images", "view_*.png")))
    return c2ws, Ks, names, base, base


# ── 位姿插值：统一走 _orbit_traj（与 MVP/UMVP 渲染器逐字节一致）──
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _orbit_traj import (  # noqa: E402
    build_path, order_cameras, rotmat_to_quat, quat_to_rotmat, slerp, catmull_rom,
)


# ── 渲染与编码 ────────────────────────────────────────────────────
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
    ap.add_argument("--model", default=os.environ.get("ORBIT_MODEL", "hisi"),
                    choices=["hisi", "fs_s1_p"])
    ap.add_argument("--out-dir", default=os.environ.get("ORBIT_OUT_DIR", ""))
    ap.add_argument("--size", type=int, default=int(os.environ.get("ORBIT_RENDER_SIZE", "448")))
    ap.add_argument("--fps", type=int, default=int(os.environ.get("ORBIT_FPS", "24")))
    ap.add_argument("--frames-per-seg", type=int,
                    default=int(os.environ.get("ORBIT_FRAMES_PER_SEG", "12")))
    ap.add_argument("--pingpong", type=int, default=int(os.environ.get("ORBIT_PINGPONG", "1")))
    ap.add_argument("--order", default=os.environ.get("ORBIT_ORDER", "pca"),
                    choices=["pca", "time"],
                    help="pca=按位置主轴排序（默认）；time=按拍摄时序")
    ap.add_argument("--bg", type=float, default=float(os.environ.get("ORBIT_BG", "1.0")))
    ap.add_argument("--no-video", type=int, default=int(os.environ.get("ORBIT_NO_VIDEO", "0")))
    ap.add_argument("--no-frames", type=int, default=int(os.environ.get("ORBIT_NO_FRAMES", "0")))
    ap.add_argument("--crf", default=os.environ.get("ORBIT_CRF", "20"))
    a = ap.parse_args()

    if not a.case_dir:
        sys.exit("❌ 需要 --case-dir")
    case_dir = Path(a.case_dir)
    case = case_dir.name

    # ---- 源数据 ----
    if a.model == "hisi":
        cands = [case_dir / f"{case.removesuffix('_recentered')}_stage1_recentered.ply",
                 case_dir / f"{case}_stage1_recentered.ply"]
        ply = next((p for p in cands if p.is_file()), None)
        if ply is None:
            sys.exit(f"❌ 海思 PLY 不存在: {cands[0]}")
        c2ws, Ks, names, W, H = hisi_cameras(str(case_dir))
        tag = "hisi"
    else:
        ply = case_dir / "finesplat" / "ply" / f"{case}_s1_p.ply"
        if not ply.is_file():
            sys.exit(f"❌ FineSplat PLY 不存在: {ply}")
        c2ws, Ks, names, W, H = fs_cameras(str(case_dir), "s1_p")
        tag = "fs_s1_p"

    out_dir = Path(a.out_dir) if a.out_dir else (case_dir / tag / "orbit")
    frames_dir = out_dir / "frames"
    if not a.no_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)
        for f in frames_dir.glob("frame_*.png"):
            f.unlink()
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"🚀 [14] {case} | {tag}")
    print(f"  📦 {ply}")
    means, scales, quats, opac, colors, deg = load_ply(str(ply))
    print(f"  🏋️  {len(means):,} 高斯，SH deg={deg}，{W}x{H}")

    # ---- 轨迹 ----
    order, axis = order_cameras(c2ws, a.order)
    path = build_path(c2ws, order, a.frames_per_seg, bool(a.pingpong))
    C0 = c2ws[:, :3, 3]
    print(f"  🧭 相机链顺序 {order.tolist()}（{a.order}），"
          f"基线 {np.linalg.norm(C0.max(0) - C0.min(0)):.2f} m")
    print(f"  🎬 {len(path)} 帧 @ {a.fps} fps"
          f"（每段 {a.frames_per_seg}，pingpong={bool(a.pingpong)}）")

    # ---- 渲染 ----
    import torch
    from gsplat import rasterization

    dev = "cuda"
    s = a.size / float(W)
    k0 = Ks[0]
    K = np.array([[k0[0] * s, 0, k0[2] * s],
                  [0, k0[1] * s, k0[3] * s], [0, 0, 1]], dtype=np.float64)
    Kt = torch.from_numpy(K).float().to(dev)[None]
    bg = torch.full((3,), a.bg, device=dev)
    G = dict(means=torch.from_numpy(means).to(dev),
             quats=torch.from_numpy(quats).to(dev),
             scales=torch.from_numpy(scales).to(dev),
             opac=torch.from_numpy(opac).to(dev),
             sh=torch.from_numpy(colors).to(dev))

    tiles, covs = [], []
    with torch.no_grad():
        for i, (C, R, seg, u) in enumerate(path):
            c2w = np.eye(4)
            c2w[:3, :3] = R
            c2w[:3, 3] = C
            w2c = torch.from_numpy(np.linalg.inv(c2w)).float().to(dev)[None]
            img, alpha, _ = rasterization(
                G["means"], G["quats"], G["scales"], G["opac"], G["sh"],
                w2c, Kt, a.size, a.size, sh_degree=deg, packed=False,
                backgrounds=bg[None], render_mode="RGB")
            rgb = img[0].clamp(0, 1).mul(255).byte().cpu().numpy()
            tiles.append(rgb)
            covs.append(float((alpha[0, ..., 0] >= 0.5).float().mean()))
            if (i + 1) % 24 == 0 or i + 1 == len(path):
                print(f"      帧 {i + 1}/{len(path)}  覆盖率 {covs[-1]:.3f}")
    del G
    torch.cuda.empty_cache()

    if not a.no_frames:
        from PIL import Image
        for i, rgb in enumerate(tiles):
            Image.fromarray(rgb).save(frames_dir / f"frame_{i:04d}.png")

    mp4 = out_dir / "orbit.mp4"
    if not a.no_video:
        proc = subprocess.Popen(
            [ffmpeg_exe(), "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{a.size}x{a.size}", "-r", str(a.fps), "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf),
             "-movflags", "+faststart", str(mp4)],
            stdin=subprocess.PIPE)
        for rgb in tiles:
            proc.stdin.write(rgb.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            sys.exit("❌ ffmpeg 编码失败")
        print(f"  🎉 {mp4}（{mp4.stat().st_size / 1e6:.2f} MB）")

    meta = {
        "case": case, "model": tag, "ply": str(ply), "n_gaussians": int(len(means)),
        "sh_degree": deg, "image_size": [W, H], "render_size": a.size, "fps": a.fps,
        "n_frames": len(path), "frames_per_seg": a.frames_per_seg,
        "pingpong": bool(a.pingpong), "bg": a.bg, "order": a.order,
        "camera_order": [int(x) for x in order],
        "baseline_m": float(np.linalg.norm(c2ws[:, :3, 3].max(0) - c2ws[:, :3, 3].min(0))),
        "trajectory": [{"center": [float(x) for x in C], "seg": int(seg),
                        "u": float(u), "coverage": covs[i]}
                       for i, (C, _, seg, u) in enumerate(path)],
        "coverage_mean": float(np.mean(covs)),
        "coverage_min": float(np.min(covs)),
        "intrinsics": K.tolist(),
    }
    with open(out_dir / "orbit.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  📄 {out_dir / 'orbit.json'}（覆盖率 mean={meta['coverage_mean']:.3f} "
          f"min={meta['coverage_min']:.3f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

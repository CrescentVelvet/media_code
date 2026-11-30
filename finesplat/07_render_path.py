"""沿输入相机轨迹内插渲染：PLY + cameras.json → 一段环绕视频。

为什么能直接拿官方模块拼：`src/utils/ply_io.py` 头注释写明 PLY 与 `cameras.json` 同处
**归一化场景坐标系**（gaussians 存的就是归一化后的位置/尺度），所以这里不需要任何
Sim(3)/尺度换算——`gaussians_from_ply` 读回的 GaussianField 与 cameras.json 的 c2w
天然同帧，`GaussianRenderer.render` 就是训练/评测里那一个光栅化调用。

相机路径：把 context 相机串成**闭环**，位置用 Catmull-Rom（C¹ 连续，过每个控制点），
朝向在同一段 t 上做 SLERP。不做 squad/样条旋转——段与段之间朝向速度会有拐点，
但过点准确、不会出现插值旋转漂到镜头外，视觉上足够；真要 C¹ 旋转得引入 squad。

用法：
    python 07_render_path.py --ply <point_cloud.ply> --cameras <cameras.json> --out <dir> \
        --frames-per-seg 24 --size 448

产出：
    <out>/frames/frame_0000.png ...   逐帧
    <out>/orbit.mp4                   H.264 / yuv420p，可直接嵌 PPT
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

import imageio.v2 as imageio
import imageio_ffmpeg


def _import_official(repo: str):
    """官方仓必须在 sys.path 上；不在就报一条能照做的错。"""
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        from src.model.gaussians import GaussianRenderer
        from src.model.sh_eval import _spherical_harmonics
        from src.utils.ply_io import gaussians_from_ply
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"需要官方仓在 sys.path 上（当前 FINESPLAT_REPO={repo!r}）："
            "设置 FINESPLAT_REPO=<官方仓根> 或 --repo"
        ) from exc
    return GaussianRenderer, _spherical_harmonics, gaussians_from_ply


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """四元数球面插值（wxyz），走短弧。"""
    d = float(np.dot(q0, q1))
    if d < 0:  # 同一旋转有两个符号，取短弧
        q1, d = -q1, -d
    if d > 0.9995:  # 太近时退化到线性插值，避免除零
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(d)
    s = math.sin(theta)
    return (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / s


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """3×3 旋转矩阵 → 单位四元数 (w,x,y,z)。"""
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s]
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s]
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s]
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def catmull_rom(p0, p1, p2, p3, t):
    """均匀 Catmull-Rom：过 p1→p2，靠 p0/p3 定切线。"""
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def build_path(c2ws: np.ndarray, frames_per_seg: int, easing: bool):
    """闭环相机路径 → 每帧的 (center, R, 段号)。"""
    n = len(c2ws)
    centers = c2ws[:, :3, 3].astype(np.float64)
    quats = [rotmat_to_quat(c2ws[i, :3, :3]) for i in range(n)]
    for i in range(n):  # 统一到同一半球，避免相邻段各自走长弧
        if i and np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]

    frames = []
    for i in range(n):
        p0, p1, p2, p3 = (centers[(i - 1) % n], centers[i],
                          centers[(i + 1) % n], centers[(i + 2) % n])
        q1, q2 = quats[i], quats[(i + 1) % n]
        for k in range(frames_per_seg):
            t = k / frames_per_seg
            u = t * t * (3 - 2 * t) if easing else t  # smoothstep：段两端速度为 0
            frames.append((catmull_rom(p0, p1, p2, p3, u), quat_to_rotmat(slerp(q1, q2, u)), i))
    return frames


def write_video(frames_dir: Path, mp4: Path, fps: int, bitrate: str = "8M") -> None:
    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        sys.exit("❌ 没有帧可写")
    writer = imageio.get_writer(
        str(mp4), fps=fps, codec="libx264", quality=None, bitrate=bitrate,
        ffmpeg_log_level="error", macro_block_size=1,  # 尺寸已是偶数，别让 imageio 再缩
        output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    try:
        for p in pngs:
            writer.append_data(imageio.imread(p))
    finally:
        writer.close()
    print(f"   ffmpeg: {imageio_ffmpeg.get_ffmpeg_exe()}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True, help="02 导出的 point_cloud.ply")
    ap.add_argument("--cameras", required=True, help="同目录 cameras.json")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--frames-per-seg", type=int, default=24, help="每段（相邻 context 之间）帧数")
    ap.add_argument("--size", type=int, default=448, help="渲染边长；224 是模型训练分辨率，放大只提高采样")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--bitrate", default="8M",
                    help="H.264 码率；PPT 内嵌批量用小码率（2M）即可，8M 是单段精看用")
    ap.add_argument("--sh-degree", type=int, default=1)
    ap.add_argument("--repo", default=os.environ.get("FINESPLAT_REPO", ""))
    args = ap.parse_args()

    GaussianRenderer, _spherical_harmonics, gaussians_from_ply = _import_official(args.repo)
    if not torch.cuda.is_available():
        sys.exit("❌ 需要 CUDA（gsplat 光栅化）")
    dev = "cuda"

    out = Path(args.out)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for f in frames_dir.glob("frame_*.png"):  # 重跑避免旧帧和新参数混在一起
        f.unlink()

    cam = json.loads(Path(args.cameras).read_text(encoding="utf-8"))
    c2ws = np.asarray(cam["context"]["c2w"], dtype=np.float64)
    intr = np.asarray(cam["context"]["fxfycxcy"], dtype=np.float64)
    if len(c2ws) < 2:
        sys.exit(f"❌ 至少要 2 个 context 相机才能插值，cameras.json 里只有 {len(c2ws)} 个")
    size0 = float(cam["image_size"])

    g = gaussians_from_ply(args.ply, device=dev)
    n_gauss = g.xyz.shape[1]
    print(f"🚀 [07] 相机轨迹内插渲染")
    print(f"  📁 PLY     : {args.ply}（{n_gauss:,} 高斯）")
    print(f"  🎥 相机    : {len(c2ws)} 个 context，闭环 {len(c2ws)} 段 × {args.frames_per_seg} 帧")
    print(f"  📐 分辨率  : {args.size}²（模型拟合在 {size0:.0f}²，内参按比例放大）")
    print(f"  💾 输出    : {out}")

    scale = args.size / size0
    fx, fy, cx, cy = (float(v) for v in intr[0])  # numpy 标量直接进 torch.tensor 会变 float64
    test_intr = torch.tensor([fx * scale, fy * scale, cx * scale, cy * scale],
                             dtype=torch.float32, device=dev)

    path = build_path(c2ws, args.frames_per_seg, easing=True)
    total = len(path)
    step = max(total // 20, 1)
    with torch.no_grad():
        for idx, (center, R, seg) in enumerate(path):
            c2w = torch.eye(4, device=dev)
            c2w[:3, :3] = torch.from_numpy(R).float().to(dev)
            c2w[:3, 3] = torch.from_numpy(center).float().to(dev)
            img = GaussianRenderer.render(
                g.xyz[0], g.feature[0], g.scale[0], g.rotation[0],
                # opacity_degree=0：官方按 (N, D, 1) 传入、在 render 里 sigmoid 后 squeeze，
                # 而 PLY 存的是 C0 * coeff、读回又除掉 C0，所以必须走同一个 SH 求值才等价
                _spherical_harmonics(
                    0, (g.xyz[0] - c2w[:3, 3][None, :])[None], g.opacity[0][None],
                )[0],
                c2w, test_intr, args.size, args.size, args.sh_degree,
                near_plane=0.01, far_plane=1e6, render_mode="RGB",
            )[0].clamp(0, 1)
            arr = (img.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            imageio.imwrite(frames_dir / f"frame_{idx:04d}.png", arr)
            if idx % step == 0:
                print(f"  🖼️ {idx + 1}/{total}  seg={seg}  C=({center[0]:+.2f},{center[1]:+.2f},{center[2]:+.2f})")

    write_video(frames_dir, out / "orbit.mp4", args.fps, args.bitrate)
    mb = (out / "orbit.mp4").stat().st_size / 1e6
    print(f"🎉 Done: {out / 'orbit.mp4'}（{total} 帧 @ {args.fps} fps，{mb:.1f} MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

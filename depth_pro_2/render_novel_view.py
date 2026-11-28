#!/usr/bin/env python3
"""Render the four fusion arms from a NOVEL camera (no input frame occupies it).

Self-view rendering is an identity trap: arm A stores ten shells, each ~0.4 m in
front of its own camera, so from that camera it reproduces every input photo and
looks aligned. Rotating around the subject's vertical axis and pulling back
exposes the shells as separate copies while a metrically consistent cloud stays
one object.

Env vars: CASE_DIR, OUT_DIR (<CASE_DIR>/depth_pro_2), PLY_DIR, DEG (default 25),
NOVEL_SRC_FRAME (default 5), SUBJECT_RADIUS_M (default 1.0).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_geometry import render_splat  # noqa: E402

ARMS = [("A 原始+拼接", "depth_pro_2_baseline_concat.ply"),
        ("B 逐帧λ+拼接", "depth_pro_2_scaled_concat.ply"),
        ("B2 支持滤波", "depth_pro_2.ply"),
        ("C TSDF", "depth_pro_2_tsdf.ply")]
FONT_CANDIDATES = ["/mnt/c/Windows/Fonts/msyhbd.ttc", "/mnt/c/Windows/Fonts/msyh.ttc",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def font(size):
    for p in FONT_CANDIDATES:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load(p):
    v = PlyData.read(str(p))["vertex"]
    return (np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32),
            np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8))


def rot_axis(axis, deg):
    a = np.deg2rad(deg)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) * np.cos(a) + np.sin(a) * K + (1 - np.cos(a)) * np.outer(axis, axis)


def main():
    case_dir = Path(os.environ["CASE_DIR"])
    out = Path(os.environ.get("OUT_DIR", str(case_dir / "depth_pro_2")))
    ply_dir = Path(os.environ.get("PLY_DIR", str(case_dir / "depth_pro_2_pointcloud")))
    novel_dir = out / "novel_view"
    novel_dir.mkdir(parents=True, exist_ok=True)
    deg = float(os.environ.get("DEG", "25"))
    src = int(os.environ.get("NOVEL_SRC_FRAME", "5"))
    radius = float(os.environ.get("SUBJECT_RADIUS_M", "1.0"))

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    h, w = frames[0]["height"], frames[0]["width"]
    K = np.asarray(frames[0]["K"])

    # recentered samples define the world origin at the subject (stage1 bounds
    # centerX/Y/Z = 0), so the origin is the rotation centre. The metric cloud is
    # only used to gather the subject points that must fit in frame.
    centre = np.zeros(3, dtype=np.float64)
    world_b, _ = load(ply_dir / "depth_pro_2_scaled_concat.ply")
    pw = world_b[np.linalg.norm(world_b, axis=1) < radius * 1.5]
    if len(pw) < 1000:  # fall back to whatever sits in front of frame 0
        c0 = np.asarray(frames[0]["c2w"])
        cam0 = (world_b - c0[:3, 3]) @ c0[:3, :3]
        near = cam0[(cam0[:, 2] > 0.5) & (cam0[:, 2] < 6.0)]
        pw = near[:200_000] + c0[:3, 3]
    subject = pw
    print(f"🎯 subject points within {radius * 1.5:.1f} m of origin: {len(subject)}")

    ups = np.stack([np.asarray(f["c2w"])[:3, 1] for f in frames])
    up = ups.mean(0)
    up /= np.linalg.norm(up)
    print(f"🧭 world up {np.round(up, 3)} (frame spread {float(ups.std(0).max()):.4f})")

    cs = np.asarray(frames[src]["c2w"])
    Rz = rot_axis(up, deg)
    R_new = Rz @ cs[:3, :3]
    C_new = centre + Rz @ (cs[:3, 3] - centre)
    # pull back along the optical axis until the subject fills ~80% of the frame
    fill = 0.0
    for _ in range(12):
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = R_new, C_new
        cam = (subject - C_new) @ R_new
        z = cam[:, 2]
        if (z <= 0.05).any():
            C_new = C_new - 0.2 * R_new[:, 2]
            continue
        u = K[0, 0] * cam[:, 0] / z + K[0, 2]
        v = K[1, 1] * cam[:, 1] / z + K[1, 2]
        fill = max((v.max() - v.min()) / h, (u.max() - u.min()) / w)
        if fill > 0.82:
            C_new = C_new - 0.15 * R_new[:, 2]
        else:
            break
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = R_new, C_new
    fr_novel = {"K": K.tolist(), "c2w": c2w.tolist(), "w2c": np.linalg.inv(c2w).tolist(),
                "width": w, "height": h}
    print(f"📷 novel camera {np.round(C_new, 3)} m, dist to subject "
          f"{float(np.linalg.norm(C_new - centre)):.2f} m, fill={fill:.2f}")

    S = 300
    cells = []
    for title, fn in ARMS:
        xyz, col = load(ply_dir / fn)
        img, dep, cov = render_splat(xyz, col, fr_novel, (h, w))
        Image.fromarray(img).save(novel_dir / f"novel_{fn.replace('.ply', '')}.png")
        zmed = float(np.median(dep[np.isfinite(dep)])) if np.isfinite(dep).any() else float("nan")
        cells.append((title, img, zmed, cov, len(xyz)))
        print(f"  {title:14s} pts={len(xyz):>9d} cov={cov:.3f} z_med={zmed:.2f}m")

    cw = 12 + 4 * (S + 10)
    canvas = Image.new("RGB", (cw, S + 78), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    ft, fs = font(18), font(13)
    d.text((12, 6), f"{manifest.get('scene', case_dir.name)}：新机位（绕竖直轴 {deg:+.0f}°，"
                    f"十帧都没有的视角）", font=ft, fill=(8, 31, 92))
    for i, (title, img, zmed, cov, npts) in enumerate(cells):
        x = 12 + i * (S + 10)
        canvas.paste(Image.fromarray(img).resize((S, S), Image.LANCZOS), (x, 30))
        d.rectangle([x, 30, x + S - 1, 30 + S - 1], outline=(212, 215, 224))
        d.text((x + 2, 30 + S + 2), title, font=fs, fill=(32, 52, 107))
        d.text((x + 2, 30 + S + 20), f"{npts / 1e6:.2f}M 点 · z {zmed:.2f} m · 覆盖 {cov * 100:.0f}%",
               font=fs, fill=(115, 127, 161))
    dst = novel_dir / "arms_novel_view.png"
    canvas.save(dst)
    print(f"🎉 saved {dst}")


if __name__ == "__main__":
    main()

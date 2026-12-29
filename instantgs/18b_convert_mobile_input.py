#!/usr/bin/env python3
"""把端侧 InstantGS 的 igs_mobile_input.bin 转成 COLMAP 场景，供 PC 官方 InstantGS 同输入对照。

文件格式（instantgs_mobile.cpp DumpInput）：
  8B magic "IGSINP01"，3×int32 n,m,W，
  每相机 16 float c2w + 9 float K + 2 float width,height，
  n 张 W×W×3 uint8 RGB，
  m×3 float landmarks。
官方 InstantGS 光栅器假定主点居中，因此写 COLMAP 内参时用 fx/fy 和 W/2，点颜色由多视角投影采样。
"""
import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np

import importlib
hybrid = importlib.import_module("10_hybrid_prepare")


def sample_point_colors(xyz, cams, imgs, w):
    rgb = np.zeros((len(xyz), 3), np.float64)
    cnt = np.zeros(len(xyz), np.float64)
    for cam, img in zip(cams, imgs):
        m = np.asarray(cam["c2w"], np.float64).reshape(4, 4)
        k = np.asarray(cam["K"], np.float64).reshape(3, 3)
        rot = m[:3, :3]
        t = m[:3, 3]
        c = (xyz - t) @ rot  # c2w: [right, down, forward] columns
        z = c[:, 2]
        ok = z > 0.02
        if not np.any(ok):
            continue
        cc = c[ok]
        uv = cc[:, :2] / cc[:, 2:3]
        u = uv[:, 0] * k[0, 0] + k[0, 2]
        v = uv[:, 1] * k[1, 1] + k[1, 2]
        inb = (u >= 0) & (u < w) & (v >= 0) & (v < w)
        idx = np.flatnonzero(ok)[inb]
        uu = np.clip(np.rint(u[inb]).astype(int), 0, w - 1)
        vv = np.clip(np.rint(v[inb]).astype(int), 0, w - 1)
        rgb[idx] += img[vv, uu]
        cnt[idx] += 1.0
    good = cnt > 0
    rgb[good] /= cnt[good, None]
    rgb[~good] = 128.0
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = args.input.read_bytes()
    if data[:8] != b"IGSINP01":
        raise ValueError("bad magic")
    n, m, w = struct.unpack_from("<iii", data, 8)
    off = 20
    cams = []
    for i in range(n):
        vals = struct.unpack_from("<" + "f" * 27, data, off)
        off += 27 * 4
        cam = dict(c2w=list(vals[:16]), K=list(vals[16:25]), width=float(vals[25]), height=float(vals[26]))
        cams.append(cam)
    rgb_bytes = n * w * w * 3
    raw = np.frombuffer(data, np.uint8, count=rgb_bytes, offset=off).reshape(n, w, w, 3)
    off += rgb_bytes
    xyz = np.frombuffer(data, "<f4", count=m * 3, offset=off).reshape(m, 3).astype(np.float64)

    args.out.mkdir(parents=True, exist_ok=False)
    rgb_dir = args.out / "rgb"
    rgb_dir.mkdir()
    frames = []
    k0 = np.asarray(cams[0]["K"], np.float64).reshape(3, 3)
    fx, fy = float(k0[0, 0]), float(k0[1, 1])
    # 官方 InstantGS 只存 fov，主点固定图像中心。
    centered_k = np.array([[fx, 0, w / 2.0], [0, fy, w / 2.0], [0, 0, 1]], np.float64)
    for i in range(n):
        name = f"{i:02d}.png"
        cv2.imwrite(str(rgb_dir / name), raw[i, :, :, ::-1])
        frames.append(dict(file_path=name, w=w, h=w, fx=fx, fy=fy, cx=w / 2.0, cy=w / 2.0))
    c2w = np.stack([np.asarray(c["c2w"], np.float64).reshape(4, 4) for c in cams])
    hybrid.write_colmap_scene(args.out, rgb_dir, frames, c2w, 1.0)
    colors = sample_point_colors(xyz, cams, raw, w)
    hybrid.write_points3d_bin(args.out / "sparse" / "0" / "points3D.bin", xyz, colors)
    out_cams = [dict(K=centered_k.tolist(), c2w=c["c2w"], width=w, height=w) for c in cams]
    (args.out / "cameras.json").write_text(json.dumps(dict(cameras=out_cams, ids=list(range(n)),
                                                           source_principal=[k0[0, 2], k0[1, 2]])))
    (args.out / "train.json").write_text(json.dumps(dict(cameras=out_cams)))
    raw.tofile(args.out / "gt.bin")
    print(f"wrote {n} views, {m} points, {w}x{w}, fx={fx:.3f}, fy={fy:.3f}")


if __name__ == "__main__":
    main()

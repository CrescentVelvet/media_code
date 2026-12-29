#!/usr/bin/env python3
"""从 K9050 罐子采集准备同输入、同位姿的 InstantGS 与 B005 对照。"""
import argparse
import importlib
import json
from pathlib import Path

import cv2
import numpy as np

hybrid = importlib.import_module("10_hybrid_prepare")


def normalize(poses):
    # 与 App LoadSceneInputs 的 Gram-Schmidt 和最大平移分量归一化一致。
    mean = poses[:10].mean(0)
    forward = mean[:3, 2] / np.linalg.norm(mean[:3, 2])
    right = np.cross(mean[:3, 1], forward)
    right /= np.linalg.norm(right)
    avg = np.eye(4)
    avg[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    avg[:3, 3] = mean[:3, 3]
    poses = np.linalg.inv(avg) @ poses
    poses[:, :3, 3] /= np.abs(poses[:10, :3, 3]).max()
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True, help="含 inputs.bin、scene_v10 和 igs_jar/raw")
    ap.add_argument("--out", type=Path, required=True, help="新的空目录")
    ap.add_argument("--inner", type=Path, help="用前一次的 cameras.json 做端点留出，重新三角化")
    ap.add_argument("--dense", action="store_true", help="固定前 19 个相机，追加输入范围内其余帧")
    args = ap.parse_args()
    raw = args.archive / "igs_jar"
    scene = args.archive / "scene_v10"
    cams = json.loads((scene / "cameras.json").read_text())["cameras"]
    ids = np.fromfile(raw / "frontend_poses.bin", "<i4", count=10, offset=1072)
    if ids.tolist() != [0, 11, 19, 25, 31, 35, 41, 48, 55, 63]:
        raise ValueError("采集不匹配，仅适用于 onestop_1798423478795")
    middle = (ids[:-1] + ids[1:]) // 2
    indices = np.r_[ids, middle]
    if args.dense:
        extent = range(5, 60) if args.inner else range(64)
        indices = np.r_[indices, [i for i in extent if i not in indices]]
    k = np.array(cams[0]["K"]).reshape(3, 3)
    k[:2] *= 504 / cams[0]["width"]
    # 官方光栅器假定主点居中。两路统一裁到 496²，主点误差 < 0.25 px。
    k[:2, 2] -= (4, 1)
    if np.max(np.abs(k[:2, 2] - 248)) > 0.25:
        raise ValueError(k)
    k[:2, 2] = 248
    c2w = [np.array(c["c2w"]).reshape(4, 4) for c in cams]
    gt = np.fromfile(args.archive / "inputs.bin", "<f4").reshape(10, 3, 504, 504)
    sift = cv2.SIFT_create(nfeatures=1800, contrastThreshold=0.018)
    images, points, desc = [], [], []
    for i, idx in enumerate(indices):
        data = np.fromfile(raw / "raw" / f"raw_{idx:04d}.rgb", "u1", offset=16)
        rgb = data.reshape(504, 2, 504, 2, 3).mean((1, 3))
        if i < 10:
            np.testing.assert_allclose(rgb / 255, gt[i].transpose(1, 2, 0), atol=1e-6)
        image = np.rint(rgb[1:497, 4:500]).astype(np.uint8)
        images.append(image)
        kp, d = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
        points.append(np.array([p.pt for p in kp]))
        desc.append(d)

    if args.inner:
        original = json.loads(args.inner.read_text())
        if original["ids"][:19] != indices[:19].tolist():
            raise ValueError("相机顺序不匹配")
        order = [10, *range(1, 9), 18, *range(11, 18), 0, 9, *range(19, len(indices))]
        c2w = list(normalize(np.array([original["cameras"][i]["c2w"] for i in order[:19]])))
        indices = indices[order]
        images, points, desc = ([seq[i] for i in order] for seq in (images, points, desc))
    proj = [k @ np.linalg.inv(c)[:3] for c in c2w[:10]]

    def match(i, j):
        pairs = cv2.BFMatcher().knnMatch(desc[i], desc[j], k=2)
        return np.array([(a.queryIdx, a.trainIdx) for a, b in pairs if a.distance < 0.72 * b.distance],
                        dtype=int).reshape(-1, 2).T

    # 只在输入相机之间三角化。每个特征保留一条有足够视差的观测。
    tracks = [{} for _ in ids]
    for i in range(10):
        for j in range(i + 1, min(10, i + 4)):
            a, b = match(i, j)
            if not len(a):
                continue
            x = cv2.triangulatePoints(proj[i], proj[j], points[i][a].T, points[j][b].T)
            x /= x[3:]
            valid = np.isfinite(x).all(0)
            for v, key in ((i, a), (j, b)):
                uv = proj[v] @ x
                err = np.linalg.norm((uv[:2] / uv[2:]).T - points[v][key], axis=1)
                valid &= (uv[2] > 0.1) & (uv[2] < 50) & (err < 1.5)
            u, v = (x[:3].T - c2w[t][:3, 3] for t in (i, j))
            valid &= (u*v).sum(1) < np.cos(np.deg2rad(2)) * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            for t in np.flatnonzero(valid):
                tracks[i][a[t]] = tracks[j][b[t]] = x[:3, t]
    xyz, colors = [], []
    for i, track in enumerate(tracks):
        for key, coord in track.items():
            x, y = np.rint(points[i][key]).astype(int).clip(0, 495)
            xyz.append(coord)
            colors.append(images[i][y, x])
    xyz, keep = np.unique(np.asarray(xyz), axis=0, return_index=True)
    print(f"🔍 输入三角化 {len(xyz)} 点")
    # 评测帧和新增输入均只解位姿，固定初始化点云。每个 2D 特征仅保留一票。
    diagnostics = []
    for i in range(len(c2w), len(indices)):
        matches = {}
        neighbors = (range(max(0, i - 11), min(10, i - 7)) if i < 19
                     else np.argsort(abs(indices[:10] - indices[i]), kind="stable")[:4])
        for j in neighbors:
            for a, b in zip(*match(i, j)):
                if b in tracks[j]:
                    matches.setdefault(a, tracks[j][b])
        obj = np.array(list(matches.values()))
        uv = points[i][list(matches)]
        ok, rv, tv, inliers = cv2.solvePnPRansac(obj, uv, k, None, iterationsCount=300, reprojectionError=2.5)
        if not ok or len(inliers) < 16:
            raise ValueError(f"PnP 不可靠，帧 {indices[i]}")
        obj, uv = obj[inliers[:, 0]], uv[inliers[:, 0]]
        rv, tv = cv2.solvePnPRefineLM(obj, uv, k, None, rv, tv)
        delta = cv2.projectPoints(obj, rv, tv, k, None)[0].reshape(-1, 2) - uv
        rms = float(np.sqrt(np.mean((delta**2).sum(1))))
        diagnostics.append(dict(frame=int(indices[i]), inliers=len(obj), rms=rms))
        print(diagnostics[-1])
        pose = np.eye(4)
        pose[:3] = np.c_[cv2.Rodrigues(rv)[0], tv]
        c2w.append(np.linalg.inv(pose))

    out = args.out.resolve()
    folder = out / "rgb"
    folder.mkdir(parents=True, exist_ok=False)
    frames = []
    for i, image in enumerate(images):
        name = f"{i:02d}.png"
        if not cv2.imwrite(str(folder / name), image[:, :, ::-1]):
            raise OSError(name)
        frames.append(dict(file_path=name, w=496, h=496, fx=k[0, 0], fy=k[1, 1], cx=248, cy=248))
    hybrid.write_colmap_scene(out, folder, frames, np.stack(c2w), 1)
    hybrid.write_points3d_bin(out / "sparse/0/points3D.bin", xyz, np.array(colors)[keep])
    if not args.inner:
        (out / "scene.ply").symlink_to((scene / "scene.ply").resolve(strict=True))
    cameras = [dict(K=k.tolist(), c2w=c.tolist(), width=496, height=496) for c in c2w]
    (out / "cameras.json").write_text(json.dumps(dict(cameras=cameras, ids=indices.tolist(), pnp=diagnostics,
                                                      edge=bool(args.inner))))
    inputs = [dict(K=k.flatten().tolist(), c2w=c.flatten().tolist(), width=496, height=496) for c in c2w[:10]]
    (out / "train.json").write_text(json.dumps(dict(cameras=inputs)))
    rgb = np.array(images, dtype=np.float32).transpose(0, 3, 1, 2) / 255
    rgb.tofile(out / "gt.bin")
    rgb[:10].tofile(out / "train.bin")


if __name__ == "__main__":
    main()

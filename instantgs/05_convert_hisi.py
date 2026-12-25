# -*- coding: utf-8 -*-
"""05_convert_hisi.py — 海思端侧重建数据（自带 COLMAP sparse）→ InstantGS 可读场景。

为什么需要转换（两个硬冲突，均已回原文核对）：
  1. 相机模型：数据集 cameras.bin 是 **OPENCV**（带 k1/k2/p1/p2 畸变），
     而 InstantGS 的 utils/colmap.py:39-40 **只支持 PINHOLE / SIMPLE_PINHOLE**，
     遇到 OPENCV 直接 ValueError。→ 本脚本去畸变后写 PINHOLE。
  2. 图像位置：COLMAP 里的 image name 是 `view_00_source_000.png`，
     实际文件在 `depthanything3_sfm/images/`。InstantGS 用 `-i images` 找
     `<source_path>/images/`，所以要摆到约定位置。

输入（每个 case 目录）：
  <case>/colmap_sfm_results/sparse/0/{cameras,images,points3D}.bin
  <case>/depthanything3_sfm/images/*.png        （704x704，10 张）

输出：
  OUT_DIR/images/*.png                 去畸变（保持原文件名，InstantGS 要求纯文件名）
  OUT_DIR/sparse/0/{cameras,images,points3D}.bin

点云口径：只用 COLMAP 自己的稀疏点（本 case 仅 604 点）。
  ⚠️ 不用 <case>/*_stage1_recentered.ply（307MB）——那是 FineSplat Stage-1 的产物，
  拿它初始化会让对比不公平（InstantGS 吃到对手的几何先验）。

位姿口径：直接沿用 COLMAP 的 w2c，不做任何手性翻转。
  COLMAP 的 images.bin 存的就是 w2c（OpenCV 相机系），与 InstantGS 读取口径一致。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case_dir", required=True, help="海思 case 目录（含 colmap_sfm_results/）")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--images_subdir", default="depthanything3_sfm/images",
                    help="图像所在子目录（相对 case_dir）")
    ap.add_argument("--colmap_bin", default=None)
    args = ap.parse_args()

    import cv2
    from PIL import Image

    repo = os.environ.get("INSTANTGS_DIR", os.path.expanduser("~/repos/InstantGS"))
    if not os.path.isdir(repo):
        print(f"ERROR: 找不到官方仓 {repo}（INSTANTGS_DIR 可覆盖）", file=sys.stderr)
        sys.exit(1)
    sys.path.insert(0, repo)
    from utils.colmap import (read_extrinsics_binary, read_intrinsics_binary,
                              read_points3d_binary, qvec2rotmat)

    sparse_in = os.path.join(args.case_dir, "colmap_sfm_results", "sparse", "0")
    img_in = os.path.join(args.case_dir, args.images_subdir)
    for p in (sparse_in, img_in):
        if not os.path.isdir(p):
            print(f"ERROR: 目录不存在: {p}", file=sys.stderr)
            sys.exit(1)

    ext = read_extrinsics_binary(os.path.join(sparse_in, "images.bin"))
    intr = read_intrinsics_binary(os.path.join(sparse_in, "cameras.bin"))
    pts, rgb = read_points3d_binary(os.path.join(sparse_in, "points3D.bin"))
    n = len(ext)
    print(f"[05] images={n}  cameras={len(intr)}  points3D={len(pts)}")
    if n < 9:
        # InstantGS 每 8 张留 1 张做测试（dataset_readers.py 的 rows[::8]）
        print(f"ERROR: 只有 {n} 帧，InstantGS 至少需要 9 帧才有测试集", file=sys.stderr)
        sys.exit(1)

    # ── 相机：OPENCV → 去畸变 → PINHOLE ────────────────────────────────
    if len(intr) != 1:
        print(f"ERROR: 期望单个相机，实测 {len(intr)} 个", file=sys.stderr)
        sys.exit(1)
    cam = list(intr.values())[0]
    W, H = cam.width, cam.height
    if cam.model == "PINHOLE":
        fx, fy, cx, cy = cam.params[:4]
        dist = np.zeros(4, dtype=np.float64)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        newK, roi = K, (0, 0, W, H)
        print(f"[05] 已是 PINHOLE，无需去畸变  {W}x{H}")
    elif cam.model in ("OPENCV", "SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        if cam.model == "OPENCV":
            fx, fy, cx, cy, k1, k2, p1, p2 = cam.params[:8]
            dist = np.array([k1, k2, p1, p2], dtype=np.float64)
        elif cam.model == "SIMPLE_PINHOLE":
            f = cam.params[0]
            fx = fy = f
            cx, cy = cam.params[1], cam.params[2]
            dist = np.zeros(4, dtype=np.float64)
        elif cam.model == "SIMPLE_RADIAL":
            f, cx, cy, k1 = cam.params[:4]
            fx = fy = f
            dist = np.array([k1, 0, 0, 0], dtype=np.float64)
        else:  # RADIAL
            f, cx, cy, k1, k2 = cam.params[:5]
            fx = fy = f
            dist = np.array([k1, k2, 0, 0], dtype=np.float64)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        # alpha=0 裁掉黑边，避免去畸变后边缘出现无效像素
        newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (W, H), 0)
        print(f"[05] {cam.model} → PINHOLE: {W}x{H} -> crop {roi[2]}x{roi[3]}, "
              f"K' fx={newK[0,0]:.1f} fy={newK[1,1]:.1f} cx={newK[0,2]:.1f} cy={newK[1,2]:.1f}")
    else:
        print(f"ERROR: 不支持的相机模型 {cam.model}", file=sys.stderr)
        sys.exit(1)
    rx, ry, rw, rh = [int(v) for v in roi]
    if rw <= 0 or rh <= 0:
        print("ERROR: getOptimalNewCameraMatrix 返回空 ROI", file=sys.stderr)
        sys.exit(1)
    newK[0, 2] -= rx
    newK[1, 2] -= ry

    # ── 图像：去畸变 + 裁剪，文件名保持原样 ─────────────────────────────
    out_img = os.path.join(args.out_dir, "images")
    os.makedirs(out_img, exist_ok=True)
    by_name = sorted(ext.values(), key=lambda e: e.name)
    for i, e in enumerate(by_name):
        src = os.path.join(img_in, e.name)
        if not os.path.isfile(src):
            print(f"ERROR: 图像缺失 {src}", file=sys.stderr)
            sys.exit(1)
        dst = os.path.join(out_img, e.name)
        if os.path.exists(dst):
            continue
        arr = np.asarray(Image.open(src).convert("RGB"))
        if arr.shape[:2] != (H, W):
            print(f"ERROR: {e.name} 尺寸 {arr.shape[:2]} 与相机 {W}x{H} 不符", file=sys.stderr)
            sys.exit(1)
        if cam.model == "PINHOLE":
            Image.fromarray(arr).save(dst)
        else:
            und = cv2.undistort(arr, K, dist, None, newK)
            Image.fromarray(und[ry:ry + rh, rx:rx + rw]).save(dst)
        if (i + 1) % 5 == 0 or i == n - 1:
            print(f"[05] decoded {i + 1}/{n}")

    # ── 写 COLMAP txt（位姿原样沿用，只改相机模型）───────────────────────
    sparse_out = os.path.join(args.out_dir, "sparse", "0")
    os.makedirs(sparse_out, exist_ok=True)
    with open(os.path.join(sparse_out, "cameras.txt"), "w") as fc, \
            open(os.path.join(sparse_out, "images.txt"), "w") as fi:
        fc.write("# Camera list with one line of data per camera:\n")
        fc.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        fc.write("1 PINHOLE %d %d %.6f %.6f %.6f %.6f\n"
                 % (rw, rh, newK[0, 0], newK[1, 1], newK[0, 2], newK[1, 2]))
        fi.write("# Image list with two lines of data per image:\n")
        fi.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        fi.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for i, e in enumerate(by_name):
            q, t = np.asarray(e.qvec), np.asarray(e.tvec)
            fi.write("%d %.9f %.9f %.9f %.9f %.9f %.9f %.9f 1 %s\n"
                     % (i + 1, q[0], q[1], q[2], q[3], t[0], t[1], t[2], e.name))
            fi.write("\n")

    with open(os.path.join(sparse_out, "points3D.txt"), "w") as fp:
        fp.write("# 3D point list with one line of data per point:\n")
        fp.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        for j in range(len(pts)):
            fp.write("%d %.6f %.6f %.6f %d %d %d 1.0\n"
                     % (j + 1, pts[j, 0], pts[j, 1], pts[j, 2],
                        int(rgb[j, 0]), int(rgb[j, 1]), int(rgb[j, 2])))
    print(f"[05] 写入 {len(pts)} 个 COLMAP 稀疏点（未用 FineSplat 的稠密 ply）")

    # ── txt → BIN ─────────────────────────────────────────────────────
    colmap_bin = args.colmap_bin or os.path.expanduser("~/miniconda3/envs/colmap/bin/colmap")
    if not os.path.isfile(colmap_bin):
        print(f"ERROR: 找不到 colmap: {colmap_bin}", file=sys.stderr)
        sys.exit(1)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = (os.path.expanduser("~/miniconda3/envs/colmap/lib")
                              + os.pathsep + env.get("LD_LIBRARY_PATH", ""))
    r = subprocess.run([colmap_bin, "model_converter",
                        "--input_path", sparse_out, "--output_path", sparse_out,
                        "--output_type", "BIN"], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"ERROR: model_converter 失败\n{r.stdout}\n{r.stderr}", file=sys.stderr)
        sys.exit(1)

    # ── 从 BIN 回读校验（等价于 InstantGS 训练时读到的几何）──────────────
    print("[05] 从 COLMAP 二进制回读校验:")
    ext2 = read_extrinsics_binary(os.path.join(sparse_out, "images.bin"))
    intr2 = read_intrinsics_binary(os.path.join(sparse_out, "cameras.bin"))
    pts2, _ = read_points3d_binary(os.path.join(sparse_out, "points3D.bin"))
    cam2 = list(intr2.values())[0]
    if cam2.model != "PINHOLE":
        print(f"ERROR: 回读相机模型是 {cam2.model}，应为 PINHOLE", file=sys.stderr)
        sys.exit(1)
    fx2, fy2, cx2, cy2 = cam2.params[:4]
    W2, H2 = cam2.width, cam2.height
    by2 = sorted(ext2.values(), key=lambda e: e.name)
    ok = True
    for idx in sorted(set([0, n // 2, n - 1])):
        e = by2[idx]
        Rb = qvec2rotmat(np.asarray(e.qvec))
        tb = np.asarray(e.tvec)
        Pc = (Rb @ pts2.T).T + tb
        z = Pc[:, 2]
        front = z > 1e-3
        u = fx2 * Pc[:, 0] / np.maximum(z, 1e-9) + cx2
        v = fy2 * Pc[:, 1] / np.maximum(z, 1e-9) + cy2
        inside = front & (u >= 0) & (u < W2) & (v >= 0) & (v < H2)
        print(f"  {e.name}: 相机前 {front.mean():.3f}  落入画面 {inside.mean():.3f}  "
              f"深度中位 {np.median(z[front]) if front.any() else float('nan'):.2f}")
        if inside.mean() < 0.30:
            ok = False
    if not ok:
        print("ERROR: 回读投影覆盖率 <0.30，位姿/内参错位，不要进训练", file=sys.stderr)
        sys.exit(1)

    # 测试集划分预览（rows[::8]）
    test = list(range(0, n, 8))
    train = [i for i in range(n) if i not in test]
    print(f"[05] InstantGS 默认划分: train={len(train)} test={len(test)} "
          f"(test 索引 {test} → {[by2[i].name for i in test]})")
    print(f"[05] ✅ done -> {args.out_dir}")


if __name__ == "__main__":
    main()

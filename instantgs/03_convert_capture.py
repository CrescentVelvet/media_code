# -*- coding: utf-8 -*-
"""03_convert_capture.py — Remy/Harmony 手机采集包 → InstantGS 可读的 COLMAP 场景。

为什么不能直接用 som_human/01_convert_capture.py：
  那个输出 COLMAP **txt**（D-3DGS readColmapSceneInfo 读 txt），
  而 InstantGS 的 utils/colmap.py **只有 read_*_binary**，且
  sparse_directory() 明确找 `sparse/0/images.bin`（utils/colmap.py:27-30），
  找不到二进制就会去读不存在的 sparse/images.bin 直接失败。
  所以本脚本：同一套去畸变/位姿逻辑 → 写 txt → 调 colmap model_converter 转 BIN。

输入（Remy 标准包）：
  RAW_DIR/transforms.json  逐帧 w/h/cx/cy/fl_x/fl_y/k1..k3/p1/p2 + transform_matrix
  RAW_DIR/image/*.heic
  RAW_DIR/pcd.ply

位姿约定（沿用 som_human/01_convert_capture.py 2026-10-13 实测判定）：
  transform_matrix = c2w，OpenGL 相机系（y 上 z 朝后）
  → OpenCV w2c = inv(M @ diag(1,-1,-1,1))，COLMAP 存的正是这个 w2c。

输出：
  OUT_DIR/images/%05d.png        去畸变 + ROI 裁剪
  OUT_DIR/sparse/0/{cameras,images,points3D}.{txt,bin}

注意：
  - InstantGS 只支持 PINHOLE / SIMPLE_PINHOLE（utils/colmap.py:39-40 显式报错），
    本脚本去畸变后写 PINHOLE。
  - 图像名**必须是纯文件名**，不能带子目录（utils/colmap.py:33-36 check_flat_image_name）。
  - image name stem 必须唯一（同上，Counter 检查）。
  - InstantGS 每 8 张留 1 张做测试（scene/dataset_readers.py: rows[::8]）。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np


def rotmat2qvec(R):
    """旋转矩阵 → COLMAP 四元数 (qw,qx,qy,qz)。

    ⛔ 2026-12-25 实测事故：早先版本只填了 K 的对角项，缺 6 个非对角项，
    导致 np.linalg.eigh 拿到退化矩阵，**所有非单位旋转都被算成轴对齐的伪四元数**
    （实测全轨迹退化成 (0,0,0,1) / (0,1,0,0)），训练 PSNR 只有 15.9 dB。
    下面是 COLMAP 官方 read_write_model.rotmat2qvec 的完整实现，勿再简化。
    """
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, Rxy + Ryx, Rxz + Rzx, Ryz - Rzy],
        [Rxy + Ryx, Ryy - Rxx - Rzz, Ryz + Rzy, Rzx - Rxz],
        [Rxz + Rzx, Ryz + Rzy, Rzz - Rxx - Ryy, Rxy - Ryx],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec = -qvec
    return qvec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="采集包目录（transforms.json/image/pcd.ply）")
    ap.add_argument("--out_dir", required=True, help="输出 COLMAP 场景目录")
    ap.add_argument("--keep_frac", type=float, default=0.90,
                    help="点云按「到相机中心距离」保留的比例（去离群飞点）")
    ap.add_argument("--colmap_bin", default=None,
                    help="colmap 可执行文件路径；默认 ~/miniconda3/envs/colmap/bin/colmap")
    ap.add_argument("--max_frames", type=int, default=0,
                    help="只取前 N 帧（0=全部）。InstantGS 是逐场景优化，帧太多只是拖慢")
    args = ap.parse_args()

    import cv2
    from PIL import Image
    from pillow_heif import register_heif_opener
    from plyfile import PlyData
    register_heif_opener()

    raw, out = args.raw_dir, args.out_dir
    for need in ("transforms.json", "image", "pcd.ply"):
        if not os.path.exists(os.path.join(raw, need)):
            print(f"ERROR: 采集包缺少 {need}: {raw}", file=sys.stderr)
            sys.exit(1)

    with open(os.path.join(raw, "transforms.json")) as f:
        meta = json.load(f)
    frames = sorted(meta["frames"], key=lambda f: f["file_path"])
    if args.max_frames > 0:
        frames = frames[:args.max_frames]
    n = len(frames)
    if n < 9:
        # InstantGS 每 8 张留 1 张做测试（rows[::8]），太少没有测试集
        print(f"ERROR: 只有 {n} 帧，InstantGS 每 8 张留 1 张做测试，至少需要 9 帧", file=sys.stderr)
        sys.exit(1)
    print(f"[03] {n} frames (sorted by file_path)")

    # ── 内参（全序列一致）──────────────────────────────────────────────
    f0 = frames[0]
    w, h = int(f0["w"]), int(f0["h"])
    K = np.array([[f0["fl_x"], 0, f0["cx"]],
                  [0, f0["fl_y"], f0["cy"]],
                  [0, 0, 1]], dtype=np.float64)
    dist = np.array([f0["k1"], f0["k2"], f0["p1"], f0["p2"], f0["k3"]], dtype=np.float64)
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0)
    rx, ry, rw, rh = [int(v) for v in roi]
    if rw <= 0 or rh <= 0:
        print("ERROR: getOptimalNewCameraMatrix 返回空 ROI，畸变参数可能异常", file=sys.stderr)
        sys.exit(1)
    newK[0, 2] -= rx
    newK[1, 2] -= ry
    print("[03] undistort: %dx%d -> crop %dx%d, K' fx=%.1f fy=%.1f cx=%.1f cy=%.1f"
          % (w, h, rw, rh, newK[0, 0], newK[1, 1], newK[0, 2], newK[1, 2]))

    # ── 逐帧：HEIC → 去畸变 → 裁剪 → PNG ───────────────────────────────
    img_dir = os.path.join(out, "images")
    os.makedirs(img_dir, exist_ok=True)
    for i, fr in enumerate(frames):
        dst = os.path.join(img_dir, "%05d.png" % i)
        if os.path.exists(dst):
            continue
        im = Image.open(os.path.join(raw, fr["file_path"]))
        if im.size != (w, h):
            print(f"ERROR: {fr['file_path']} 解码尺寸 {im.size} 与 json {w}x{h} 不符",
                  file=sys.stderr)
            sys.exit(1)
        arr = np.asarray(im.convert("RGB"))
        und = cv2.undistort(arr, K, dist, None, newK)
        crop = und[ry:ry + rh, rx:rx + rw]
        Image.fromarray(crop).save(dst)
        if (i + 1) % 30 == 0 or i == n - 1:
            print(f"[03] decoded {i + 1}/{n}")

    # ── 位姿：c2w(OpenGL) → w2c(OpenCV)，写 COLMAP txt ────────────────────
    FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
    sparse_dir = os.path.join(out, "sparse", "0")
    os.makedirs(sparse_dir, exist_ok=True)
    cam_positions = []
    with open(os.path.join(sparse_dir, "cameras.txt"), "w") as fc, \
            open(os.path.join(sparse_dir, "images.txt"), "w") as fi:
        fc.write("# Camera list with one line of data per camera:\n")
        fc.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        fc.write("1 PINHOLE %d %d %.6f %.6f %.6f %.6f\n"
                 % (rw, rh, newK[0, 0], newK[1, 1], newK[0, 2], newK[1, 2]))
        fi.write("# Image list with two lines of data per image:\n")
        fi.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        fi.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for i, fr in enumerate(frames):
            M = np.array(fr["transform_matrix"], dtype=np.float64)  # c2w, OpenGL
            M_cv = M @ FLIP                                          # c2w, OpenCV
            M_w2c = np.linalg.inv(M_cv)
            R, t = M_w2c[:3, :3], M_w2c[:3, 3]
            q = rotmat2qvec(R)
            cam_positions.append(M_cv[:3, 3])
            fi.write("%d %.9f %.9f %.9f %.9f %.9f %.9f %.9f 1 %05d.png\n"
                     % (i + 1, q[0], q[1], q[2], q[3], t[0], t[1], t[2], i))
            fi.write("\n")  # 空 points2D 行
    cam_positions = np.array(cam_positions)

    # ── 点云：pcd.ply → 离群过滤 → points3D.txt ─────────────────────────
    v = PlyData.read(os.path.join(raw, "pcd.ply"))["vertex"]
    P = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    C = np.stack([v["red"], v["green"], v["blue"]], axis=1)
    cen = cam_positions.mean(0)
    d = np.linalg.norm(P - cen, axis=1)
    thr = np.quantile(d, args.keep_frac)
    keep = d <= thr
    Pk, Ck = P[keep], C[keep]
    print("[03] points: %d -> %d (keep_frac=%.2f, dist<=%.2f)"
          % (len(P), len(Pk), args.keep_frac, thr))
    with open(os.path.join(sparse_dir, "points3D.txt"), "w") as fp:
        fp.write("# 3D point list with one line of data per point:\n")
        fp.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        for j in range(len(Pk)):
            fp.write("%d %.6f %.6f %.6f %d %d %d 1.0\n"
                     % (j + 1, Pk[j, 0], Pk[j, 1], Pk[j, 2], Ck[j, 0], Ck[j, 1], Ck[j, 2]))

    # ── 自检：把保留点投回图像（位姿约定错了这里就会挂）─────────────────
    print("[03] verify projection with stored params:")
    ok = True
    for i in range(0, n, max(1, n // 8)):
        M = np.array(frames[i]["transform_matrix"], dtype=np.float64) @ FLIP
        M_w2c = np.linalg.inv(M)
        Ph = np.concatenate([Pk[::50], np.ones((len(Pk[::50]), 1))], axis=1)
        Pc = (M_w2c @ Ph.T).T
        z = Pc[:, 2]
        front = z > 0.01
        u = newK[0, 0] * Pc[:, 0] / np.maximum(z, 1e-9) + newK[0, 2]
        vv = newK[1, 1] * Pc[:, 1] / np.maximum(z, 1e-9) + newK[1, 2]
        inside = front & (u >= 0) & (u < rw) & (vv >= 0) & (vv < rh)
        print("  frame %3d: depth>0 %.3f  in-image %.3f" % (i, front.mean(), inside.mean()))
        if front.mean() < 0.5:
            ok = False
    if not ok:
        print("ERROR: 投影自检失败（位姿约定可能变了），不要进训练", file=sys.stderr)
        sys.exit(1)

    # ── txt → BIN（InstantGS 只读二进制）────────────────────────────────
    colmap_bin = args.colmap_bin or os.path.expanduser(
        "~/miniconda3/envs/colmap/bin/colmap")
    if not os.path.isfile(colmap_bin):
        print(f"ERROR: 找不到 colmap: {colmap_bin}", file=sys.stderr)
        sys.exit(1)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = (os.path.expanduser("~/miniconda3/envs/colmap/lib")
                              + os.pathsep + env.get("LD_LIBRARY_PATH", ""))
    print("[03] colmap model_converter TXT -> BIN")
    r = subprocess.run([colmap_bin, "model_converter",
                        "--input_path", sparse_dir,
                        "--output_path", sparse_dir,
                        "--output_type", "BIN"],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"ERROR: model_converter 失败 rc={r.returncode}\n{r.stdout}\n{r.stderr}",
              file=sys.stderr)
        sys.exit(1)

    # ── 硬校验：InstantGS 实际要的文件必须都在 ──────────────────────────
    print("[03] 校验 InstantGS 必需文件:")
    missing = []
    for fn in ("images.bin", "cameras.bin", "points3D.bin"):
        p = os.path.join(sparse_dir, fn)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            print(f"  ✅ {fn}  {os.path.getsize(p)} B")
        else:
            print(f"  ❌ {fn} 缺失或为空")
            missing.append(fn)
    n_img = len([f for f in os.listdir(img_dir) if f.endswith(".png")])
    print(f"  images: {n_img} png  (期望 {n})")
    if n_img != n:
        missing.append("images 数量不符")
    if missing:
        print(f"ERROR: 缺失 {missing}", file=sys.stderr)
        sys.exit(1)

    # ── ⛔ 关键自检：从 BIN 回读位姿，验证 InstantGS 实际会读到的几何 ──────
    # 2026-12-25 教训：早先的自检用脚本自己的中间变量（w2c 矩阵）算投影，
    # 位姿写错也照样 "depth>0 1.000" 全过，结果训练 PSNR 只有 15.9 dB。
    # 这里必须用 InstantGS 自己的 read_extrinsics_binary + qvec2rotmat 回读，
    # 才等价于训练时真实读到的位姿。
    print("[03] 从 COLMAP 二进制回读校验（等价于 InstantGS 训练时读到的位姿）:")
    repo = os.environ.get("INSTANTGS_DIR", os.path.expanduser("~/repos/InstantGS"))
    if os.path.isdir(repo):
        sys.path.insert(0, repo)
        from utils.colmap import (read_extrinsics_binary, read_intrinsics_binary,
                                  read_points3d_binary, qvec2rotmat)
        ext = read_extrinsics_binary(os.path.join(sparse_dir, "images.bin"))
        intr = read_intrinsics_binary(os.path.join(sparse_dir, "cameras.bin"))
        pts, _ = read_points3d_binary(os.path.join(sparse_dir, "points3D.bin"))
        cam = list(intr.values())[0]
        fx, fy, cx, cy = cam.params[:4]
        Wb, Hb = cam.width, cam.height
        by_name = sorted(ext.values(), key=lambda e: e.name)
        ok_bin = True
        sample = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        for idx in sample:
            e = by_name[idx]
            Rb = qvec2rotmat(np.asarray(e.qvec))       # 与 dataset_readers.py 同口径
            tb = np.asarray(e.tvec)
            Pc = (Rb @ pts.T).T + tb
            z = Pc[:, 2]
            front = z > 1e-3
            u = fx * Pc[:, 0] / np.maximum(z, 1e-9) + cx
            v = fy * Pc[:, 1] / np.maximum(z, 1e-9) + cy
            inside = front & (u >= 0) & (u < Wb) & (v >= 0) & (v < Hb)
            print(f"  {e.name}: 相机前 {front.mean():.3f}  落入画面 {inside.mean():.3f}  "
                  f"深度中位 {np.median(z[front]):.3f}")
            # 判定：至少 30% 的点落在画面内，否则几何明显错位
            if inside.mean() < 0.30:
                ok_bin = False
        # 四元数退化检测：全为轴对齐伪四元数说明 rotmat2qvec 有问题
        ident = sum(1 for e in by_name if np.allclose(np.abs(np.asarray(e.qvec)), [0, 0, 0, 1], atol=1e-3)
                    or np.allclose(np.abs(np.asarray(e.qvec)), [1, 0, 0, 0], atol=1e-3))
        if ident > 1:
            print(f"ERROR: {ident}/{len(by_name)} 帧四元数退化为单位/轴对齐，"
                  f"rotmat2qvec 有 bug", file=sys.stderr)
            sys.exit(1)
        if not ok_bin:
            print("ERROR: 二进制回读投影覆盖率过低（<0.30），位姿或点云错位，不要进训练",
                  file=sys.stderr)
            sys.exit(1)
        print("  ✅ 二进制回读校验通过")
    else:
        print(f"  ⚠️ 未找到官方仓 {repo}，跳过二进制回读校验（INSTANTGS_DIR 可覆盖）")

    # InstantGS 的 sparse_directory 优先找 sparse/0/images.bin，命中即用
    print(f"[03] ✅ done -> {out}")
    print(f"[03]    训练: CUSTOM_SCENE={out} bash instantgs/02_train_single.sh custom")


if __name__ == "__main__":
    main()

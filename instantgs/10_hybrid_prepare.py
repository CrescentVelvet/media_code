# -*- coding: utf-8 -*-
"""10_hybrid_prepare.py — B005 / InstantGS / 「B005 初始化 + InstantGS 精修」三路对比的数据准备。

统一切分：InstantGS 每 8 张留 1 张（dataset_readers.py 的 rows[::8]），10 帧里第 0、8 帧
留出，其余 8 帧训练。三路都用这 8/2 划分。

子命令
  split  从 cameras_mvp.json 抽出 8 张训练视角写成 8 帧 json，供 finesplat/72_rebuild_views.py
         跑 B005 的 8 视角重建（留出帧不进网络，混合实验的初始化才没有泄漏）。
  init   读 B005-8v 的 PLY：
           ① 用 gsplat 渲 8 张输入视角 + 2 张留出视角，算白底整图 PSNR（B005 的留出分数）；
           ② 把高斯中心从「2Xplat 归一化系」搬回 cameras_mvp 世界系，再用 8 对相机的 Sim(3)
              搬进 COLMAP 世界系，写成 InstantGS 的 sparse/0/points3D.bin。
         InstantGS 的 read_points3d_binary 只读 xyz+rgb，create_from_pcd 用它初始化位置与颜色，
         尺度/旋转/不透明度仍按官方逻辑初始化——官方仓一行不改。
"""
import argparse
import json
import os
import re
import struct
import sys

import numpy as np

C0 = 0.28209479177387814  # SH 0 阶基函数常数


def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def load_sorted_frames(cam_json):
    with open(cam_json, encoding="utf-8") as f:
        d = json.load(f)
    # InstantGA 按图像文件名排序后取 rows[::8]，这里按同一顺序排，索引才对得上
    frames = sorted(d["frames"], key=lambda fr: natural_key(os.path.basename(fr["file_path"])))
    return d, frames


def c2w_of(frame):
    return np.linalg.inv(np.asarray(frame["w2c"], dtype=np.float64))


# ───────────────────────── split ─────────────────────────
def cmd_split(a):
    d, frames = load_sorted_frames(os.path.join(a.case_dir, "cameras_mvp.json"))
    hold = sorted(int(x) for x in a.holdout.split(","))
    ctx = [i for i in range(len(frames)) if i not in hold]
    if len(frames) != 10 or ctx != [1, 2, 3, 4, 5, 6, 7, 9]:
        sys.exit(f"❌ 期望 10 帧且留出 0/8，实测 {len(frames)} 帧，ctx={ctx}")
    os.makedirs(a.out_dir, exist_ok=True)
    d["frames"] = [frames[i] for i in ctx]
    d["note"] = (d.get("note", "") + " | 8-view split for hybrid exp: dropped idx "
                 + ",".join(map(str, hold)))
    with open(os.path.join(a.out_dir, "cameras_mvp.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    link = os.path.join(a.out_dir, "images")
    if not os.path.exists(link):
        os.symlink(os.path.join(a.case_dir, "images"), link)
    print(f"✅ split: {len(d['frames'])} 帧 → {a.out_dir}（留出 {[frames[i]['file_path'] for i in hold]}）")


# ───────────────────────── init ─────────────────────────
def sh_dc_to_rgb(f_dc):
    return np.clip(0.5 + C0 * f_dc, 0.0, 1.0)


def read_ply_xyz_rgb(path):
    from plyfile import PlyData
    v = PlyData.read(path)["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float64)
    rgb = sh_dc_to_rgb(f_dc)
    opa = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float64)))
    return xyz, rgb, opa


def write_points3d_bin(path, xyz, rgb_u8):
    # COLMAP points3D.bin：每点 id/xyz/rgb/error/track_len(0)/无 track。InstantGS 的读取器按 track_len 跳过轨道
    n = len(xyz)
    rec = np.zeros(n, dtype=np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3),
                                     ("err", "<f8"), ("n", "<u8")]))
    rec["id"] = np.arange(1, n + 1)
    rec["xyz"] = xyz
    rec["rgb"] = rgb_u8
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", n))
        f.write(rec.tobytes())


def fit_sim3(c2w_src, c2w_dst):
    """X_dst ≈ s·R·X_src + t。旋转用相机朝向做 Procrustes（小弧段只靠中心点定旋转会退化），
    尺度/平移用相机中心。"""
    R_src, C_src = c2w_src[:, :3, :3], c2w_src[:, :3, 3]
    R_dst, C_dst = c2w_dst[:, :3, :3], c2w_dst[:, :3, 3]
    H = np.einsum("nij,nkj->ik", R_src, R_dst)  # Σ R_src R_dstᵀ
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    Cs = (R @ C_src.T).T
    s = np.sqrt(((C_dst - C_dst.mean(0)) ** 2).sum() / ((Cs - Cs.mean(0)) ** 2).sum())
    t = C_dst.mean(0) - s * Cs.mean(0)
    rot_deg = np.array([np.degrees(np.arccos(np.clip(
        (np.trace((R @ R_src[i]).T @ R_dst[i]) - 1) / 2, -1, 1))) for i in range(len(R_src))])
    center_res = np.linalg.norm(s * Cs + t - C_dst, axis=1)
    return s, R, t, float(rot_deg.mean()), float(center_res.max())


def cmd_init(a):
    import torch
    from gsplat import rasterization
    sys.path.insert(0, a.repo)
    from omegaconf import OmegaConf
    from src.utils.dataset_utils import (_build_avg_camera_frame,
                                         _load_frame_image_and_intrinsics)
    sys.path.insert(0, a.instantgs_dir)
    from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
    from PIL import Image

    S = a.size
    cfg = OmegaConf.load(a.config)
    scene_scale = float(cfg.data.get("scene_scale", 1.0))
    crop = bool(cfg.data.get("square_crop", True))

    _, frames = load_sorted_frames(os.path.join(a.case_dir, "cameras_mvp.json"))
    _, ctx_frames = load_sorted_frames(os.path.join(a.split_dir, "cameras_mvp.json"))
    ctx_names = {os.path.basename(fr["file_path"]) for fr in ctx_frames}
    ctx_idx = [i for i, fr in enumerate(frames) if os.path.basename(fr["file_path"]) in ctx_names]
    hold_idx = [i for i in range(len(frames)) if i not in ctx_idx]
    c2w_all = np.stack([c2w_of(fr) for fr in frames])

    # 与 70 号 render_scene 同款归一化：只用输入相机建参考系，平移按 max|t| 归一
    c2w_in = c2w_all[ctx_idx]
    A = _build_avg_camera_frame(torch.from_numpy(c2w_in).float()).numpy().astype(np.float64)
    w2a = np.linalg.inv(A)
    c2w_n = np.einsum("ij,njk->nik", w2a, c2w_all)
    # 🔴 max|t| 只在 8 个输入相机上取（与 72 号 render_scene 一致）；留出相机可能更远，
    #    若混进去尺度会变，PLY 渲出来就和 72 号的 self PSNR 对不上（case2 实测 20.3 vs 28.0）
    scale = 1.0 / (scene_scale * np.abs(c2w_n[ctx_idx, :3, 3]).max())
    c2w_n[:, :3, 3] *= scale

    xyz_n, rgb, opa = read_ply_xyz_rgb(a.ply)
    dev = "cuda"
    # InstantGS 只要中心点做初始化；渲染 B005 留出视角仍需完整高斯，所以这里按 01_render_case 口径读全属性
    sys.path.insert(0, a.hb_dir)
    from importlib import import_module
    load_ply = import_module("01_render_case").load_ply
    m, scales, quats, opacities, colors, deg = load_ply(a.ply)
    os.makedirs(a.out_dir, exist_ok=True)
    per_view = {}
    for i in range(len(frames)):
        try:
            img, k = _load_frame_image_and_intrinsics(frames[i], a.case_dir, S, S, crop)
        except TypeError:
            img, k = _load_frame_image_and_intrinsics(frames[i], a.case_dir, S, S, crop, "lanczos")
        gt = img.float().clamp(0, 1).permute(1, 2, 0).numpy()  # (3,H,W) → (H,W,3)
        fx, fy, cx, cy = [float(v) for v in k]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        w2c = np.linalg.inv(c2w_n[i])
        with torch.no_grad():
            rc, ra, _ = rasterization(
                means=torch.from_numpy(m).to(dev), quats=torch.from_numpy(quats).to(dev),
                scales=torch.from_numpy(scales).to(dev), opacities=torch.from_numpy(opacities).to(dev),
                colors=torch.from_numpy(colors).to(dev),
                viewmats=torch.from_numpy(w2c[None].astype(np.float32)).to(dev),
                Ks=torch.from_numpy(K[None]).to(dev),
                width=S, height=S, sh_degree=deg, render_mode="RGB", packed=False)
        rgb_r = rc.clamp(0, 1).cpu().numpy()[0]
        alpha = ra.cpu().numpy()[0]
        render = np.clip(rgb_r + (1.0 - alpha) * 1.0, 0.0, 1.0)  # 与海思主榜一致：alpha 合成白底
        mse = float(((render - gt) ** 2).mean())
        psnr = float("inf") if mse <= 0 else 10 * np.log10(1.0 / mse)
        tag = "ctx" if i in ctx_idx else "holdout"
        per_view[os.path.basename(frames[i]["file_path"])] = {"split": tag, "psnr": round(psnr, 4)}
        if tag == "holdout":
            Image.fromarray((render * 255).round().astype(np.uint8)).save(
                os.path.join(a.out_dir, f"b005_holdout_{i:02d}.png"))
    self_psnr = float(np.mean([v["psnr"] for v in per_view.values() if v["split"] == "ctx"]))
    hold_psnr = float(np.mean([v["psnr"] for v in per_view.values() if v["split"] == "holdout"]))
    print(f"🎯 B005-8v 渲染：输入 {self_psnr:.3f} dB（{len(ctx_idx)} 帧）| 留出 {hold_psnr:.3f} dB（{len(hold_idx)} 帧）")
    print("   逐视角:", {k: v["psnr"] for k, v in per_view.items()})
    # 坐标映射自检：用导出的 PLY 重渲 8 张输入视角，必须复现 72 号用模型直接渲染的 self PSNR
    ref = json.load(open(os.path.join(a.out_dir, "metrics_b005_8v.json"), encoding="utf-8"))
    ref_psnr = float(ref["scenes"][0]["views"]["self"]["psnr"])
    if abs(ref_psnr - self_psnr) > 0.05:
        sys.exit(f"❌ PLY 重渲输入视角 {self_psnr:.3f} dB 与 72 号模型渲染 {ref_psnr:.3f} dB 不一致，"
                 "坐标归一化有误，不能用于混合初始化")
    metrics = {"case": os.path.basename(a.case_dir), "ply": a.ply, "n_gaussians": int(len(xyz_n)),
               "b005_self8_psnr": round(self_psnr, 4), "b005_holdout2_psnr": round(hold_psnr, 4),
               "per_view": per_view}
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "b005_8v_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1, ensure_ascii=False)

    X_col, s, R, t, rot_deg, center_res, radius, in_frac = b005_to_colmap(
        a, frames, ctx_idx, c2w_all, A, scale, xyz_n)

    keep = np.arange(len(X_col))
    if 0 < a.max_points < len(X_col):
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(X_col), a.max_points, replace=False))
    os.makedirs(os.path.join(a.out_scene, "sparse", "0"), exist_ok=True)
    link = os.path.join(a.out_scene, "images")
    if not os.path.exists(link):
        os.symlink(os.path.join(a.igs_scene, "images"), link)
    for b in ("cameras.bin", "images.bin"):
        src = os.path.join(a.igs_scene, "sparse", "0", b)
        dst = os.path.join(a.out_scene, "sparse", "0", b)
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)
    write_points3d_bin(os.path.join(a.out_scene, "sparse", "0", "points3D.bin"),
                       X_col[keep], (rgb[keep] * 255).round().astype(np.uint8))
    print(f"✅ InstantGS 初始化场景：{len(keep)} / {len(X_col)} 个 B005 高斯中心 → {a.out_scene}")

    out = dict(metrics, n_init_points=int(len(keep)),
               sim3={"scale": s, "rot_res_deg_mean": rot_deg, "center_res_max": center_res,
                     "radius": radius}, proj_in_frac=float(np.mean(in_frac)))
    with open(os.path.join(a.out_dir, "b005_8v_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)


def b005_to_colmap(a, frames, ctx_idx, c2w_all, A, scale, xyz_n):
    """B005 归一化系 → cameras_mvp 世界系 → COLMAP 世界系（Sim(3)，用 8 个训练相机拟合）。"""
    sys.path.insert(0, a.instantgs_dir)
    from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
    X_a = xyz_n / scale
    X_mvp = (A[:3, :3] @ X_a.T).T + A[:3, 3]
    ext = read_extrinsics_binary(os.path.join(a.igs_scene, "sparse", "0", "images.bin"))
    colmap = {e.name: (qvec2rotmat(e.qvec), np.asarray(e.tvec)) for e in ext.values()}
    names = [os.path.basename(frames[i]["file_path"]) for i in ctx_idx]
    missing = [n for n in names if n not in colmap]
    if missing:
        sys.exit(f"❌ COLMAP images.bin 里找不到训练帧: {missing}")
    c2w_col = np.stack([np.vstack([np.hstack([R.T, (-R.T @ t)[:, None]]), [0, 0, 0, 1]])
                        for R, t in (colmap[n] for n in names)])
    s, R, t, rot_deg, center_res = fit_sim3(c2w_all[ctx_idx], c2w_col)
    radius = float(np.linalg.norm(c2w_col[:, :3, 3] - c2w_col[:, :3, 3].mean(0), axis=1).max())
    X_col = (s * (R @ X_mvp.T)).T + t
    print(f"📐 Sim(3) cameras_mvp→COLMAP：s={s:.4f} 旋转残差 {rot_deg:.3f}° 中心残差 {center_res:.4f}"
          f"（半径 {radius:.3f}，{100 * center_res / radius:.1f}%）")
    # 中心残差来自端侧位姿与 COLMAP 位姿本身的差异（case1 约 7%），不作为硬门槛；硬门槛是旋转残差和投影自检
    if rot_deg > 2.0:
        sys.exit("❌ 两套位姿旋转残差 >2°，先查位姿来源")
    # 投影自检：搬过去后的点应落在 8 个训练相机的视锥内
    intr = list(read_intrinsics_binary(os.path.join(a.igs_scene, "sparse", "0", "cameras.bin")).values())[0]
    fx, fy, cx, cy = [float(v) for v in intr.params[:4]]
    W, H = int(intr.width), int(intr.height)
    in_frac = []
    for n in names:
        Rm, tm = colmap[n]
        Xc = (Rm @ X_col.T).T + tm
        z = Xc[:, 2]
        u = Xc[:, 0] / np.maximum(z, 1e-9) * fx + cx
        v = Xc[:, 1] / np.maximum(z, 1e-9) * fy + cy
        in_frac.append(float(np.mean((z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H))))
    print(f"🔍 投影自检：训练相机视锥内占比 {np.mean(in_frac):.3f}（min {np.min(in_frac):.3f}）")
    if np.mean(in_frac) < 0.5:
        sys.exit("❌ 搬进 COLMAP 系后不到一半的点落在训练相机视锥内，Sim(3) 不可信")
    return X_col, s, R, t, rot_deg, center_res, radius, in_frac


def quat_mul(a, b):
    """四元数乘法（w,x,y,z），用于把 Sim(3) 的旋转作用到每个高斯的朝向上。"""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def rot_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[i + 1] = 0.25 * s
    q[j + 1] = (R[j, i] + R[i, j]) / s
    q[k + 1] = (R[k, i] + R[i, k]) / s
    return q


def write_instantgs_ply(path, xyz, log_scales, quats, opacity_logit, dc, rest):
    """按 InstantGS 自家 PLY 的列序写（xyz, f_dc×3, f_rest×45, opacity, scale×3, rot×4）。
    f_rest 用 float（它的 load_ply 允许 float，只有 int8 才需要 exponent），下标 = channel*15 + coef。
    参数化与 3DGS 相同：opacity 为 logit、scale 为 log、rot 为 (w,x,y,z)、SH 为原始系数。"""
    from plyfile import PlyData, PlyElement
    n = len(xyz)
    dtype = [(c, "<f4") for c in ("x", "y", "z")] + [(f"f_dc_{i}", "<f4") for i in range(3)] \
        + [(f"f_rest_{i}", "<f4") for i in range(45)] + [("opacity", "<f4")] \
        + [(f"scale_{i}", "<f4") for i in range(3)] + [(f"rot_{i}", "<f4") for i in range(4)]
    v = np.zeros(n, dtype=dtype)
    v["x"], v["y"], v["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for i in range(3):
        v[f"f_dc_{i}"] = dc[:, i]
    for i in range(45):
        v[f"f_rest_{i}"] = rest[:, i]
    v["opacity"] = opacity_logit
    for i in range(3):
        v[f"scale_{i}"] = log_scales[:, i]
    for i in range(4):
        v[f"rot_{i}"] = quats[:, i]
    PlyData([PlyElement.describe(v, "vertex")]).write(path)


def cmd_full(a):
    """完整参数初始化：把 B005 的全部高斯（位置/尺度/朝向/不透明度/球谐）写成 InstantGS 自家格式的 PLY，
    供 13_train_full_init.py 用官方 load_ply 读入后直接建训练存储。

    🔴 场景建在 B005 自己的坐标系（2Xplat 归一化系）里，而不是 COLMAP 世界系（2026-12-26 实测）：
    B005 的高斯极度各向异性（长宽比中位数 ~1e4），连同样条一起做带旋转的 Sim(3) 后渲染从 29.65 掉到 25.1 dB
    （纯缩放不掉分），是 fp32 协方差的精度损失。所以位姿改用采集端的 cameras_mvp.json（B005 的几何本来就与它自洽），
    整个世界只做无旋转的均匀缩放（尺度取 COLMAP 场景的量级，让 InstantGS 的超参仍在它熟悉的范围），
    高斯的位置乘 s、尺度乘 s，朝向与球谐原样不动。"""
    import torch
    sys.path.insert(0, a.repo)
    from omegaconf import OmegaConf
    from src.utils.dataset_utils import _build_avg_camera_frame
    sys.path.insert(0, a.hb_dir)
    from importlib import import_module
    load_ply = import_module("01_render_case").load_ply
    sys.path.insert(0, a.instantgs_dir)
    from utils.colmap import read_extrinsics_binary
    cfg = OmegaConf.load(a.config)
    scene_scale = float(cfg.data.get("scene_scale", 1.0))
    _, frames = load_sorted_frames(os.path.join(a.case_dir, "cameras_mvp.json"))
    c2w_all = np.stack([c2w_of(fr) for fr in frames])
    ctx_names = {os.path.basename(fr["file_path"])
                 for fr in load_sorted_frames(os.path.join(a.split_dir, "cameras_mvp.json"))[1]}
    ctx_idx = [i for i, fr in enumerate(frames) if os.path.basename(fr["file_path"]) in ctx_names]
    A = _build_avg_camera_frame(torch.from_numpy(c2w_all[ctx_idx]).float()).numpy().astype(np.float64)
    w2a = np.linalg.inv(A)
    c2w_n = np.einsum("ij,njk->nik", w2a, c2w_all)
    scale = 1.0 / (scene_scale * np.abs(c2w_n[ctx_idx, :3, 3]).max())
    c2w_n[:, :3, 3] *= scale
    means, scales, quats, opacities, colors, deg = load_ply(a.ply)
    # 只借 COLMAP 场景的尺度量级（相机到原点的平均距离），不做旋转：世界 = s × 归一化系
    ext = read_extrinsics_binary(os.path.join(a.igs_scene, "sparse", "0", "images.bin"))
    r_col = float(np.mean([np.linalg.norm(np.asarray(e.tvec)) for e in ext.values()]))
    r_n = float(np.mean([np.linalg.norm(c2w_n[i, :3, 3]) for i in ctx_idx]))
    s = r_col / r_n
    X = means * s
    rest = np.zeros((len(means), 45), dtype=np.float64)
    for ch in range(3):
        for k in range((deg + 1) ** 2 - 1):  # 剩余系数个数 = (deg+1)²-1；colors[:, 1+k, ch] = 第 k+1 个系数
            rest[:, ch * 15 + k] = colors[:, 1 + k, ch]
    with np.errstate(over="ignore"):
        logit = np.log(opacities / np.clip(1 - opacities, 1e-9, None))
    write_instantgs_ply(a.out_ply, X, np.log(np.maximum(scales, 1e-12)) + np.log(s), quats, logit,
                        colors[:, 0, :], rest)
    print(f"✅ 完整参数初始化 PLY：{len(X)} 个高斯 → {a.out_ply}")
    write_colmap_scene(a.out_scene, os.path.join(a.case_dir, "images"), frames, c2w_n, s)
    print(f"✅ InstantGS 场景（B005 坐标系，s={s:.4f}）：{a.out_scene}")


def write_colmap_scene(out_dir, images_dir, frames, c2w_n, s):
    """按 InstantGS 读得懂的 COLMAP 二进制写一个场景：PINHOLE 相机 + 每帧 w2c + 空点云。
    点云留空：完整初始化时不按点建高斯，InstantGS 只用相机算场景半径。"""
    os.makedirs(os.path.join(out_dir, "sparse", "0"), exist_ok=True)
    link = os.path.join(out_dir, "images")
    if not os.path.exists(link):
        os.symlink(images_dir, link)
    fr = frames[0]
    W, H = int(fr["w"]), int(fr["h"])
    with open(os.path.join(out_dir, "sparse", "0", "cameras.bin"), "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<IiQQ", 1, 1, W, H))  # camera_id=1, model=PINHOLE(1)
        f.write(struct.pack("<4d", fr["fx"], fr["fy"], fr["cx"], fr["cy"]))
    with open(os.path.join(out_dir, "sparse", "0", "images.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(frames)))
        for i, frame in enumerate(frames):
            c2w = c2w_n[i].copy()
            c2w[:3, 3] *= s
            R = c2w[:3, :3].T              # COLMAP 存 w2c：R = R_c2wᵀ，t = -R·C
            t = -R @ c2w[:3, 3]
            q = rot_to_quat(R)
            f.write(struct.pack("<I7dI", i + 1, *q, *t, 1))  # 与 InstantGS 的 <idddddddi 对齐：qvec/tvec 都是 double
            f.write(os.path.basename(frame["file_path"]).encode() + b"\x00")
            f.write(struct.pack("<Q", 0))
    with open(os.path.join(out_dir, "sparse", "0", "points3D.bin"), "wb") as f:
        f.write(struct.pack("<Q", 0))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("split")
    p.add_argument("--case-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--holdout", default="0,8")
    p.set_defaults(fn=cmd_split)
    p = sub.add_parser("init")
    p.add_argument("--case-dir", required=True, help="原始 case 目录（10 帧 cameras_mvp.json + images/）")
    p.add_argument("--split-dir", required=True, help="split 子命令的输出目录（8 帧 json）")
    p.add_argument("--ply", required=True, help="B005 8 视角重建的 PLY")
    p.add_argument("--igs-scene", required=True, help="05 号转出的 InstantGS COLMAP 场景")
    p.add_argument("--out-scene", required=True, help="混合实验的 InstantGS 场景输出目录")
    p.add_argument("--out-dir", required=True, help="B005 留出渲染图与 metrics 输出目录")
    p.add_argument("--repo", default="/mnt/c/code/2Xplat")
    p.add_argument("--config", required=True, help="B005 评测 yaml")
    p.add_argument("--hb-dir", default=None, help="hisilicon_bench 目录（读 01_render_case.load_ply）")
    p.add_argument("--instantgs-dir", default=os.path.expanduser("~/repos/InstantGS"))
    p.add_argument("--size", type=int, default=704)
    p.add_argument("--max-points", type=int, default=0, help="初始化点数上限，0 = 全部")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("full", help="完整参数初始化：B005 全部高斯 → InstantGS 格式 PLY")
    for k in ("--case-dir", "--split-dir", "--ply", "--igs-scene", "--out-scene"):
        p.add_argument(k, required=True)
    p.add_argument("--out-ply", required=True)
    p.add_argument("--repo", default="/mnt/c/code/2Xplat")
    p.add_argument("--config", required=True)
    p.add_argument("--hb-dir", default=None)
    p.add_argument("--instantgs-dir", default=os.path.expanduser("~/repos/InstantGS"))
    p.set_defaults(fn=cmd_full)
    a = ap.parse_args()
    if a.cmd in ("init", "full") and a.hb_dir is None:
        a.hb_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hisilicon_bench")
    a.fn(a)


if __name__ == "__main__":
    main()

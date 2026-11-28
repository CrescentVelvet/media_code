#!/usr/bin/env python3
"""重跑原生 DA3（RGB-only，全 10 图），把深度反投影成点云并导出 PLY。

与 51 号 rgb 分支同条件（extrinsics=None, infer_gs=True, saddle_balanced, process_res=704），
不训练、不优化、不写高斯。点云 = 官方反投影公式（K^-1 @ (u,v,1) * z），再用与相机
一致的 Umeyama Sim(3) 落到 stage1 输入世界，与 depthanything3.ply 同坐标系可直接叠看。

Env:
  CASE           案例目录（默认 海思v2/case1_nopose_recentered）
  PROCESS_RES    默认 704
  DA3_MODEL_DIR  权重目录（含 model.safetensors）
  CONF_PCTS      conf 百分位档，逗号分隔，默认 "0,40,80"
  MAX_DIST       米；>0 时额外导出一档 conf 80 + 相机深度裁剪
  OUT_DIR        输出目录，默认 CASE/depthanything3_pointcloud
  PREFIX         PLY 前缀，默认 pointcloud
  NEIGHBOR_CHECK 1=与既有高斯 PLY 做最近邻核对（默认 1）
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from importlib.util import module_from_spec, spec_from_file_location  # noqa: E402

# 复用 36 号的案例输入解析（stage1 / glTF 两套相机约定都走官方口径）
_spec = spec_from_file_location("hisi_cam", SCRIPT_DIR / "36_run_hisilicon_cameras.py")
_cam = module_from_spec(_spec)
_spec.loader.exec_module(_cam)

DEFAULT_CASE = "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered"


def dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def as44(ext):
    """(3,4) 或 (4,4) extrinsics -> (4,4)。"""
    ext = np.asarray(ext, dtype=np.float64)
    if ext.shape == (4, 4):
        return ext
    if ext.shape == (3, 4):
        h = np.eye(4, dtype=np.float64)
        h[:3, :4] = ext
        return h
    raise ValueError(f"extrinsics 形状非法: {ext.shape}")


def unproject(depth, K, w2c, colors, conf, conf_thr, max_dist=0.0):
    """官方口径反投影：ray = K^-1 @ (u,v,1)，Xc = ray * depth[z]，Xw = c2w @ Xc。

    一次生成全部视角的点与颜色；conf_thr 为绝对阈值（调用方传百分位值）。
    """
    n, h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    pix = np.stack([us, vs, np.ones_like(us)], axis=-1).reshape(-1, 3)  # (H*W,3)
    pts_all, col_all, view_all = [], [], []
    for i in range(n):
        d = depth[i]
        valid = np.isfinite(d) & (d > 0)
        if conf is not None:
            valid &= conf[i] >= conf_thr
        if max_dist > 0:
            valid &= d <= max_dist
        if not np.any(valid):
            continue
        d_flat = d.reshape(-1)
        vidx = np.flatnonzero(valid.reshape(-1))
        k_inv = np.linalg.inv(np.asarray(K[i], dtype=np.float64))
        c2w = np.linalg.inv(as44(w2c[i]))
        rays = k_inv @ pix[vidx].T
        xc = rays * d_flat[vidx][None, :]
        xw = (c2w @ np.vstack([xc, np.ones((1, xc.shape[1]))]))[:3].T
        pts_all.append(xw.astype(np.float32))
        col_all.append(colors[i].reshape(-1, 3)[vidx].astype(np.uint8))
        view_all.append(np.full(len(vidx), i, dtype=np.int16))
    if not pts_all:
        return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8),
                np.zeros((0,), np.int16))
    return (np.concatenate(pts_all), np.concatenate(col_all), np.concatenate(view_all))


def write_ply(path, points, colors, comment=""):
    """二进制 PLY：xyz float32 + rgb uint8，逐顶点交错。"""
    n = len(points)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"拒绝覆盖已有 PLY: {path}")
    rec = np.zeros(n, dtype=np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1")]))
    rec["x"], rec["y"], rec["z"] = points[:, 0], points[:, 1], points[:, 2]
    rec["red"], rec["green"], rec["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    header = "\n".join([
        "ply",
        "format binary_little_endian 1.0",
        f"comment {comment}" if comment else "comment da3_human unprojected depth pointcloud",
        f"element vertex {n}",
        "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue",
        "end_header",
    ]) + "\n"
    tmp = path.with_suffix(".partial.ply")
    with open(tmp, "wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)
    os.replace(tmp, path)
    return {"path": str(path), "n_points": int(n), "bytes": path.stat().st_size}


PLY_TYPES = {
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
    "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
    "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
}


def read_ply_xyz(path, nmax=None):
    """顺序读 PLY 前 nmax 个顶点的 xyz。

    必须按 property 声明的类型算 stride：本脚本导出的 PLY 是 float32 xyz + uchar rgb，
    统一当 float32 读会错位并读出垃圾值（曾导致最近邻核对报 data must be finite）。
    """
    with open(path, "rb") as f:
        nver = None
        props = []  # [(name, dtype)]
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            if line.startswith("element vertex"):
                nver = int(line.split()[-1])
            elif line.startswith("property") and nver is not None:
                parts = line.split()
                if parts[1] == "list":
                    raise ValueError(f"不支持 list property: {line}")
                if parts[1] not in PLY_TYPES:
                    raise ValueError(f"未知 PLY 类型: {parts[1]}")
                props.append((parts[2], PLY_TYPES[parts[1]]))
            elif line == "end_header":
                break
        dt = np.dtype(props)
        take = nver if nmax is None or nmax >= nver else nmax
        buf = np.frombuffer(f.read(take * dt.itemsize), dtype=dt)
        return nver, np.stack([buf["x"], buf["y"], buf["z"]], axis=1).astype(np.float64)


def main():
    case = Path(os.environ.get("CASE", DEFAULT_CASE))
    process_res = int(os.environ.get("PROCESS_RES", "704"))
    model_dir = os.environ.get("DA3_MODEL_DIR", "") or os.environ.get("DA3_HUMAN_MODEL_DIR", "")
    conf_pcts = [float(x) for x in os.environ.get("CONF_PCTS", "0,40,80").split(",") if x.strip()]
    max_dist = float(os.environ.get("MAX_DIST", "0"))
    prefix = os.environ.get("PREFIX", "pointcloud")
    out_dir = Path(os.environ.get("OUT_DIR", str(case / "depthanything3_pointcloud")))
    neighbor_check = os.environ.get("NEIGHBOR_CHECK", "1") == "1"
    if not case.is_dir():
        sys.exit(f"❌ 案例目录不存在: {case}")
    if not (Path(model_dir) / "model.safetensors").is_file():
        sys.exit(f"❌ DA3 权重缺失: {model_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    files, input_ext, input_ixt, camera_path, manifest = _cam.load_inputs(case)
    print(f"🖼️ 输入: {len(files)} 图 {manifest.get('input_camera_convention')}", flush=True)

    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.pose_align import align_poses_umeyama

    print(f"🏋️ 加载原生 DA3: {model_dir}", flush=True)
    model = DepthAnything3.from_pretrained(model_dir).to("cuda").eval()

    # rgb 分支：不喂输入相机（与 depthanything3.ply 的产生条件一致）
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.time()
    pred = model.inference(
        [str(p) for p in files], extrinsics=None, intrinsics=None,
        process_res=process_res, infer_gs=True,
        ref_view_strategy="saddle_balanced", export_dir=None, export_format="")
    dt = time.time() - t0
    depth = np.asarray(pred.depth, dtype=np.float32)
    conf = np.asarray(pred.conf, dtype=np.float32) if pred.conf is not None else None
    K = np.asarray(pred.intrinsics, dtype=np.float64)
    w2c = np.asarray(pred.extrinsics, dtype=np.float64)
    imgs = np.asarray(pred.processed_images)
    gmeans = None
    if getattr(pred, "gaussians", None) is not None:
        gmeans = np.asarray(pred.gaussians.means.shape)
    print(f"⏱️ 前向 {dt:.1f}s | depth {depth.shape} conf {None if conf is None else conf.shape} "
          f"| K {K.shape} w2c {w2c.shape} | images {imgs.shape} | gaussians {gmeans}", flush=True)
    print(f"📊 depth median={float(np.median(depth)):.3f}m min={float(depth.min()):.3f} "
          f"max={float(depth.max()):.3f} NaN={int(np.isnan(depth).sum())}", flush=True)
    if conf is not None:
        qs = np.percentile(conf, [1, 10, 40, 50, 70, 90, 99])
        print("📊 conf 分位 p1/10/40/50/70/90/99 = " + ", ".join(f"{v:.3f}" for v in qs), flush=True)

    # 原生预测相机 -> 输入世界：与 36/51 号高斯完全相同的 Umeyama Sim(3)
    R, t, scale = align_poses_umeyama(input_ext, w2c, ransac=len(w2c) >= 10, random_state=42)
    c2w_est = np.linalg.inv(as44_batch(w2c))
    c2w_tgt = np.linalg.inv(as44_batch(input_ext))
    aligned_C = scale * (c2w_est[:, :3, 3] @ R.T) + t
    cam_err = np.linalg.norm(aligned_C - c2w_tgt[:, :3, 3], axis=1)
    print(f"🎯 Sim(3): scale={scale:.4f} 相机对齐误差 mean={cam_err.mean():.4f}m "
          f"max={cam_err.max():.4f}m（与高斯 PLY 同一变换）", flush=True)

    np.savez_compressed(
        out_dir / "da3_depth.npz", depth=depth,
        conf=np.zeros_like(depth) if conf is None else conf,
        intrinsics=K, extrinsics=w2c,
        image_shape=np.asarray(depth.shape[-2:]),
        image_names=np.asarray([p.name for p in files]),
        sim3_rotation=R, sim3_translation=t, sim3_scale=np.asarray(scale),
        note=np.asarray("depth/extrinsics 为 rgb 分支原生预测；sim3 用以落到 stage1 输入世界"))

    reports = []
    for pct in conf_pcts:
        thr = -np.inf if pct <= 0 else float(np.percentile(conf, pct)) if conf is not None else -np.inf
        pts, cols, views = unproject(depth, K, w2c, imgs, conf, thr)
        if len(pts) == 0:
            print(f"⚠️ conf p{pct:g} 无有效点", flush=True)
            continue
        pts_w = scale * (pts.astype(np.float64) @ R.T) + t
        tag = f"conf{int(pct):02d}"
        info = write_ply(out_dir / f"{prefix}_{tag}.ply", pts_w.astype(np.float32), cols,
                         comment=f"DA3 rgb-only depth unprojection, conf>p{int(pct)}, "
                                 f"aligned to stage1 input world")
        dist = np.linalg.norm(pts_w - c2w_tgt[:, :3, 3].mean(0), axis=1)
        info.update({
            "conf_percentile": pct, "conf_threshold": None if thr == -np.inf else thr,
            "bbox_min": pts_w.min(0).round(4).tolist(), "bbox_max": pts_w.max(0).round(4).tolist(),
            "dist_to_cam_mean_m": {f"p{q}": round(float(np.percentile(dist, q)), 4)
                                   for q in (50, 90, 99)},
            "per_view_points": np.bincount(views, minlength=len(files)).tolist(),
        })
        reports.append(info)
        print(f"✅ conf p{int(pct):02d}: {info['n_points']:,} 点 "
              f"({info['bytes'] / 1e6:.1f}MB) bbox={info['bbox_min']}~{info['bbox_max']}", flush=True)

    if max_dist > 0 and conf is not None:
        thr = float(np.percentile(conf, 80))
        pts, cols, views = unproject(depth, K, w2c, imgs, conf, thr, max_dist=max_dist)
        if len(pts):
            pts_w = scale * (pts.astype(np.float64) @ R.T) + t
            info = write_ply(out_dir / f"{prefix}_conf80_d{max_dist:g}m.ply",
                             pts_w.astype(np.float32), cols,
                             comment=f"DA3 rgb-only depth unprojection, conf>p80, depth<={max_dist}m")
            info.update({"conf_percentile": 80, "conf_threshold": thr, "max_dist_m": max_dist})
            reports.append(info)
            print(f"✅ conf p80 + depth<={max_dist}m: {info['n_points']:,} 点", flush=True)

    # 与既有高斯 PLY 最近邻核对：验证点云与已交付高斯是否同一几何/同一世界
    neighbor = None
    gaussian_ply = case / "depthanything3.ply"
    if neighbor_check and gaussian_ply.is_file() and reports:
        try:
            from scipy.spatial import cKDTree
            n_g, gxyz = read_ply_xyz(gaussian_ply, nmax=1_200_000)
            rng = np.random.default_rng(0)
            gsub = gxyz[rng.choice(len(gxyz), min(150_000, len(gxyz)), replace=False)]
            ref = max(reports, key=lambda r: r["n_points"])
            _, pxyz = read_ply_xyz(Path(ref["path"]), nmax=1_200_000)
            psub = pxyz[rng.choice(len(pxyz), min(150_000, len(pxyz)), replace=False)]
            tree = cKDTree(psub)
            dq, _ = tree.query(gsub, k=1, workers=-1)
            neighbor = {
                "reference": ref["path"], "gaussian_ply": str(gaussian_ply),
                "n_gaussian_sampled": int(len(gsub)), "n_point_sampled": int(len(psub)),
                "nn_dist_m": {f"p{q}": round(float(np.percentile(dq, q)), 4)
                              for q in (10, 50, 90, 99)},
                "frac_gaussian_within_2cm": round(float((dq <= 0.02).mean()), 4),
                "frac_gaussian_within_5cm": round(float((dq <= 0.05).mean()), 4),
            }
            print(f"🔍 高斯→点云最近邻: p50={neighbor['nn_dist_m']['p50']}m "
                  f"p90={neighbor['nn_dist_m']['p90']}m "
                  f"≤2cm={neighbor['frac_gaussian_within_2cm']:.1%}", flush=True)
        except Exception as exc:  # 核对失败不掩盖主结果
            neighbor = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"⚠️ 最近邻核对失败: {exc}", flush=True)

    summary = {
        "case": case.name, "protocol": "rgb_only_all10_depth_unproject",
        "model": model_dir, "process_res": process_res,
        "n_views": len(files), "image_names": [p.name for p in files],
        "camera_json": str(camera_path),
        "output_world": "stage1 输入 OpenCV 世界（与 depthanything3.ply 同系，无显示旋转）",
        "infer_seconds": round(dt, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
        "depth_shape": list(depth.shape), "depth_median_m": float(np.median(depth)),
        "gaussians_shape": None if gmeans is None else gmeans.tolist(),
        "sim3": {"rotation": R.tolist(), "translation": t.tolist(), "scale": float(scale),
                 "camera_err_mean_m": float(cam_err.mean()), "camera_err_max_m": float(cam_err.max())},
        "pointclouds": reports, "neighbor_vs_gaussian_ply": neighbor,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "仅评估 DA3 深度几何；不含训练/优化；不代表画质验收",
    }
    dump_json(out_dir / "pointcloud_summary.json", summary)
    print(f"🎉 完成: {out_dir}", flush=True)


def as44_batch(ext):
    ext = np.asarray(ext, dtype=np.float64)
    if ext.shape[1:] == (4, 4):
        return ext
    h = np.tile(np.eye(4, dtype=np.float64), (len(ext), 1, 1))
    h[:, :3, :4] = ext
    return h


if __name__ == "__main__":
    main()

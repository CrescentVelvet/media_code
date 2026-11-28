#!/usr/bin/env python3
"""原生 DA3 深度反投影点云导出，支持 rgb / capture / sfm 三种相机输入模式。

三种模式的坐标链路**不同**，不能共用一套后处理：

  rgb      extrinsics=None，depth 在 DA3 自身尺度；必须事后 Umeyama Sim(3) 落到
           stage1 输入世界（与 depthanything3.ply 同系）。
  capture  喂 stage1 采集相机（米制）。官方 `_align_to_input_extrinsics_intrinsics`
           (align_to_input_ext_scale=True) 已把 depth 除以 Umeyama scale 并直接采用
           输入外参，因此 depth+extrinsics 已是输入世界自洽，**禁止再套 Sim(3)**。
  sfm      喂 COLMAP 最终模型（仅注册视角，OPENCV 去畸变后 K），同上由官方归一；
           世界尺度是 SfM 任意尺度，不是米制。

VERIFY_SCALE=1（pose 模式默认开）会再跑一次 align_to_input_ext_scale=False，
用 depth 比值对照 umeyama scale，把“官方确实缩放了深度”变成可核对的数字。

Env:
  CASE           案例目录（默认 海思v2/case1_nopose_recentered）
  MODES          rgb,capture,sfm 任意组合，默认 "rgb"
  PROCESS_RES    默认 704
  DA3_MODEL_DIR  权重目录（含 model.safetensors）
  CONF_PCTS      conf 百分位档，默认 "0,40,80"
  MAX_DIST       米；>0 时额外导出一档 conf80 + 深度裁剪
  OUT_DIR        默认 CASE/depthanything3_pointcloud/modes，每个模式一个子目录
  NEIGHBOR_CHECK 1=与对应模式的正式高斯 PLY 做最近邻核对（默认 1）
  VERIFY_SCALE   1=pose 模式复核深度缩放（默认 1）
  OVERWRITE      1=允许覆盖本模式目录内已有同名 PLY（默认 0 拒绝）
  SAVE_IMAGES    1=把 processed_images 一并存进 npz（默认 0）。59 号回投渲染需要
                 与 depth 逐像素对齐的 GT，批量时靠它复用同一次推理，避免重跑三模式。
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
MODES = ("rgb", "capture", "sfm")
# 各模式对应的正式高斯 PLY，用于最近邻核对（不存在就跳过）
GAUSS_PLY = {"rgb": "depthanything3.ply", "capture": "depthanything3_cameras.ply",
             "sfm": "depthanything3_sfm.ply"}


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


def as44_batch(ext):
    ext = np.asarray(ext, dtype=np.float64)
    if ext.shape[1:] == (4, 4):
        return ext
    h = np.tile(np.eye(4, dtype=np.float64), (len(ext), 1, 1))
    h[:, :3, :4] = ext
    return h


def to_uint8(imgs):
    """processed_images 可能是 uint8 或 float[0,1]；直接 astype(uint8) 会把 float 全归零。"""
    a = np.asarray(imgs)
    if a.dtype == np.uint8:
        return a
    if a.max() <= 1.0 + 1e-3:
        return np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.clip(a, 0, 255).astype(np.uint8)


def unproject(depth, K, w2c, colors, conf, conf_thr, max_dist=0.0):
    """官方口径反投影：ray = K^-1 @ (u,v,1)，Xc = ray * depth[z]，Xw = c2w @ Xc。"""
    n, h, w = depth.shape
    colors = to_uint8(colors)  # float[0,1] 直接 astype(uint8) 会全归零，颜色就没了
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


def write_ply(path, points, colors, comment="", overwrite=False):
    """二进制 PLY：xyz float32 + rgb uint8，逐顶点交错。"""
    n = len(points)
    if (path.exists() or path.is_symlink()):
        if not overwrite:
            raise FileExistsError(f"拒绝覆盖已有 PLY（OVERWRITE=0）: {path}")
        path.unlink()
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

    必须按 property 声明的类型算 stride：本脚本导出的是 float32 xyz + uchar rgb，
    统一当 float32 读会错位并读出垃圾值。
    """
    with open(path, "rb") as f:
        nver = None
        props = []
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


def load_pose_inputs(mode, case, work_dir):
    """按模式返回 (files, 送入推理的extrinsics, 送推理的intrinsics, 目标世界extrinsics, provenance)。

    rgb 模式 ext_pass=None（不喂相机），但 ext_target 仍是 stage1 相机——事后 Sim(3) 的
    对齐目标，两者不能混为一个变量。
    """
    if mode in ("rgb", "capture"):
        files, ext, ixt, camera_path, manifest = _cam.load_inputs(case)
        prov = {"camera_json": str(camera_path),
                "camera_convention": manifest.get("input_camera_convention"),
                "source": "stage1 采集位姿（米制）" if mode == "capture" else "不喂相机",
                "image_dir": str(Path(files[0]).parent)}
        ext44 = as44_batch(ext)
        if mode == "rgb":
            return files, None, None, ext44, prov
        return files, ext44, np.asarray(ixt, dtype=np.float64), ext44, prov

    # sfm：复用 38 号，只取注册成功的视角，OPENCV 去畸变后 K/外参保持原口径
    spec = spec_from_file_location("hisi_sfm", SCRIPT_DIR / "38_run_hisilicon_sfm.py")
    sfm_mod = module_from_spec(spec)
    spec.loader.exec_module(sfm_mod)
    inputs = sfm_mod.load_sfm_inputs(case, work_dir)
    prov = {"source": "colmap_sfm_results/sparse/0（仅注册视角，OPENCV 去畸变）",
            "n_registered": int(len(inputs["files"])),
            "sfm_dir": str(inputs["sfm_dir"]),
            "sfm_provenance": inputs["sfm_provenance"],
            "image_dir": str(Path(inputs["files"][0]).parent)}
    return (inputs["files"], as44_batch(inputs["w2cs"]),
            np.asarray(inputs["intrinsics"], np.float64), None, prov)


def run_mode(model, mode, case, out_dir, process_res, conf_pcts, max_dist,
             neighbor_check, verify_scale, overwrite, save_images=False):
    print(f"\n{'=' * 70}\n🚀 模式 {mode}", flush=True)
    work_dir = out_dir.parent / f"{mode}_input"
    files, ext_in, ixt_in, ext_target, prov = load_pose_inputs(mode, case, work_dir)
    print(f"🖼️ {len(files)} 图 | {prov['source']}", flush=True)

    from depth_anything_3.utils.pose_align import align_poses_umeyama

    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pred = model.inference(
        [str(p) for p in files], extrinsics=ext_in, intrinsics=ixt_in,
        process_res=process_res, infer_gs=True,
        ref_view_strategy="saddle_balanced", export_dir=None, export_format="")
    dt = time.time() - t0

    depth = np.asarray(pred.depth, dtype=np.float32)
    conf = np.asarray(pred.conf, dtype=np.float32) if pred.conf is not None else None
    K = np.asarray(pred.intrinsics, dtype=np.float64)
    w2c = as44_batch(pred.extrinsics)
    imgs = np.asarray(pred.processed_images)
    print(f"⏱️ 前向 {dt:.1f}s | depth {depth.shape} conf {None if conf is None else conf.shape} "
          f"| K {K.shape} w2c {w2c.shape} | images {imgs.shape}", flush=True)

    # ---------- 坐标链路 + 断言 ----------
    scale_check = None
    if mode == "rgb":
        if ext_target is None:
            raise RuntimeError("[rgb] 缺 stage1 目标相机，无法做事后 Sim(3)")
        R, t, scale = align_poses_umeyama(ext_target, w2c, ransac=len(w2c) >= 10, random_state=42)
        c2w_est = np.linalg.inv(w2c)
        c2w_tgt = np.linalg.inv(ext_target)
        cam_err = np.linalg.norm(scale * (c2w_est[:, :3, 3] @ R.T) + t - c2w_tgt[:, :3, 3], axis=1)
        world = {"name": "stage1 输入 OpenCV 世界（米制，与 depthanything3.ply 同系）",
                 "post_sim3_applied": True, "sim3_scale": float(scale),
                 "camera_err_mean_m": float(cam_err.mean()), "camera_err_max_m": float(cam_err.max())}
        print(f"🎯 事后 Sim(3): scale={scale:.4f} 相机误差 mean={cam_err.mean():.4f} "
              f"max={cam_err.max():.4f} m", flush=True)
    else:
        # 位姿模式：官方已把 depth 归一、外参直接采用输入，这里只做核对，绝不改点
        dev = float(np.abs(w2c[:, :3, :] - ext_in[:, :3, :]).max())
        if dev > 1e-4:
            raise RuntimeError(f"[{mode}] pred.extrinsics 未采用输入相机，偏差 {dev:.3e}；"
                               f"坐标链路不成立，拒绝继续")
        s_ref2est = align_poses_umeyama(ext_in, w2c, ransac=len(w2c) >= 10, random_state=42)[2]
        if abs(s_ref2est - 1.0) > 1e-3:
            raise RuntimeError(f"[{mode}] 对齐后 umeyama(input, pred) scale={s_ref2est:.6f} 不为 1，"
                               f"说明外参未完全采用输入，拒绝继续")
        world = {"name": ("stage1 输入 OpenCV 世界（米制）" if mode == "capture"
                          else "SfM 原生坐标（任意尺度，非米制）"),
                 "post_sim3_applied": False,
                 "extrinsics_vs_input_max_abs_dev": dev,
                 "umeyama_scale_after_align": float(s_ref2est)}
        print(f"✅ 位姿模式核对: pred.ext/输入 最大偏差={dev:.3e} | 对齐后 scale={s_ref2est:.6f} "
              f"→ 官方已归一，不再套 Sim(3)", flush=True)
        R, t, scale = np.eye(3), np.zeros(3), 1.0

        if verify_scale:
            # 复核深度确实被归一：跑一次在 align 之前的状态（depth 原生、外参为对齐后的预测相机），
            # 此时 umeyama(pred->input) 才是官方真正用到的 scale。
            # 注意不能用对齐后的外参去算 scale（那必然得 1.0，会把复核变成恒真）。
            torch.manual_seed(42)
            np.random.seed(42)
            pred_n = model.inference(
                [str(p) for p in files], extrinsics=ext_in, intrinsics=ixt_in,
                align_to_input_ext_scale=False, process_res=process_res, infer_gs=False,
                ref_view_strategy="saddle_balanced", export_dir=None, export_format="")
            d_native = np.asarray(pred_n.depth, dtype=np.float32)
            w2c_n = as44_batch(pred_n.extrinsics)
            s_api = align_poses_umeyama(w2c_n, ext_in, ransac=len(w2c) >= 10,
                                        random_state=42)[2]  # 与官方同向：pred -> input
            ratio = float(np.median(d_native / depth))
            rel = abs(ratio - s_api) / s_api
            cand = {
                "official_scale_pred_to_input": float(s_api),
                "native_over_aligned_depth_ratio": ratio,
                "rel_err": float(rel),
                "depth_factor_to_input_world": float(1.0 / s_api),
                "verdict": ("depth 已被官方按 scale 归一（pred.depth = 原生 / scale）"
                            if rel < 1e-3 else "⚠️ 深度缩放与 umeyama scale 不匹配"),
                "max_abs_depth_diff": float(np.abs(d_native - depth).max()),
                "noalign_extrinsics_vs_input_max_abs_dev": float(
                    np.abs(w2c_n[:, :3, :] - ext_in[:, :3, :]).max()),
            }
            if rel >= 1e-3:
                raise RuntimeError(f"[{mode}] 深度缩放复核失败: {cand}")
            scale_check = cand
            print(f"🔬 深度缩放复核: 官方 scale={s_api:.6f}（深度×{1.0 / s_api:.4f} 进输入世界）"
                  f" | native/aligned 中位比={ratio:.6f} 相对误差={rel:.2e} → {cand['verdict']}",
                  flush=True)

    np.savez_compressed(
        out_dir / "da3_depth.npz", depth=depth,
        conf=np.zeros_like(depth) if conf is None else conf,
        intrinsics=K, extrinsics=w2c,
        image_shape=np.asarray(depth.shape[-2:]),
        image_names=np.asarray([Path(p).name for p in files]),
        # SAVE_IMAGES=0 时留空占位：59 号据此判断能否直接复用，缺失就要求重跑
        images=to_uint8(imgs) if save_images else np.zeros((0,), np.uint8),
        camera_input_extrinsics=np.zeros((0, 4, 4)) if ext_in is None else ext_in,
        camera_input_intrinsics=np.zeros((0, 3, 3)) if ixt_in is None else np.asarray(ixt_in),
        camera_target_extrinsics=np.zeros((0, 4, 4)) if ext_target is None else ext_target,
        sim3_rotation=R, sim3_translation=t, sim3_scale=np.asarray(scale),
        note=np.asarray(f"mode={mode}; depth/extrinsics 为官方 prediction 原值; "
                        f"post_sim3_applied={world['post_sim3_applied']}"))

    # ---------- 点云 ----------
    reports = []
    for pct in conf_pcts:
        thr = -np.inf if (pct <= 0 or conf is None) else float(np.percentile(conf, pct))
        pts, cols, views = unproject(depth, K, w2c, imgs, conf, thr)
        if len(pts) == 0:
            print(f"⚠️ conf p{pct:g} 无有效点", flush=True)
            continue
        pts_w = scale * (pts.astype(np.float64) @ R.T) + t
        tag = f"conf{int(pct):02d}"
        info = write_ply(out_dir / f"pointcloud_{tag}.ply", pts_w.astype(np.float32), cols,
                         comment=f"DA3 {mode} depth unprojection, conf>p{int(pct)}, world={mode}",
                         overwrite=overwrite)
        cams = np.linalg.inv(w2c)[:, :3, 3]
        cams_w = scale * (cams @ R.T) + t
        dist = np.linalg.norm(pts_w - cams_w.mean(0), axis=1)
        info.update({
            "conf_percentile": pct, "conf_threshold": None if thr == -np.inf else thr,
            "bbox_min": pts_w.min(0).round(4).tolist(), "bbox_max": pts_w.max(0).round(4).tolist(),
            "dist_to_cam_mean": {f"p{q}": round(float(np.percentile(dist, q)), 4)
                                 for q in (50, 90, 99)},
            "frac_point_beyond_5m": round(float((dist > 5).mean()), 4),
            "per_view_points": np.bincount(views, minlength=len(files)).tolist(),
        })
        reports.append(info)
        print(f"✅ {tag}: {info['n_points']:,} 点 ({info['bytes'] / 1e6:.1f}MB) "
              f"bbox={info['bbox_min']}~{info['bbox_max']} >5m={info['frac_point_beyond_5m']:.1%}", flush=True)

    if max_dist > 0 and conf is not None:
        thr = float(np.percentile(conf, 80))
        pts, cols, _ = unproject(depth, K, w2c, imgs, conf, thr, max_dist=max_dist)
        if len(pts):
            pts_w = scale * (pts.astype(np.float64) @ R.T) + t
            info = write_ply(out_dir / f"pointcloud_conf80_d{max_dist:g}m.ply",
                             pts_w.astype(np.float32), cols,
                             comment=f"DA3 {mode}, conf>p80, depth<={max_dist}", overwrite=overwrite)
            info.update({"conf_percentile": 80, "conf_threshold": thr, "max_dist": max_dist})
            reports.append(info)
            print(f"✅ conf p80 + depth<={max_dist}: {info['n_points']:,} 点", flush=True)

    # ---------- 与该模式正式高斯 PLY 的最近邻核对 ----------
    neighbor = None
    gaussian_ply = case / GAUSS_PLY[mode]
    if neighbor_check and gaussian_ply.is_file() and reports:
        try:
            from scipy.spatial import cKDTree
            _, gxyz = read_ply_xyz(gaussian_ply, nmax=1_200_000)
            rng = np.random.default_rng(0)
            gsub = gxyz[rng.choice(len(gxyz), min(150_000, len(gxyz)), replace=False)]
            ref = max(reports, key=lambda r: r["n_points"])
            _, pxyz = read_ply_xyz(Path(ref["path"]), nmax=1_200_000)
            psub = pxyz[rng.choice(len(pxyz), min(150_000, len(pxyz)), replace=False)]
            d_g2p, _ = cKDTree(psub).query(gsub, k=1, workers=-1)
            d_p2g, _ = cKDTree(gsub).query(psub, k=1, workers=-1)
            neighbor = {
                "reference": ref["path"], "gaussian_ply": str(gaussian_ply),
                "n_gaussian_sampled": int(len(gsub)), "n_point_sampled": int(len(psub)),
                "gaussian_to_point": {f"p{q}": round(float(np.percentile(d_g2p, q)), 4)
                                      for q in (10, 50, 90, 99)},
                "point_to_gaussian": {f"p{q}": round(float(np.percentile(d_p2g, q)), 4)
                                      for q in (10, 50, 90, 99)},
                "frac_gaussian_within_2cm": round(float((d_g2p <= 0.02).mean()), 4),
                "frac_gaussian_beyond_10cm": round(float((d_g2p > 0.10).mean()), 4),
            }
            print(f"🔍 高斯→点云 p50={neighbor['gaussian_to_point']['p50']} "
                  f"≤2cm={neighbor['frac_gaussian_within_2cm']:.1%} | "
                  f"点云→高斯 p50={neighbor['point_to_gaussian']['p50']}", flush=True)
        except Exception as exc:  # 核对失败不掩盖主结果
            neighbor = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"⚠️ 最近邻核对失败: {exc}", flush=True)

    summary = {
        "mode": mode, "case": case.name, "protocol": "three_mode_depth_unproject",
        "process_res": process_res, "n_views": len(files),
        "image_names": [Path(p).name for p in files], "input": prov,
        "world": world, "infer_seconds": round(dt, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
        "depth_shape": list(depth.shape), "depth_median": float(np.median(depth)),
        "depth_unit": "m" if mode in ("rgb", "capture") else "SfM 任意单位",
        "depth_scale_verification": scale_check,
        "pointclouds": reports, "neighbor_vs_gaussian": neighbor,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "仅评估 DA3 深度几何；不含训练/优化；不代表画质验收",
    }
    dump_json(out_dir / "summary.json", summary)
    print(f"🎉 模式 {mode} 完成: {out_dir}", flush=True)
    return summary


def main():
    case = Path(os.environ.get("CASE", DEFAULT_CASE))
    modes = [m.strip() for m in os.environ.get("MODES", "rgb").split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad or not modes:
        sys.exit(f"❌ MODES 非法: {bad or modes}，可选 {MODES}")
    process_res = int(os.environ.get("PROCESS_RES", "704"))
    model_dir = os.environ.get("DA3_MODEL_DIR", "") or os.environ.get("DA3_HUMAN_MODEL_DIR", "")
    conf_pcts = [float(x) for x in os.environ.get("CONF_PCTS", "0,40,80").split(",") if x.strip()]
    max_dist = float(os.environ.get("MAX_DIST", "0"))
    out_root = Path(os.environ.get("OUT_DIR", str(case / "depthanything3_pointcloud/modes")))
    neighbor_check = os.environ.get("NEIGHBOR_CHECK", "1") == "1"
    verify_scale = os.environ.get("VERIFY_SCALE", "1") == "1"
    overwrite = os.environ.get("OVERWRITE", "0") == "1"
    save_images = os.environ.get("SAVE_IMAGES", "0") == "1"
    if not case.is_dir():
        sys.exit(f"❌ 案例目录不存在: {case}")
    if not (Path(model_dir) / "model.safetensors").is_file():
        sys.exit(f"❌ DA3 权重缺失: {model_dir}")

    from depth_anything_3.api import DepthAnything3
    print(f"🏋️ 加载原生 DA3: {model_dir}", flush=True)
    model = DepthAnything3.from_pretrained(model_dir).to("cuda").eval()

    summaries = {}
    for mode in modes:
        out_dir = out_root / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        summaries[mode] = run_mode(model, mode, case, out_dir, process_res, conf_pcts,
                                   max_dist, neighbor_check, verify_scale, overwrite,
                                   save_images)

    dump_json(out_root / "modes_summary.json", {
        "case": case.name, "modes": modes, "process_res": process_res,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "world_note": "rgb 事后 Sim(3) 到 stage1 米制；capture 官方归一后即 stage1 米制；"
                      "sfm 官方归一后为 SfM 任意尺度",
        "per_mode": summaries})
    print(f"\n🎉 全部完成: {out_root}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""用官方反投影函数 + 官方 exporter 复核 55 号手写点云，并导出官方原生点云。

三件事：
  1. 对拍：以 55 号落盘的 depth/conf/K/w2c 为同一输入，分别跑官方
     `_depths_to_world_points_with_colors` 与 55 号 `unproject`，逐点比最大偏差。
  2. 官方原生导出：`export_to_glb`（官方点云 glb，含自适应 conf 阈值与 1M 下采样）、
     `export_to_colmap`（官方 COLMAP 模型，points3D 为原生反投影点）。
  3. 输出官方版 PLY（官方函数生成 + 与 55 相同的 Sim(3) 到输入世界），与手写版并列。

Env:
  CASE, PROCESS_RES, DA3_MODEL_DIR, OUT_DIR（默认 CASE/depthanything3_pointcloud）, NPZ
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from importlib.util import module_from_spec, spec_from_file_location  # noqa: E402

_spec55 = spec_from_file_location("pc55", SCRIPT_DIR / "55_export_da3_pointcloud.py")
_pc = module_from_spec(_spec55)
_spec55.loader.exec_module(_pc)

DEFAULT_CASE = "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered"


def main():
    case = Path(os.environ.get("CASE", DEFAULT_CASE))
    out_dir = Path(os.environ.get("OUT_DIR", str(case / "depthanything3_pointcloud")))
    npz_path = Path(os.environ.get("NPZ", str(out_dir / "da3_depth.npz")))
    process_res = int(os.environ.get("PROCESS_RES", "704"))
    model_dir = os.environ.get("DA3_MODEL_DIR", "") or os.environ.get("DA3_HUMAN_MODEL_DIR", "")
    if not npz_path.is_file():
        sys.exit(f"❌ 缺 55 号落盘: {npz_path}")

    z = np.load(npz_path, allow_pickle=False)
    depth = z["depth"].astype(np.float32)
    conf = z["conf"].astype(np.float32)
    K = z["intrinsics"].astype(np.float64)
    w2c = z["extrinsics"].astype(np.float64)
    R, t, scale = z["sim3_rotation"], z["sim3_translation"], float(z["sim3_scale"])
    files, _, _, _, _ = _pc._cam.load_inputs(case)
    print(f"📂 复用 55 号落盘: depth {depth.shape} sim3 scale={scale:.4f}", flush=True)

    # 重跑一次同条件前向，仅为拿 processed_images（官方导出需要颜色）并校验确定性
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.export.glb import _depths_to_world_points_with_colors

    model = DepthAnything3.from_pretrained(model_dir).to("cuda").eval()
    torch.manual_seed(42)
    np.random.seed(42)
    pred = model.inference(
        [str(p) for p in files], extrinsics=None, intrinsics=None,
        process_res=process_res, infer_gs=True,
        ref_view_strategy="saddle_balanced", export_dir=None, export_format="")
    imgs = np.asarray(pred.processed_images)
    depth2 = np.asarray(pred.depth, dtype=np.float32)
    det = float(np.abs(depth2 - depth).max())
    print(f"🔁 同 seed 重跑 depth 与落盘值最大差 {det:.3e}（确定性检查）", flush=True)
    if imgs.shape[:3] != depth.shape:
        sys.exit(f"❌ 图像与深度尺寸不一致: {imgs.shape} vs {depth.shape}")

    thr40 = float(np.percentile(conf, 40))
    # ---- 官方函数 ----
    p_off, c_off = _depths_to_world_points_with_colors(
        depth, K, w2c, imgs, conf, thr40)
    # ---- 55 号手写实现，同一输入 ----
    p_mine, c_mine, _ = _pc.unproject(depth, K, w2c, imgs, conf, thr40)
    print(f"📊 官方 {len(p_off):,} 点 / 手写 {len(p_mine):,} 点", flush=True)

    if len(p_off) != len(p_mine):
        sys.exit(f"❌ 点数不一致，无法逐点对拍: {len(p_off)} vs {len(p_mine)}")
    d = np.linalg.norm(p_off.astype(np.float64) - p_mine.astype(np.float64), axis=1)
    col_eq = bool(np.array_equal(c_off, c_mine))
    check = {
        "n_points": int(len(p_off)),
        "conf_threshold_p40": thr40,
        "xyz_max_abs_dev_m": float(d.max()),
        "xyz_p999_dev_m": float(np.percentile(d, 99.9)),
        "colors_identical": col_eq,
        "verdict": "PASS" if (d.max() < 1e-5 and col_eq) else "FAIL",
    }
    print(f"🎯 对拍: 最大偏差 {check['xyz_max_abs_dev_m']:.3e}m, "
          f"p99.9 {check['xyz_p999_dev_m']:.3e}m, 颜色一致={col_eq} → {check['verdict']}", flush=True)

    # 官方函数结果 + 同一 Sim(3) → 输入世界，落盘供直接对比
    p_off_w = scale * (p_off.astype(np.float64) @ R.T) + t
    off_ply_path = out_dir / "pointcloud_official_conf40.ply"
    if off_ply_path.exists():
        off_ply = {"path": str(off_ply_path), "n_points": int(len(p_off)),
                   "skipped": "已存在，不覆盖"}
        print(f"⏭️ 官方版 PLY 已存在，保留: {off_ply_path}", flush=True)
    else:
        off_ply = _pc.write_ply(off_ply_path, p_off_w.astype(np.float32), c_off,
                                comment="official _depths_to_world_points_with_colors, conf>p40, "
                                        "same Sim(3) to stage1 input world")
    print(f"✅ 官方版 PLY: {off_ply['path']} ({off_ply['n_points']:,} 点)", flush=True)

    # ---- 官方 exporter：glb（原生点云导出）----
    exports = {}
    try:
        from depth_anything_3.utils.export.glb import export_to_glb
        gdir = out_dir / "official_glb"
        gdir.mkdir(parents=True, exist_ok=True)
        gpath = gdir / "scene.glb"
        if gpath.exists():
            exports["glb"] = {"path": str(gpath), "bytes": gpath.stat().st_size, "reused": True}
            print(f"⏭️ 官方 glb 已存在，复用: {gpath}", flush=True)
        else:
            path = export_to_glb(pred, str(gdir), num_max_points=1_000_000, show_cameras=False,
                                 export_depth_vis=False)
            exports["glb"] = {"path": str(path), "bytes": os.path.getsize(path)}
            print(f"✅ 官方 glb: {path} ({os.path.getsize(path) / 1e6:.1f}MB)", flush=True)
    except Exception as exc:
        exports["glb"] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"⚠️ 官方 glb 导出失败: {exc}", flush=True)

    # ---- 官方 exporter：colmap（points3D 为原生反投影点）----
    try:
        from depth_anything_3.utils.export.colmap import export_to_colmap
        cdir = out_dir / "official_colmap"
        cdir.mkdir(parents=True, exist_ok=True)
        if not (cdir / "points3D.bin").exists():
            export_to_colmap(pred, str(cdir), [str(p) for p in files],
                             conf_thresh_percentile=40.0)
        import pycolmap
        rec = pycolmap.Reconstruction(str(cdir))
        pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
        exports["colmap"] = {"dir": str(cdir), "n_points3D": int(len(pts)),
                             "xyz_min": pts.min(0).round(4).tolist(),
                             "xyz_max": pts.max(0).round(4).tolist()}
        if len(pts) == len(p_off):
            # points3D 按 id 迭代的顺序与函数输出不同，逐点相减无意义，改用最近邻判断点集
            from scipy.spatial import cKDTree
            dd, _ = cKDTree(p_off.astype(np.float64)).query(pts, k=1, workers=-1)
            exports["colmap"]["vs_function_nn_max_m"] = float(dd.max())
            exports["colmap"]["vs_function_nn_p999_m"] = float(np.percentile(dd, 99.9))
            print(f"✅ 官方 colmap: {len(pts):,} 个 points3D，"
                  f"与函数点集最近邻 max={dd.max():.2e}m", flush=True)
        else:
            print(f"✅ 官方 colmap: {len(pts):,} 个 points3D（点数与函数不同，跳过点集比对）",
                  flush=True)
    except Exception as exc:
        exports["colmap"] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"⚠️ 官方 colmap 导出失败: {exc}", flush=True)

    summary = {
        "case": case.name, "checked_npz": str(npz_path),
        "determinism_rerun_depth_max_abs_diff": det,
        "official_vs_handwritten": check,
        "official_exports": exports,
        "note": "对拍输入为同一份 depth/conf/K/w2c/imgs；官方函数与手写实现点序相同",
    }
    _pc.dump_json(out_dir / "verify_official_summary.json", summary)
    print("🎉 复核完成", flush=True)


if __name__ == "__main__":
    main()

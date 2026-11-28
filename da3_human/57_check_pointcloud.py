#!/usr/bin/env python3
"""核对 DA3 点云与已交付高斯的几何一致性，并输出三视图。

不生成新几何，只做两件事：
  1. 双向最近邻：高斯中心 → 点云、点云 → 高斯中心，判断两者是否同一表面；
  2. 三视图散点（按 RGB 上色）+ 相机中心，直接肉眼判断点云贴不贴物体。

Env:
  CASE, OUT_DIR（默认 CASE/depthanything3_pointcloud）, GAUSS_PLY（默认 CASE/depthanything3.ply）
  POINT_PLY（默认 OUT_DIR/pointcloud_official_conf40.ply）
  SAMPLE_GAUSS / SAMPLE_POINT / PLOT_SAMPLE
"""
import os
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from importlib.util import module_from_spec, spec_from_file_location  # noqa: E402

_spec55 = spec_from_file_location("pc55", SCRIPT_DIR / "55_export_da3_pointcloud.py")
_pc = module_from_spec(_spec55)
_spec55.loader.exec_module(_pc)

DEFAULT_CASE = "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered"


def read_ply_rgb(path, nmax=None):
    """读 xyz + rgb；按 property 声明类型算 stride（rgb 是 uchar）。"""
    with open(path, "rb") as f:
        nver = None
        props = []
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            if line.startswith("element vertex"):
                nver = int(line.split()[-1])
            elif line.startswith("property") and nver is not None:
                parts = line.split()
                props.append((parts[2], _pc.PLY_TYPES[parts[1]]))
            elif line == "end_header":
                break
        dt = np.dtype(props)
        take = nver if nmax is None or nmax >= nver else nmax
        buf = np.frombuffer(f.read(take * dt.itemsize), dtype=dt)
        xyz = np.stack([buf["x"], buf["y"], buf["z"]], axis=1).astype(np.float64)
        names = buf.dtype.names
        if {"red", "green", "blue"} <= set(names):
            rgb = np.stack([buf["red"], buf["green"], buf["blue"]], axis=1)
        else:
            rgb = None
        return nver, xyz, rgb


def main():
    case = Path(os.environ.get("CASE", DEFAULT_CASE))
    out_dir = Path(os.environ.get("OUT_DIR", str(case / "depthanything3_pointcloud")))
    gauss_ply = Path(os.environ.get("GAUSS_PLY", str(case / "depthanything3.ply")))
    point_ply = Path(os.environ.get("POINT_PLY", str(out_dir / "pointcloud_official_conf40.ply")))
    n_g = int(os.environ.get("SAMPLE_GAUSS", "200000"))
    n_p = int(os.environ.get("SAMPLE_POINT", "1200000"))
    n_plot = int(os.environ.get("PLOT_SAMPLE", "500000"))
    # 多档点云一起核对：conf>p0 与高斯同量级，才是"高斯是否忠实于自身深度"的对照
    tiers = [p for p in [point_ply, out_dir / "pointcloud_official_conf40.ply",
                         out_dir / "pointcloud_conf00.ply",
                         out_dir / "pointcloud_conf80.ply"] if p.is_file()]
    tiers = list(dict.fromkeys(tiers))
    for p in (gauss_ply, *tiers):
        if not p.is_file():
            sys.exit(f"❌ 缺文件: {p}")

    from scipy.spatial import cKDTree

    n_gv, gxyz, _ = read_ply_rgb(gauss_ply, nmax=1_500_000)
    fin_g = np.isfinite(gxyz).all(1)
    gxyz = gxyz[fin_g]
    rng = np.random.default_rng(0)
    gsub = gxyz[rng.choice(len(gxyz), min(n_g, len(gxyz)), replace=False)]
    print(f"📂 高斯 {n_gv:,}（读前 {len(gxyz):,}，抽样 {len(gsub):,}）", flush=True)

    stats = {
        "gaussian_ply": str(gauss_ply), "n_gaussian_total": int(n_gv),
        "n_gaussian_sampled": int(len(gsub)),
        "pointclouds": [],
    }

    cam_npz = case / "depthanything3/cameras.npz"
    cam = None
    if cam_npz.is_file():
        e = np.load(cam_npz)["extrinsics"]
        cam = np.einsum("nij,nj->ni", -e[:, :, :3].transpose(0, 2, 1), e[:, :, 3])
        stats["camera_centers"] = cam.round(3).tolist()

    def q(a):
        return {f"p{x}": round(float(np.percentile(a, x)), 4) for x in (10, 50, 90, 99)}

    plot_data = None
    for tier in tiers:
        n_pv, pxyz, prgb = read_ply_rgb(tier)
        fin_p = np.isfinite(pxyz).all(1)
        pxyz, prgb = pxyz[fin_p], prgb[fin_p]
        psub = pxyz[rng.choice(len(pxyz), min(n_p, len(pxyz)), replace=False)]
        d_g2p, _ = cKDTree(psub).query(gsub, k=1, workers=-1)
        d_p2g, _ = cKDTree(gsub).query(psub, k=1, workers=-1)
        item = {
            "point_ply": str(tier), "n_point_total": int(n_pv),
            "gaussian_to_point_nn_m": q(d_g2p),
            "point_to_gaussian_nn_m": q(d_p2g),
            "frac_gaussian_within_2cm": round(float((d_g2p <= 0.02).mean()), 4),
            "frac_gaussian_within_5cm": round(float((d_g2p <= 0.05).mean()), 4),
            "frac_gaussian_beyond_10cm": round(float((d_g2p > 0.10).mean()), 4),
            "point_bbox_min": pxyz.min(0).round(3).tolist(),
            "point_bbox_max": pxyz.max(0).round(3).tolist(),
        }
        if cam is not None:
            dc = np.linalg.norm(pxyz - cam.mean(0), axis=1)
            item["point_dist_to_cam_mean_m"] = q(dc)
            item["frac_point_beyond_5m"] = round(float((dc > 5).mean()), 4)
        stats["pointclouds"].append(item)
        print(f"🔍 {tier.name}: 高斯→点云 {item['gaussian_to_point_nn_m']} "
              f"≤2cm={item['frac_gaussian_within_2cm']:.1%} "
              f">10cm={item['frac_gaussian_beyond_10cm']:.1%}", flush=True)
        if tier == point_ply:
            plot_data = (pxyz, prgb)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if plot_data is None:
        n_pv, pxyz, prgb = read_ply_rgb(tiers[0])
        plot_data = (pxyz[np.isfinite(pxyz).all(1)], prgb[np.isfinite(pxyz).all(1)])
    pxyz, prgb = plot_data
    idx = rng.choice(len(pxyz), min(n_plot, len(pxyz)), replace=False)
    P = pxyz[idx]
    C = prgb[idx].astype(np.float32) / 255.0
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.8), facecolor="#0e1116")
    # 世界是 Y-up（stage1 OpenGL c2w 转 OpenCV w2c 后仍 Y 向上）：正面必须取 (X,Y)
    views = [("front  X-Y (Y up)", 0, 1), ("side  Z-Y", 2, 1), ("top  X-Z", 0, 2)]
    for ax, (title, i, j) in zip(axes, views):
        ax.set_facecolor("#0e1116")
        ax.scatter(P[:, i], P[:, j], c=C, s=0.35, linewidths=0, alpha=0.75)
        if cam is not None:
            ax.scatter(cam[:, i], cam[:, j], c="#00e5ff", s=45, marker="^",
                       edgecolors="white", linewidths=0.6, label="cameras")
            ax.legend(loc="upper right", fontsize=8, facecolor="#0e1116",
                      labelcolor="white", framealpha=0.6)
        ax.set_title(title, color="white", fontsize=12)
        ax.set_aspect("equal")
        ax.tick_params(colors="#9aa4b2", labelsize=8)
        for s in ax.spines.values():
            s.set_color("#2a3140")
        ax.grid(color="#1d232e", linewidth=0.5)
    fig.suptitle(f"DA3 official depth pointcloud ({len(pxyz):,} pts, conf>p40) — "
                 f"stage1 input world", color="white", fontsize=13)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_png = fig_dir / "pointcloud_three_views.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, facecolor="#0e1116")
    plt.close(fig)
    print(f"🖼️ {out_png}", flush=True)
    stats["figure"] = str(out_png)

    _pc.dump_json(out_dir / "check_pointcloud_summary.json", stats)
    print("🎉 核对完成", flush=True)


if __name__ == "__main__":
    main()

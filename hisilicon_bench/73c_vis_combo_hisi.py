#!/usr/bin/env python3
"""73c_vis_combo_hisi.py — 海思 34 例：每个 case 一页「预测深度 + 斜侧点云」B003 vs E6 合成图（无 GT）。

布局（一张 png，给 72 号挂附页）：
  左块 3 行 × 2 列：行 = B003 / E6 / |Δz|（第 3 行左格放输入图），列 = 渲染 RGB / 预测深度 z
  右块 2 行 × 1 列：同一斜侧虚拟相机下的高斯中心点云，上 B003 / 下 E6，按深度着色，
                    不透明度 < 0.1 的高斯不画（与 E7 deck「可见高斯」口径一致）
斜侧相机：以 view0 的光轴为基准绕世界 Y 轴偏转 +35°，目标点 = 不透明度加权的中位点，
距离 = 1.5 × 加权 p90 半径；两臂共用同一相机、同一色标。
没有 GT：看的是几何结构差异（floater / 表面厚度 / 细长物体），不是正确性。

Env 同 73b（B003_ROOT / E6_ROOT / E6_ARM / REPO / CONFIG / DATA_ROOT / CASES / S / OUT_DIR）。
"""
import importlib.util
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_b73", os.path.join(HERE, "73b_vis_depth_hisi.py"))
b73 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b73)
load_ply = b73.load_ply


def oblique_camera(c2ws, z_center, means, opac):
    """以 view0 为基准的斜侧虚拟相机，返回 (R 列=相机轴, C 光心)。
    目标点 = view0 中心射线上的点（深度 z_center，取自预测深度图中心像素——主体通常在画面中央），
    距离 = 2.2×z_center；绕输入相机的平均「上」轴偏转 40°，再俯视 20°。"""
    c2w0 = c2ws[0]
    fwd = c2w0[:3, 2] / np.linalg.norm(c2w0[:3, 2])
    C0 = c2w0[:3, 3]
    if not np.isfinite(z_center) or z_center <= 0:
        w = opac.astype(np.float64)
        w = w / max(w.sum(), 1e-9)
        order = np.argsort(means[:, 1])
        cs = np.cumsum(w[order])
        target = np.array([np.interp(0.5, cs, means[order, k]) for k in range(3)])
        z_center = float(np.linalg.norm(target - C0))
    target = C0 + fwd * z_center
    # 场景「上」方向 = 输入相机 y 轴（OpenCV y 向下）的平均再取反
    up = -np.mean([c[:3, 1] for c in c2ws], axis=0)
    up /= np.linalg.norm(up)

    def _rot(v, axis, deg):
        ax = axis / np.linalg.norm(axis)
        a = np.deg2rad(deg)
        return (v * np.cos(a) + np.cross(ax, v) * np.sin(a) + ax * (ax @ v) * (1 - np.cos(a)))

    fwd = _rot(fwd, up, 40.0)                       # 偏航 40°
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    fwd = _rot(fwd, right, -20.0)                   # 俯视 20°（朝上看一眼结构）
    fwd /= np.linalg.norm(fwd)
    C = target - fwd * 2.2 * z_center
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    R = np.stack([right, up2, fwd], axis=1)   # 列 = 相机轴在世界系
    return R, C


def project_scatter(ax, means, opac, R, C, vmin, vmax, n_max=250_000):
    m = opac >= 0.1
    p = means[m]
    z_all = (p - C) @ R[:, 2]
    keep = z_all > 1e-6
    p, z_all = p[keep], z_all[keep]
    if len(p) > n_max:
        idx = np.random.default_rng(0).choice(len(p), n_max, replace=False)
        p, z_all = p[idx], z_all[idx]
    x = (p - C) @ R[:, 0] / z_all
    y = (p - C) @ R[:, 1] / z_all
    order = np.argsort(-z_all)              # 远的先画
    sc = ax.scatter(x[order], y[order], c=z_all[order], s=0.25, cmap="turbo_r",
                    vmin=vmin, vmax=vmax, linewidths=0, rasterized=True)
    lim = 0.9
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 0.75, lim * 0.75)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    return sc


def main():
    data_root = os.environ.get("DATA_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    b003_root = os.environ.get("B003_ROOT", "/mnt/d/output/results/hisilicon_bench/b003")
    e6_root = os.environ.get("E6_ROOT", "/mnt/d/output/results/hisilicon_bench/e6_depthsup_120k")
    e6_arm = os.environ.get("E6_ARM", "e6_depthsup_120k")
    repo = os.environ.get("REPO", "/mnt/c/code/2Xplat")
    S = int(os.environ.get("S", "704"))
    out_dir = os.environ.get("OUT_DIR", "/mnt/d/output/results/hisilicon_bench/vis_combo_hisi")
    os.makedirs(out_dir, exist_ok=True)
    cases = os.environ.get("CASES", "").split() or [f"case{i}" for i in range(1, 35)]
    import glob

    def find_ply(root, case, arm):
        hits = glob.glob(os.path.join(root, case, f"{arm}_*.ply"))
        if not hits:
            sys.exit(f"❌ {case}: 找不到 {root}/{case}/{arm}_*.ply")
        return hits[0]

    for case in cases:
        png = os.path.join(out_dir, f"{case}_combo.png")
        if os.path.isfile(png) and os.environ.get("FORCE", "0") != "1":
            print(f"⏭️ {case} 已有", flush=True)
            continue
        cam_json = os.path.join(data_root, f"{case}_nopose_recentered", "cameras_mvp.json")
        plies = {"B003 (E3 80K)": find_ply(b003_root, case, "b003"),
                 "E6 depth supervision (120K)": find_ply(e6_root, case, e6_arm)}
        res = {nm: b73.render_arm(p, cam_json, repo, os.environ.get(
            "CONFIG", os.path.join(os.path.dirname(HERE), "finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml")),
            S, [0])[0] for nm, p in plies.items()}
        names = list(plies)
        b, e = res[names[0]], res[names[1]]
        gt = np.asarray(Image.open(b["gt"]).convert("RGB").resize((S, S)), dtype=np.float32) / 255
        valid = b["zconf"] & e["zconf"]
        zmax = float(np.percentile(np.concatenate([b["z"][valid], e["z"][valid]]), 98)) if valid.any() else 1.0
        diff = np.ma.masked_where(~valid, np.abs(e["z"] - b["z"]))

        # 点云：两臂共用斜侧相机（按 B003 的分布定，E6 沿用），共用色标
        s73 = b73._load_73()
        c2ws, _, _, _ = s73.cams_from_mvp_json(cam_json, repo, os.environ.get(
            "CONFIG", os.path.join(os.path.dirname(HERE), "finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml")))
        mB, _, _, oB, _, _ = load_ply(plies[names[0]])
        mE, _, _, oE, _, _ = load_ply(plies[names[1]])
        zc = float(b["z"][S // 2, S // 2]) if b["zconf"][S // 2, S // 2] else float("nan")
        R, C = oblique_camera(c2ws, zc, mB, oB)
        zB = ((mB - C) @ R[:, 2])[oB >= 0.1]
        zE = ((mE - C) @ R[:, 2])[oE >= 0.1]
        zmin = float(np.percentile(np.concatenate([zB, zE]), 2))
        zmax_pc = float(np.percentile(np.concatenate([zB, zE]), 98))

        fig = plt.figure(figsize=(16, 9), constrained_layout=True)
        outer = fig.add_gridspec(1, 2, width_ratios=[2.0, 1.3])
        gl = outer[0].subgridspec(3, 2)
        gr = outer[1].subgridspec(2, 1)
        for r, (nm, d) in enumerate(zip(names, (b, e))):
            ax = fig.add_subplot(gl[r, 0]); ax.imshow(d["rgb"]); ax.set_ylabel(nm, fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            ax = fig.add_subplot(gl[r, 1])
            im = ax.imshow(np.ma.masked_where(~d["zconf"], d["z"]), cmap="turbo_r", vmin=0, vmax=zmax)
            ax.set_xticks([]); ax.set_yticks([])
        ax = fig.add_subplot(gl[2, 0]); ax.imshow(gt); ax.set_ylabel("|E6 - B003| depth", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        ax = fig.add_subplot(gl[2, 1])
        imd = ax.imshow(diff, cmap="magma", vmin=0, vmax=max(0.2, float(np.percentile(diff[valid], 98)) if valid.any() else 1))
        ax.set_xticks([]); ax.set_yticks([])
        for i, (nm, m_, o_) in enumerate(((names[0], mB, oB), (names[1], mE, oE))):
            ax = fig.add_subplot(gr[i])
            sc = project_scatter(ax, m_, o_, R, C, zmin, zmax_pc)
            ax.set_title(f"point cloud (oblique 40°, tilt 20°) · {nm.split(' (')[0]} · opacity>=0.1", fontsize=10)
        for c, t in enumerate(["render", "pred depth z (no GT)"]):
            fig.axes[c].set_title(t, fontsize=10)
        fig.axes[4].set_ylabel("|E6 - B003| depth", fontsize=11)
        cb1 = fig.colorbar(im, ax=[fig.axes[1], fig.axes[3]], shrink=0.6, label="z (scene units)")
        cb2 = fig.colorbar(imd, ax=[fig.axes[5]], shrink=0.8, label="|Δz|")
        cb3 = fig.colorbar(sc, ax=[fig.axes[6], fig.axes[7]], shrink=0.6, label="z (scene units)")
        med = float(np.median(diff)) if valid.any() else float("nan")
        fig.suptitle(f"{case} · left: predicted depth (rows B003 / E6 / |dz|, median |dz|={med:.3f}) · "
                     f"right: Gaussian centres from one oblique camera (no GT: floaters / surface thickness / thin structures)",
                     fontsize=12)
        fig.savefig(png, dpi=100)
        plt.close(fig)
        print(f"🖼️ {png}", flush=True)
    print("HISI_VIS_COMBO_DONE")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""73d_vis_cloud3_hisi.py — 海思 34 例：每 case 一张「三视角点云」B003 vs E6 合成图（无 GT）。

与 73c 的区别：73c 右侧只有 1 个斜侧视角；这里 3 个视角 × 2 臂 = 6 格，
让 floater、表面厚度、细长物体在不同方向上都能看到。只读 PLY + cameras_mvp.json，不跑模型、不用 GPU。

布局（16:9，给 72 号挂附页）：
  行 = B003 (E3 80K) / E6 depth supervision (120K)
  列 = 右斜侧（偏航 +40°，俯 20°）/ 左斜侧（偏航 −40°，俯 20°）/ 俯视（俯 65°）
  同一列两臂共用相机与色标（z 沿该视角光轴，2–98 百分位），红三角 = 10 个输入相机位置
  点 = 高斯中心，不透明度 < 0.1 不画（与 73c / E7 deck 口径一致）
相机目标点 = B003 不透明度加权的中位点（73c 用中心像素深度，这里不渲染深度图），距离 2.2× 该点深度。

Env（同 73c）：DATA_ROOT / B003_ROOT / E6_ROOT / E6_ARM / REPO / CONFIG / CASES / OUT_DIR
  OUT_DIR 默认 /mnt/d/output/results/hisilicon_bench/vis_cloud3_hisi
  B003_ARM / B003_LABEL / E6_LABEL（2026-12-24 加）：上面一行的臂与两行的图注可换，
  默认仍是 B003 vs E6；用于「起点谱系 vs 新臂」的点云对照（如 E8-1-A1 26K vs E6-2-A2 20K）。
"""
import glob
import importlib.util
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_c73", os.path.join(HERE, "73c_vis_combo_hisi.py"))
c73 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c73)
load_ply = c73.load_ply

VIEWS = (("右斜侧 40°", 40.0, 20.0), ("左斜侧 40°", -40.0, 20.0), ("俯视 65°", 0.0, 65.0))
OPAC_MIN = 0.1


def view_camera(c2ws, target, z_center, yaw_deg, tilt_down_deg):
    """返回 (R 列=相机轴, C 光心)。几何与 73c.oblique_camera 相同，偏航 / 俯视角参数化。"""
    c2w0 = c2ws[0]
    fwd = c2w0[:3, 2] / np.linalg.norm(c2w0[:3, 2])
    up = -np.mean([c[:3, 1] for c in c2ws], axis=0)
    up /= np.linalg.norm(up)

    def _rot(v, axis, deg):
        ax = axis / np.linalg.norm(axis)
        a = np.deg2rad(deg)
        return v * np.cos(a) + np.cross(ax, v) * np.sin(a) + ax * (ax @ v) * (1 - np.cos(a))

    fwd = _rot(fwd, up, yaw_deg)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    # (right × fwd) = up，所以绕 right 取负角才是俯视（fwd 转向 −up）
    fwd = _rot(fwd, right, -tilt_down_deg)
    fwd /= np.linalg.norm(fwd)
    C = target - fwd * 2.2 * z_center
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    R = np.stack([right, up2, fwd], axis=1)
    return R, C


def prepare(means, opac, R, C, n_max=250_000):
    """可见高斯投影到虚拟相机，返回 (x, y, z, n_total)，远的排在前面。"""
    m = opac >= OPAC_MIN
    p = means[m]
    z_all = (p - C) @ R[:, 2]
    keep = z_all > 1e-6
    p, z_all = p[keep], z_all[keep]
    if len(p) > n_max:
        idx = np.random.default_rng(0).choice(len(p), n_max, replace=False)
        p, z_all = p[idx], z_all[idx]
    x = (p - C) @ R[:, 0] / z_all
    y = (p - C) @ R[:, 1] / z_all
    order = np.argsort(-z_all)
    return x[order], y[order], z_all[order], int(m.sum())


def draw(ax, pts, lim, vmin, vmax, cams, R, C):
    x, y, z_all = pts[:3]
    sc = ax.scatter(x, y, c=z_all, s=0.9, cmap="turbo_r", vmin=vmin, vmax=vmax,
                    linewidths=0, rasterized=True)
    zc = (cams - C) @ R[:, 2]
    ok = zc > 1e-6
    ax.scatter(((cams[ok] - C) @ R[:, 0]) / zc[ok], ((cams[ok] - C) @ R[:, 1]) / zc[ok],
               marker="v", s=42, c="#C00000", edgecolors="white", linewidths=0.6, zorder=5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 0.62, lim * 0.62)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return sc


def frame_lim(pts_list, q=99.0):
    """两臂共用画幅：取两臂投影 |x|、|y|/0.62 的 q 百分位，下限 0.9（≈ 73c 的固定画幅）。"""
    v = np.concatenate([np.abs(np.concatenate([p[0], p[1] / 0.62])) for p in pts_list])
    return float(max(0.9, np.percentile(v, q)))


def main():
    data_root = os.environ.get("DATA_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    b003_root = os.environ.get("B003_ROOT", "/mnt/d/output/results/hisilicon_bench/b003")
    b003_arm = os.environ.get("B003_ARM", "b003")
    e6_root = os.environ.get("E6_ROOT", "/mnt/d/output/results/hisilicon_bench/e6_depthsup_120k")
    e6_arm = os.environ.get("E6_ARM", "e6_depthsup_120k")
    names = (os.environ.get("B003_LABEL", "B003 (E3 80K)"),
             os.environ.get("E6_LABEL", "E6 depth supervision (120K)"))
    repo = os.environ.get("REPO", "/mnt/c/code/2Xplat")
    cfg = os.environ.get("CONFIG", os.path.join(os.path.dirname(HERE), "finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml"))
    out_dir = os.environ.get("OUT_DIR", "/mnt/d/output/results/hisilicon_bench/vis_cloud3_hisi")
    os.makedirs(out_dir, exist_ok=True)
    cases = os.environ.get("CASES", "").split() or [f"case{i}" for i in range(1, 35)]
    font = "/mnt/c/Windows/Fonts/msyh.ttc"
    if os.path.isfile(font):
        font_manager.fontManager.addfont(font)
        bold = "/mnt/c/Windows/Fonts/msyhbd.ttc"
        if os.path.isfile(bold):
            font_manager.fontManager.addfont(bold)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    def find_ply(root, case, arm):
        hits = glob.glob(os.path.join(root, case, f"{arm}_*.ply"))
        if not hits:
            sys.exit(f"❌ {case}: 找不到 {root}/{case}/{arm}_*.ply")
        return hits[0]

    s73 = c73.b73._load_73()
    for case in cases:
        png = os.path.join(out_dir, f"{case}_cloud3.png")
        if os.path.isfile(png) and os.environ.get("FORCE", "0") != "1":
            print(f"⏭️ {case} 已有", flush=True)
            continue
        cam_json = os.path.join(data_root, f"{case}_nopose_recentered", "cameras_mvp.json")
        c2ws, _, _, _ = s73.cams_from_mvp_json(cam_json, repo, cfg)
        mB, _, _, oB, _, _ = load_ply(find_ply(b003_root, case, b003_arm))
        mE, _, _, oE, _, _ = load_ply(find_ply(e6_root, case, e6_arm))
        w = oB.astype(np.float64)
        order = np.argsort(mB[:, 1])
        cs = np.cumsum(w[order]) / max(w.sum(), 1e-9)
        tgt = np.array([np.interp(0.5, cs, mB[order, k]) for k in range(3)])
        zc = float(np.linalg.norm(tgt - c2ws[0][:3, 3]))

        fig = plt.figure(figsize=(16, 9), constrained_layout=True)
        gs = fig.add_gridspec(2, 3)
        grid = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]
        nvis = {}
        for ci, (vname, yaw, tilt) in enumerate(VIEWS):
            R, C = view_camera(c2ws, tgt, zc, yaw, tilt)
            pB = prepare(mB, oB, R, C)
            pE = prepare(mE, oE, R, C)
            nvis[0], nvis[1] = pB[3], pE[3]
            zall = np.concatenate([pB[2], pE[2]])
            vmin, vmax = np.percentile(zall, 2), np.percentile(zall, 98)
            lim = frame_lim((pB, pE))
            for ri, pts in enumerate((pB, pE)):
                sc = draw(grid[ri][ci], pts, lim, vmin, vmax, c2ws[:, :3, 3], R, C)
            fig.colorbar(sc, ax=[grid[0][ci], grid[1][ci]], shrink=0.82, pad=0.02,
                         label="z (scene units)")
            grid[0][ci].set_title(vname, fontsize=14, fontweight="bold")
        for ri, nm in enumerate(names):
            grid[ri][0].set_ylabel(f"{nm}\n可见高斯 {nvis[ri]:,}", fontsize=12, fontweight="bold")
        fig.suptitle(f"{case} · Gaussian centres, opacity ≥ 0.1 · 同一列两臂共用相机与色标 · "
                     f"▼ = 10 个输入相机 · 无 GT", fontsize=13)
        fig.savefig(png, dpi=110)
        plt.close(fig)
        print(f"🖼️ {png}  visible B={nvis[0]:,} E6={nvis[1]:,}", flush=True)
        print(f"PC3_DONE {case}", flush=True)
    print("HISI_VIS_CLOUD3_DONE")


if __name__ == "__main__":
    main()

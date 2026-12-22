#!/usr/bin/env python3
"""74_render_ply_virtual_views.py — 海思每例：按输入左右轨迹范围各外扩 7.5% 渲染 B003 vs E6。

海思每例只有 10 帧、PLY 用全部 10 帧重建，没有留出帧可当外推 GT，因此这里只比画面、不算 PSNR。

外推相机的定义（逐例自适应，MODE=range）：
  1. 用 B003 在输入视角 0 的预测深度估计场景目标中心；
  2. 取 10 个输入相机相对目标中心在水平面内的方位角，找最大空隙，得到这组轨迹实际覆盖的左右范围；
  3. 在左右端点外各扩展该范围的 7.5%（EXTEND_FRAC=0.075，总跨度 +15%）作为左/右外推视角；
  4. 外推相机保持对应输入端点的水平半径和高度，朝向中心点，两臂共用同一组相机与内参；
  5. 若输入接近完整环绕（空隙较小），外扩步长最多取空隙的 1/4，避免左右外推相机重叠。

每例输出：
  <OUT_DIR>/caseN/left_{B,E6}.jpg
  <OUT_DIR>/caseN/right_{B,E6}.jpg
  <OUT_DIR>/caseN/cam_meta.json        # 视角范围、外推角和相机位姿小图数据
  <OUT_DIR>/grid_caseN.jpg             # 2x2 渲染速览（上 B003 / 下 E6）

Env：
  DATA_ROOT / B003_ROOT / E6_ROOT / E6_ARM / REPO / CONFIG / CASES / OUT_DIR / S
  FORCE=1 覆盖已有输出；EXTEND_FRAC 默认 0.075（总跨度 +15%）
WSL（需 gsplat）：
  CASES="case1 case12" OUT_DIR=/mnt/d/output/results/hisilicon_bench/vis_virtual_range \
    ~/miniconda3/envs/mvp/bin/python hisilicon_bench/74_render_ply_virtual_views.py
"""
import glob
import importlib.util
import json
import os
import sys

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_b73", os.path.join(HERE, "73b_vis_depth_hisi.py"))
b73 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b73)
load_ply = b73.load_ply
from gsplat import rasterization  # noqa: E402

NAMES = {"B": "B003 (E3 80K)", "E6": "E6 depth supervision (120K)"}


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("zero-length vector")
    return v / n


def _wrap_deg(v):
    v = (float(v) + 180.0) % 360.0 - 180.0
    return 180.0 if v == -180.0 else v


def _load_gauss(ply):
    means, scales, quats, opac, colors, deg = load_ply(ply)
    return {
        "means_np": means,
        "means": torch.from_numpy(means).cuda(),
        "quats": torch.from_numpy(quats).cuda(),
        "scales": torch.from_numpy(scales).cuda(),
        "opac": torch.from_numpy(opac).cuda().float(),
        "colors": torch.from_numpy(colors).cuda(),
        "deg": deg,
    }


def _w2c(R, C):
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = R.T
    m[:3, 3] = -R.T @ C
    return m


def _render(g, R, C, K, S):
    with torch.no_grad():
        rc, ra, _ = rasterization(
            means=g["means"], quats=g["quats"], scales=g["scales"], opacities=g["opac"],
            colors=g["colors"], viewmats=torch.from_numpy(_w2c(R, C)[None]).cuda().float(),
            Ks=torch.from_numpy(K[None]).cuda().float(), width=S, height=S,
            sh_degree=g["deg"], render_mode="RGB", packed=False)
    rgb = rc[0].clamp(0, 1).cpu().numpy()
    rgb = (rgb + (1 - ra[0].cpu().numpy())).clip(0, 1)  # 白底，同 73b / 主榜口径
    return rgb


def _render_depth(g, R, C, K, S):
    z = (g["means_np"] - C) @ R
    zc = torch.from_numpy(z[:, 2:3].astype(np.float32)).cuda()
    with torch.no_grad():
        rd, ad, _ = rasterization(
            means=g["means"], quats=g["quats"], scales=g["scales"], opacities=g["opac"],
            colors=zc, viewmats=torch.from_numpy(_w2c(R, C)[None]).cuda().float(),
            Ks=torch.from_numpy(K[None]).cuda().float(), width=S, height=S,
            sh_degree=None, render_mode="RGB", packed=False,
            backgrounds=torch.zeros(1, 1, device="cuda"))
    a = ad[0, ..., 0].clamp(min=1e-6)
    return (rd[0, ..., 0] / a).cpu().numpy(), ad[0, ..., 0].cpu().numpy()


def estimate_scene_center(g_b, c2ws, ks, base, S0=176):
    """在 B003 视角 0 的中心区域渲染深度，反投影后取中位数作为场景中心。

    相比直接使用整片 PLY 的中位数，这样不会被背景、地面和大尺度 floater 拉偏；
    对正面近拍（如 case6）也仍能给出正确的场景深度。
    """
    R, C = c2ws[0, :3, :3], c2ws[0, :3, 3]
    sc = S0 / float(base)
    fx, fy, cx, cy = ks[0] * sc
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    z, alpha = _render_depth(g_b, R, C, K, S0)
    yy, xx = np.mgrid[:S0, :S0]
    central = (np.abs(xx - cx) <= 0.17 * S0) & (np.abs(yy - cy) <= 0.20 * S0)
    mask = central & (alpha > 0.5) & np.isfinite(z) & (z > 1e-3)
    if mask.sum() < 32:
        mask = (alpha > 0.5) & np.isfinite(z) & (z > 1e-3)
    if mask.sum() == 0:
        vis = g_b["means_np"][g_b["opac"].cpu().numpy() >= 0.1]
        return np.median(vis, axis=0) if len(vis) else c2ws[:, :3, 3].mean(0)
    zz = z[mask]
    pc = np.stack([(xx[mask] - cx) / fx * zz, (yy[mask] - cy) / fy * zz, zz], axis=1)
    world = C[None, :] + pc @ R.T
    return np.median(world, axis=0)


def occupied_arc(az_deg):
    """返回方位角轨迹覆盖的连续区间（去掉最大空隙）及左右端点。"""
    az = np.asarray(az_deg, dtype=np.float64)
    a = np.sort(np.mod(az, 360.0))
    gaps = np.mod(np.roll(a, -1) - a, 360.0)
    j = int(np.argmax(gaps))
    gap = float(gaps[j])
    start = float(a[(j + 1) % len(a)])
    span = max(0.0, 360.0 - gap)
    t = np.mod(az - start, 360.0)
    i_left = int(np.argmin(t))
    i_right = int(np.argmax(t))
    return {
        "start": start,
        "span": span,
        "gap": gap,
        "t": t,
        "i_left": i_left,
        "i_right": i_right,
    }


def camera_at_azimuth(target, ref_c, az_deg, down_ref):
    """保持参考相机相对中心的高度和水平半径，转到 az_deg 并朝向中心。"""
    rel = ref_c - target
    rho = float(np.hypot(rel[0], rel[2]))
    if rho < 1e-12:
        rho = float(np.linalg.norm(rel))
    a = np.deg2rad(az_deg)
    C = target + np.array([rho * np.sin(a), rel[1], -rho * np.cos(a)], dtype=np.float64)
    fwd = _unit(target - C)
    right = _unit(np.cross(down_ref, fwd))
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=1)
    return R, C


def _pose_xy(C, target, scale):
    rel = C - target
    return [float(rel[0] / scale), float(-rel[2] / scale)]


def _fwd_xy(R):
    f = R[:, 2]
    n = float(np.hypot(f[0], f[2])) + 1e-12
    return [float(f[0] / n), float(-f[2] / n)]


def _find_ply(root, case, arm):
    hits = glob.glob(os.path.join(root, case, f"{arm}_*.ply"))
    if not hits:
        sys.exit(f"❌ {case}: 找不到 {root}/{case}/{arm}_*.ply")
    return hits[0]


def main():
    data_root = os.environ.get("DATA_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    b003_root = os.environ.get("B003_ROOT", "/mnt/d/output/results/hisilicon_bench/b003")
    e6_root = os.environ.get("E6_ROOT", "/mnt/d/output/results/hisilicon_bench/e6_depthsup_120k")
    e6_arm = os.environ.get("E6_ARM", "e6_depthsup_120k")
    repo = os.environ.get("REPO", "/mnt/c/code/2Xplat")
    cfg = os.environ.get(
        "CONFIG",
        os.path.join(os.path.dirname(HERE), "finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml"),
    )
    out_dir = os.environ.get("OUT_DIR", "/mnt/d/output/results/hisilicon_bench/vis_virtual_range")
    S = int(os.environ.get("S", "704"))
    extend_frac = float(os.environ.get("EXTEND_FRAC", "0.075"))
    cases = os.environ.get("CASES", "").split() or [f"case{i}" for i in range(1, 35)]
    os.makedirs(out_dir, exist_ok=True)

    for f in ("/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/msyhbd.ttc"):
        if os.path.isfile(f):
            font_manager.fontManager.addfont(f)
    if os.path.isfile("/mnt/c/Windows/Fonts/msyh.ttc"):
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname="/mnt/c/Windows/Fonts/msyh.ttc").get_name()
    plt.rcParams["axes.unicode_minus"] = True
    s73 = b73._load_73()

    for case in cases:
        od = os.path.join(out_dir, case)
        meta_path = os.path.join(od, "cam_meta.json")
        grid_path = os.path.join(out_dir, f"grid_{case}.jpg")
        if os.path.isfile(meta_path) and os.path.isfile(grid_path) and os.environ.get("FORCE", "0") != "1":
            print(f"⏭️ {case} 已有", flush=True)
            continue
        os.makedirs(od, exist_ok=True)
        cam_json = os.path.join(data_root, f"{case}_nopose_recentered", "cameras_mvp.json")
        c2ws, ks, base, _ = s73.cams_from_mvp_json(cam_json, repo, cfg)
        plies = {"B": _find_ply(b003_root, case, "b003"), "E6": _find_ply(e6_root, case, e6_arm)}
        gauss = {arm: _load_gauss(plies[arm]) for arm in ("B", "E6")}

        target = estimate_scene_center(gauss["B"], c2ws, ks, base)
        C_in = c2ws[:, :3, 3]
        rel = C_in - target
        az_in = np.degrees(np.arctan2(rel[:, 0], -rel[:, 2]))
        arc = occupied_arc(az_in)
        # 正常弧段：左右各外扩 15% 跨度；接近整圈环绕时，约束到最大空隙的 1/4，
        # 让左右两个外推相机仍位于未覆盖的空隙内且不互相越过。
        step = min(extend_frac * arc["span"], 0.25 * max(arc["gap"], 0.0))
        az_left = _wrap_deg(arc["start"] - step)
        az_right = _wrap_deg(arc["start"] + arc["span"] + step)
        i_left, i_right = arc["i_left"], arc["i_right"]

        down_ref = np.mean(c2ws[:, :3, 1], axis=0)
        down_ref = down_ref - (down_ref @ np.array([0.0, 0.0, 1.0])) * np.array([0.0, 0.0, 1.0])
        down_ref = _unit(down_ref)
        R_l, C_l = camera_at_azimuth(target, C_in[i_left], az_left, down_ref)
        R_r, C_r = camera_at_azimuth(target, C_in[i_right], az_right, down_ref)
        views = [
            ("left", "外推左", az_left, i_left, R_l, C_l),
            ("right", "外推右", az_right, i_right, R_r, C_r),
        ]

        rendered = {"left": {}, "right": {}}
        for key, label, az_ext, src_i, R, C in views:
            sc = S / float(base)
            K = np.array([
                [ks[src_i][0] * sc, 0, ks[src_i][2] * sc],
                [0, ks[src_i][1] * sc, ks[src_i][3] * sc],
                [0, 0, 1],
            ], dtype=np.float32)
            for arm in ("B", "E6"):
                img = _render(gauss[arm], R, C, K, S)
                rendered[key][arm] = img
                Image.fromarray((img * 255.0 + 0.5).astype(np.uint8)).save(
                    os.path.join(od, f"{key}_{arm}.jpg"), quality=92)

        radial = np.hypot(rel[:, 0], rel[:, 2])
        pose_scale = float(np.median(radial)) or 1.0
        pose = {
            "input_xy": [_pose_xy(c, target, pose_scale) for c in C_in],
            "input_fwd": [_fwd_xy(c2ws[i, :3, :3]) for i in range(len(c2ws))],
            "extrap_left_xy": _pose_xy(C_l, target, pose_scale),
            "extrap_left_fwd": _fwd_xy(R_l),
            "extrap_right_xy": _pose_xy(C_r, target, pose_scale),
            "extrap_right_fwd": _fwd_xy(R_r),
            "scale": pose_scale,
        }
        meta = {
            "case": case,
            "method": "input_arc_extend",
            "extend_frac_each_side": extend_frac,
            "target_center": target.tolist(),
            "input_az_deg": az_in.tolist(),
            "input_arc_start_deg": _wrap_deg(arc["start"]),
            "input_span_deg": float(arc["span"]),
            "uncovered_gap_deg": float(arc["gap"]),
            "extend_step_deg": float(step),
            "extrap_az_deg": {"left": az_left, "right": az_right},
            "endpoint_view_index": {"left": i_left, "right": i_right},
            "pose_plot": pose,
            "views": [
                {
                    "key": key,
                    "label": label,
                    "az_deg": float(az),
                    "source_view_index": int(src),
                    "endpoint_az_deg": float(az_in[src]),
                    "outward_deg": float(step),
                }
                for key, label, az, src, _, _ in views
            ],
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        fig, axes = plt.subplots(2, 2, figsize=(8.2, 8.2), constrained_layout=True)
        for ci, (key, label, az_ext, _, _, _) in enumerate(views):
            axes[0, ci].set_title(
                f"{label} · 方位 {az_ext:+.1f}°（超出端点 {step:.1f}°）",
                fontsize=11.5, color="#1A2230")
            for ri, arm in enumerate(("B", "E6")):
                axes[ri, ci].imshow(rendered[key][arm])
                axes[ri, ci].set_xticks([])
                axes[ri, ci].set_yticks([])
                if ci == 0:
                    axes[ri, ci].set_ylabel(NAMES[arm], fontsize=12, fontweight="bold",
                                            color="#1E4FA8" if arm == "B" else "#E07B1A")
        fig.savefig(grid_path, dpi=85, pil_kwargs={"quality": 88})
        plt.close(fig)
        print(
            f"🖼️ {case}: 输入跨度 {arc['span']:.1f}°，左右各外扩 {step:.1f}°，"
            f"方位 {az_left:+.1f}° / {az_right:+.1f}° → {meta_path}",
            flush=True)
    print("VIRTUAL_VIEWS_DONE")


if __name__ == "__main__":
    main()

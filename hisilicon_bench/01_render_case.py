#!/usr/bin/env python3
"""渲染单个 case 的 3DGS PLY 到输入视角，与 GT 输入图算整图 PSNR。

Env vars:
  CASE_DIR   case 目录（WSL 路径，如 /mnt/d/dataset/.../case1_nopose_recentered）
  PLY_NAME   PLY 文件名（默认自动找 *_stage1_recentered.ply）
  OUT_ROOT   输出根目录（默认 /mnt/d/output/results/hisilicon_bench）
  TAG        模型标签/子目录名（默认 hisi_stage1）
  CAMERAS    相机 json（默认 prior_camera.json；w2c，+z 朝前 OpenCV 约定）
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

SH_C0 = 0.28209479177387814


def load_ply(path):
    """解析 3DGS 格式 PLY，返回 means/scales/quats/opacities/colors[N,K,3]。"""
    from plyfile import PlyData

    with open(path, "rb") as f:
        ply = PlyData.read(f)
    v = ply["vertex"]
    n = v.count

    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1)).astype(np.float32)
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12
    with np.errstate(over="ignore"):  # opacity 很大的正值 exp 溢出→inf→sigmoid=0，属正常
        opacities = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))

    # f_rest 总数 = 3 通道 × ((deg+1)^2 - 1)，由总数反推 SH 阶数
    n_rest = len([k for k in v.properties if k.name.startswith("f_rest_")])
    if n_rest % 3 != 0:
        sys.exit(f"❌ f_rest 数 {n_rest} 不是 3 的倍数")
    n_coef = n_rest // 3
    deg = int(round((n_coef + 1) ** 0.5)) - 1
    if (deg + 1) ** 2 - 1 != n_coef:
        sys.exit(f"❌ f_rest 数 {n_rest} 不是合法 SH 序列")

    # gsplat colors: [N, K, 3]，通道最后；dc = 0.5 + C0 * f_dc
    colors = np.zeros((n, (deg + 1) ** 2, 3), dtype=np.float32)
    colors[:, 0, :] = 0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
    if n_rest > 0:
        rest = np.stack([v[f"f_rest_{i}"] for i in range(n_rest)], axis=1).astype(np.float32)
        # PLY 里 f_rest 按 [通道, 系数] 交错存储：f_rest_i, i = ch*deg_count + coef
        n_coef = (deg + 1) ** 2 - 1
        for ch in range(3):
            colors[:, 1:, ch] = rest[:, ch * n_coef:(ch + 1) * n_coef]
    return means, scales, quats, opacities, colors, deg


def load_cameras(case_dir):
    """构造 w2c：rotation3x3/position 经 D R^T D 转换（D=diag(1,-1,-1)）。

    prior_camera.json 的 [R·D|t] 约定与该 PLY 不兼容（点大量投影出画，实测渲染为空），
    而 [D·R^T·D | -D·R^T·t] 在近处点上 10 视角 Z>0≈100%、图像内 80~97%（2026-12-01 实测）。
    返回 {camera_id: {w2c, K}}。
    """
    stage1 = glob.glob(os.path.join(case_dir, "*_stage1_cameras.json"))
    if not stage1:
        sys.exit(f"❌ stage1 cameras json 未找到: {case_dir}")
    D = np.diag([1.0, -1.0, -1.0])
    with open(stage1[0], encoding="utf-8") as f:
        sc = json.load(f)
    W, H = sc["imageWidth"], sc["imageHeight"]
    cams = {}
    for i, view in enumerate(sc["views"]):
        cid = f"view_{i:02d}_source_{view['sourceIndex']:03d}"
        R = np.array(view["rotation3x3"], dtype=np.float64).reshape(3, 3)
        t = np.array(view["position"], dtype=np.float64)
        Rw = D @ R.T @ D
        tw = -(D @ R.T) @ t
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = Rw
        w2c[:3, 3] = tw
        cams[cid] = {
            "w2c": w2c,
            "K": np.array([[view["fx"], 0, view["cx"]], [0, view["fy"], view["cy"]], [0, 0, 1]], dtype=np.float64),
        }
    return cams, W, H


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse)


def main():
    case_dir = os.environ.get("CASE_DIR", "")
    if not case_dir:
        sys.exit("❌ CASE_DIR not set")
    ply_name = os.environ.get("PLY_NAME", "")
    if not ply_name:
        cands = glob.glob(os.path.join(case_dir, "*_stage1_recentered.ply"))
        if not cands:
            sys.exit(f"❌ 未找到 *_stage1_recentered.ply: {case_dir}")
        ply_name = os.path.basename(cands[0])
    out_root = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
    tag = os.environ.get("TAG", "hisi_stage1")

    case_name = os.path.basename(case_dir.rstrip("/"))
    ply_path = os.path.join(case_dir, ply_name)
    out_dir = os.path.join(out_root, tag, case_name)
    os.makedirs(os.path.join(out_dir, "render"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "compare"), exist_ok=True)

    print(f"🚀 [01] 渲染 {case_name}")
    print(f"  📦 PLY: {ply_path}")
    print(f"  🎮 tag: {tag}")

    cams, W, H = load_cameras(case_dir)
    means, scales, quats, opacities, colors, deg = load_ply(ply_path)
    print(f"  🏋️ 高斯数 {len(means)}，SH degree {deg}，分辨率 {W}x{H}")

    # numpy 投影 sanity check：在近处点上验证 w2c 约定（Z>0 在前、点落图像内）
    near = means[np.abs(means).max(axis=1) < 2.0]
    rng = np.random.default_rng(0)
    sample = near[rng.choice(len(near), size=min(20000, len(near)), replace=False)].astype(np.float64)
    viewmats = []
    Ks = []
    order = sorted(cams.keys())
    for cid in order:
        cam = cams[cid]
        w2c = cam["w2c"]
        cam_pts = sample @ w2c[:3, :3].T + w2c[:3, 3]
        zpos = (cam_pts[:, 2] > 0).mean()
        u = cam_pts[:, 0] / cam_pts[:, 2] * cam["K"][0, 0] + cam["K"][0, 2]
        v = cam_pts[:, 1] / cam_pts[:, 2] * cam["K"][1, 1] + cam["K"][1, 2]
        inside = ((u >= 0) & (u < W) & (v >= 0) & (v < H) & (cam_pts[:, 2] > 0)).mean()
        print(f"  🔍 {cid}: Z>0={zpos:.2%} 图像内={inside:.2%}")
        viewmats.append(w2c)
        Ks.append(cam["K"])

    device = "cuda"
    from gsplat import rasterization

    means_t = torch.from_numpy(means).to(device)
    scales_t = torch.from_numpy(scales).to(device)
    quats_t = torch.from_numpy(quats).to(device)
    opac_t = torch.from_numpy(opacities).to(device)
    colors_t = torch.from_numpy(colors).to(device)
    viewmats_t = torch.from_numpy(np.stack(viewmats)).to(device).float()
    Ks_t = torch.from_numpy(np.stack(Ks)).to(device).float()
    # backgrounds=None → gsplat 默认黑底，等价 zeros
    with torch.no_grad():
        render_colors, render_alphas, _ = rasterization(
            means=means_t,
            quats=quats_t,
            scales=scales_t,
            opacities=opac_t,
            colors=colors_t,
            viewmats=viewmats_t,
            Ks=Ks_t,
            width=W,
            height=H,
            sh_degree=deg,
            render_mode="RGB",
        )
    renders = render_colors.clamp(0, 1).cpu().numpy()  # [C,H,W,3]

    results = {}
    comp_paths = []
    for i, cid in enumerate(order):
        gt_path = os.path.join(case_dir, "images", f"{cid}.png")
        if not os.path.exists(gt_path):
            print(f"⚠️ GT 缺失 {gt_path}，跳过 {cid}")
            continue
        gt = np.asarray(Image.open(gt_path).convert("RGB"), dtype=np.float32) / 255.0
        if gt.shape[0] != H or gt.shape[1] != W:
            gt = np.asarray(Image.open(gt_path).convert("RGB").resize((W, H)), dtype=np.float32) / 255.0
        r = renders[i]
        p = psnr(r, gt)
        results[cid] = p
        Image.fromarray((r * 255).astype(np.uint8)).save(os.path.join(out_dir, "render", f"{cid}.png"))
        comp = np.concatenate([r, gt], axis=1)
        comp_path = os.path.join(out_dir, "compare", f"cmp_{cid}.png")
        Image.fromarray((comp * 255).astype(np.uint8)).save(comp_path)
        comp_paths.append(comp_path)
        print(f"  ✅ {cid}: PSNR {p:.3f} dB")

    mean_psnr = float(np.mean(list(results.values()))) if results else float("nan")
    summary = {
        "case": case_name,
        "tag": tag,
        "ply": ply_name,
        "n_gaussians": int(len(means)),
        "sh_degree": deg,
        "resolution": [W, H],
        "n_views": len(results),
        "psnr_per_view": results,
        "psnr_mean": mean_psnr,
    }
    with open(os.path.join(out_dir, "psnr.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  🎉 mean PSNR {mean_psnr:.3f} dB → {out_dir}/psnr.json")

    # contact sheet: 每格 = 渲染|GT 横拼缩略，2 列
    if comp_paths:
        thumbs = []
        for p_ in comp_paths:
            im = Image.open(p_)  # (H, 2W)
            im = im.resize((W, H // 2))
            thumbs.append(im)
        cols = 2
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (W * cols, (H // 2) * rows))
        for idx, im in enumerate(thumbs):
            sheet.paste(im, ((idx % cols) * W, (idx // cols) * (H // 2)))
        sheet.save(os.path.join(out_dir, "compare", "contact_sheet.png"))
        print(f"  🖼️ contact sheet → {out_dir}/compare/contact_sheet.png")


if __name__ == "__main__":
    main()

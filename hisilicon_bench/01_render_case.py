#!/usr/bin/env python3
"""渲染单个 case 的 3DGS PLY 到输入视角，与 GT 输入图算整图 PSNR（alpha 合成白底）。

支持四个模型源（env MODEL）：
  hisi       海思竞品 *_stage1_recentered.ply
  fs_s1_p    FineSplat stage-1 有输入位姿（finesplat/ply/*_s1_p.ply）
  fs_s1_np   FineSplat stage-1 无输入位姿（finesplat/ply/*_s1_np.ply）
  fs_s1_sfm  FineSplat stage-1 COLMAP SfM 位姿（finesplat/ply/*_s1_sfm.ply）

Env vars:
  CASE_DIR    case 目录（WSL 路径）
  MODEL       hisi | fs_s1_p | fs_s1_np | fs_s1_sfm
  OUT_ROOT    输出根目录
  BG          背景灰度（默认 1.0 白底，与 FineSplat 官方自评口径一致）

口径（2026-12-02 核定，可复现 FineSplat 官方 28.095 dB）：
  - PLY f_dc/f_rest 存「原始 SH 系数」，不做 3DGS 的 0.5+C0*x 变换
  - opacity 是普通 logit
  - 704 原生渲染；alpha 合成白底（不用 gsplat backgrounds，其 packed 语义不一致）
  - 整图 PSNR，[0,1] 浮点，无 mask
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

SH_C0 = 0.28209479177387814
D_FLIP = np.diag([1.0, -1.0, -1.0])


def load_ply(path):
    """解析 3DGS PLY，按「原始 SH 系数」约定返回 colors[N,K,3]。"""
    from plyfile import PlyData

    v = PlyData.read(path)["vertex"]
    n = v.count

    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1)).astype(np.float32)
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12
    with np.errstate(over="ignore"):
        opacities = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))

    n_rest = len([k for k in v.properties if k.name.startswith("f_rest_")])
    if n_rest % 3 != 0:
        sys.exit(f"❌ f_rest 数 {n_rest} 不是 3 的倍数")
    n_coef = n_rest // 3
    deg = int(round((n_coef + 1) ** 0.5)) - 1
    if (deg + 1) ** 2 - 1 != n_coef:
        sys.exit(f"❌ f_rest 数 {n_rest} 不是合法 SH 序列")

    colors = np.zeros((n, (deg + 1) ** 2, 3), dtype=np.float32)
    # f_dc 即原始 SH 系数（不是 0.5 + C0*x）
    colors[:, 0, :] = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
    if n_rest > 0:
        rest = np.stack([v[f"f_rest_{i}"] for i in range(n_rest)], axis=1).astype(np.float32)
        for ch in range(3):
            colors[:, 1:, ch] = rest[:, ch * n_coef:(ch + 1) * n_coef]
    return means, scales, quats, opacities, colors, deg


def hisi_cameras(case_dir, S):
    """海思：stage1_cameras.json 的 rotation3x3/position 经 D R^T D 转 w2c。

    prior_camera.json 的 matrix 与该 PLY 不兼容（实测渲染为空）。
    """
    stage1 = glob.glob(os.path.join(case_dir, "*_stage1_cameras.json"))
    if not stage1:
        sys.exit(f"❌ stage1 cameras json 未找到: {case_dir}")
    with open(stage1[0], encoding="utf-8") as f:
        sc = json.load(f)
    W, H = sc["imageWidth"], sc["imageHeight"]
    s = S / W
    viewmats, Ks, names = [], [], []
    for i, view in enumerate(sc["views"]):
        cid = f"view_{i:02d}_source_{view['sourceIndex']:03d}"
        R = np.array(view["rotation3x3"], dtype=np.float64).reshape(3, 3)
        t = np.array(view["position"], dtype=np.float64)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = D_FLIP @ R.T @ D_FLIP
        w2c[:3, 3] = -(D_FLIP @ R.T) @ t
        viewmats.append(w2c)
        Ks.append([[view["fx"] * s, 0, view["cx"] * s],
                   [0, view["fy"] * s, view["cy"] * s], [0, 0, 1]])
        names.append(f"{cid}.png")
    return np.stack(viewmats), np.stack(Ks), names, W, H


def fs_cameras(case_dir, model, S):
    """FineSplat：cameras.json 的 target.c2w（OpenCV c2w，场景归一化尺度）。

    target = 输入 10 视角自身（quad_summary 记为自一致评测），非 held-out。
    三个位姿来源各读自己那次推理产出的 cameras.json：
      fs_s1_p   → s1_p/   （竞品位姿）
      fs_s1_np  → s1_np/  （DA3 自预测）
      fs_s1_sfm → s1_sfm/ （COLMAP SfM）
    """
    tag = FS_POSE_TAG.get(model)
    if tag is None:
        sys.exit(f"❌ {model} 不是 FineSplat 模型，无位姿 tag")
    sub = glob.glob(os.path.join(case_dir, "finesplat", tag, "*", "cameras.json"))
    if not sub:
        sys.exit(f"❌ FineSplat cameras.json 未找到: {case_dir}/finesplat/{tag}")
    with open(sub[0], encoding="utf-8") as f:
        d = json.load(f)
    base = d["image_size"]
    s = S / base
    viewmats, Ks = [], []
    for m, k in zip(d["target"]["c2w"], d["target"]["fxfycxcy"]):
        viewmats.append(np.linalg.inv(np.array(m, dtype=np.float64)))
        Ks.append([[k[0] * s, 0, k[2] * s], [0, k[1] * s, k[3] * s], [0, 0, 1]])
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(case_dir, "images", "view_*.png")))
    return np.stack(viewmats), np.stack(Ks), names, S, S


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse)


MODEL_PLY = {
    "hisi": ("*_stage1_recentered.ply", None),
    "fs_s1_p": ("*_s1_p.ply", "finesplat/ply"),
    "fs_s1_np": ("*_s1_np.ply", "finesplat/ply"),
    "fs_s1_sfm": ("*_s1_sfm.ply", "finesplat/ply"),
}

# 模型 → 位姿目录 tag（fs_cameras 用）。hisi 不在表内，走 hisi_cameras。
FS_POSE_TAG = {
    "fs_s1_p": "s1_p",
    "fs_s1_np": "s1_np",
    "fs_s1_sfm": "s1_sfm",
}


def main():
    case_dir = os.environ.get("CASE_DIR", "")
    if not case_dir:
        sys.exit("❌ CASE_DIR not set")
    model = os.environ.get("MODEL", "hisi")
    if model not in MODEL_PLY:
        sys.exit(f"❌ MODEL 必须是 {list(MODEL_PLY)}")
    out_root = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
    tag = os.environ.get("TAG", model)
    bg = float(os.environ.get("BG", "1.0"))

    pattern, subdir = MODEL_PLY[model]
    search_dir = os.path.join(case_dir, subdir) if subdir else case_dir
    cands = glob.glob(os.path.join(search_dir, pattern))
    if not cands:
        sys.exit(f"❌ 未找到 {pattern} in {search_dir}")
    ply_path = cands[0]

    case_name = os.path.basename(case_dir.rstrip("/"))
    out_dir = os.path.join(out_root, tag, case_name)
    os.makedirs(os.path.join(out_dir, "render"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "compare"), exist_ok=True)

    print(f"🚀 [01] {case_name} | model={model}")
    print(f"  📦 PLY: {ply_path}")

    means, scales, quats, opacities, colors, deg = load_ply(ply_path)
    if model == "hisi":
        viewmats, Ks, names, W, H = hisi_cameras(case_dir, 704)
    else:
        viewmats, Ks, names, W, H = fs_cameras(case_dir, model, 704)
    print(f"  🏋️ 高斯 {len(means)}，SH {deg}，{W}x{H}，{len(names)} 视角，bg={bg}")

    device = "cuda"
    from gsplat import rasterization

    percent = (means - means.mean(axis=0)) / (np.abs(means - means.mean(axis=0)).max() + 1e-9) * 2.0
    print(f"  ✅ SH 原始系数约定 | 点云归一化半径 p90={np.percentile(np.linalg.norm(percent, axis=1), 90):.3f}")

    with torch.no_grad():
        render_colors, render_alphas, _ = rasterization(
            means=torch.from_numpy(means).to(device),
            quats=torch.from_numpy(quats).to(device),
            scales=torch.from_numpy(scales).to(device),
            opacities=torch.from_numpy(opacities).to(device),
            colors=torch.from_numpy(colors).to(device),
            viewmats=torch.from_numpy(viewmats).to(device).float(),
            Ks=torch.from_numpy(Ks).to(device).float(),
            width=W, height=H, sh_degree=deg, render_mode="RGB", packed=False,
        )
    rgbs = render_colors.clamp(0, 1).cpu().numpy()
    alphas = render_alphas.cpu().numpy()
    # alpha 合成到固定背景（gsplat backgrounds 在 packed/非 packed 下语义不一致，统一手动合成）
    renders = np.clip(rgbs + (1.0 - alphas) * bg, 0.0, 1.0)

    results = {}
    comp_paths = []
    for i, fn in enumerate(names):
        gt_path = os.path.join(case_dir, "images", fn)
        if not os.path.exists(gt_path):
            print(f"⚠️ GT 缺失 {gt_path}")
            continue
        im = Image.open(gt_path).convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H), Image.LANCZOS)
        gt = np.asarray(im, dtype=np.float32) / 255.0
        r = renders[i]
        p = psnr(r, gt)
        cid = fn[:-4]
        results[cid] = p
        Image.fromarray((r * 255).astype(np.uint8)).save(os.path.join(out_dir, "render", fn))
        comp_path = os.path.join(out_dir, "compare", f"cmp_{fn}")
        Image.fromarray((np.concatenate([r, gt], axis=1) * 255).astype(np.uint8)).save(comp_path)
        comp_paths.append(comp_path)
        print(f"  ✅ {cid}: PSNR {p:.3f} dB  alpha={alphas[i].mean():.4f}")

    mean_psnr = float(np.mean(list(results.values()))) if results else float("nan")
    summary = {
        "case": case_name, "model": model, "tag": tag,
        "ply": os.path.basename(ply_path),
        "n_gaussians": int(len(means)), "sh_degree": deg, "resolution": [W, H],
        "bg": bg, "alpha_mean": float(alphas.mean()),
        "n_views": len(results), "psnr_per_view": results, "psnr_mean": mean_psnr,
    }
    with open(os.path.join(out_dir, "psnr.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  🎉 mean PSNR {mean_psnr:.3f} dB  (alpha {alphas.mean():.4f})")

    if comp_paths:
        thumbs = []
        for p_ in comp_paths:
            im = Image.open(p_).resize((W, H // 2))
            thumbs.append(im)
        cols = 2
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (W * cols, (H // 2) * rows))
        for idx, im in enumerate(thumbs):
            sheet.paste(im, ((idx % cols) * W, (idx // cols) * (H // 2)))
        sheet.save(os.path.join(out_dir, "compare", "contact_sheet.png"))


if __name__ == "__main__":
    main()

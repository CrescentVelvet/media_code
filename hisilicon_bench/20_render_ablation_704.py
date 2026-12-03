#!/usr/bin/env python3
"""把视角数消融（v6 / v10）产出的 PLY 按主榜口径渲染到 704，重算 PSNR。

为什么需要这一步：`19_ablation_viewcount.sh` 走 FineSplat 官方推理，`02_run_inference.sh`
的 RESIZE 只到 224（改 704 会在 stage-2 触发 CUDA device-side assert），而主榜
`01_render_case.py` 的口径是「224 推理出的 PLY → gsplat 渲染到 704」。两者的 PLY 是同一份
东西，差别只在渲染分辨率。不把消融对齐到 704，25.24 dB 会和主表 24.59 dB（704）混着看，
被误读成「6 图超过海思」。

Env vars:
  CASE        case 名（如 case1）
  ABL_ROOT    消融产物根目录（含 <case>/{v6,v10}/000001_<case>/）
  DATA_ROOT   数据集根目录
  S           渲染边长（默认 704）
  TAG         输出子目录名（默认 v6_704 / v10_704，用 ARM 指定单臂）
  ARM         v6 | v10 | both（默认 both）

口径与 01_render_case.py 完全一致：PLY f_dc/f_rest 存原始 SH 系数、opacity 普通 logit、
alpha 合成白底、整图 PSNR 无 mask。
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

# 复用主榜的 PLY 解析与 PSNR，避免两份实现漂移
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

_r = import_module("01_render_case")
load_ply, psnr = _r.load_ply, _r.psnr
from gsplat import rasterization


def render_arm(case, arm, abl_root, data_root, S):
    src = os.path.join(abl_root, case, arm, f"000001_{case}")
    ply = os.path.join(src, "point_cloud.ply")
    cam_path = os.path.join(src, "cameras.json")
    for p in (ply, cam_path):
        if not os.path.exists(p):
            sys.exit(f"❌ 缺文件: {p}")

    with open(cam_path, encoding="utf-8") as f:
        d = json.load(f)
    base = d["image_size"]
    s = S / base
    viewmats, Ks = [], []
    for m, k in zip(d["target"]["c2w"], d["target"]["fxfycxcy"]):
        viewmats.append(np.linalg.inv(np.array(m, dtype=np.float64)))
        Ks.append([[k[0] * s, 0, k[2] * s], [0, k[1] * s, k[3] * s], [0, 0, 1]])
    n_tgt = len(viewmats)

    # target 视角顺序 = 输入 images 的 _evenly_spaced 子集，与 19_ablation_viewcount.sh 同一套下标
    case_dir = os.path.join(data_root, f"{case}_nopose_recentered")
    all_names = sorted(os.path.basename(p)
                       for p in glob.glob(os.path.join(case_dir, "images", "view_*.png"))
                       if os.path.basename(p).startswith("view_"))
    if n_tgt == len(all_names):
        names = all_names
    else:
        idx = sorted({int(round(i)) for i in np.linspace(0, len(all_names) - 1, n_tgt)})
        names = [all_names[i] for i in idx]
    if len(names) != n_tgt:
        sys.exit(f"❌ {arm}: target {n_tgt} 个但解析出 {len(names)} 个视角名")

    means, scales, quats, opacities, colors, deg = load_ply(ply)

    device = "cuda"
    with torch.no_grad():
        rc, ra, _ = rasterization(
            means=torch.from_numpy(means).to(device),
            quats=torch.from_numpy(quats).to(device),
            scales=torch.from_numpy(scales).to(device),
            opacities=torch.from_numpy(opacities).to(device),
            colors=torch.from_numpy(colors).to(device),
            viewmats=torch.from_numpy(np.stack(viewmats)).to(device).float(),
            Ks=torch.from_numpy(np.stack(Ks)).to(device).float(),
            width=S, height=S, sh_degree=deg, render_mode="RGB", packed=False,
        )
    rgbs = rc.clamp(0, 1).cpu().numpy()
    alphas = ra.cpu().numpy()
    renders = np.clip(rgbs + (1.0 - alphas) * 1.0, 0.0, 1.0)

    per_view = {}
    for i, fn in enumerate(names):
        gt_path = os.path.join(case_dir, "images", fn)
        im = Image.open(gt_path).convert("RGB")
        if im.size != (S, S):
            im = im.resize((S, S), Image.LANCZOS)
        gt = np.asarray(im, dtype=np.float32) / 255.0
        per_view[fn[:-4]] = psnr(renders[i], gt)

    out_dir = os.path.join(abl_root, case, f"{arm}_704", f"000001_{case}")
    os.makedirs(out_dir, exist_ok=True)

    # SAVE_RENDER=1 时落 704 渲染图（拼 PPT 对比图用）。默认不存，避免 34 例 x 2 臂 x 6 视角占盘。
    if os.environ.get("SAVE_RENDER") == "1":
        rd = os.path.join(out_dir, "render")
        os.makedirs(rd, exist_ok=True)
        for i, fn in enumerate(names):
            Image.fromarray((renders[i] * 255).astype(np.uint8)).save(os.path.join(rd, fn))

    summary = {
        "case": case, "arm": arm, "ply": os.path.basename(ply),
        "n_gaussians": int(len(means)), "resolution": [S, S],
        "n_context": len(d["context"]["c2w"]), "n_target": n_tgt,
        "alpha_mean": float(alphas.mean()),
        "views": names,
        "psnr_per_view": per_view,
        "psnr_mean": float(np.mean(list(per_view.values()))),
    }
    with open(os.path.join(out_dir, "psnr.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main():
    case = os.environ.get("CASE", "")
    if not case:
        sys.exit("❌ CASE not set")
    abl_root = os.environ.get("ABL_ROOT",
                              "/mnt/d/output/results/hisilicon_bench/vcount_ablation")
    data_root = os.environ.get("DATA_ROOT",
                               "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    S = int(os.environ.get("S", "704"))
    arm = os.environ.get("ARM", "both")

    arms = ["v6", "v10"] if arm == "both" else [arm]
    print(f"🚀 [20] {case} | {S}x{S} | ctx={'/'.join(arms)}")
    for a in arms:
        r = render_arm(case, a, abl_root, data_root, S)
        print(f"  ✅ {a:4s} ctx={r['n_context']:2d} gauss={r['n_gaussians']:7d} "
              f"alpha={r['alpha_mean']:.4f}  PSNR {r['psnr_mean']:.4f}")


if __name__ == "__main__":
    main()

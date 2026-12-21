#!/usr/bin/env python3
"""73b_vis_depth_hisi.py — 海思 34 例：B003 vs E6 预测深度可视化（无 GT，看几何改了哪里）。

同一输入视角、同一相机（cameras_mvp.json 经 73 号归一化），从两臂的 PLY 各渲染：
  RGB（与 44 号同口径）+ expected z-depth（深度当颜色、sh_degree=None，alpha 归一化；90 号同款）
每个 (case, view) 出一张图：
  行 1  B003（E6 的起点）：输入图 | 渲染 | 预测深度(z) | alpha
  行 2  E6（深度监督 120K）：同上
  行 3  |E6 − B003| 深度差异（米制：按 PLY 的场景尺度，与 cameras 归一化同系）
没有 GT，不能算误差；但能看：细长物体是否立起来、墙面/地面是否更平、floater 是否减少。

Env:
  B003_ROOT（默认 /mnt/d/output/results/hisilicon_bench/b003）
  E6_ROOT（默认 /mnt/d/output/results/hisilicon_bench/e6_depthsup_120k）
  E6_ARM（默认 e6_depthsup_120k）  CONFIG（默认 depth_supervision yaml，scene_scale 同基线）
  CASES（空格分隔，默认前 8 例）  VIEWS（默认 0）  S（默认 704）
  OUT_DIR（默认 /mnt/d/output/results/hisilicon_bench/vis_depth_hisi）
"""
import glob
import importlib.util
import json
import os
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from importlib import import_module  # noqa: E402

_r = import_module("01_render_case")
load_ply = _r.load_ply
from gsplat import rasterization  # noqa: E402


def _load_73():
    mc = os.path.dirname(HERE)
    p = os.path.join(mc, "finesplat", "73_interp_fourway_video.py")
    spec = importlib.util.spec_from_file_location("_s73", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render_arm(ply, cam_json, repo, config, S, views):
    s73 = _load_73()
    c2ws, ks, base, _ = s73.cams_from_mvp_json(cam_json, repo, config)
    with open(cam_json, encoding="utf-8") as f:
        frames = json.load(f)["frames"]
    means, scales, quats, opacities, colors, deg = load_ply(ply)
    sc = S / float(base)
    out = {}
    dev = "cuda"
    for v in views:
        i = v if v < len(c2ws) else 0
        K = np.array([[ks[i][0] * sc, 0, ks[i][2] * sc],
                      [0, ks[i][1] * sc, ks[i][3] * sc], [0, 0, 1]], dtype=np.float32)
        R, C = c2ws[i][:3, :3], c2ws[i][:3, 3]
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R.T
        w2c[:3, 3] = -R.T @ C
        means_t = torch.from_numpy(means).to(dev)
        opac_t = torch.from_numpy(opacities).to(dev).float()
        with torch.no_grad():
            rc, ra, _ = rasterization(
                means=means_t, quats=torch.from_numpy(quats).to(dev),
                scales=torch.from_numpy(scales).to(dev), opacities=opac_t,
                colors=torch.from_numpy(colors).to(dev),
                viewmats=torch.from_numpy(w2c[None]).to(dev).float(),
                Ks=torch.from_numpy(K[None]).to(dev).float(),
                width=S, height=S, sh_degree=deg, render_mode="RGB", packed=False)
            # expected z-depth：每高斯相机系 z 当 D=1 颜色，render/alpha（90 号同款，版本无关）
            z = (means_t.cpu().numpy() - C) @ R  # (N,3) 相机系
            zc = torch.from_numpy(z[:, 2:3].astype(np.float32)).to(dev)
            rd, ad, _ = rasterization(
                means=means_t, quats=torch.from_numpy(quats).to(dev),
                scales=torch.from_numpy(scales).to(dev), opacities=opac_t, colors=zc,
                viewmats=torch.from_numpy(w2c[None]).to(dev).float(),
                Ks=torch.from_numpy(K[None]).to(dev).float(),
                width=S, height=S, sh_degree=None, render_mode="RGB", packed=False,
                backgrounds=torch.zeros(1, 1, device=dev))
        a = ad[0, ..., 0].clamp(min=1e-6)
        out[v] = {
            "rgb": (rc[0].clamp(0, 1).cpu().numpy() + (1 - ra[0].cpu().numpy()) * 1.0).clip(0, 1),
            "alpha": ra[0, ..., 0].cpu().numpy(),
            "z": (rd[0, ..., 0] / a).cpu().numpy(),
            "zconf": (ad[0, ..., 0] > 0.5).cpu().numpy(),
            "gt": os.path.join(os.path.dirname(cam_json), frames[i]["file_path"]),
        }
    return out


def main():
    b003_root = os.environ.get("B003_ROOT", "/mnt/d/output/results/hisilicon_bench/b003")
    e6_root = os.environ.get("E6_ROOT", "/mnt/d/output/results/hisilicon_bench/e6_depthsup_120k")
    e6_arm = os.environ.get("E6_ARM", "e6_depthsup_120k")
    repo = os.environ.get("REPO", "/mnt/c/code/2Xplat")
    mc = os.path.dirname(HERE)
    config = os.environ.get("CONFIG", os.path.join(mc, "finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml"))
    data_root = os.environ.get("DATA_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    S = int(os.environ.get("S", "704"))
    out_dir = os.environ.get("OUT_DIR", "/mnt/d/output/results/hisilicon_bench/vis_depth_hisi")
    cases = os.environ.get("CASES", "").split() or [f"case{i}" for i in range(1, 9)]
    views = [int(x) for x in os.environ.get("VIEWS", "0").split(",")]
    os.makedirs(out_dir, exist_ok=True)
    from PIL import Image

    def find_ply(root, case, arm):
        hits = glob.glob(os.path.join(root, case, f"{arm}_*.ply"))
        if not hits:
            sys.exit(f"❌ {case}: 找不到 {root}/{case}/{arm}_*.ply")
        return hits[0]

    for case in cases:
        cam_json = os.path.join(data_root, f"{case}_nopose_recentered", "cameras_mvp.json")
        arms = [("B003 (E3 80K)", find_ply(b003_root, case, "b003")),
                ("E6 depth supervision (120K)", find_ply(e6_root, case, e6_arm))]
        res = {name: render_arm(p, cam_json, repo, config, S, views) for name, p in arms}
        names = [n for n, _ in arms]
        for v in views:
            b, e = res[names[0]][v], res[names[1]][v]
            gt = np.asarray(Image.open(b["gt"]).convert("RGB").resize((S, S)), dtype=np.float32) / 255
            valid = b["zconf"] & e["zconf"]
            vmax = float(np.percentile(np.concatenate([b["z"][valid], e["z"][valid]]), 98)) if valid.any() else 1.0
            diff = np.ma.masked_where(~valid, np.abs(e["z"] - b["z"]))
            dm = float(np.median(diff)) if valid.any() else float("nan")
            fig, ax = plt.subplots(3, 4, figsize=(15, 10.5), constrained_layout=True)
            for r, (nm, d) in enumerate(zip(names, (b, e))):
                ax[r, 0].imshow(gt); ax[r, 0].set_ylabel(nm, fontsize=11)
                ax[r, 1].imshow(d["rgb"])
                im = ax[r, 2].imshow(np.ma.masked_where(~d["zconf"], d["z"]), cmap="turbo_r", vmin=0, vmax=vmax)
                ax[r, 3].imshow(d["alpha"], cmap="gray", vmin=0, vmax=1)
            ax[2, 0].imshow(gt); ax[2, 0].set_ylabel("|E6 - B003| depth", fontsize=11)
            ax[2, 1].axis("off")
            imd = ax[2, 2].imshow(diff, cmap="magma", vmin=0, vmax=max(0.2, float(np.percentile(diff[valid], 98)) if valid.any() else 1))
            ax[2, 3].axis("off")
            for a in ax.ravel():
                a.set_xticks([]); a.set_yticks([])
            for c, t in enumerate(["input", "render", "pred depth z (no GT)", "alpha"]):
                ax[0, c].set_title(t, fontsize=10)
            fig.colorbar(im, ax=ax[:2, 2].ravel().tolist(), shrink=0.6, label="z (scene units)")
            fig.colorbar(imd, ax=[ax[2, 2]], shrink=0.8, label="|Δz|")
            fig.suptitle(f"{case}  view {v}  (no GT: compare rows — thin structures / flatness / floaters; "
                         f"median |Δz|={dm:.3f})", fontsize=11)
            png = os.path.join(out_dir, f"{case}_v{v}.png")
            fig.savefig(png, dpi=100); plt.close(fig)
            print(f"🖼️ {png}  median|Δz|={dm:.3f}", flush=True)
    print("HISI_VIS_DEPTH_DONE")


if __name__ == "__main__":
    main()

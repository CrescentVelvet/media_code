#!/usr/bin/env python3
"""88_eval_1080_psnr.py — 在 1080×1080 渲染下重算 B000 / B003 / B006 的 10 视角 self PSNR。

与 704 完全同口径（原始 SH、普通 opacity logit、白底 alpha 合成、整图 PSNR），只是：
  · 渲染边长 S=1080；内参 K 按 S/704 缩放（相机 JSON 里给的是 K704）
  · GT 从源图重新裁 1080²（与 704 同一 cover-resize + 中心裁方，不改用 704 上采样）
渲染器：
  · B000：common gsplat，PLY=stage1_recentered_full.ply，相机=cameras.json（hisi views）
  · B003 / B006：2Xplat 归一化后的 cams_from_mvp_json（同 44 号），PLY=各自 704 导出
用法：
  python 88_eval_1080_psnr.py --res 1080             # 全量 52 例 × 3 臂
  python 88_eval_1080_psnr.py --res 704 --cases object:case001   # 复现性核对
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/mnt/d/dataset/实验结果/前馈式测试用例-B000-B003-B006-三方评测")
PREP = Path("/mnt/d/output/results/hisilicon_bench/feedforward_test_threeway/prepared")
B000_REPO = Path("/mnt/d/dataset/模型结果/B000-海思竞品/hap_3dgs")
REPO_2X = Path("/mnt/c/code/2Xplat")
MC = Path("/mnt/c/code/media_code")
CFG = {"B003": MC / "finesplat/configs/stage1/exp448_p8_gpp64_2xplat.yaml",
       "B006": MC / "finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml"}
CREATORS = {}  # 3 arms -> renderers filled in main


def crop_cover_square(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    s = max(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    img = img.resize((nw, nh), Image.LANCZOS)
    x0, y0 = (nw - size) // 2, (nh - size) // 2
    return img.crop((x0, y0, x0 + size, y0 + size))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=1080)
    ap.add_argument("--cases", default="", help="逗号分隔 split:case_id；缺省全部 52")
    ap.add_argument("--models", default="B000,B003,B006")
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    S = a.res
    models = a.models.split(",")

    manifest = json.loads((PREP / "manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if a.cases:
        want = set(a.cases.split(","))
        cases = [c for c in cases if f"{c['split']}:{c['case_id']}" in want]

    import torch
    from gsplat import rasterization
    sys.path.insert(0, str(B000_REPO))
    from hap3dgs import camera_io
    rc = load_mod("_rc", Path(__file__).parent / "01_render_case.py")
    load_ply, psnr = rc.load_ply, rc.psnr
    s73 = load_mod("_s73", MC / "finesplat/73_interp_fourway_video.py")

    out_dir = ROOT / f"eval_{S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_view_path = out_dir / f"PSNR_{S}_PER_VIEW{a.out_suffix}.csv"
    per_case_path = out_dir / f"PSNR_{S}_PER_CASE{a.out_suffix}.csv"
    done = set()
    if per_case_path.is_file() and not a.force:
        for r in csv.DictReader(open(per_case_path, encoding="utf-8")):
            done.add((r["split"], r["model"], r["case_id"]))
    fv = open(per_view_path, "a" if done else "w", encoding="utf-8", newline="\n")
    wv = csv.writer(fv)
    if not done:
        wv.writerow(["split", "model", "case_id", "view", "psnr", "alpha"])
    fc = open(per_case_path, "a" if done else "w", encoding="utf-8", newline="\n")
    wc = csv.writer(fc)
    if not done:
        wc.writerow(["split", "model", "case_id", "source_name", "psnr_mean", "n_views", "alpha_mean", "n_gaussians", "seconds"])

    for ci, c in enumerate(cases, 1):
        split, cid, cname, src_dir = c["split"], c["case_id"], c["case_name"], Path(c["source_dir"])
        # GT：从源图重新裁 S²
        views = json.loads((src_dir / "stage1_views.json").read_text(encoding="utf-8"))["views"]
        gts = []
        for v in views:
            im = Image.open(src_dir / "images" / v["img"]).convert("RGB")
            gts.append(np.asarray(crop_cover_square(im, S), dtype=np.float32) / 255.0)
        cam_json = PREP / split / cname / "cameras_mvp.json"
        for model in models:
            if (split, model, cid) in done:
                continue
            t0 = time.time()
            if model == "B000":
                d = ROOT / "B000" / split / cid
                ply = d / "stage1_recentered_full.ply"
                cinfo = camera_io.load_cameras_json(str(d / "cameras.json"), target_size=704)
                c2ws = cinfo["c2w_rec"]; k4 = cinfo["intrinsics"].astype(np.float64)
                sc = S / 704.0
                ks = k4 * sc
                means, scales, quats, opacities, colors, deg = load_ply(str(ply))
                viewmats = []
                for i in range(len(c2ws)):
                    R = c2ws[i][:3, :3].astype(np.float64); C = c2ws[i][:3, 3].astype(np.float64)
                    w2c = np.eye(4); w2c[:3, :3] = R.T; w2c[:3, 3] = -R.T @ C
                    viewmats.append(w2c)
                Ks = [[[ks[i][0], 0, ks[i][2]], [0, ks[i][1], ks[i][3]], [0, 0, 1]] for i in range(len(ks))]
            else:
                ply = ROOT / model / split / cid / f"{model.lower()}_{448 if model == 'B003' else 768}_704_{cid}_nopose_r.ply"
                c2ws, ks4, base, _ = s73.cams_from_mvp_json(str(cam_json), str(REPO_2X), str(CFG[model]))
                means, scales, quats, opacities, colors, deg = load_ply(str(ply))
                sc = S / float(base)
                ks = np.asarray(ks4, dtype=np.float64) * sc
                viewmats = []
                for i in range(len(c2ws)):
                    R = c2ws[i][:3, :3]; C = c2ws[i][:3, 3]
                    w2c = np.eye(4); w2c[:3, :3] = R.T; w2c[:3, 3] = -R.T @ C
                    viewmats.append(w2c)
                Ks = [[[ks[i][0], 0, ks[i][2]], [0, ks[i][1], ks[i][3]], [0, 0, 1]] for i in range(len(ks))]
            with torch.no_grad():
                r_c, r_a, _ = rasterization(
                    means=torch.from_numpy(means).cuda(), quats=torch.from_numpy(quats).cuda(),
                    scales=torch.from_numpy(scales).cuda(), opacities=torch.from_numpy(opacities).cuda(),
                    colors=torch.from_numpy(colors).cuda(),
                    viewmats=torch.from_numpy(np.stack(viewmats)).cuda().float(),
                    Ks=torch.from_numpy(np.asarray(Ks, dtype=np.float32)).cuda().float(),
                    width=S, height=S, sh_degree=deg, render_mode="RGB", packed=False)
            rgbs = r_c.clamp(0, 1).cpu().numpy(); alphas = r_a.cpu().numpy()
            renders = np.clip(rgbs + (1.0 - alphas), 0.0, 1.0)
            pv = [float(psnr(renders[i], gts[i])) for i in range(len(gts))]
            am = float(alphas.mean())
            dt = time.time() - t0
            for i, p in enumerate(pv):
                wv.writerow([split, model, cid, f"view_{i:02d}", f"{p:.6f}", f"{float(alphas[i].mean()):.6f}"])
            wc.writerow([split, model, cid, c["source_name"], f"{float(np.mean(pv)):.6f}", len(pv), f"{am:.6f}", int(len(means)), f"{dt:.1f}"])
            fv.flush(); fc.flush()
            print(f"  ✅ [{ci:02d}/{len(cases)}] {split}/{cid} {model} PSNR@{S}={np.mean(pv):.4f} ({dt:.1f}s)", flush=True)
            del means, scales, quats, opacities, colors, r_c, r_a
            torch.cuda.empty_cache()
    fv.close(); fc.close()
    print(f"🎉 done → {per_case_path}")


if __name__ == "__main__":
    main()
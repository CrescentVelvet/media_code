#!/usr/bin/env python3
"""把 896² 增训（B002）的 PLY 按主榜口径渲染到 704，重算 10 图自一致 PSNR。

## 与 25_render_448_704.py 的唯一区别：相机来源
B001（fs448）的产出自带 `000001_case<N>/cameras.json`，25 号直接读它。
B002 这批**只有裸 PLY**，没有 cameras.json、没有 metrics.json —— 它是训练侧直接
导出的点云，不带推理产物。

## 为什么可以复用 fs448 的 cameras.json（必读，否则会渲错）
判据（2026-12-12 实测 case1，点云质心 + 半径分位）：

| PLY | 高斯数 | 质心 | r5/r50/r95 |
|---|---|---|---|
| B002 (hr896) | 2,007,040 | [-1.0896, -0.6275, 4.3028] | 1.777 / 3.356 / 19.968 |
| fs448 (B001) | 501,760 | [-1.1178, -0.6287, 4.3308] | 1.808 / 3.393 / 20.308 |
| fs224 (s1_p) | 125,440 | [-1.1057, -0.6222, 4.3849] | 1.911 / 3.428 / 19.391 |
| 海思竞品 | 1,240,064 | [-1.5504, -1.0629, 4.1126] | 2.874 / 4.675 / 28.630 |

B002 与 fs448/fs224 同处**FineSplat 归一化系**（质心差 < 0.03，远小于与海思的 0.5+），
所以它的 c2w 必须用 FineSplat 系相机，**不能**用海思端侧系（会整体错位、画面只剩墙）。

## 内参为什么可以跨基准分辨率复用
三档的内参严格按分辨率线性缩放，FOV 相同：
  fx@224 = 218.44 · fx@448 = 436.89 · fx@704 = 686.54（海思 704 也是 686.54）
所以「用 448 基准缩到 704」与「用 896 基准缩到 704」得到**同一个 K**。
不依赖 B002 自己的 896 推理产物（那批也没落盘）。

## 像素/口径（与 01_render_case.py 完全一致）
原始 SH 系数、opacity 普通 logit、alpha 合成白底、整图 PSNR [0,1] 无 mask。

Env vars:
  B002_PLY_ROOT  B002 PLY 目录（默认 /mnt/d/dataset/测试数据/前馈重建训练结果/ply_448_896_B001_46k）
  CAM_ROOT       相机来源根（默认 /mnt/d/output/results/hisilicon_bench/fs448）
  OUT_ROOT       输出根（默认 /mnt/d/output/results/hisilicon_bench）
  ARM            输出子目录名（默认 b002）
  S              渲染边长（默认 704）
  CASES          空格分隔；缺省按 B002_PLY_ROOT 里的 PLY 自动扫
  SAVE_RENDER    1 = 落 704 渲染图（拼 PPT 用）
"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

_r = import_module("01_render_case")
load_ply, psnr = _r.load_ply, _r.psnr
from gsplat import rasterization

PLY_PAT = "*_nopose_recentered_hr896.ply"


def case_of(ply_path):
    m = re.match(r"(case\d+)_", os.path.basename(ply_path))
    return m.group(1) if m else None


def render_one(case, ply, cam_root, data_root, S, save_render, out_root, arm):
    cam_path = os.path.join(cam_root, case, f"000001_{case}", "cameras.json")
    if not os.path.exists(ply):
        sys.exit(f"❌ 缺 PLY: {ply}")
    if not os.path.exists(cam_path):
        sys.exit(f"❌ 缺相机: {cam_path}（B002 无自带相机，必须给同系 arm）")

    with open(cam_path, encoding="utf-8") as f:
        d = json.load(f)
    base = d["image_size"]
    s = S / float(base)
    viewmats, Ks = [], []
    for m, k in zip(d["target"]["c2w"], d["target"]["fxfycxcy"]):
        viewmats.append(np.linalg.inv(np.array(m, dtype=np.float64)))
        Ks.append([[k[0] * s, 0, k[2] * s],
                   [0, k[1] * s, k[3] * s], [0, 0, 1]])
    n_tgt = len(viewmats)

    case_dir = os.path.join(data_root, f"{case}_nopose_recentered")
    names = sorted(os.path.basename(p) for p in
                   glob.glob(os.path.join(case_dir, "images", "view_*.png")))
    if len(names) != n_tgt:
        sys.exit(f"❌ {case}: target {n_tgt} 个但解析出 {len(names)} 个视角名")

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

    out_dir = os.path.join(out_root, arm, case, "render704")
    os.makedirs(out_dir, exist_ok=True)
    if save_render:
        rd = os.path.join(out_dir, "render")
        os.makedirs(rd, exist_ok=True)
        for i, fn in enumerate(names):
            Image.fromarray((renders[i] * 255).astype(np.uint8)).save(os.path.join(rd, fn))

    summary = {
        "case": case, "arm": arm, "ply": os.path.basename(ply),
        "ply_dir": os.path.dirname(ply),
        "n_gaussians": int(len(means)), "sh_degree": deg,
        "cam_json": cam_path, "cam_image_size": int(base),
        "resolution": [S, S], "n_views": n_tgt,
        "alpha_mean": float(alphas.mean()),
        "views": names,
        "psnr_per_view": per_view,
        "psnr_mean": float(np.mean(list(per_view.values()))),
    }
    with open(os.path.join(out_dir, "psnr.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main():
    ply_root = os.environ.get("B002_PLY_ROOT",
                              "/mnt/d/dataset/测试数据/前馈重建训练结果/ply_448_896_B001_46k")
    cam_root = os.environ.get("CAM_ROOT",
                              "/mnt/d/output/results/hisilicon_bench/fs448")
    out_root = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
    data_root = os.environ.get("DATA_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    arm = os.environ.get("ARM", "b002")
    S = int(os.environ.get("S", "704"))
    save_render = os.environ.get("SAVE_RENDER") == "1"

    cases = os.environ.get("CASES", "").split()
    if not cases:
        found = {}
        for p in glob.glob(os.path.join(ply_root, PLY_PAT)):
            c = case_of(p)
            if c:
                found[c] = p
        cases = sorted(found, key=lambda x: int(x[4:]))
        ply_map = found
    else:
        ply_map = {c: os.path.join(ply_root, f"{c}_nopose_recentered_hr896.ply") for c in cases}

    print(f"🚀 [36] B002(896) → {S}² 统一渲染 | {len(cases)} 例")
    print(f"  📦 PLY: {ply_root}")
    print(f"  📷 相机: {cam_root}/case*/000001_case*/cameras.json（同归一化系，内参按 S/base 缩放）")
    rows = []
    for case in cases:
        try:
            r = render_one(case, ply_map[case], cam_root, data_root, S, save_render, out_root, arm)
        except SystemExit as e:
            print(f"  ⚠️  {case}: {e}")
            continue
        rows.append(r)
        print(f"  ✅ {case:8s} gauss={r['n_gaussians']:8d} alpha={r['alpha_mean']:.4f} "
              f"PSNR@{S} {r['psnr_mean']:.4f}")

    if rows:
        mean = float(np.mean([r["psnr_mean"] for r in rows]))
        alphas = float(np.mean([r["alpha_mean"] for r in rows]))
        print(f"\n🎉 {len(rows)} 例均值：PSNR@{S} = {mean:.4f} dB | alpha {alphas:.4f}")
        out = os.path.join(out_root, f"summary_{arm}_{S}.json")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"S": S, "arm": arm, "n_cases": len(rows),
                       "psnr_mean": mean, "alpha_mean": alphas,
                       "cases": rows}, f, ensure_ascii=False, indent=2)
        print(f"   汇总写入 {out}")


if __name__ == "__main__":
    main()

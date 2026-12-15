#!/usr/bin/env python3
"""44_render_b003_704.py — B003 的 PLY 按**四方榜同款 gsplat 口径**渲 704，重算 10 图自一致 PSNR。

## 为什么要有这个脚本（72 号已经算过 PSNR 了）

72 号（`finesplat/72_rebuild_views.py`）用 **2Xplat 原生渲染**算 self PSNR，
而四方榜的 hisi/fs224/fs448/b002 **全部来自 gsplat 渲 PLY**。两条链路若不等价，
B003 的数字就不能与四方榜并排。

**已实测等价**（2026-12-14，case1，704²）：

| 链路 | self PSNR |
|---|---|
| 72 号 native forward | 28.5242 |
| 本脚本（gsplat 渲 PLY） | 28.5241 |

逐视角最大差 **0.001 dB**，画面目检一致 → 两条链路可互换。
所以本脚本不是「重算」，而是**把 B003 换到与四方榜完全相同的口径上**。

## 相机：与 B002 完全不同（这是最容易搞错的地方）

| arm | 相机来源 | 坐标系 |
|---|---|---|
| B001/B002 | `fs448/case<N>/000001_<case>/cameras.json` | FineSplat 归一化系 |
| **B003** | `cameras_mvp.json` 经 **render_scene 归一化** | **2Xplat 归一化系** |

B003 的 PLY 活在 2Xplat 归一化系（`w2a = inv(_build_avg_camera_frame(c2w_in))`，
平移再乘 `1/(scene_scale × max|in_n 平移|)`），**与 FineSplat 系不通用**。
借用 `fs448` 的 cameras.json 会整体错位（画面只剩背景墙）。
归一化实现直接复用 `73_interp_fourway_video.cams_from_mvp_json()`，不自己重写。

## 像素/口径（与 01_render_case.py / 36 号完全一致）

原始 SH 系数、opacity 普通 logit、alpha 合成白底 `rgb+(1-a)`、整图 PSNR [0,1] 无 mask。

Env vars:
  B003_ROOT     B003 产物根（默认 /mnt/d/output/results/hisilicon_bench/b003）
  DATA_ROOT     海思数据根
  REPO          2Xplat 仓根（归一化要用 dataset_utils）
  CONFIG        exp448 yaml（scene_scale）
  OUT_ROOT      输出根（默认 /mnt/d/output/results/hisilicon_bench）
  ARM           输出子目录名（默认 b003）
  S             渲染边长（默认 704）
  CASES         空格分隔；缺省自动扫 B003_ROOT
  SAVE_RENDER   1 = 落 704 渲染图
"""
import glob
import importlib.util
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


def _load_73():
    """复用 73 号的相机归一化（世界上只需要一份正确实现）。"""
    mc = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(mc, "finesplat", "73_interp_fourway_video.py")
    spec = importlib.util.spec_from_file_location("_s73", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def case_of(path):
    """从文件名取 case 号。

    ⚠️ 72 号导出的文件名是 `b003_case1_nopose_rec.ply` —— **label 在前**，
    所以不能 `re.match(r"(case\\d+)_")`（会匹配不到，扫出 0 例）。
    用 search 找 `case<N>` 段。
    """
    m = re.search(r"(case\d+)_", os.path.basename(path))
    return m.group(1) if m else None


def render_one(case, ply, b003_root, data_root, repo, config, S,
               save_render, out_root, arm):
    case_dir = os.path.join(data_root, f"{case}_nopose_recentered")
    cam_json = os.path.join(case_dir, "cameras_mvp.json")
    if not os.path.isfile(ply):
        sys.exit(f"❌ 缺 PLY: {ply}")
    if not os.path.isfile(cam_json):
        sys.exit(f"❌ 缺相机: {cam_json}")

    s73 = _load_73()
    c2ws, ks, base, cam_src = s73.cams_from_mvp_json(cam_json, repo, config)
    n_tgt = len(c2ws)

    # GT 用 cameras_mvp.json 里的 file_path（顺序与 frames 一致，不要自己拼文件名）
    with open(cam_json, encoding="utf-8") as f:
        frames = json.load(f)["frames"]
    if len(frames) != n_tgt:
        sys.exit(f"❌ {case}: frames {len(frames)} != c2w {n_tgt}")

    means, scales, quats, opacities, colors, deg = load_ply(ply)

    sc = S / float(base)
    Ks = [np.array([[ks[i][0] * sc, 0, ks[i][2] * sc],
                    [0, ks[i][1] * sc, ks[i][3] * sc], [0, 0, 1]],
                   dtype=np.float32) for i in range(n_tgt)]
    viewmats = []
    for i in range(n_tgt):
        w2c = np.eye(4, dtype=np.float64)
        R = c2ws[i][:3, :3]
        C = c2ws[i][:3, 3]
        w2c[:3, :3] = R.T
        w2c[:3, 3] = -R.T @ C
        viewmats.append(w2c)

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
    for i, fr in enumerate(frames):
        gt_path = os.path.join(case_dir, fr["file_path"])
        im = Image.open(gt_path).convert("RGB")
        if im.size != (S, S):
            im = im.resize((S, S), Image.LANCZOS)
        gt = np.asarray(im, dtype=np.float32) / 255.0
        per_view[os.path.basename(fr["file_path"])[:-4]] = psnr(renders[i], gt)

    out_dir = os.path.join(out_root, arm, case, "render704")
    os.makedirs(out_dir, exist_ok=True)
    if save_render:
        rd = os.path.join(out_dir, "render")
        os.makedirs(rd, exist_ok=True)
        for i, fr in enumerate(frames):
            Image.fromarray((renders[i] * 255).astype(np.uint8)).save(
                os.path.join(rd, os.path.basename(fr["file_path"])))

    summary = {
        "case": case, "arm": arm, "ply": os.path.basename(ply),
        "n_gaussians": int(len(means)), "sh_degree": deg,
        "cam_json": cam_json, "cam_image_size": int(base), "cam_src": cam_src,
        "resolution": [S, S], "n_views": n_tgt,
        "alpha_mean": float(alphas.mean()),
        "views": [os.path.basename(fr["file_path"]) for fr in frames],
        "psnr_per_view": per_view,
        "psnr_mean": float(np.mean(list(per_view.values()))),
    }
    with open(os.path.join(out_dir, "psnr.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main():
    b003_root = os.environ.get(
        "B003_ROOT", "/mnt/d/output/results/hisilicon_bench/b003")
    data_root = os.environ.get(
        "DATA_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    repo = os.environ.get("REPO", "/mnt/c/code/2Xplat")
    mc = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config = os.environ.get(
        "CONFIG", os.path.join(mc, "finesplat", "configs", "stage1",
                               "exp448_p8_gpp64_2xplat.yaml"))
    out_root = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
    arm = os.environ.get("ARM", "b003")
    S = int(os.environ.get("S", "704"))
    save_render = os.environ.get("SAVE_RENDER") == "1"

    cases = os.environ.get("CASES", "").split()
    ply_map = {}
    if not cases:
        # 🔴 glob 前缀按 arm 参数化（2026-12-15 修）：原来写死 "b003_*.ply"，
        #    B004（label=b004_e4_40k）的 PLY 会 glob 不到。
        for p in glob.glob(os.path.join(b003_root, "case*", f"{arm}_*.ply")):
            c = case_of(os.path.basename(p))
            if c:
                ply_map[c] = p
        cases = sorted(ply_map, key=lambda x: int(x[4:]))
    else:
        for c in cases:
            hits = glob.glob(os.path.join(b003_root, c, f"{arm}_*.ply"))
            if not hits:
                sys.exit(f"❌ {c}: 找不到 {arm}_*.ply（先跑对应臂的 43 号推理）")
            ply_map[c] = hits[0]

    print(f"🚀 [44] B003 PLY → {S}² gsplat 渲染 | {len(cases)} 例")
    print(f"  📦 PLY  : {b003_root}")
    print(f"  📷 相机 : cameras_mvp.json 经 render_scene 归一化（**不是** fs448）")
    rows = []
    for case in cases:
        try:
            r = render_one(case, ply_map[case], b003_root, data_root, repo,
                           config, S, save_render, out_root, arm)
        except SystemExit as e:
            print(f"  ⚠️  {case}: {e}")
            continue
        rows.append(r)
        print(f"  ✅ {case:8s} gauss={r['n_gaussians']:8d} "
              f"alpha={r['alpha_mean']:.4f} PSNR@{S} {r['psnr_mean']:.4f}")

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

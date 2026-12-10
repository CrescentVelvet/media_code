#!/usr/bin/env python3
"""把 448² 增训权重的 PLY 按主榜口径渲染到 704，重算 10 图自一致 PSNR。

## 为什么必须重渲
`71_batch_s1_448.sh` 产出的 metrics.json 是**在 448² 上算的**（28.58 dB @ case1），
主榜 hisi / fs_s1_p 是**在 704² 上算的**（24.59 / 22.06 dB 均值）。两个分辨率不能混看：
同一份 case6 的 s1_p PLY 只改渲染边长，224²→23.98、448²→19.24、704²→16.99 dB
（2026-12-10 实测，alpha 也从 0.955 掉到 0.792）。所以三方必须统一到 704。

## 口径（与 01_render_case.py / 20_render_ablation_704.py 完全一致）
- PLY 的 f_dc/f_rest 存**原始 SH 系数**，不做 3DGS 的 0.5+C0*x 变换
- opacity 是普通 logit
- alpha 合成白底（不用 gsplat backgrounds，packed 语义不一致）
- 整图 PSNR，[0,1] 浮点，无 mask
- 10 个输入视角各算一次，取均值

## 内参缩放
448 权重的 cameras.json 里 `image_size=448`，内参 fx/fy/cx/cy 是 448² 基准。
渲染到 704 时 `s = 704/448`，内参与 GT 图同步缩放 —— 与 01_render_case.py 的 fs_cameras() 同一写法。

Env vars:
  ARM_ROOT   448 推理产物根（默认 /mnt/d/output/results/hisilicon_bench/fs448）
  DATA_ROOT  数据集根
  S          渲染边长（默认 704）
  TAG        输出子目录名（默认 fs448_704）
  SAVE_RENDER 1 = 落 704 渲染图（拼 PPT 用）
  CASES      空格分隔的 case 列表；缺省自动扫 ARM_ROOT
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

# 复用主榜的 PLY 解析与 PSNR，避免两份实现漂移
_r = import_module("01_render_case")
load_ply, psnr = _r.load_ply, _r.psnr
from gsplat import rasterization


def render_one(case, arm_root, data_root, S, save_render):
    src = os.path.join(arm_root, case, f"000001_{case}")
    ply = os.path.join(src, "point_cloud.ply")
    cam_path = os.path.join(src, "cameras.json")
    for p in (ply, cam_path):
        if not os.path.exists(p):
            sys.exit(f"❌ 缺文件: {p}")

    with open(cam_path, encoding="utf-8") as f:
        d = json.load(f)
    base = d["image_size"]                      # 448
    s = S / float(base)                         # 704/448
    viewmats, Ks = [], []
    for m, k in zip(d["target"]["c2w"], d["target"]["fxfycxcy"]):
        viewmats.append(np.linalg.inv(np.array(m, dtype=np.float64)))
        Ks.append([[k[0] * s, 0, k[2] * s],
                   [0, k[1] * s, k[3] * s], [0, 0, 1]])
    n_tgt = len(viewmats)

    # GT 视角名：target 是 10 个输入视角自身（自一致），顺序与 images 目录一致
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

    out_dir = os.path.join(arm_root, case, "render704")
    os.makedirs(out_dir, exist_ok=True)
    if save_render:
        rd = os.path.join(out_dir, "render")
        os.makedirs(rd, exist_ok=True)
        for i, fn in enumerate(names):
            Image.fromarray((renders[i] * 255).astype(np.uint8)).save(os.path.join(rd, fn))

    summary = {
        "case": case, "arm": "fs448", "ply": os.path.basename(ply),
        "n_gaussians": int(len(means)), "sh_degree": deg,
        "input_resolution": int(base), "resolution": [S, S],
        "n_views": n_tgt,
        "alpha_mean": float(alphas.mean()),
        "views": names,
        "psnr_per_view": per_view,
        "psnr_mean": float(np.mean(list(per_view.values()))),
        "psnr_448_native": _native_psnr(src),
    }
    with open(os.path.join(out_dir, "psnr.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def _native_psnr(src):
    """448² 原生 PSNR（推理时算的），仅记录，不参与主榜比较。"""
    m = os.path.join(src, "metrics.json")
    if not os.path.exists(m):
        return None
    try:
        with open(m, encoding="utf-8") as f:
            return float(json.load(f)["summary"]["psnr"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return None


def main():
    arm_root = os.environ.get("ARM_ROOT",
                              "/mnt/d/output/results/hisilicon_bench/fs448")
    data_root = os.environ.get("DATA_ROOT",
                               "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    S = int(os.environ.get("S", "704"))
    save_render = os.environ.get("SAVE_RENDER") == "1"

    cases = os.environ.get("CASES", "").split()
    if not cases:
        cases = sorted(
            (os.path.basename(p) for p in glob.glob(os.path.join(arm_root, "case*"))
             if os.path.isdir(p)),
            key=lambda x: (len(x), x))
        # case1..case34 自然序
        cases = sorted(cases, key=lambda x: int("".join(c for c in x if c.isdigit()) or 0))

    print(f"🚀 [25] 448 权重 → {S}² 统一渲染 | {len(cases)} 例")
    rows = []
    for case in cases:
        try:
            r = render_one(case, arm_root, data_root, S, save_render)
        except SystemExit as e:
            print(f"  ⚠️  {case}: {e}")
            continue
        rows.append(r)
        nat = r["psnr_448_native"]
        nat_s = f"{nat:.4f}" if nat is not None else "—"
        print(f"  ✅ {case:8s} gauss={r['n_gaussians']:7d} alpha={r['alpha_mean']:.4f} "
              f"PSNR@704 {r['psnr_mean']:.4f} | @448 {nat_s}")

    if rows:
        mean704 = float(np.mean([r["psnr_mean"] for r in rows]))
        nats = [r["psnr_448_native"] for r in rows if r["psnr_448_native"] is not None]
        print(f"\n🎉 {len(rows)} 例均值：PSNR@704 = {mean704:.4f} dB")
        if nats:
            print(f"   参考：PSNR@448 原生 = {float(np.mean(nats)):.4f} dB（不参与主榜）")
        out = os.path.join(arm_root, "summary_fs448_704.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"S": S, "n_cases": len(rows),
                       "psnr_mean_704": mean704,
                       "psnr_mean_448_native": float(np.mean(nats)) if nats else None,
                       "cases": rows}, f, ensure_ascii=False, indent=2)
        print(f"   汇总写入 {out}")


if __name__ == "__main__":
    main()

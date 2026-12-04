#!/usr/bin/env python3
"""UMVP 输入位姿回渲自检：在原 16 个输入视角（含补帧）渲染并与 GT 算 PSNR。

与 11_infer_case.py 的区别：那个走 `model.forward(..., eval_mode=True)` 一次出
全部渲染；这里走 `GaussianRenderer.render` 逐视角渲染 —— 也就是
`18_render_orbit_umvp.py` 视频用的**同一条代码路径**。目的是证明视频渲染器本身
没走偏，而不是再测一遍模型。

判据：唯一 10 视角（非补帧）的 PSNR 应接近 11_infer_case 自重建分数
（case10 letterbox 实测约 27.97 dB）。补帧视角是重复帧，分数无意义，不参与均值。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

UMVP_REPO = Path(os.environ.get("UMVP_REPO", str(Path.home() / "repos/UMVP")))
WEIGHT = os.environ.get("UMVP_WEIGHT", "/mnt/d/wheel/umvp/umvp_960x540.pt")
RW, RH = 960, 544


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--frames-json", default="")
    ap.add_argument("--n-in", type=int, default=16)
    ap.add_argument("--size", type=int, default=704)
    ap.add_argument("--prep", default="letterbox", choices=["letterbox", "stretch"])
    ap.add_argument("--repo", default=str(UMVP_REPO))
    ap.add_argument("--ckpt", default=WEIGHT)
    ap.add_argument("--config", default="configs/inference.yaml")
    ap.add_argument("--render-hw", default="",
                    help="非空时按 HxW 渲染（如 544x960），用于与 11_infer_case 直接对拍")
    a = ap.parse_args()

    case_dir = Path(a.case_dir)
    case = case_dir.name
    frames_json = Path(a.frames_json) if a.frames_json else \
        Path(f"/home/velvet/output/umvp_results/prepared/{case}.json")
    if not frames_json.is_file():
        sys.exit(f"❌ 缺 {frames_json}（先跑 10_convert_hisilicon_cameras.py）")

    spec = importlib.util.spec_from_file_location("u11", HERE / "11_infer_case.py")
    u11 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(u11)

    repo = Path(a.repo).expanduser().resolve()
    model, cfg = u11.build_model(repo, repo / a.config, Path(a.ckpt), False)
    group = cfg.model.get("group_size", 4)

    blob = json.loads(frames_json.read_text(encoding="utf-8"))
    frames = blob["frames"]
    n_avail = len(frames)
    in_idx, pad, n_used = u11.pick_input_frames(n_avail, a.n_in, group)
    print(f"🔍 {case} | UMVP 输入位姿回渲")
    print(f"  📌 输入 {n_used}（真实 {n_avail} + 补 {pad}），渲染 {a.size}²")

    from PIL import Image
    imgs, intrs, c2ws, gts, bounds = [], [], [], [], []
    for i in in_idx:
        f = frames[i]
        arr = np.array(Image.open(case_dir / f["file_path"]).convert("RGB"))
        t, k, bd = u11.prep_image(arr, f["fx"], f["fy"], f["cx"], f["cy"], a.prep)
        imgs.append(t)
        intrs.append(k)
        bounds.append(bd)
        c2ws.append(np.asarray(f["w2c"], dtype=np.float64).copy())
        gts.append(arr)  # 原图 uint8，稍后按内容区裁

    I = torch.stack(imgs)
    KI = torch.tensor(intrs, dtype=torch.float32)
    CI = torch.from_numpy(np.stack(c2ws)).float()
    i_c2w, _ = u11.normalize_c2w(CI, CI.clone())

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        g = model.predict_gaussians(I.unsqueeze(0).cuda(), KI.unsqueeze(0).cuda(),
                                    i_c2w.unsqueeze(0).cuda())
    print(f"  🏋️  {g['xyz'].shape[1]:,} 高斯")

    from model.umvp import GaussianRenderer
    gc = cfg.model.gaussians
    if a.render_hw:
        RH_R, RW_R = (int(x) for x in a.render_hw.lower().split("x"))
    else:
        RH_R = RW_R = a.size
    # 与 18_render_orbit_umvp.py 同一套内参换算（按内容区，不按画布）
    bd = bounds[0]
    pad_l, pad_r = int(bd[0]), int(bd[1])
    content_w = pad_r - pad_l
    k0 = np.asarray(intrs[0], dtype=np.float64)
    if a.render_hw:
        # 画布口径：内容区原样回放（与 11_infer_case 的 960x544 渲染一致）。
        # 注意 GT 必须用**同一张 letterbox 图**（含灰边）：11_infer_case 的
        # 自重建分数就是在含灰边的 target 上算的，灰边区被模型渲成灰会抬高分数。
        sx, sy = RW_R / float(RW), RH_R / float(RH)
        K = np.array([[k0[0] * sx, 0, k0[2] * sx],
                      [0, k0[1] * sy, k0[3] * sy], [0, 0, 1]], dtype=np.float64)
        gt_crop = "prepped"
    elif a.prep == "letterbox":
        s = a.size / float(content_w)
        K = np.array([[k0[0] * s, 0, (k0[2] - pad_l) * s],
                      [0, k0[1] * s, k0[3] * s], [0, 0, 1]], dtype=np.float64)
        gt_crop = "center"
    else:
        K = np.array([[k0[0] * a.size / RW, 0, k0[2] * a.size / RW],
                      [0, k0[1] * a.size / RH, k0[3] * a.size / RH],
                      [0, 0, 1]], dtype=np.float64)
        gt_crop = "stretch"
    fxfycxcy = torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                            dtype=torch.float32, device="cuda")
    c2w_np = i_c2w.cpu().numpy().astype(np.float64)

    per_view = []
    per_valid = []
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        for i in range(I.shape[0]):
            c2w_i = torch.from_numpy(c2w_np[i]).float().cuda()
            rgb = GaussianRenderer.render(
                g["xyz"].float(), g["feature"].float(), g["scale"].float(),
                g["rotation"].float(), g["opacity"].float(),
                c2w_i.unsqueeze(0).unsqueeze(0), fxfycxcy.unsqueeze(0).unsqueeze(0),
                RW_R, RH_R, gc.sh_degree, gc.near_plane, gc.far_plane,
                gc.opacity_degree)
            r = rgb[0, 0].clamp(0, 1).cpu().numpy()
            # 渲染图是「内容区放大到 size²」，GT 按同样方式从原图 centercrop + resize
            # 才能逐像素对齐；直接整图 LANCZOS 会引入 3 dB 的纯缩放差异（不是渲染误差）。
            h0, w0 = gts[i].shape[:2]
            if gt_crop == "prepped":
                gta = imgs[i].permute(1, 2, 0).numpy().astype(np.float32)
            elif gt_crop == "center":
                side = min(h0, w0)
                y0, x0 = (h0 - side) // 2, (w0 - side) // 2
                gta = np.asarray(
                    Image.fromarray(gts[i][y0:y0 + side, x0:x0 + side]).resize(
                        (RW_R, RH_R), Image.LANCZOS), dtype=np.float32) / 255.0
            else:  # canvas：按画布宽高各向异性缩放，与 model 前向的预处理一致
                gta = np.asarray(
                    Image.fromarray(gts[i]).resize((RW_R, RH_R), Image.LANCZOS),
                    dtype=np.float32) / 255.0
            per_view.append(psnr(r, gta))
            mh, mw = RH_R // 10, RW_R // 10
            per_valid.append(psnr(r[mh:RH_R - mh, mw:RW_R - mw],
                                  gta[mh:RH_R - mh, mw:RW_R - mw]))

    uniq = len(set(in_idx))
    real = per_view[:uniq]
    realv = per_valid[:uniq]
    print(f"  📊 唯一 {uniq} 视角：全图 {np.mean(real):.3f} dB  "
          f"中心 80% {np.mean(realv):.3f} dB")
    if pad:
        print(f"  ℹ️  补帧 {pad} 个视角分数不参与均值（重复帧，无参考意义）")
    print(f"  📊 逐视角 {[round(float(x), 2) for x in per_view]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

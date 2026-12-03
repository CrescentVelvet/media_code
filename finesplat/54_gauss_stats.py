#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""54_gauss_stats.py — 抓到模型内部的高斯参数，看 ctx 为什么只有 17.6 dB。

模型 forward 不输出 gaussians（只在内部渲染时用），所以这里 patch
GaussianRenderer.apply 把参数截出来。

关注点（对应源码 model/mvp.py:463-470）：
  - n_gauss = V × H × W：每个输入视角每像素一个（224²×6 = 300,544）
  - xyz 是**沿输入相机射线的深度参数化**：dist=sigmoid(·)·max_dist
  - scale 经 scale_bias 与 scale_max 截断
  - opacity 只对 sh0 分量加 opacity_bias
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--scenes-file", default=os.path.join(SCRIPT_DIR, "monitor31_scenes.txt"))
    ap.add_argument("--finesplat-repo", default="/data/00950754/repos/FineSplat")
    ap.add_argument("--mvp-repo", default="/data/00950754/repos/MVP")
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import torch

    for k in ("ckpt", "config", "data_root", "scenes_file"):
        setattr(args, k, os.path.abspath(getattr(args, k)))

    fs = os.path.abspath(args.finesplat_repo)
    mvp = os.path.abspath(args.mvp_repo)
    for p in (fs, mvp):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.path.insert(0, SCRIPT_DIR)

    # ---- patch：截获真正送进光栅化的高斯参数
    import model.mvp as mvp_mod
    captured = {}

    orig_apply = mvp_mod.GaussianRenderer.apply

    class _Capture:
        def __init__(self, *a, **kw):
            captured["xyz"] = a[0].detach().clone()
            captured["feature"] = a[1].detach().clone()
            captured["scale"] = a[2].detach().clone()
            captured["rotation"] = a[3].detach().clone()
            captured["opacity"] = a[4].detach().clone()
            captured["c2w"] = a[5].detach().clone()
            self._out = orig_apply(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._out, name)

        def __iter__(self):
            return iter(self._out)

        def __getitem__(self, i):
            return self._out[i]

    mvp_mod.GaussianRenderer.apply = _Capture

    from evaluate_stage1_native import build_model, load_ema_weights

    model, mcfg, meta = build_model(args.config, os.path.abspath(args.mvp_repo))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    step = load_ema_weights(model, ck)
    dev = torch.device("cuda")
    model = model.to(dev)
    model.eval()
    print("ckpt step=%s" % step)
    print("gauss cfg: scale_bias=%s scale_max=%s opacity_bias=%s max_dist=%s"
          % (mcfg.model.gaussians.get("scale_bias"),
             mcfg.model.gaussians.get("scale_max"),
             mcfg.model.gaussians.get("opacity_bias"),
             mcfg.model.gaussians.get("max_dist")))

    from src.utils.dataset_utils import (
        _build_avg_camera_frame, _load_frame_image_and_intrinsics,
        _w2c_stack_to_c2w)

    h = int(mcfg.data.resize_h)
    w = int(mcfg.data.get("resize_w", h))
    crop = bool(mcfg.data.get("square_crop", True))

    ids = [l.strip() for l in open(args.scenes_file, encoding="utf-8") if l.strip()][: args.limit]
    rows = []
    for sid in ids:
        sd = os.path.join(args.data_root, "test", sid)
        jp = os.path.join(sd, "opencv_cameras.json")
        if not os.path.isfile(jp):
            continue
        with open(jp, encoding="utf-8") as f:
            frames = json.load(f)["frames"][: args.views]
        imgs, intr = [], []
        for m in frames:
            t, k = _load_frame_image_and_intrinsics(m, sd, h, w, crop, "lanczos")
            imgs.append(t)
            intr.append(k)
        im = torch.stack(imgs)
        kk = torch.from_numpy(np.array(intr, dtype=np.float32))
        c2w = _w2c_stack_to_c2w(frames)
        w2a = torch.inverse(_build_avg_camera_frame(c2w))
        c2w_n = torch.matmul(w2a.unsqueeze(0), c2w)
        sf = 1.0 / (float(mcfg.data.get("scene_scale", 1.0))
                    * c2w_n[:, :3, 3].abs().max())
        c2w_n[:, :3, 3] *= sf

        inp = {"image": im[None].to(dev), "fxfycxcy": kk[None].to(dev),
               "c2w": c2w_n[None].to(dev)}
        captured.clear()
        with torch.no_grad():
            out = model(inp, dict(inp))

        if "scale" not in captured:
            print("[%s] capture failed, keys=%s" % (sid[:12], list(captured)))
            continue

        xyz = captured["xyz"].reshape(-1, 3).float().cpu().numpy()
        sc = captured["scale"].reshape(-1, 3).float().cpu().numpy()
        op = captured["opacity"].reshape(-1).float().cpu().numpy()
        rend = out["render"][0].detach().float().cpu().numpy()   # (V,3,H,W)

        # 高斯在场景中的空间范围 vs 相机间距（判断是不是糊成一大团）
        c = c2w_n[:, :3, 3].cpu().numpy()
        cam_span = float(np.linalg.norm(c.max(0) - c.min(0)))
        g_span = float(np.linalg.norm(xyz.max(0) - xyz.min(0)))

        r = {
            "scene": sid,
            "n_gauss": int(xyz.shape[0]),
            "scale_p50": float(np.median(sc)),
            "scale_p99": float(np.percentile(sc, 99)),
            "scale_max": float(sc.max()),
            "opacity_mean": float(op.mean()),
            "opacity_p50": float(np.percentile(op, 50)),
            "opacity_gt_0p5": float((op > 0.5).mean()),
            "opacity_lt_0p1": float((op < 0.1).mean()),
            "gauss_span": g_span,
            "cam_span": cam_span,
            "span_ratio": g_span / (cam_span + 1e-9),
            "render_std": float(rend.std()),
            "render_min": float(rend.min()),
            "render_max": float(rend.max()),
        }
        rows.append(r)
        print("  %s n=%-7d scale p50 %.5f p99 %.5f max %.5f | op mean %.3f >0.5 %.2f <0.1 %.2f"
              % (sid[:12], r["n_gauss"], r["scale_p50"], r["scale_p99"], r["scale_max"],
                 r["opacity_mean"], r["opacity_gt_0p5"], r["opacity_lt_0p1"]))
        print("      gauss_span %.3f vs cam_span %.3f (ratio %.2f) | render std %.4f [%.3f,%.3f]"
              % (g_span, cam_span, r["span_ratio"], r["render_std"],
                 r["render_min"], r["render_max"]))

    if rows:
        print("\n===== 汇总（%d 场景）=====" % len(rows))
        for k in ("n_gauss", "scale_p50", "scale_p99", "opacity_mean",
                  "opacity_gt_0p5", "span_ratio", "render_std"):
            v = [r[k] for r in rows]
            print("  %-18s mean %10.4f  min %10.4f  max %10.4f"
                  % (k, np.mean(v), np.min(v), np.max(v)))
    if args.out:
        json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

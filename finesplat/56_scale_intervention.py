#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""56_scale_intervention.py — V3 干预：改高斯尺度，看 PSNR 响应。

背景：V2 已证 opacity 不是瓶颈（抬升只会变差）。剩下首要嫌疑是
      scale — p99 与 max 全部顶在 scale_max=-1.2 截断，可能整体过模糊。

做法：渲染前对 scale（log 域）做两种干预，各自独立扫参：
  A. 加偏移：scale_logit += delta（所有高斯统一放大/缩小）
  B. 改截断：把送进渲染器的 scale 重新 clamp 到新的上界 cap
（不改权重、不重训，纯诊断探针）

判读：
  - 存在某个 delta 或 cap 让 PSNR 明显上升 → 尺度截断是瓶颈，需改配置
  - 全部变差或不动 → 尺度也不是瓶颈，回退到「步数不足」结论
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse <= 0 else float(10.0 * np.log10(1.0 / mse))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--scenes-file", default=os.path.join(SCRIPT_DIR, "monitor31_scenes.txt"))
    ap.add_argument("--finesplat-repo", default="/data/00950754/repos/FineSplat")
    ap.add_argument("--mvp-repo", default="/data/00950754/repos/MVP")
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--deltas", default="0,-0.5,-1,-1.5,-2,-3")
    ap.add_argument("--caps", default="", help="额外测试的 scale 上界，逗号分隔；空=跳过")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import torch

    for k in ("ckpt", "config", "data_root", "scenes_file"):
        setattr(args, k, os.path.abspath(getattr(args, k)))
    deltas = [float(x) for x in args.deltas.split(",") if x.strip()]
    caps = [float(x) for x in args.caps.split(",") if x.strip()]

    fs = os.path.abspath(args.finesplat_repo)
    mvp = os.path.abspath(args.mvp_repo)
    for p in (fs, mvp):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.path.insert(0, SCRIPT_DIR)

    import model.mvp as mvp_mod
    state = {"delta": 0.0, "cap": None}
    orig_apply = mvp_mod.GaussianRenderer.apply

    def _patched(*a, **kw):
        if state["delta"] or state["cap"] is not None:
            a = list(a)
            sc = a[2]                                  # a[2] = scale
            if state["delta"]:
                sc = sc + state["delta"]
            if state["cap"] is not None:
                sc = sc.clamp(max=state["cap"])
            a[2] = sc
            a = tuple(a)
        return orig_apply(*a, **kw)

    mvp_mod.GaussianRenderer.apply = _patched

    from evaluate_stage1_native import build_model, load_ema_weights
    from src.utils.dataset_utils import (
        _build_avg_camera_frame, _load_frame_image_and_intrinsics,
        _w2c_stack_to_c2w)

    model, mcfg, meta = build_model(args.config, mvp)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    step = load_ema_weights(model, ck)
    dev = torch.device("cuda")
    model = model.to(dev)
    model.eval()
    print("ckpt step=%s  scale_bias=%.3f scale_max=%.3f"
          % (step, mcfg.model.gaussians.scale_bias, mcfg.model.gaussians.scale_max))

    h = int(mcfg.data.resize_h)
    w = int(mcfg.data.get("resize_w", h))
    crop = bool(mcfg.data.get("square_crop", True))
    ids = [l.strip() for l in open(args.scenes_file, encoding="utf-8") if l.strip()][: args.limit]

    cache = []
    for sid in ids:
        sd = os.path.join(args.data_root, "test", sid)
        if not os.path.isfile(os.path.join(sd, "opencv_cameras.json")):
            continue
        with open(os.path.join(sd, "opencv_cameras.json"), encoding="utf-8") as f:
            frames = json.load(f)["frames"][: args.views]
        imgs, intr, ok = [], [], True
        for m in frames:
            try:
                t, k = _load_frame_image_and_intrinsics(m, sd, h, w, crop, "lanczos")
            except Exception as e:
                print("  skip %s: %s" % (sid[:12], e)); ok = False; break
            imgs.append(t); intr.append(k)
        if not ok:
            continue
        im = torch.stack(imgs)
        kk = torch.from_numpy(np.array(intr, dtype=np.float32))
        c2w = _w2c_stack_to_c2w(frames)
        w2a = torch.inverse(_build_avg_camera_frame(c2w))
        c2w_n = torch.matmul(w2a.unsqueeze(0), c2w)
        sf = 1.0 / (float(mcfg.data.get("scene_scale", 1.0))
                    * c2w_n[:, :3, 3].abs().max())
        c2w_n[:, :3, 3] *= sf
        cache.append((sid, im, kk, c2w_n))
    if not cache:
        print("no scene")
        return 1
    print("loaded %d scenes" % len(cache))

    def run():
        pv, stds = [], []
        for sid, im, kk, c2w_n in cache:
            inp = {"image": im[None].to(dev), "fxfycxcy": kk[None].to(dev),
                   "c2w": c2w_n[None].to(dev)}
            with torch.no_grad():
                out = model(inp, dict(inp))
            raw = out["render"][0].detach().float().cpu().numpy()
            gt = im.numpy()
            for v in range(raw.shape[0]):
                pv.append(psnr(raw[v], gt[v]))
            stds.append(float(raw.std()))
        return float(np.mean(pv)), float(np.mean(stds))

    rows = []
    print("\n[A] scale 统一偏移 scale_logit += delta")
    print("%-8s %10s %10s %9s" % ("delta", "ctx_psnr", "vs_base", "std"))
    base = None
    for d in deltas:
        state["delta"], state["cap"] = float(d), None
        p, s = run()
        if base is None:
            base = p
        rows.append({"kind": "delta", "value": d, "ctx_psnr": p, "vs_base": p - base, "std": s})
        print("%-8.2f %10.3f %+10.3f %9.4f" % (d, p, p - base, s))

    if caps:
        print("\n[B] 改 scale 上界 cap（原 scale_max=%.3f）" % mcfg.model.gaussians.scale_max)
        print("%-8s %10s %10s %9s" % ("cap", "ctx_psnr", "vs_base", "std"))
        for c in caps:
            state["delta"], state["cap"] = 0.0, float(c)
            p, s = run()
            rows.append({"kind": "cap", "value": c, "ctx_psnr": p, "vs_base": p - base, "std": s})
            print("%-8.2f %10.3f %+10.3f %9.4f" % (c, p, p - base, s))

    state["delta"], state["cap"] = 0.0, None
    best = max(rows, key=lambda r: r["ctx_psnr"])
    gain = best["ctx_psnr"] - base
    print("\n" + "=" * 70)
    print("基线 %.3f dB；最佳 %s=%.2f → %.3f dB（%+.3f）"
          % (base, best["kind"], best["value"], best["ctx_psnr"], gain))
    if gain > 1.0:
        print("判定：**scale 是瓶颈**（%+.2f dB 可恢复），需改 scale_bias/scale_max 后重训。" % gain)
    else:
        print("判定：scale 不是瓶颈（%+.2f dB）。当前尺度接近最优，回退到步数/表达力方向。" % gain)
    print("=" * 70)

    out = args.out or os.path.join(os.path.dirname(args.ckpt), "scale_intervention.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"ckpt": args.ckpt, "step": str(step), "views": args.views,
                   "n_scenes": len(cache), "base_psnr": base,
                   "rows": rows, "best": best, "gain": gain}, f,
                  ensure_ascii=False, indent=2)
    print("写入 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

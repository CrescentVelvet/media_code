#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""55_opacity_intervention.py — V2 因果干预：抬高 opacity logit，看 PSNR 是否跳变。

命题：1-a 把 opacity logit 训到 −37（sigmoid≈1e−16，数学上全透明），
      这是 ctx/tgt 都糊的**因果**主因，还是只是相关现象？

做法：同一份权重、同一批场景，只在渲染前给 opacity logit 加常数 DELTA
（不改权重、不重训），扫一组 DELTA 看 PSNR 响应。

判读：
  - 若存在某 DELTA 让 PSNR 大幅上升（如 +5dB 以上）→ opacity 塌陷是因果主因，
    继续训练/换超参才有意义，且指出了具体病灶。
  - 若 PSNR 几乎不动或下降 → opacity 不是主因，需回退到几何/尺度方向。

注意：这是**诊断探针**，不是可用修复。人为抬 logit 不改变权重本身学到的内容，
只用于回答「透明度是否是当前瓶颈」。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def psnr(a, b):
    """与官方口径一致：raw 未 clamp 进 PSNR，按 [0,1] 数据范围。"""
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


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
    ap.add_argument("--deltas", default="0,10,20,30,36,40,50",
                    help="给 opacity logit 加的常数列表（逗号分隔）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import torch

    for k in ("ckpt", "config", "data_root", "scenes_file"):
        setattr(args, k, os.path.abspath(getattr(args, k)))
    deltas = [float(x) for x in args.deltas.split(",") if x.strip() != ""]

    fs = os.path.abspath(args.finesplat_repo)
    mvp = os.path.abspath(args.mvp_repo)
    for p in (fs, mvp):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.path.insert(0, SCRIPT_DIR)

    # ---- patch：渲染前给 opacity 加 delta
    import model.mvp as mvp_mod
    state = {"delta": 0.0, "seen": 0}
    orig_apply = mvp_mod.GaussianRenderer.apply

    def _patched(*a, **kw):
        if state["delta"]:
            a = list(a)
            a[4] = a[4] + state["delta"]     # a[4] = opacity logit
            a = tuple(a)
        state["seen"] += 1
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
    ob = float(mcfg.model.gaussians.get("opacity_bias", -2.0))
    print("ckpt step=%s  opacity_bias=%.3f" % (step, ob))
    print("deltas: %s" % deltas)

    h = int(mcfg.data.resize_h)
    w = int(mcfg.data.get("resize_w", h))
    crop = bool(mcfg.data.get("square_crop", True))

    ids = [l.strip() for l in open(args.scenes_file, encoding="utf-8") if l.strip()][: args.limit]

    # 先准备好所有场景的张量，避免每个 delta 重复解码
    cache = []
    for sid in ids:
        sd = os.path.join(args.data_root, "test", sid)
        jp = os.path.join(sd, "opencv_cameras.json")
        if not os.path.isfile(jp):
            continue
        with open(jp, encoding="utf-8") as f:
            frames = json.load(f)["frames"][: args.views]
        imgs, intr = [], []
        ok = True
        for m in frames:
            try:
                t, k = _load_frame_image_and_intrinsics(m, sd, h, w, crop, "lanczos")
            except Exception as e:
                print("  skip %s: %s" % (sid[:12], e))
                ok = False
                break
            imgs.append(t)
            intr.append(k)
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
        print("no scene loaded")
        return 1
    print("loaded %d scenes" % len(cache))

    print("\n%-8s %9s %9s %10s %9s" % ("delta", "sigmoid", "ctx_psnr", "vs_base", "render_std"))
    rows = []
    base = None
    for d in deltas:
        state["delta"] = float(d)
        pv, stds = [], []
        for sid, im, kk, c2w_n in cache:
            inp = {"image": im[None].to(dev), "fxfycxcy": kk[None].to(dev),
                   "c2w": c2w_n[None].to(dev)}
            with torch.no_grad():
                out = model(inp, dict(inp))
            raw = out["render"][0].detach().float().cpu().numpy()   # (V,3,H,W)
            gt = im.numpy()                                          # (V,3,H,W)
            for v in range(raw.shape[0]):
                pv.append(psnr(raw[v], gt[v]))
            stds.append(float(raw.std()))
        m_p = float(np.mean(pv))
        if base is None:
            base = m_p
        sig = 1.0 / (1.0 + np.exp(-(d + ob)))  # 仅示意：delta 直接作用于已加 bias 的 logit
        rows.append({"delta": d, "ctx_psnr": m_p, "vs_base": m_p - base,
                     "render_std": float(np.mean(stds)), "n_views": len(pv)})
        print("%-8.0f %9.2e %9.3f %+10.3f %9.4f"
              % (d, sig, m_p, m_p - base, float(np.mean(stds))))
    state["delta"] = 0.0

    print("\n" + "=" * 70)
    best = max(rows, key=lambda r: r["ctx_psnr"])
    gain = best["ctx_psnr"] - base
    print("基线 ctx PSNR %.3f dB（delta=0）" % base)
    print("最佳 delta=%.0f → %.3f dB（%+.3f）" % (best["delta"], best["ctx_psnr"], gain))
    if gain > 5.0:
        print("判定：**opacity 塌陷是因果主因**。抬透明度即可让 PSNR 跳变 %+.1f dB，" % gain)
        print("      说明权重里已有可用几何/颜色，只是被全透明的 opacity 压住了。")
    elif gain > 1.0:
        print("判定：opacity 有实质影响（%+.2f dB），但不足以单独解释模糊。" % gain)
    else:
        print("判定：**opacity 不是主因**（%+.2f dB）。权重里的内容本身就不足以重建，" % gain)
        print("      需回退到尺度/几何/收敛方向，透明度只是伴随现象。")
    print("=" * 70)

    out = args.out or os.path.join(os.path.dirname(args.ckpt), "opacity_intervention.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"ckpt": args.ckpt, "step": str(step), "opacity_bias": ob,
                   "views": args.views, "n_scenes": len(cache),
                   "rows": rows, "base_psnr": base,
                   "best": best, "gain": gain}, f, ensure_ascii=False, indent=2)
    print("写入 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""57_ceiling_probe.py — 测「当前权重能达到的渲染上限」，不看参数只看结果。

思路：前面 V2/V3 都是单参数干预。这里做一组**组合**干预，目的不是修好，
而是测出「这份权重在渲染侧还能榨出多少」：

  A. 只改 opacity（+delta）            —— 已知会变差，作对照
  B. 只改 scale（-0.3）                —— 已知 +0.3
  C. opacity 与 scale 同时最优
  D. 全部关闭 alpha（opacity→很大）+ 最小尺度 —— 测「无 alpha 遮挡」的上限
  E. 背景色改黑（原为白 ones）         —— 看出背景是否吃掉 PSNR

地面真值参考：flat baseline（每视角均值填充）约 13.5～13.8 dB。
若所有组合都打不过 18～19 dB，说明权重里的内容就这么多，属表达力上限。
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

    import model.mvp as mvp_mod
    state = {"op": 0.0, "sc": 0.0, "bg": None}
    orig_apply = mvp_mod.GaussianRenderer.apply
    orig_render = mvp_mod.GaussianRenderer.render

    def _patched(*a, **kw):
        a = list(a)
        if state["op"]:
            a[4] = a[4] + state["op"]
        if state["sc"]:
            a[2] = a[2] + state["sc"]
        return orig_apply(*tuple(a), **kw)

    mvp_mod.GaussianRenderer.apply = _patched

    # 背景色：render() 内部硬编码 ones 白底，这里通过包装改不了，
    # 所以在算 PSNR 时对「白底」与「黑底」分别记一次（用 alpha 近似不可行），
    # 改为直接对渲染结果做背景校正：不做。保留占位，明确标注未执行。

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
    print("ckpt step=%s" % step)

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
            except Exception:
                ok = False; break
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
        # flat baseline：同一场景所有 GT 的逐像素均值
        flat = im.mean(0, keepdim=True).expand_as(im)
        cache.append((sid, im, kk, c2w_n, flat))
    if not cache:
        print("no scene")
        return 1
    print("loaded %d scenes" % len(cache))

    def run():
        pv, flat_pv = [], []
        for sid, im, kk, c2w_n, flat in cache:
            inp = {"image": im[None].to(dev), "fxfycxcy": kk[None].to(dev),
                   "c2w": c2w_n[None].to(dev)}
            with torch.no_grad():
                out = model(inp, dict(inp))
            raw = out["render"][0].detach().float().cpu().numpy()
            gt = im.numpy()
            fl = flat.numpy()
            for v in range(raw.shape[0]):
                pv.append(psnr(raw[v], gt[v]))
                flat_pv.append(psnr(fl[v], gt[v]))
        return float(np.mean(pv)), float(np.mean(flat_pv))

    combos = [
        ("baseline",              0.0,   0.0),
        ("op+10",                10.0,   0.0),
        ("op+36",                36.0,   0.0),
        ("scale-0.3",             0.0,  -0.3),
        ("op+36 scale-0.3",      36.0,  -0.3),
        ("op+10 scale-0.3",      10.0,  -0.3),
        ("op+5  scale-0.3",       5.0,  -0.3),
        ("op-10 scale-0.3",     -10.0,  -0.3),
    ]
    print("\n%-22s %10s %13s" % ("combo", "ctx_psnr", "flat_baseline"))
    rows = []
    flat_ref = None
    for name, o, s in combos:
        state["op"], state["sc"] = o, s
        p, f = run()
        if flat_ref is None:
            flat_ref = f
        rows.append({"combo": name, "op": o, "sc": s, "ctx_psnr": p, "flat": f})
        print("%-22s %10.3f %13.3f" % (name, p, f))
    state["op"], state["sc"] = 0.0, 0.0

    best = max(rows, key=lambda r: r["ctx_psnr"])
    print("\n" + "=" * 72)
    print("flat baseline（不看模型）: %.3f dB" % flat_ref)
    print("最佳组合 %s: %.3f dB" % (best["combo"], best["ctx_psnr"]))
    print("相对 flat 的增益: %+.3f dB" % (best["ctx_psnr"] - flat_ref))
    print("=" * 72)
    if best["ctx_psnr"] - flat_ref < 5.0:
        print("判定：**权重内容上限很低**（比 flat 好不到 5dB）。")
        print("      渲染侧已无油水，问题在 backbone 产出的高斯内容本身。")
    else:
        print("判定：渲染侧仍有 %+.1f dB 空间，值得继续排查参数化。"
              % (best["ctx_psnr"] - flat_ref))

    out = args.out or os.path.join(os.path.dirname(args.ckpt), "ceiling_probe.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"ckpt": args.ckpt, "step": str(step), "flat_baseline": flat_ref,
                   "rows": rows, "best": best}, f, ensure_ascii=False, indent=2)
    print("写入 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

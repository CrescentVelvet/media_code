#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""76 号：自训 1-b 权重在海思 v2 上沿内插轨迹渲 704² 视频（主观指标）。

## 为什么单独写而不用 26_render_threeway_video.py

26 号走 **PLY 往返**（`load_ply` → gsplat）。1-b 不走 PLY：
- 74 号是直接拿 `forward` 捕获的高斯渲 704²，已验证与主榜口径一致；
- 走 PLY 会多一次「导出 + 重载」，引入序列化舍入与 SH 布局转换风险，
  而 1-b 的 `opacity_degree=0`（视角无关）虽可压标量，但没必要冒这个险。
所以本脚本**复用 74 号的前向 + 捕获**，只把「按 10 个输入视角渲」换成
「按内插轨迹渲」，保证与 74 号的 PSNR 数字同源。

## 轨迹口径（与 26 / 67 号逐行等价）

**直接 import 26 号的 `build_open_path`**，不复制一份实现（两份一定漂移）：
- 10 个 context 机位按拍摄顺序串成**开链**（不闭环），端点复制自身做切线外推
- 位置 Catmull-Rom（含 smoothstep 缓动），朝向 SLERP（统一半球走短弧）
- 12 帧/段 × 9 段 + 1 = **109 帧**，正放+倒放 = 217 帧，24 fps

## 坐标系

1-b 的高斯活在 **MVP 归一化坐标系**（`dataset.py:203-224` 的 avg camera frame
+ `max|t|` 归一）。74 号的 `load_case` 已做同一套归一化，本脚本直接复用，
所以轨迹控制点与高斯同系，**不需要也不能再归一化**。

## 用法

    python 76_render_1b_hisilicon_video.py \
        --case-dir "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered" \
        --out /mnt/d/output/results/hisilicon_bench/threeway_1b_video/case1/my1b

    # 全量 34 例用 77 号批量壳
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="/mnt/d/output/model/finesplat/1b/"
                                      "ckpt_0000000000070000_ema.pt")
    ap.add_argument("--config", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "configs/stage1/app_backbone_finetune.server.yaml"))
    ap.add_argument("--mvp-repo", default="/mnt/c/code/MVP")
    ap.add_argument("--fs-repo", default=os.path.expanduser("~/repos/FineSplat"))
    ap.add_argument("--bench-dir", default="/mnt/c/code/media_code/hisilicon_bench")
    ap.add_argument("--in-size", type=int, default=224)
    ap.add_argument("--size", type=int, default=704)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--frames-per-seg", type=int, default=12)
    ap.add_argument("--group-size", type=int, default=2)
    ap.add_argument("--bg", type=float, default=1.0)
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--preset", default="slow")
    args = ap.parse_args()

    script_dir = os.path.abspath(os.path.dirname(__file__))
    for k in ("case_dir", "out", "ckpt", "config", "mvp_repo", "fs_repo", "bench_dir"):
        setattr(args, k, os.path.abspath(os.path.expanduser(getattr(args, k))))
    for p in (args.ckpt, args.config):
        if not os.path.isfile(p):
            sys.exit("❌ 不存在: %s" % p)

    # 26 号的轨迹函数（单一实现，不复制）
    sys.path.insert(0, args.bench_dir)
    sys.path.insert(0, args.fs_repo)
    sys.path.insert(0, script_dir)
    sys.path.insert(0, args.mvp_repo)
    from importlib import import_module
    _tw = import_module("26_render_threeway_video")
    build_open_path = _tw.build_open_path

    # 74 号的 load_case / scale_intr（同源，保证与 PSNR 数字一致）
    _i74 = import_module("74_infer_1b_hisilicon")
    load_case, scale_intr = _i74.load_case, _i74.scale_intr

    case_name = os.path.basename(args.case_dir.rstrip("/"))
    print("🚀 [76] 1-b 内插轨迹视频 %s" % case_name)
    print("  🤖 %s" % args.ckpt)
    print("  🎥 %d² @ %d fps，%d 帧/段" % (args.size, args.fps, args.frames_per_seg))

    images, intr, c2w, gts, (src_w, src_h), names = load_case(args.case_dir, args.in_size)
    v = images.shape[0]
    if v % args.group_size != 0:
        sys.exit("❌ 视角数 %d 不能被 group_size %d 整除" % (v, args.group_size))
    n_ctrl = v
    n_frames = (n_ctrl - 1) * args.frames_per_seg + 1
    print("  🛤  %d 个控制点 → %d 帧（正放+倒放 %d 帧）"
          % (n_ctrl, n_frames, n_frames * 2 - 1))

    from evaluate_stage1_native import build_model, load_ema_weights
    model, mcfg, meta = build_model(args.config, args.mvp_repo)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    step = load_ema_weights(model, ck)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()
    print("  🏗️ %s  prope2=%s prope3=%s  step=%s"
          % (meta["class_name"], meta.get("prope_grid_stage2"),
             meta.get("prope_grid_stage3"), step))

    import model.mvp as mvp_mod
    captured = {}
    orig_apply = mvp_mod.GaussianRenderer.apply

    class _Capture:
        def __init__(self, *a, **kw):
            for i, key in enumerate(("xyz", "feature", "scale", "rotation", "opacity")):
                captured[key] = a[i].detach().clone()
            self._out = orig_apply(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._out, name)

        def __iter__(self):
            return iter(self._out)

        def __getitem__(self, i):
            return self._out[i]

    mvp_mod.GaussianRenderer.apply = _Capture
    try:
        batch = {"image": images.unsqueeze(0).to(dev),
                 "fxfycxcy": intr.unsqueeze(0).to(dev),
                 "c2w": c2w.unsqueeze(0).to(dev)}
        with torch.no_grad():
            model(batch, {k: t.clone() for k, t in batch.items()})
    finally:
        mvp_mod.GaussianRenderer.apply = orig_apply
    if not captured:
        sys.exit("❌ 没捕获到高斯")
    print("  ⏱️ 前向完成，高斯 %d" % int(captured["xyz"].shape[1]))

    # ---- 轨迹：c2w 已在 MVP 归一化系，与高斯同系 ----
    path = build_open_path(c2w.numpy().astype(np.float64), args.frames_per_seg)
    S = args.size
    # 内参：224² 基准 → S² 基准。轨迹上内参不变（只换位置/朝向）。
    k0 = scale_intr(intr[:1], args.in_size, S)[0]
    cfg = model.config.model.gaussians
    from gsplat import rasterization
    import imageio.v2 as imageio

    frames_dir = os.path.join(args.out, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    for f in os.listdir(frames_dir):
        if f.startswith("frame_"):
            os.remove(os.path.join(frames_dir, f))

    K = torch.zeros(1, 3, 3, device=dev)
    K[0, 0, 0], K[0, 1, 1] = k0[0], k0[1]
    K[0, 0, 2], K[0, 1, 2], K[0, 2, 2] = k0[2], k0[3], 1.0

    n = 0
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for idx, (center, R, seg) in enumerate(path):
            R_t = torch.from_numpy(R).float().to(dev)
            C_t = torch.from_numpy(center).float().to(dev)
            w2c = torch.eye(4, device=dev)
            w2c[:3, :3] = R_t.T
            w2c[:3, 3] = -R_t.T @ C_t
            rgb, alpha, _ = rasterization(
                captured["xyz"][0],
                F.normalize(captured["rotation"][0], p=2, dim=-1),
                captured["scale"][0].exp(),
                captured["opacity"][0],
                captured["feature"][0],
                w2c[None], K, S, S,
                sh_degree=cfg.sh_degree, sh_degree_opacity=cfg.opacity_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                packed=False, absgrad=False, sparse_grad=False,
                render_mode="RGB", backgrounds=None, rasterize_mode="classic")
            img = (rgb[0] + (1.0 - alpha[0, ..., 0:1]) * args.bg).clamp(0, 1)
            arr = (img.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            imageio.imwrite(os.path.join(frames_dir, "frame_%04d.png" % idx), arr)
            n += 1
    print("  ✅ 渲 %d 帧" % n)

    mp4 = os.path.join(args.out, "walkthrough.mp4")
    pngs = sorted(os.path.join(frames_dir, f) for f in os.listdir(frames_dir)
                  if f.startswith("frame_"))
    seq = pngs + list(reversed(pngs[:-1]))
    writer = imageio.get_writer(
        mp4, fps=args.fps, codec="libx264", quality=None,
        ffmpeg_params=["-crf", str(args.crf), "-preset", args.preset],
        ffmpeg_log_level="error", macro_block_size=1,
        output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    try:
        for p in seq:
            writer.append_data(imageio.imread(p))
    finally:
        writer.close()

    meta_out = {
        "case": case_name, "arm": "my1b", "ckpt": args.ckpt, "step": step,
        "input_resolution": [args.in_size, args.in_size],
        "size": S, "fps": args.fps, "frames_per_seg": args.frames_per_seg,
        "n_control_points": n_ctrl, "frames": n, "video_frames": len(seq),
        "n_gaussians": int(captured["xyz"].shape[1]),
        "trajectory": "开链 Catmull-Rom + SLERP，端点复制切线，不闭环（复用 26 号 build_open_path）",
        "mp4": mp4,
    }
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=2)
    print("  💾 %s（%.2f MB，%d 帧）"
          % (mp4, os.path.getsize(mp4) / 1e6, len(seq)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

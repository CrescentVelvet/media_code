#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""72_rebuild_views.py — 用第一轮 ckpt 重建渲染，直观检查自重建作弊。

> 2026-12-12 立项。起因：5K/10K 权重层面完全健康（NaN=0、gap=0、EMA 紧跟），
> 但权重健康 ≠ 几何健康。第一轮 uniform+uniform 是 100% 自重建，需看渲染判断
> 「高斯是否已贴输入相机」——**渲染输入视角看不出来**（深度图沿自己的射线自洽），
> 必须渲**非输入视角**才暴露。

═══════════════════════════════════════════════════════════════════
三视角口径（每场景渲 3 类，逐类回答不同问题）
═══════════════════════════════════════════════════════════════════
  self     渲染 input 视角自身 —— 训练直接监督过，应最好；只作「模型没坏」基线
  official 官方 heldout 语义（target ⊆ input 窗口，448 下 4/4 重叠）
           —— 与 70 号评测同口径，用于和已有 A/B/C 数字对齐
  strict   真留出（剔除 input 后再选 target）—— **本脚本核心**
           input 视角的高斯从未被这些相机监督过，作弊几何在这里露馅

⚠️ 判读铁律（见 2026-12-12 18 号 PLY 分析）：
   self 正常**不能**反证几何正常；只有 strict 差才能证明作弊几何。

用法（WSL finesplat env，占 GPU）：
  python finesplat/72_rebuild_views.py \\
      --repo /mnt/c/code/2Xplat \\
      --config finesplat/configs/stage1/exp448_p8_gpp64_2xplat.yaml \\
      --ckpt <5K或10K.pt> --label 5k \\
      --scenes-glob '~/datasets/dl3dv_480_fs/test/*/opencv_cameras.json' \\
      --n-scenes 3 --out /mnt/d/output/results/finesplat_results/rebuild_5k

输出：每场景 3 类视角各渲 1 帧 + GT，2×2 拼图（GT / self / official / strict）
      + metrics.json（PSNR 按三类分别统计，**不混算**）
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    print(msg, flush=True)


def _import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def psnr(a, b):
    """a/b: (H,W,3) float [0,1]。"""
    mse = float(((a - b) ** 2).mean())
    if mse <= 1e-12:
        return 99.0
    return float(10 * np.log10(1.0 / mse))


def main():
    ap = argparse.ArgumentParser(description="第一轮 ckpt 重建渲染（self/official/strict 三视角）")
    ap.add_argument("--repo", required=True, help="2Xplat 仓（须已打 loadckpt + stop_v10 补丁）")
    ap.add_argument("--config", required=True, help="exp448 yaml")
    ap.add_argument("--ckpt", required=True, help="ckpt .pt")
    ap.add_argument("--label", default="", help="标签（5k/10k），用于文件名")
    ap.add_argument("--scenes-glob", required=True, help="opencv_cameras.json 的 glob")
    ap.add_argument("--n-scenes", type=int, default=3)
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--in-res", type=int, default=448)
    ap.add_argument("--tgt-res", type=int, default=448)
    ap.add_argument("--num-input", type=int, default=10)
    ap.add_argument("--num-target", type=int, default=10)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch

    log("🚀 72_rebuild_views — 重建渲染（self / official / strict 三视角）")
    log(f"  repo  : {args.repo}")
    log(f"  ckpt  : {os.path.basename(args.ckpt)}  label={args.label}")
    log(f"  out   : {args.out}")

    # ── 补丁前置检查（不打 loadckpt 权重会静默损坏；不打 v10 无 10 视角窗口）──
    for f, m, why in [
        ("src/model/model.py", "[exp448-loadckpt]", "权重会静默损坏（depth 被平均、offset 清零）"),
        ("src/datasets/dynamic_dataset.py", "10: (40,", "DataLoader 报 NotImplementedError"),
    ]:
        p = os.path.join(args.repo, f)
        if not os.path.isfile(p):
            log(f"  ❌ 缺文件 {p}")
            sys.exit(1)
        with open(p, encoding="utf-8", errors="replace") as fh:
            if m not in fh.read():
                log(f"  ❌ 补丁未打：{f} 缺 '{m}' —— {why}")
                sys.exit(1)
    log("  ✅ 必需补丁在位（loadckpt + 10 视角窗口）")

    sc70 = _import_file("_sc70", os.path.join(SCRIPT_DIR, "70_eval_abc_dl3dv.py"))
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    log(f"  device: {dev}")

    log("  🔧 建模型 + 灌 EMA …")
    model, cfg, info = sc70.build_model(args.repo, args.config, args.ckpt,
                                        args.in_res, False, dev)
    miss = info.get("missing") if isinstance(info, dict) else None
    log(f"  ✅ 模型就绪（missing keys: {len(miss) if miss else 0}）")

    cam_jsons = sorted(glob.glob(os.path.expanduser(args.scenes_glob)))[: args.n_scenes]
    if not cam_jsons:
        log(f"  ❌ glob 没匹配到场景：{args.scenes_glob}")
        sys.exit(1)
    log(f"  场景 {len(cam_jsons)} 个")

    os.makedirs(args.out, exist_ok=True)
    all_metrics = {"label": args.label, "ckpt": os.path.basename(args.ckpt),
                   "in_res": args.in_res, "tgt_res": args.tgt_res,
                   "seed": args.seed, "scenes": []}

    for ci, cj in enumerate(cam_jsons):
        sname = os.path.basename(os.path.dirname(cj))
        scene_dir = os.path.dirname(os.path.abspath(cj))
        frames = sc70.load_frames(cj)
        n_total = len(frames)
        log(f"\n── [{ci+1}/{len(cam_jsons)}] {sname[:24]}  frames={n_total} ──")

        # 三类视角
        in_self, out_self = sc70.pick_indices(n_total, args.num_input,
                                              args.num_target, heldout=False,
                                              seed=args.seed)
        in_off, out_off = sc70.pick_indices(n_total, args.num_input,
                                            args.num_target, heldout=True,
                                            seed=args.seed,
                                            heldout_mode="official")
        try:
            in_str, out_str = sc70.pick_indices(n_total, args.num_input,
                                                args.num_target, heldout=True,
                                                seed=args.seed,
                                                heldout_mode="strict")
        except Exception as e:
            log(f"  ⚠️ strict 取帧失败（场景帧数不足？）：{type(e).__name__}: {e}")
            in_str, out_str = None, None

        overlap_off = len(set(in_off) & set(out_off))
        overlap_str = (len(set(in_str) & set(out_str)) if in_str else None)
        log(f"  input idx : {in_self}")
        log(f"  official  : target∩input = {overlap_off}/{len(out_off)}")
        if in_str:
            log(f"  strict    : target∩input = {overlap_str}/{len(out_str)}  ← 真留出")

        entry = {"scene": sname, "n_frames": n_total,
                 "input_idx": in_self,
                 "overlap_official": overlap_off,
                 "overlap_strict": overlap_str,
                 "views": {}}

        renders = {}
        for vname, (in_idx, out_idx) in [
            ("self", (in_self, out_self)),
            ("official", (in_off, out_off)),
            ("strict", (in_str, out_str)),
        ]:
            if in_idx is None:
                continue
            try:
                raw, gt = sc70.render_scene(model, cfg, frames, scene_dir,
                                            in_idx, out_idx, dev,
                                            args.in_res, args.tgt_res)
            except Exception as e:
                log(f"  ❌ {vname} 渲染失败: {type(e).__name__}: {e}")
                continue
            # render_scene 返回 (raw, gt)，都是 (N,3,H,W) 张量（raw 未 clamp）
            def to_np(x, i=0):
                x = x.detach().float().cpu().numpy()
                if x.ndim == 4:
                    x = x[i]
                x = np.transpose(x, (1, 2, 0))      # (3,H,W) → (H,W,3)
                return np.clip(x, 0, 1)

            r0, g0 = to_np(raw), to_np(gt)
            if r0.shape != g0.shape:
                log(f"  ⚠️ {vname} 形状不一致 render={r0.shape} gt={g0.shape}")
            p = psnr(r0, g0)
            renders[vname] = (r0, g0)
            # 逐视角 PSNR（全部 target 视角，不只第 1 帧）
            n_v = raw.shape[0]
            per = []
            for i in range(n_v):
                per.append(psnr(to_np(raw, i), to_np(gt, i)))
            entry["views"][vname] = {
                "psnr": round(float(np.mean(per)), 3),
                "psnr_per_view": [round(v, 3) for v in per],
                "n_views": n_v,
            }
            log(f"  {vname:9s} PSNR = {np.mean(per):.3f} dB  "
                f"（{n_v} 视角逐帧: {per[0]:.2f} … {per[-1]:.2f}）")

        # ── 出 2×2 拼图（GT / self / official / strict）──
        try:
            from PIL import Image
            tiles = []
            g = renders["self"][1] if "self" in renders else None
            for vname in ("self", "official", "strict"):
                if vname in renders:
                    tiles.append((vname, renders[vname][0]))
            if g is not None and tiles:
                h, w = g.shape[:2]
                canvas = np.zeros((h * 2, w * 2, 3), dtype=np.float32)
                canvas[:h, :w] = g
                positions = [(0, w), (h, 0), (h, w)]
                for i, (vname, img) in enumerate(tiles[:3]):
                    r, c = positions[i]
                    canvas[r:r + h, c:c + w] = img[:h, :w]
                png = os.path.join(args.out, f"{args.label}_{sname[:16]}_2x2.png")
                Image.fromarray((canvas * 255).astype(np.uint8)).save(png)
                log(f"  🖼️ {png}  （左上 GT，右上 self，左下 official，右下 strict）")
                entry["png"] = png
        except Exception as e:
            log(f"  ⚠️ 出图失败: {type(e).__name__}: {e}")

        all_metrics["scenes"].append(entry)

    # ── 汇总（三类分开统计，不混算）──
    log("\n" + "=" * 70)
    log("汇总（PSNR 按视角类别分开，**不混算**）")
    for vname in ("self", "official", "strict"):
        vals = [s["views"][vname]["psnr"] for s in all_metrics["scenes"]
                if vname in s.get("views", {})]
        if vals:
            log(f"  {vname:9s} n={len(vals)}  mean={np.mean(vals):.3f} dB  "
                f"min={np.min(vals):.3f}  max={np.max(vals):.3f}")
        else:
            log(f"  {vname:9s} 无数据")
    log("")
    log("⚠️ 判读：self 高而 strict 明显低 = 自重建作弊几何已发生（高斯贴输入相机）。")
    log("   self 高 + strict 也高 = 几何健康。strict 低但 self 也低 = 模型整体能力不足。")

    mpath = os.path.join(args.out, f"metrics_{args.label}.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    log(f"📄 {mpath}")


if __name__ == "__main__":
    main()

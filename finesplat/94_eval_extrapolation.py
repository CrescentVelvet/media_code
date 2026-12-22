#!/usr/bin/env python3
"""94_eval_extrapolation.py — 外推视角评测：几何改善能否转化为渲染收益（无 GT 深度也可跑）。

动机（2026-12-22）：自一致 / 窗口内插 PSNR 对几何不敏感（视差小，深度错了像素不动），E6 的几何收益
在这类口径上不兑现。本脚本在**输入相机包围圈之外**的目标视角上比较各 ckpt 的渲染 PSNR：
几何决定像素的地方，几何改善才应转化为 PSNR。

视角划分（每个场景一个窗口，与训练同款 10 输入）：
  输入   : 轨迹前段连续 L 帧（默认 60）里均匀 10 帧
  外推   : 到输入质心距离 > EXTRAP_RATIO × 输入半径（默认 1.5）的帧中随机 10 帧
  内插   : 窗口内非输入帧中随机 10 帧（对照）
  半径/距离在归一化后的相机平移上算（与加载器同口径：输入相机中心化 + max|t| 缩放）。
输出：每场景 {interp_psnr, extrap_psnr, extrap_dist_ratio, n_extrap_cand}，汇总均值 + 配对差。
PSNR 口径：448² 输入 → 448² 渲染（训练分辨率，两 ckpt 同口径；不与 704 榜直接比）。

用法：
  python 94_eval_extrapolation.py --repo <2Xplat> --scenes-file <test list> \
    --ckpt B=<E3 C80K> --ckpt E6=<ckpt> --out <json> [--limit 3] [--window 60 --extrap-ratio 1.5]
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 本脚本可放在仓外（如蓝区 scratch 目录）运行：FS_DIR 指向仓内 finesplat/，从那里借 90/70/12d 号
_FS = os.environ.get("FS_DIR", SCRIPT_DIR)
_spec = importlib.util.spec_from_file_location("_e90", os.path.join(_FS, "90_eval_depth_geometry.py"))
e90 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e90)
log = e90.log


def cam_positions(frames, idx):
    from src.utils.dataset_utils import _w2c_stack_to_c2w
    c2w = _w2c_stack_to_c2w([frames[i] for i in idx]).numpy()
    return c2w[:, :3, 3]


def main():
    ap = argparse.ArgumentParser(description="外推视角评测（几何 → 渲染）")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scenes-file", required=True)
    ap.add_argument("--ckpt", action="append", default=[], required=True, help="标签=路径，可多次；第一个为参照")
    ap.add_argument("--cfg", default=os.path.join(_FS, "configs/stage1/exp448_p8_gpp64_2xplat.yaml"))
    ap.add_argument("--window", type=int, default=60, help="输入窗口帧数（轨迹前段）")
    ap.add_argument("--extrap-ratio", type=float, default=1.5, help="外推：到输入质心距离 / 输入半径 的阈值")
    ap.add_argument("--extrap-max-ratio", type=float, default=0.0,
                    help="外推距离上限（>0 生效）：只用 (ratio, max_ratio] 区间内的帧，做「温和外推」分段评测")
    ap.add_argument("--num-input", type=int, default=10)
    ap.add_argument("--num-target", type=int, default=10)
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda")
    from omegaconf import OmegaConf
    # 视角划分阶段（在 build_model 之前）就要用 src.utils.dataset_utils，先把仓加进 sys.path
    if args.repo not in sys.path:
        sys.path.insert(0, args.repo)
    cfg0 = OmegaConf.load(args.cfg)
    ckpts = [(it.split("=", 1)[0], it.split("=", 1)[1]) for it in args.ckpt]
    for _, p in ckpts:
        if not os.path.isfile(p):
            raise SystemExit(f"❌ ckpt 不存在：{p}")
    scenes = e90.resolve_scene_paths(args.scenes_file)
    if args.limit:
        scenes = scenes[:args.limit]
    log(f"🚀 [94] 外推评测：{len(scenes)} 场景 × {len(ckpts)} ckpt；窗口 {args.window}，外推阈值 ×{args.extrap_ratio}")

    # 先定所有场景的视角划分（与 ckpt 无关），再逐 ckpt 评
    splits = []
    for si, sj in enumerate(scenes):
        frames = e90.mod70.load_frames(sj)
        rng = np.random.default_rng(args.seed + si)
        n = len(frames)
        L = min(args.window, n)
        if n < args.num_input + 4 or L < args.num_input:
            log(f"  ⚭ {os.path.basename(sj)} 帧 {n} 不够，跳过"); continue
        win = np.arange(0, L)
        inp = np.unique(win[np.linspace(0, L - 1, args.num_input, dtype=int)]).tolist()
        # 输入相机：中心化 + max|t| 缩放（与加载器同口径）
        P_in = cam_positions(frames, inp)
        c = P_in.mean(0)
        t_in = P_in - c
        scale = 1.0 / np.abs(t_in).max()
        r_in = float(np.linalg.norm(t_in, axis=1).max()) * scale
        P_all = cam_positions(frames, list(range(n)))
        d_all = np.linalg.norm((P_all - c) * scale, axis=1)
        hi = args.extrap_max_ratio if args.extrap_max_ratio > 0 else np.inf
        extrap_cand = np.where((d_all > args.extrap_ratio * r_in) & (d_all <= hi * r_in))[0]
        interp_cand = np.array([i for i in win if i not in set(inp)])
        if len(extrap_cand) < 3:
            log(f"  ⚭ {os.path.basename(sj)} 外推候选仅 {len(extrap_cand)} 帧（运动太小），跳过")
            continue
        extrap = np.sort(rng.choice(extrap_cand, size=min(args.num_target, len(extrap_cand)), replace=False)).tolist()
        interp = np.sort(rng.choice(interp_cand, size=min(args.num_target, len(interp_cand)), replace=False)).tolist() if len(interp_cand) else []
        splits.append((sj, frames, inp, interp, extrap,
                       float(np.mean(d_all[extrap]) / max(r_in, 1e-9)), int(len(extrap_cand))))
    log(f"  可评场景 {len(splits)}；外推距离/输入半径 中位 "
        f"{np.median([s[5] for s in splits]):.2f}")

    result = {"scenes_file": args.scenes_file, "window": args.window, "extrap_ratio": args.extrap_ratio,
              "extrap_max_ratio": args.extrap_max_ratio,
              "res": args.res, "seed": args.seed, "splits": [
                  {"scene": os.path.basename(s[0]), "n_extrap_cand": s[6], "extrap_dist_ratio": round(s[5], 3)}
                  for s in splits], "ckpts": {}}
    for label, path in ckpts:
        log(f"\n🏋️ 载入 {label}: {path}")
        model, cfg, loadinfo = e90.mod70.build_model(args.repo, args.cfg, path, args.res, False, dev)
        model.eval()
        log(f"    load_state_dict: missing={loadinfo.get('missing')} unexpected={loadinfo.get('unexpected')}")
        rows = []
        for sj, frames, inp, interp, extrap, dratio, ncand in splits:
            rec = {"scene": os.path.basename(os.path.dirname(sj))[:16], "extrap_dist_ratio": dratio}
            for name, idx in (("interp", interp), ("extrap", extrap)):
                if not idx:
                    continue
                try:
                    inp_d, tgt_d, _, gt_img = e90.build_scene(frames, os.path.dirname(sj), inp, idx, args.res, cfg, dev)
                    _, render = e90.gaussians_of(model, inp_d, tgt_d)
                    ps = [e90.psnr_of(render[k], gt_img[k]) for k in range(len(idx))]
                    rec[f"{name}_psnr"] = float(np.mean(ps))
                    rec[f"{name}_n"] = len(idx)
                except Exception as e:  # noqa: BLE001 —— 单场景 IO/解码错误（蓝区实测 Errno 5）不该杀掉整轮
                    log(f"  ⚠️ {os.path.basename(os.path.dirname(sj))[:24]} {name} 失败：{type(e).__name__}: {str(e)[:80]}")
                    continue
            if "extrap_psnr" not in rec and "interp_psnr" not in rec:
                continue
            rows.append(rec)
            log(f"  {label} {rec['scene'][:28]:28s} interp={rec.get('interp_psnr', float('nan')):.2f} "
                f"extrap={rec.get('extrap_psnr', float('nan')):.2f} dist×{dratio:.2f}")
        result["ckpts"][label] = {"path": path, "rows": rows, "summary": {
            k: float(np.mean([r[k] for r in rows if k in r])) if any(k in r for r in rows) else None
            for k in ("interp_psnr", "extrap_psnr", "extrap_dist_ratio")}}
        del model
        torch.cuda.empty_cache()

    ref = ckpts[0][0]
    rs = result["ckpts"][ref]["summary"]
    log("\n===== 汇总（场景平均；括号 = 相对参照的差）=====")
    log(f"{'指标'.ljust(14)}" + "".join(l.rjust(22) for l, _ in ckpts))
    for k, nm in (("interp_psnr", "内插 PSNR"), ("extrap_psnr", "外推 PSNR"), ("extrap_dist_ratio", "外推距离×半径")):
        line = nm.ljust(14)
        for l, _ in ckpts:
            v = result["ckpts"][l]["summary"].get(k)
            if v is None:
                line += "—".rjust(22)
            elif l == ref:
                line += f"{v:.3f}".rjust(22)
            else:
                line += f"{v:.3f}({v - rs[k]:+.3f})".rjust(22)
        log(line)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    log(f"✅ 已写 {args.out}")
    log("EXTRAP_EVAL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

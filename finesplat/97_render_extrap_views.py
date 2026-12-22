#!/usr/bin/env python3
"""97_render_extrap_views.py — 把 94 号外推评测的目标帧渲染出来存图（GT / B / E6），供 PPT 放对比图。

视角划分与 94 号逐行一致（同 seed、同窗口、同阈值），所以这里的 PSNR 应与 extrap_*.json 对得上。
每个场景：1 个内插目标 + 3 个外推目标（从 94 号同一候选集随机取），两臂各渲染一遍。
输出目录：<out>/<scene16>/<name>_{gt,B,E6}.png + summary.json（PSNR、距离比、帧号）。

用法（蓝区，与 69 号同环境）：
  python 97_render_extrap_views.py --repo <2Xplat> --scenes-file <test_list_960.txt> \
    --pick 032dee9fb0a8bc1b ... --ckpt B=<E3 C80K> --ckpt E6=<e6mix2 120K> --out <dir>
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_FS = os.environ.get("FS_DIR", SCRIPT_DIR)
_spec = importlib.util.spec_from_file_location("_e90", os.path.join(_FS, "90_eval_depth_geometry.py"))
e90 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e90)
log = e90.log
# 94 号在蓝区只放在 scratch 目录（仓内 FS_DIR 没有），先找同目录再找 FS_DIR
_p94 = next((p for p in (os.path.join(SCRIPT_DIR, "94_eval_extrapolation.py"),
                         os.path.join(_FS, "94_eval_extrapolation.py")) if os.path.isfile(p)), None)
if _p94 is None:
    sys.exit("❌ 找不到 94_eval_extrapolation.py（需与 97 号同目录或在 FS_DIR）")
_spec94 = importlib.util.spec_from_file_location("_e94", _p94)
e94 = importlib.util.module_from_spec(_spec94)
_spec94.loader.exec_module(e94)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scenes-file", required=True)
    ap.add_argument("--pick", nargs="+", required=True, help="场景目录名前 16 位")
    ap.add_argument("--ckpt", action="append", default=[], required=True)
    ap.add_argument("--cfg", default=os.path.join(_FS, "configs/stage1/exp448_p8_gpp64_2xplat.yaml"))
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--extrap-ratio", type=float, default=1.5)
    ap.add_argument("--num-input", type=int, default=10)
    ap.add_argument("--num-target", type=int, default=10)
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--pick-mode", choices=("spread", "nearest"), default="spread",
                    help="spread = 94 号抽中的 10 帧里均匀取 3；nearest = 包围圈外最近的 10%% 候选里均匀取 3（最温和外推）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    if a.repo not in sys.path:
        sys.path.insert(0, a.repo)
    from omegaconf import OmegaConf
    cfg0 = OmegaConf.load(a.cfg)
    scenes_all = e90.resolve_scene_paths(a.scenes_file)
    # 94 号按清单顺序编号 seed+si，这里必须沿用同一清单、同一序号
    sel = [(si, sj) for si, sj in enumerate(scenes_all)
           if any(os.path.basename(os.path.dirname(sj)).startswith(p) for p in a.pick)]
    if len(sel) != len(a.pick):
        sys.exit(f"❌ 清单里只匹配到 {len(sel)}/{len(a.pick)} 个场景")

    # 与 94 号相同的划分（含「帧不够 / 外推候选 < 3 则跳过」）
    splits = {}
    for si, sj in sel:
        frames = e90.mod70.load_frames(sj)
        rng = np.random.default_rng(a.seed + si)
        n = len(frames)
        L = min(a.window, n)
        if n < a.num_input + 4 or L < a.num_input:
            log(f"  ⚭ {sj} 帧不够，跳过"); continue
        win = np.arange(0, L)
        inp = np.unique(win[np.linspace(0, L - 1, a.num_input, dtype=int)]).tolist()
        P_in = e94.cam_positions(frames, inp)
        c = P_in.mean(0)
        t_in = P_in - c
        scale = 1.0 / np.abs(t_in).max()
        r_in = float(np.linalg.norm(t_in, axis=1).max()) * scale
        P_all = e94.cam_positions(frames, list(range(n)))
        d_all = np.linalg.norm((P_all - c) * scale, axis=1)
        extrap_cand = np.where(d_all > a.extrap_ratio * r_in)[0]
        interp_cand = np.array([i for i in win if i not in set(inp)])
        if len(extrap_cand) < 3:
            log(f"  ⚭ {sj} 外推候选不足，跳过"); continue
        extrap_all = np.sort(rng.choice(extrap_cand, size=min(a.num_target, len(extrap_cand)), replace=False)).tolist()
        interp_all = np.sort(rng.choice(interp_cand, size=min(a.num_target, len(interp_cand)), replace=False)).tolist() if len(interp_cand) else []
        key = os.path.basename(os.path.dirname(sj))[:16]
        # 展示用 3 帧：在 94 号抽中的 10 帧里按帧序均匀取，避免相邻帧几乎是同一视角
        ex3 = [extrap_all[i] for i in np.linspace(0, len(extrap_all) - 1, min(3, len(extrap_all))).astype(int)]
        if a.pick_mode == "nearest":
            order = extrap_cand[np.argsort(d_all[extrap_cand])]
            near = order[: max(3, int(round(0.1 * len(order))))]
            ex3 = [int(near[i]) for i in np.linspace(0, len(near) - 1, 3).astype(int)]
        splits[key] = (sj, frames, inp, interp_all[:1], ex3, d_all, r_in)
    os.makedirs(a.out, exist_ok=True)
    ext = ".jpg" if os.environ.get("JPG", "0") == "1" else ".png"   # 蓝区→本机链路慢时存 JPEG
    ckpts = [(it.split("=", 1)[0], it.split("=", 1)[1]) for it in a.ckpt]
    summary = {}
    for label, path in ckpts:
        model, cfg, _ = e90.mod70.build_model(a.repo, a.cfg, path, a.res, False, dev)
        model.eval()
        for key, (sj, frames, inp, interp, extrap, d_all, r_in) in splits.items():
            od = os.path.join(a.out, key)
            os.makedirs(od, exist_ok=True)
            for name, idx in (("interp", interp), ("extrap", extrap)):
                if not idx:
                    continue
                inp_d, tgt_d, _, gt_img = e90.build_scene(frames, os.path.dirname(sj), inp, idx, a.res, cfg, dev)
                _, render = e90.gaussians_of(model, inp_d, tgt_d)
                for k, fi in enumerate(idx):
                    g = (gt_img[k].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                    r = (render[k].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                    tag = f"{name}{k}_f{fi}"
                    if label == ckpts[0][0]:
                        Image.fromarray(g).save(os.path.join(od, f"{tag}_gt{ext}"), quality=92)
                    Image.fromarray(r).save(os.path.join(od, f"{tag}_{label}{ext}"), quality=92)
                    ps = e90.psnr_of(render[k], gt_img[k])
                    rec = summary.setdefault(key, {}).setdefault(tag, {"frame": fi, "dist_ratio": float(d_all[fi] / r_in), "psnr": {}})
                    rec["psnr"][label] = ps
        del model
        torch.cuda.empty_cache()
        log(f"✅ {label} 完成 {len(splits)} 场景")
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    log(f"🎉 EXTRAP_VIEWS_DONE → {a.out}")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""110 号（WSL）：PC 端参考渲染——用 gsplat 从场景的输入相机渲染 App 写出的 scene.ply，与输入原图并排。

用途：区分「重建模块」和「渲染模块」的问题。手机 PLY 已与 FP32 模型输出逐字段对拍（107 号），这里再看同一 PLY 在
PC 参考渲染器里长什么样；若 PC 渲染正常而手机查看器异常，问题在查看器（相机/尺度/SH 解码）。
用法:
  python 110_render_ply_ref.py --scene <scene 目录（scene.ply + cameras.json）> --images <输入图目录> --out <输出目录>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os

import numpy as np
import PIL.Image as Image
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images")
    inputs.add_argument("--imgs-bin", help="手机 imgs_01.bin，float32 [V,3,res,res]，按原始精度计算逐视角整图 PSNR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--npz", default="", help="直接渲染模型原始输出的 npz（xyz/feature/scale/rotation/opacity/fxfycxcy/c2w），不经 PLY")
    ap.add_argument("--npz-opacity-is-logit", action="store_true", help="npz 里的 opacity 已是 logit（含 C0）；默认按模型原始输出处理，乘 SH 常数 C0")
    ap.add_argument("--rest-layout", choices=["inria", "app"], default="inria",
                    help="PLY 的 f_rest 排列：inria=通道分块 index=通道*15+(系数-1)（标准，2026-12-24 修正后的 App 写法）；app=系数分块 index=(系数-1)*15+通道（修正前 App 把系数/通道转置时的产物）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import gsplat
    dev = "cuda"
    if args.npz:
        w = np.load(args.npz)
        means = torch.tensor(w["xyz"].reshape(-1, 3), dtype=torch.float32, device=dev)
        scales = torch.exp(torch.tensor(w["scale"].reshape(-1, 3), dtype=torch.float32, device=dev))
        quats = torch.tensor(w["rotation"].reshape(-1, 4), dtype=torch.float32, device=dev)
        _op = w["opacity"].reshape(-1).astype(np.float32)
        if not args.npz_opacity_is_logit:
            _op = _op * 0.28209479177387814   # 模型输出是 0 阶球谐系数，官方渲染先乘 C0 再 sigmoid
        opac = torch.sigmoid(torch.tensor(_op, dtype=torch.float32, device=dev))
        feat = torch.tensor(w["feature"].reshape(-1, 4, 3), dtype=torch.float32, device=dev)   # [N, dc+3rest, 3]
        shs = feat
        cams = [{"c2w": w["c2w"][i].tolist(), "K": np.array([[w["fxfycxcy"][i][0], 0, w["fxfycxcy"][i][2]], [0, w["fxfycxcy"][i][1], w["fxfycxcy"][i][3]], [0, 0, 1]]).tolist()} for i in range(args.views)]
    else:
        ply = _load("107_check_camera_recon").load_ply(os.path.join(args.scene, "scene.ply"))
        means = torch.tensor(np.stack([ply["x"], ply["y"], ply["z"]], 1), dtype=torch.float32, device=dev)
        # PLY 里的 scale/opacity 已是 logit/log（App 写法与 INRIA 一致）
        scales = torch.exp(torch.tensor(np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]], 1), dtype=torch.float32, device=dev))
        quats = torch.tensor(np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]], 1), dtype=torch.float32, device=dev)
        opac = torch.sigmoid(torch.tensor(ply["opacity"], dtype=torch.float32, device=dev))
        dc = torch.tensor(np.stack([ply["f_dc_0"], ply["f_dc_1"], ply["f_dc_2"]], 1), dtype=torch.float32, device=dev)[:, None, :]
        n_rest = sum(1 for k in ply if k.startswith("f_rest_"))
        if n_rest == 9:   # 官方导出：dc + 3 阶/通道（一阶 SH），rest 按通道存放 [R1,R2,R3,G1,...]
            rest = torch.tensor(np.stack([ply[f"f_rest_{i}"] for i in range(9)], 1), dtype=torch.float32, device=dev)
            shs = torch.cat([dc, rest.reshape(means.shape[0], 3, 3).transpose(1, 2)], dim=1)
        else:
            rest = torch.tensor(np.stack([ply[f"f_rest_{i}"] for i in range(45)], 1), dtype=torch.float32, device=dev)
            # 🔴 App 写出的 PLY 只有 9 个非零 f_rest：下标 0-2 / 15-17 / 30-32。修正前（2026-12-24 之前装机）的 App 把模型的
            # feature[系数,通道] 转置写进 f_rest，这 9 个数实际是「系数 1/2/3 的 RGB」(app 布局)；修正后是标准的 INRIA 通道分块。
            # 读错布局会把 29.2 dB 算成 20.4 / 14 dB，手机 vs PC 对比前必须先确认 PLY 来自哪一版 App。
            n_rest = rest.shape[1] // 15
            if args.rest_layout == "app":
                rest = rest.reshape(means.shape[0], n_rest, 15)[:, :, :3]   # [N, 系数, 通道]
            else:
                rest = rest.reshape(means.shape[0], 3, 15).transpose(1, 2)[:, :3, :]   # [N, 系数, 通道]
            shs = torch.cat([dc, rest], dim=1)
    N = means.shape[0]
    quats = quats / (quats.norm(dim=-1, keepdim=True) + 1e-9)
    if not args.npz:
        cams = json.load(open(os.path.join(args.scene, "cameras.json"), encoding="utf-8"))["cameras"]
    if args.views < 1 or args.views > len(cams) or args.res < 1:
        ap.error("视角数或分辨率无效")
    if args.imgs_bin:
        gt_data = np.fromfile(args.imgs_bin, dtype=np.float32)
        if gt_data.size != args.views * 3 * args.res**2:
            ap.error("imgs_01.bin 字节数与 --views、--res 不符")
        if not np.isfinite(gt_data).all() or gt_data.min() < 0 or gt_data.max() > 1:
            ap.error("imgs_01.bin 必须为 [0,1] 的有限浮点值")
        gt_data = gt_data.reshape(args.views, 3, args.res, args.res).transpose(0, 2, 3, 1)
    else:
        img_files = sorted(os.listdir(args.images))[: args.views]
    scores = []
    tiles = []
    for v in range(args.views):
        c2w = torch.tensor(cams[v]["c2w"], dtype=torch.float32, device=dev).reshape(4, 4)
        w2c = torch.linalg.inv(c2w)[None]
        K = torch.tensor(cams[v]["K"], dtype=torch.float32, device=dev).reshape(1, 3, 3)
        # 相机内参对应模型分辨率，手机前端的原图通常为 504²。
        if "width" in cams[v] and "height" in cams[v]:
            K[:, 0] *= args.res / cams[v]["width"]
            K[:, 1] *= args.res / cams[v]["height"]
        # 归一化位姿系是「平均输入相机系 + 单位尺度」，与训练/100 号一致；模型输出的 max_dist 远平面足够远
        out, alpha, _ = gsplat.rasterization(means, quats, scales, opac, shs, w2c, K, args.res, args.res,
                                             sh_degree=int(round(shs.shape[1] ** 0.5)) - 1, near_plane=0.01, far_plane=100.0, render_mode="RGB")
        img = out[0].clamp(0, 1).cpu().numpy()
        if img.shape[0] == 3:   # gsplat 版本差异：有的返回 [C,H,W]
            img = img.transpose(1, 2, 0)
        rgb = (img * 255).astype(np.uint8)
        Image.fromarray(rgb).save(os.path.join(args.out, f"render_{v:02d}.png"))
        if args.imgs_bin:
            mse = float(np.mean((img - gt_data[v]) ** 2))
            if not np.isfinite(mse):
                raise ValueError(f"视角 {v} 渲染异常")
            scores.append(-10 * np.log10(max(mse, 1e-12)))
            gt = Image.fromarray((gt_data[v] * 255).astype(np.uint8))
        else:
            gt = Image.open(os.path.join(args.images, img_files[v])).convert("RGB").resize((args.res, args.res), Image.LANCZOS)
        pair = Image.new("RGB", (args.res * 2, args.res))
        pair.paste(gt, (0, 0))
        pair.paste(Image.fromarray(rgb), (args.res, 0))
        tiles.append(pair.resize((args.res, args.res // 2)))
    sheet = Image.new("RGB", (args.res * 2, args.res // 2 * ((len(tiles) + 1) // 2)))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 2) * args.res, (i // 2) * (args.res // 2)))
    sheet.save(os.path.join(args.out, "compare_sheet.jpg"), quality=88)
    if scores:
        metrics = {"psnr_db": scores, "mean_psnr_db": float(np.mean(scores)), "res": args.res}
        with open(os.path.join(args.out, "psnr.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"[110] 整图 PSNR 均值 {metrics['mean_psnr_db']:.4f} dB")
    print(f"[110] rendered {len(tiles)} views -> {args.out} (左=输入图 右=PC 渲染)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""PC 端 FP32 对照：拆开「输入视角数」与「模型分辨率」对 B005 重建质量的影响。

同一份手机输入（504² imgs_01.bin + 归一化位姿），预处理与 App `LoadSceneInputs` 一致：
504² 按像素中心对齐双线性缩放到 R²，内参加 R/504，位姿直接取 cameras.json 里的归一化 c2w
（App 与 100 号都按十个相机归一化，与参与推理的视角数无关）。
输出 npz（模型原始 xyz/feature/scale/rotation/opacity + 十个相机按 --eval-res 的 fxfycxcy/c2w），
再用 110 号 `--npz` 在同一批 504² 图上渲染并计算 PSNR。

Args:
  --imgs-bin  手机 imgs_01.bin，float32 [10,3,W,W]，[0,1]
  --cameras   scenes/<id>/cameras.json，十个相机；K 对应文件内的 width/height
  --views     参与推理的源视角下标，逗号分隔，如 0,3,6,9；可重复传入多组
  --res       模型分辨率；可重复传入多组
  --out-dir   每组写 <out-dir>/r<res>_v<views>.npz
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
OUT_NAMES = ["xyz", "feature", "scale", "rotation", "opacity"]


def resize_bilinear_app(src: np.ndarray, r: int) -> np.ndarray:
    """[C,H,W] → [C,R,R]，与 App 的像素中心对齐双线性逐式一致。"""
    _, h, w = src.shape
    scale = w / r
    ys = np.minimum((np.arange(r) + 0.5) * scale - 0.5, h - 1)
    xs = np.minimum((np.arange(r) + 0.5) * scale - 0.5, w - 1)
    y0 = np.maximum(0, np.floor(ys).astype(np.int64))
    x0 = np.maximum(0, np.floor(xs).astype(np.int64))
    y1, x1 = np.minimum(h - 1, y0 + 1), np.minimum(w - 1, x0 + 1)
    wy = (ys - y0).astype(np.float32)[None, :, None]
    wx = (xs - x0).astype(np.float32)[None, None, :]
    top = src[:, y0][:, :, x0] * (1 - wx) + src[:, y0][:, :, x1] * wx
    bot = src[:, y1][:, :, x0] * (1 - wx) + src[:, y1][:, :, x1] * wx
    return (top * (1 - wy) + bot * wy).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs-bin", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--views", action="append", required=True, help="可重复：0,3,6,9")
    ap.add_argument("--res", action="append", type=int, required=True, help="可重复：640 768")
    ap.add_argument("--eval-res", type=int, default=504)
    # 快照运行时 SCRIPT_DIR 里没有 98 号与 configs，指向仓库里的 finesplat 目录
    ap.add_argument("--finesplat-dir", default=os.environ.get("FINESPLAT_DIR", "/mnt/c/code/media_code/finesplat"))
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default="")
    args = ap.parse_args()

    imgs = np.fromfile(args.imgs_bin, dtype=np.float32)
    side = int(round((imgs.size // 30) ** 0.5))
    if imgs.size != 10 * 3 * side * side:
        sys.exit(f"❌ imgs-bin 大小 {imgs.size} 不是 [10,3,W,W]")
    imgs = imgs.reshape(10, 3, side, side)
    cams = json.load(open(args.cameras, encoding="utf-8"))["cameras"]
    if len(cams) != 10:
        sys.exit("❌ cameras.json 必须有十个相机")
    cam_w = float(cams[0].get("width") or side)
    # 渲染用：十个相机的内参换到评测分辨率，位姿原样
    ks = args.eval_res / cam_w
    fxfycxcy_eval = np.array([[c["K"][0] * ks, c["K"][4] * ks, c["K"][2] * ks, c["K"][5] * ks] for c in cams], np.float32)
    c2w_all = np.array([c["c2w"] for c in cams], np.float32).reshape(10, 4, 4)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = args.cfg or os.path.join(args.finesplat_dir, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml")
    spec = importlib.util.spec_from_file_location("m98", os.path.join(args.finesplat_dir, "98_export_b005_k9050.py"))
    m98 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m98)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m96 = m98._load("96_export_b005_onnx")

    for r in args.res:
        fxfycxcy_model = fxfycxcy_eval * (r / args.eval_res)   # 内参随模型分辨率等比缩放
        print(f"🚀 [139] 加载模型 res={r} dev={dev}")
        model = m96.build_model(args.repo, cfg, args.ckpt, r, dev)
        m96.patch_dpt_pos_embed_float32()
        import src.model.dpt_head as dh  # build_model 把 2Xplat 加进 sys.path 后才能导入
        dh.custom_interpolate = m98.matmul_interpolate
        for vstr in args.views:
            idx = [int(s) for s in vstr.split(",")]
            image = np.stack([resize_bilinear_app(imgs[v], r) for v in idx])   # [V,3,R,R]
            wrap = m98.K9050Appearance(model, r, r, len(idx)).to(dev)
            t0 = time.time()
            with torch.no_grad():
                out = wrap(torch.from_numpy(image).to(dev),
                           torch.from_numpy(fxfycxcy_model[idx]).to(dev),
                           torch.from_numpy(c2w_all[idx]).to(dev))
            dt = time.time() - t0
            tag = f"r{r}_v{'-'.join(map(str, idx))}"
            path = os.path.join(args.out_dir, tag + ".npz")
            np.savez(path, fxfycxcy=fxfycxcy_eval, c2w=c2w_all,
                     **{n: t.float().cpu().numpy() for n, t in zip(OUT_NAMES, out)})
            print(f"✅ [139] {tag}: {dt:.1f} s, 高斯 {out[0].numel() // 3}，"
                  f"xyz |mean|={out[0].float().abs().mean():.3f}，写入 {path}")
    print("🎉 [139] Done.")


if __name__ == "__main__":
    main()
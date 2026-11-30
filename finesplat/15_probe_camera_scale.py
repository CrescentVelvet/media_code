#!/usr/bin/env python3
"""扫一遍「把渲染图绕主点缩放 s 倍」的 PSNR 曲线，判断口径差是不是焦距差。

背景：同一份高斯（PLY 相同）只用不同的相机渲同一批 view，PSNR 能差 4 dB。
若最佳 s ≠ 1 且曲线在 s 上有一个尖峰，差值就是**焦距/尺度**（把渲染整体缩放能救回来）；
若最佳 s 恒为 1、平移也救不回来，则差值是别的（外参、遮挡、渲染误差）。

2026-11-30 的结论（case2，10 view）：
    ctx 内外参（II）  s=1.000 → 27.46 dB（曲线峰值在 1.000）
    tgt 内外参（TT）  s=0.988 → 26.47 dB（原 23.40，+3.06）；改成平移 2 px 掉到 19.86
    fx_ctx / fx_tgt = 215.18 / 217.68 = 0.9885，与最佳 s 吻合
    → 那 4.06 dB 里 3.06 是 1.16% 的焦距差，剩下 1.00 是外参与透视差

用法：
    python finesplat/15_probe_camera_scale.py \
        --render-a DIR_A --render-b DIR_B --target DIR_T \
        [--s-min 0.98 --s-max 1.02 --step 0.002] [--shift 2]

三个目录里的文件名按字典序一一对应（FineSplat 的 rendering/ 与 target/ 都是 0.png…）。
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
from PIL import Image


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(d * d))
    return 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-12))


def warp(im: Image.Image, s: float, dx: float = 0.0, dy: float = 0.0, pad: int = 20) -> np.ndarray:
    """绕图像主点缩放 s、再平移 (dx, dy)；先做边缘复制填充，避免越界采样成黑边。"""
    w, h = im.size
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    arr = np.pad(np.asarray(im.convert("RGB")), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    big = Image.fromarray(arr)
    a = 1.0 / s
    ox = (cx + pad) - a * cx - dx / s
    oy = (cy + pad) - a * cy - dy / s
    return np.asarray(big.transform((w, h), Image.AFFINE, (a, 0, ox, 0, a, oy), resample=Image.BICUBIC))


def load(d: pathlib.Path) -> list[pathlib.Path]:
    files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not files:
        raise SystemExit(f"❌ {d} 里没有图")
    return files


def scan(renders: list[pathlib.Path], targets: list[pathlib.Path],
         s_list: list[float], shift: int) -> dict:
    out = {"s": [], "psnr": [], "psnr_shift": []}
    for s in s_list:
        tot, tot_sh = 0.0, 0.0
        for rp, tp in zip(renders, targets):
            r = Image.open(rp)
            t = np.asarray(Image.open(tp).convert("RGB"))
            tot += psnr(warp(r, s), t)
            if shift:
                tot_sh += psnr(warp(r, 1.0, shift, 0), t)
        out["s"].append(s)
        out["psnr"].append(tot / len(targets))
        if shift:
            out["psnr_shift"].append(tot_sh / len(targets))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render-a", required=True, help="渲染目录 A（例如 context 相机那组）")
    ap.add_argument("--render-b", default=None, help="渲染目录 B（可选，通常是被怀疑焦距不对的那组）")
    ap.add_argument("--target", required=True, help="target 真图目录")
    ap.add_argument("--s-min", type=float, default=0.980)
    ap.add_argument("--s-max", type=float, default=1.020)
    ap.add_argument("--step", type=float, default=0.002)
    ap.add_argument("--shift", type=int, default=2, help="对照用的整数平移（px），0 表示不做")
    args = ap.parse_args()

    s_list = [round(x, 4) for x in np.arange(args.s_min, args.s_max + 1e-9, args.step)]
    if not any(abs(s - 1.0) < 1e-9 for s in s_list):
        s_list = sorted(s_list + [1.0])

    tgt = load(pathlib.Path(args.target))
    for tag, d in (("A", args.render_a), ("B", args.render_b)):
        if not d:
            continue
        rend = load(pathlib.Path(d))
        if len(rend) != len(tgt):
            raise SystemExit(f"❌ {d}: {len(rend)} 张渲染 vs {len(tgt)} 张 target，数量不一致")
        r = scan(rend, tgt, s_list, args.shift)
        best_i = int(np.argmax(r["psnr"]))
        at1 = r["psnr"][r["s"].index(1.0)] if 1.0 in r["s"] else float("nan")
        print(f"\n=== {tag}: {d}")
        print(f"  s=1.000        → {at1:.3f} dB")
        print(f"  最佳 s={r['s'][best_i]:.3f} → {r['psnr'][best_i]:.3f} dB  ({r['psnr'][best_i] - at1:+.3f})")
        if args.shift:
            print(f"  平移 dx={args.shift}px → {r['psnr_shift'][0]:.3f} dB  ({r['psnr_shift'][0] - at1:+.3f})")
        if abs(r["s"][best_i] - 1.0) < 1e-9:
            print("  判读：缩放救不回来 → 不是焦距差")
        else:
            print(f"  判读：最佳缩放 {r['s'][best_i]:.3f} 明显偏离 1 → 大概率是焦距/尺度口径差；"
                  f"可换算 fx 比值校核")


if __name__ == "__main__":
    main()

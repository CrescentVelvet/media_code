# -*- coding: utf-8 -*-
"""09_ply_to_standard.py — InstantGS 私有 PLY → 标准 3DGS PLY（SuperSplat / MeshLab 可读）。

为什么需要（2026-12-25 峰哥实测）：
  InstantGS 导出的 PLY **不是标准 3DGS 格式**，SuperSplat 打开是彩色雪花：

  | | 标准 3DGS | InstantGS |
  |---|---|---|
  | `f_rest_0..44` | `float` | **`char`（int8 量化码）** |
  | `f_rest_exponent` element | 无 | **有**（存每 32 个高斯一块的 SH 块指数） |

  SuperSplat 按 float 读 char 字段 → 字节错位 → 颜色/协方差全乱。

反量化公式（已回官方源码核对）：
  - `instantgs/interface/gaussian_model.cpp:66-68` `shRestFromPly`：
    `stored_exponents->view({-1, kShChannels, kShRestCoefficients})`
    → exponent element 的 45 列就是 `[channel=3, coefficient=15]` 展平
  - `instantgs/common/quantization.cuh:146-152` `shRestExponent` / `quantizeShRest`：
    量化 `code = floor(value * 2^(-e))`，故 **反量化 `value = code * 2^e`**
  - `instantgs/common/formats.h:29` `kExponentBlockGaussians = 32`
    → 高斯 g 用第 `g // 32` 块的 exponent

验证（case1, N=108758）：`f_rest_exponent count = 3399 = ceil(108758/32)` ✅
  反量化后 f_rest mean|v| = 0.057，与 f_dc（-2.1~2.9）同阶 ✅

用法：
  python 09_ply_to_standard.py --ply <instantgs.ply> --out <standard.ply>
  python 09_ply_to_standard.py --model_dir <output/case1>   # 自动找 iteration_*/point_cloud.ply
"""
import argparse
import glob
import os
import sys

import numpy as np

K_EXPONENT_BLOCK_GAUSSIANS = 32
K_SH_REST_COEFFICIENTS = 15
K_SH_CHANNELS = 3


def convert(ply_path, out_path):
    from plyfile import PlyData, PlyElement

    d = PlyData.read(ply_path)
    names = [e.name for e in d.elements]
    if "f_rest_exponent" not in names:
        print(f"⚠️ {ply_path} 没有 f_rest_exponent element —— 可能已是标准格式，跳过")
        return False

    v = d["vertex"]
    N = v.count
    ex = d["f_rest_exponent"]

    # ── 读取 int8 量化码与块指数 ──────────────────────────────────────
    codes = np.stack([v[f"f_rest_{i}"] for i in range(K_SH_REST_COEFFICIENTS * K_SH_CHANNELS)],
                     axis=1).astype(np.int32)                       # [N, 45]
    exps = np.stack([ex[f"f_rest_{i}"] for i in range(K_SH_REST_COEFFICIENTS * K_SH_CHANNELS)],
                    axis=1).astype(np.int32)                        # [blocks, 45]

    blocks = exps.shape[0]
    expected = -(-N // K_EXPONENT_BLOCK_GAUSSIANS)                    # ceil(N/32)
    if blocks != expected:
        print(f"ERROR: f_rest_exponent 行数 {blocks} != ceil({N}/32) = {expected}", file=sys.stderr)
        sys.exit(1)

    # ── 反量化：value = code * 2^e，高斯 g 用第 g//32 块 ────────────────
    gidx = np.arange(N) // K_EXPONENT_BLOCK_GAUSSIANS
    vals = codes.astype(np.float64) * np.ldexp(1.0, exps[gidx])       # [N, 45]
    vals = vals.astype(np.float32)

    # ── 组标准 3DGS vertex（f_rest_* 改 float）──────────────────────────
    dtype = [(n, "<f4") for n in ("x", "y", "z")]
    dtype += [("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4")]
    dtype += [(f"f_rest_{i}", "<f4") for i in range(K_SH_REST_COEFFICIENTS * K_SH_CHANNELS)]
    dtype += [("opacity", "<f4")]
    dtype += [("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4")]
    dtype += [("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4")]

    arr = np.empty(N, dtype=dtype)
    for n in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity", "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"):
        arr[n] = v[n].astype(np.float32)
    for i in range(K_SH_REST_COEFFICIENTS * K_SH_CHANNELS):
        arr[f"f_rest_{i}"] = vals[:, i]

    # 只写 vertex element，去掉私有的 f_rest_exponent
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(out_path)

    # ── 校验 ───────────────────────────────────────────────────────────
    chk = PlyData.read(out_path)["vertex"]
    fr = np.stack([chk[f"f_rest_{i}"] for i in range(K_SH_REST_COEFFICIENTS * K_SH_CHANNELS)], axis=1)
    print(f"✅ {out_path}")
    print(f"   高斯数 {chk.count}  (原 {N})")
    print(f"   f_rest dtype={fr.dtype.str}  min={fr.min():.4f} max={fr.max():.4f} mean|v|={np.abs(fr).mean():.5f}")
    print(f"   已移除 f_rest_exponent element（{blocks} 行）")
    print(f"   大小 {os.path.getsize(out_path)/2**20:.1f} MB "
          f"(原 {os.path.getsize(ply_path)/2**20:.1f} MB)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", help="InstantGS PLY 路径")
    ap.add_argument("--model_dir", help="模型目录（自动找 point_cloud/iteration_*/point_cloud.ply）")
    ap.add_argument("--out", help="输出 PLY（默认 <ply 同目录>/point_cloud_standard.ply）")
    ap.add_argument("--inplace", action="store_true", help="覆盖原文件（保留 .orig 备份）")
    args = ap.parse_args()

    if args.ply:
        ply = args.ply
    elif args.model_dir:
        cands = sorted(glob.glob(os.path.join(args.model_dir, "point_cloud", "iteration_*", "point_cloud.ply")))
        if not cands:
            print(f"ERROR: {args.model_dir} 下找不到 point_cloud.ply", file=sys.stderr)
            sys.exit(1)
        ply = cands[-1]                     # 取最大 iteration
        print(f"[09] 使用 {ply}")
    else:
        print("ERROR: 必须给 --ply 或 --model_dir", file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(ply):
        print(f"ERROR: 文件不存在 {ply}", file=sys.stderr)
        sys.exit(1)

    if args.inplace:
        bak = ply + ".orig"
        if not os.path.exists(bak):
            os.replace(ply, bak)
            print(f"[09] 原文件备份为 {bak}")
        out = ply
    else:
        out = args.out or os.path.join(os.path.dirname(ply), "point_cloud_standard.ply")

    if not convert(ply, out):
        sys.exit(0)


if __name__ == "__main__":
    main()

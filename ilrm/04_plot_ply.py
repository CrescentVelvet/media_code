#!/usr/bin/env python3
"""把 iLRM 输出 PLY 画成点云三视角图，目检几何结构是否成立（比 PSNR 更直观）。

用法: python 04_plot_ply.py <ply> <out.png> [sample_ratio]
注意：坐标是 iLRM 归一化世界系（输入相机最大间距 = 1），不是米制。
"""
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from plyfile import PlyData  # noqa: E402

ply_path = sys.argv[1]
out_path = sys.argv[2]
ratio = float(sys.argv[3]) if len(sys.argv) > 3 else 0.15

v = PlyData.read(ply_path)["vertex"]
xyz = np.stack([v["x"], v["y"], v["z"]], axis=1)
sh = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
rgb = np.clip(sh * 0.28209479177387814 + 0.5, 0, 1)
opacity = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"])))

keep = (opacity > 0.3) & (np.random.rand(len(xyz)) < ratio)
xyz, rgb = xyz[keep], rgb[keep]
print(f"点云: {len(xyz)} 点（过滤 opacity>0.3 后按 {ratio:.2f} 采样）")
print("包围盒:", np.round(xyz.min(0), 3), np.round(xyz.max(0), 3))

views = [
    ("front (-y)", 0, 2),   # x-z 平面
    ("side (x)", 1, 2),     # y-z 平面
    ("top (-y)", 0, 1),     # x-y 平面
]
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, (title, a, b) in zip(axes, views):
    ax.scatter(xyz[:, a], xyz[:, b], c=rgb, s=0.6, linewidths=0, alpha=0.85)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.invert_yaxis()   # 图像坐标 y 向下
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig(out_path, dpi=140)
print("💾", out_path)

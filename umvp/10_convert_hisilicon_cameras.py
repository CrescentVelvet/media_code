#!/usr/bin/env python3
"""把海思端侧 `*_stage1_cameras.json` 转成 UMVP 官方 `frames` json。

UMVP 官方数据格式（`dataset.py:55-105` 读、DL3DV benchmark 用）：
    {"scene_name": "...",
     "frames": [{"file_path": "images/xxx.png",
                 "fx","fy","cx","cy","h","w",
                 "w2c": [[4x4]]}, ...]}

注意：UMVP 的 `frames[*]["w2c"]` **名字叫 w2c，实际按 c2w 存**。
证据两条，都在官方自己的代码里：
  - `dataset.py:120-121`：`c2ws = np.stack([... frame["w2c"]]); c2ws = np.linalg.inv(c2ws)`
  - 同文件后段把 `input_c2ws` 的 `[:, :3, 2]` 当 forward、`[:, :3, 1]` 当 down，
    这是 OpenGL 约定的 c2w 轴语义。
所以转换时**直接写 c2w**，不要再求逆（写逆会让整场景镜像/翻转）。

三处必须照口径办：
1. **OpenGL → OpenCV 翻轴。** 端侧 `rotation3x3` 是 OpenGL c2w（+z 朝后）。
   UMVP 的 dataset 按 OpenGL 语义用 c2w，但 DL3DV 的官方 fruits 里存的是
   **已经翻成 OpenCV 的 c2w**——两者矛盾。以实测为准：见 EXPERIMENTS.md 的对拍记录，
   默认走 OpenCV（与 MVP/FineSplat 同口径），`--keep-gl` 可切回 OpenGL 原始值。
2. **不要自己归一化。** `dataset.py` 的 `__getitem__` 会对读到的相机统一做
   平移居中 + Gram-Schmidt 旋转对齐 + 尺度归一（`position_avg` / `pos_avg` /
   `scene_scale`），喂原始值即可，重复归一化会二次缩放。
3. **`file_path` 相对 frames json 所在目录**（`image_base_dir = data_path.rsplit('/',1)[0]`）。

Env vars:
  CASE_DIR    单个 case 目录（含 images/ 与 *_stage1_cameras.json）
  OUT         输出 frames json 路径
  KEEP_GL     1 = 保持 OpenGL 原始 c2w（默认 0，翻成 OpenCV）
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

FLIP_GL2CV = np.diag([1.0, -1.0, -1.0])


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _list_images(directory: str) -> list[str]:
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    names = [n for n in os.listdir(directory) if n.lower().endswith(exts)]
    return sorted(names, key=_natural_key)


def convert(case_dir: str, scene_name: str | None = None,
            keep_gl: bool = False) -> dict:
    cams = glob.glob(os.path.join(case_dir, "*_stage1_cameras.json"))
    if len(cams) != 1:
        sys.exit(f"❌ 应有恰好 1 份 *_stage1_cameras.json，实际 {len(cams)} 份: {case_dir}")
    with open(cams[0], encoding="utf-8") as f:
        blob = json.load(f)

    views = blob["views"]
    img_dir = os.path.join(case_dir, "images")
    if not os.path.isdir(img_dir):
        sys.exit(f"❌ 缺图片目录 {img_dir}")
    names = _list_images(img_dir)
    if len(names) != len(views):
        sys.exit(f"❌ 图片 {len(names)} 张 ≠ 相机 {len(views)} 个")

    frames, dots = [], []
    for i, (v, fn) in enumerate(zip(views, names)):
        R_gl = np.asarray(v["rotation3x3"], dtype=np.float64).reshape(3, 3)
        C = np.asarray(v["position"], dtype=np.float64)
        if abs(np.linalg.det(R_gl) - 1.0) > 1e-4:
            sys.exit(f"❌ view {i} rotation3x3 非 SO(3)（det={np.linalg.det(R_gl):.6f}）")

        c2w = np.eye(4)
        c2w[:3, :3] = R_gl if keep_gl else R_gl @ FLIP_GL2CV
        c2w[:3, 3] = C

        # 朝向自检：OpenCV 约定下 +z 应指向物体（dot 为负）；
        # OpenGL 约定下 +z 背离物体（dot 为正）。
        dots.append(float(np.dot(c2w[:3, 2], C / (np.linalg.norm(C) + 1e-12))))
        frames.append({
            "file_path": f"images/{fn}",
            "fx": float(v["fx"]), "fy": float(v["fy"]),
            "cx": float(v["cx"]), "cy": float(v["cy"]),
            "h": int(blob["imageHeight"]), "w": int(blob["imageWidth"]),
            # 字段名是 w2c，值是 c2w（见模块 docstring）
            "w2c": c2w.tolist(),
        })

    d = np.asarray(dots)
    if keep_gl:
        if d.min() < 0.2:
            sys.exit(f"❌ --keep-gl 下 +z 应背离物体（dot 应为正），实际 {d.min():+.3f}")
    else:
        if d.max() > -0.2:
            sys.exit(f"❌ 翻成 OpenCV 后 +z 应指向物体（dot 应为负），实际 {d.max():+.3f}")

    return {
        "scene_name": scene_name or os.path.basename(case_dir.rstrip("/")),
        "note": ("hisilicon stage1 cameras for UMVP; field 'w2c' actually stores c2w "
                 f"({'OpenGL' if keep_gl else 'OpenCV'} convention)"),
        "facing_dot": dots,
        "frames": frames,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scene-name", default="")
    p.add_argument("--keep-gl", action="store_true",
                   help="保持 OpenGL 原始 c2w（默认翻成 OpenCV）")
    a = p.parse_args()

    out = convert(os.path.abspath(a.case_dir), a.scene_name or None, a.keep_gl)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    d = np.asarray(out["facing_dot"])
    fr = out["frames"][0]
    print(f"✅ {len(out['frames'])} 帧 → {a.out}")
    print(f"   {fr['w']}x{fr['h']}, fx={fr['fx']:.2f} cx={fr['cx']:.2f}")
    print(f"   dot(c2w[:,2], C/|C|) = {d.min():+.3f}～{d.max():+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

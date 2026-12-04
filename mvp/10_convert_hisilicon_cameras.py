#!/usr/bin/env python3
"""把海思端侧 `*_stage1_cameras.json` 转成 MVP 官方 `opencv_cameras.json`。

MVP 官方格式（`dl3dv_benchmark/<scene>/opencv_cameras.json`，由 `dataset.py:104-213` 读）：
    {"scene_name": "...",
     "frames": [{"file_path": "xxx.png", "fx","fy","cx","cy","h","w",
                 "w2c": [[4x4]]}, ...]}

三处必须照 MVP 训练口径办，否则图像会整体翻转或尺度错配：

1. **OpenGL → OpenCV。** 端侧 `rotation3x3` 是 c2w 的旋转但相机 +z 朝后（OpenGL）。
   MVP / DA3 / FineSplat 全链路要 OpenCV（+z 朝前）。判据用可验证量
   `dot(R[:,2], C/|C|)`：翻转后必须为负（相机 +z 指向物体）。
   实测端侧原值 +0.96～+1.00，翻转后 -0.96～-1.00。

2. **场景归一化必须复刻 `dataset.py:203-224`。** MVP 训练时对**输入相机**做：
   - 平移到输入相机中心均值处（`position_avg`）
   - 旋转到输入相机的平均朝向系（forward=+z、down=+y 做 Gram-Schmidt）
   - 尺度除以 `max|t|`
   推理时这条路径同样执行（`dataset.py` 的 `__getitem__` 是无条件走的），
   所以喂进去的相机也必须先做同一套归一化吗？**不**——归一化在 `__getitem__` 里
   对读到的 w2c 现算，喂原始值即可，重复归一化会二次缩放。
   本脚本只做「格式转换 + OpenGL 翻轴」，**不做**均值/尺度归一化，交给 MVP 自己算。

3. **`file_path` 相对 frames json 所在目录。** 官方 `image_base_dir = data_path.rsplit('/',1)[0]`，
   即 scene 目录。图片目录若为 `<case>/images/`，`file_path` 写 `images/view_xx.png`。

Env vars:
  CASE_DIR   单个 case 目录（含 images/ 与 *_stage1_cameras.json）
  OUT        输出 opencv_cameras.json 路径
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

FLIP_GL2CV = np.diag([1.0, -1.0, -1.0])  # 只翻旋转的 y/z 轴


def _natural_key(name: str):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _list_images(directory: str) -> list[str]:
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    names = [n for n in os.listdir(directory) if n.lower().endswith(exts)]
    return sorted(names, key=_natural_key)


def convert(case_dir: str, scene_name: str | None = None) -> dict:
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
        # c2w(OpenGL) → c2w(OpenCV)：右乘 diag(1,-1,-1)，平移不变
        c2w = np.eye(4)
        c2w[:3, :3] = R_gl @ FLIP_GL2CV
        c2w[:3, 3] = C
        w2c = np.linalg.inv(c2w)
        dots.append(float(np.dot(c2w[:3, 2], C / (np.linalg.norm(C) + 1e-12))))
        frames.append({
            "file_path": f"images/{fn}",
            "fx": float(v["fx"]), "fy": float(v["fy"]),
            "cx": float(v["cx"]), "cy": float(v["cy"]),
            "h": int(blob["imageHeight"]), "w": int(blob["imageWidth"]),
            "w2c": w2c.tolist(),
        })

    # 自检：翻转后每台相机 +z 都应指向物体（与官方 cameras.json 同号）
    if max(dots) > -0.2:
        sys.exit(f"❌ 翻转后仍有相机 +z 背离物体（dot 最大 {max(dots):+.3f}），约定判断可能有误")

    return {
        "scene_name": scene_name or os.path.basename(case_dir.rstrip("/")),
        "note": "hisilicon stage1 cameras converted for MVP; rotation3x3(OpenGL) flipped to OpenCV c2w",
        "facing_dot_after_flip": dots,
        "frames": frames,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scene-name", default="")
    a = p.parse_args()

    out = convert(os.path.abspath(a.case_dir), a.scene_name or None)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    d = np.asarray(out["facing_dot_after_flip"])
    fr = out["frames"][0]
    print(f"✅ {len(out['frames'])} 帧 → {a.out}")
    print(f"   {fr['w']}x{fr['h']}, fx={fr['fx']:.2f} cx={fr['cx']:.2f}")
    print(f"   朝向自检 dot(c2w[:,2], C/|C|) = {d.min():+.3f}～{d.max():+.3f}（应为负）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

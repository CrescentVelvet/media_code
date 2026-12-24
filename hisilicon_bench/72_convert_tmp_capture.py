#!/usr/bin/env python3
"""72_convert_tmp_capture.py — 把端侧 App 新拍的临时数据（stage1_views.json 格式）转成评测集格式。

源格式（`临时端侧重建拍摄数据v1/<时间戳>/`）：
  images/<timestamp>.jpg        720×960 源图（views 里选中的 10 张）
  stage1_views.json             {"views": [{img, c2w(16), w2c(16), K448, K704, srcSize}, ...]}
    · c2w/w2c 已是 **OpenCV 约定**（+z 朝前；实测 dot(R[:,2], C/|C|) = -0.999），不需要
      老评测集那种 OpenGL→OpenCV 翻轴
    · K704 = 「cover 缩放到 704 再中心裁 704²」后的内参（cx≈cy≈352 与之吻合）

产物（每个时间戳一个 case 目录，与 v2 评测集同构，可直接喂 43/44/26 号）：
  <out>/<ts>_nopose_recentered/images/<timestamp>.jpg   704² 裁图
  <out>/<ts>_nopose_recentered/cameras_mvp.json         MVP 格式（w2c + K704 + h=w=704）

原始数据只读，不改。

用法：
  python 72_convert_tmp_capture.py --src <临时数据根> --out <评测集输出根>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image


def crop_cover_704(img: Image.Image, size: int = 704) -> Image.Image:
    """复刻 loader 的 _resize_to_cover + _center_square_crop（与 K704 的几何一致）。"""
    w, h = img.size
    s = max(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    img = img.resize((nw, nh), Image.LANCZOS)
    x0, y0 = (nw - size) // 2, (nh - size) // 2
    return img.crop((x0, y0, x0 + size, y0 + size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dirs = sorted(d for d in os.listdir(a.src) if os.path.isdir(os.path.join(a.src, d)))
    if not dirs:
        sys.exit(f"❌ {a.src} 下没有时间戳目录")
    for ts in dirs:
        src = os.path.join(a.src, ts)
        with open(os.path.join(src, "stage1_views.json"), encoding="utf-8") as f:
            views = json.load(f)["views"]
        case = f"{ts}_nopose_recentered"
        out = os.path.join(a.out, case)
        os.makedirs(os.path.join(out, "images"), exist_ok=True)
        frames = []
        for v in views:
            img = Image.open(os.path.join(src, "images", v["img"])).convert("RGB")
            crop_cover_704(img).save(os.path.join(out, "images", v["img"]), quality=95)
            fx, fy, cx, cy = v["K704"]
            w2c = np.array(v["w2c"], dtype=np.float64).reshape(4, 4)
            frames.append({"file_path": f"images/{v['img']}", "fx": fx, "fy": fy,
                           "cx": cx, "cy": cy, "h": 704, "w": 704,
                           "w2c": w2c.tolist()})
        with open(os.path.join(out, "cameras_mvp.json"), "w", encoding="utf-8") as f:
            json.dump({"scene_name": case,
                       "note": "converted from stage1_views.json (OpenCV c2w, no flip); "
                               "K704 = cover-resize + center-crop 704; 72_convert_tmp_capture.py",
                       "frames": frames}, f, ensure_ascii=False, indent=1)
        print(f"✅ {case}: {len(frames)} 帧 → {out}")


if __name__ == "__main__":
    main()

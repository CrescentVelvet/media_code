#!/usr/bin/env python3
"""109 号（WSL）：把 PC 测试数据集（海思端侧重建拍摄数据 case，10 张图 + DA3 相机 json）打包成手机 App 的采集目录。

产物（App 的 B005_RECON 入口按「最近一个含 frontend_poses.bin 的 work_tmp/<id>」取用）：
  <out>/frontend_poses.bin   v1 布局（与 gs_frontend.h FrontendPosesPayload 前 1152 字节一致）：位姿来自数据集相机
                              （rotation3x3 + position = camera-to-world，OpenCV 手性，与 100 号一致），内参折算到 504²
  <out>/raw/raw_%04d.rgb     1008² RGB uint8，16 字节头（magic 0x31424752, w, h, ch）——App 的回退读取路径
  <out>/cameras_src.json     数据集相机（PC 侧对照用）
用法:
  python 109_build_dataset_workdir.py --case <case_dir> --out <work_dir>
  hdc file send <work_dir> /data/app/el2/100/base/com.loopgs.b005bench/haps/entry/files/work_tmp/ds_<name>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct

import numpy as np
import PIL.Image as Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--raw-side", type=int, default=1008)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "raw"), exist_ok=True)
    # 相机用 cameras_mvp.json（10 号转换脚本产物：OpenGL 的 rotation3x3 已翻成 OpenCV 的 w2c，评测脚本 74 号用的就是它）。
    # 不能直接用 *_stage1_cameras.json 的 rotation3x3+position：那是 OpenGL 约定，轴向翻掉后模型重建出一团巨大高斯（2026-12-23 实测）
    cam_json = os.path.join(args.case, "cameras_mvp.json")
    cam = json.load(open(cam_json, encoding="utf-8"))
    views = cam["frames"][: args.views]
    V = len(views)
    src_w, src_h = int(views[0]["w"]), int(views[0]["h"])
    img_files = [v["file_path"].split("/")[-1] for v in views]
    side = args.raw_side
    for i, fn in enumerate(img_files):
        im = Image.open(os.path.join(args.case, "images", fn)).convert("RGB").resize((side, side), Image.LANCZOS)
        rgb = np.asarray(im, dtype=np.uint8)
        with open(os.path.join(args.out, "raw", f"raw_{i:04d}.rgb"), "wb") as f:
            f.write(struct.pack("<IIII", 0x31424752, side, side, 3))
            f.write(rgb.tobytes())
    # App：K_768 = K504 · R/width(504)，所以这里把数据集内参折算到 504²（按原图边长）
    s = 504.0 / src_w
    payload = struct.pack("<IIiiii ff", 0x5046474C, 1, V, V, 504, 504, 1.0, 0.0)   # magic "LGFP", version 1
    payload += struct.pack("<10i", *([1] * V))                                     # poseMask
    for v in views:
        c2w = np.linalg.inv(np.array(v["w2c"], dtype=np.float64).reshape(4, 4))
        payload += c2w.astype("<f4").tobytes()                                     # 行主序 4×4
    for v in views:
        K = np.array([[v["fx"] * s, 0, v["cx"] * s], [0, v["fy"] * s, v["cy"] * s], [0, 0, 1]], dtype=np.float64)
        payload += K.astype("<f4").tobytes()
    payload += struct.pack("<10i", *list(range(V)))                                # srcIndices
    payload += struct.pack("<10i", *list(range(V)))                                # kfIndices
    assert len(payload) == 1152, len(payload)
    with open(os.path.join(args.out, "frontend_poses.bin"), "wb") as f:
        f.write(payload)
    with open(os.path.join(args.out, "cameras_src.json"), "w", encoding="utf-8") as f:
        json.dump({"case": args.case, "imageWidth": src_w, "imageHeight": src_h, "source": "cameras_mvp.json (OpenCV w2c)"}, f)
    print(f"[109] {V} views -> {args.out} (raw {side}², K504 fx={views[0]['fx'] * s:.1f})")


if __name__ == "__main__":
    main()

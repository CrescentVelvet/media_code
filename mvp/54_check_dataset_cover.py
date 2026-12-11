#!/usr/bin/env python3
"""54: 验证 MVP `data/dataset.py` 的 `resize_cover` 分支端到端正确。

不跑训练，只构造一个最小 Dataset 实例调 `process_frames`，检查：
1. `resize_cover: true` + UE 2048² → 输出 shape `(V,3,448,448)`、内参主点 ≈ 224；
2. 同一批图走 `resize_cover: false` + `square_crop: true`（旧的拉伸口径）→
   内参与像素都被横向拉伸，用来反证两条路径确实不同（不是 switch 没生效）；
3. `resize_cover: true` 与直接调用 `_prep.prepare_image_and_intrinsics` 的结果
   **逐位相等**（确保 Dataset 里没有额外插值/量化）。

用法（在 WSL 的 MVP conda env 里跑，需要 torch）：
  MVP_COVER_PREP_DIR=/mnt/c/code/media_code/mvp \
  python /mnt/c/code/media_code/mvp/54_check_dataset_cover.py \
      --mvp /mnt/c/code/MVP --ue-root "/mnt/d/dataset/训练数据/UE-20261208-91组"
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def _build_cfg(mvp_root, flags, size=448):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(mvp_root, "configs", "train_stage3.yaml"))
    cfg.data.resize_h = size
    cfg.data.resize_w = size
    cfg.model.patch_size = 8
    cfg.model.patch_factor = 2
    for k, v in flags.items():
        cfg.data[k] = v
    # 只是占位：__init__ 会读这个清单文件，本测试不用它
    listp = os.path.join(mvp_root, "data", "dl3dv_train.txt")
    if not os.path.isfile(listp):
        listp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_empty.txt")
        with open(listp, "w", encoding="utf-8", newline="\n") as f:
            f.write("")
    cfg.data.data_path = listp
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mvp", default="/mnt/c/code/MVP")
    ap.add_argument("--ue-root", default="/mnt/d/dataset/训练数据/UE-20261208-91组")
    ap.add_argument("--size", type=int, default=448)
    a = ap.parse_args()

    sys.path.insert(0, a.mvp)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch  # noqa: F401
    from data.dataset import Dataset
    import _prep

    # 取一个真实 UE case 的前 3 帧
    lst = os.path.join(a.ue_root, "ue_test_cooper_4.txt")
    rel = open(lst, encoding="utf-8").read().split("\n")[0].strip()
    cdir = os.path.dirname(os.path.join(a.ue_root, rel))
    blob = json.load(open(os.path.join(cdir, "opencv_cameras.json"), encoding="utf-8"))
    frames = blob["frames"][:3]
    img_dir = cdir
    print(f"🚀 用 {rel.split('/')[-1][:40]} 前 3 帧")
    print(f"   原图 {frames[0]['w']}x{frames[0]['h']}  fx={frames[0]['fx']:.1f} cx={frames[0]['cx']:.1f}")

    fails = []

    def chk(name, cond, detail=""):
        print(f"  {'✅' if cond else '❌'} {name}{('  ' + detail) if detail else ''}")
        if not cond:
            fails.append(name)

    # ---------- 1. cover 路径 ----------
    print("\n🚀 [1] resize_cover: true")
    ds = Dataset(_build_cfg(a.mvp, {"resize_cover": True, "square_crop": True}, a.size))
    imgs, intr, c2w = ds.process_frames(frames, img_dir, (a.size, a.size))
    print(f"   图像 shape {tuple(imgs.shape)}  dtype {imgs.dtype}")
    print(f"   内参 [fx,fy,cx,cy] = {intr[0].tolist()}")
    chk("图像 H=W=448", tuple(imgs.shape[-2:]) == (a.size, a.size), str(tuple(imgs.shape[-2:])))
    chk("值域在 [0,1]", float(imgs.min()) >= 0.0 and float(imgs.max()) <= 1.0,
        f"[{float(imgs.min()):.3f},{float(imgs.max()):.3f}]")
    chk("主点 ≈ size/2（未形变时中心不变）", abs(float(intr[0][2]) - a.size / 2) < 1.5,
        f"cx={float(intr[0][2]):.2f}")
    # 各向同性：fx 与 fy 的缩放比应相同
    fx0, fy0 = frames[0]["fx"], frames[0]["fy"]
    ratio_x, ratio_y = float(intr[0][0]) / fx0, float(intr[0][1]) / fy0
    chk("fx/fy 缩放比一致（各向同性）", abs(ratio_x / ratio_y - 1.0) < 1e-6,
        f"sx={ratio_x:.6f} sy={ratio_y:.6f}")

    # ---------- 2. 与 _prep 直调逐位一致 ----------
    print("\n🚀 [2] 与 _prep.prepare_image_and_intrinsics 逐位一致")
    from PIL import Image
    with Image.open(os.path.join(img_dir, frames[0]["file_path"])) as im:
        ref_chw, ref_intr, _ = _prep.prepare_image_and_intrinsics(
            im, [frames[0]["fx"], frames[0]["fy"], frames[0]["cx"], frames[0]["cy"]],
            a.size, a.size, square_crop=True, resize_mode="lanczos")
    d_img = float(np.abs(imgs[0].numpy() - ref_chw).max())
    d_intr = float(np.abs(intr[0].numpy() - ref_intr).max())
    # 内参在 Dataset 里被转成 float32（torch.tensor(..., dtype=float32)），
    # 与 _prep 的 float64 相比必然有 ~1e-5 的量化误差；用**相对误差**判定。
    rel_intr = d_intr / max(float(np.abs(ref_intr).max()), 1e-9)
    chk("图像逐位一致（float32 下 0 误差）", d_img == 0.0, f"max|Δ|={d_img:g}")
    chk("内参相对误差 < 1e-6（float32 量化上限）", rel_intr < 1e-6,
        f"max|Δ|={d_intr:.3g} rel={rel_intr:.3g}")

    # ---------- 3. 反证：旧拉伸口径不同 ----------
    print("\n🚀 [3] 反证 resize_cover: false（旧拉伸口径）结果不同")
    ds2 = Dataset(_build_cfg(a.mvp, {"resize_cover": False, "square_crop": True}, a.size))
    imgs2, intr2, _ = ds2.process_frames(frames, img_dir, (a.size, a.size))
    r2x, r2y = float(intr2[0][0]) / fx0, float(intr2[0][1]) / fy0
    print(f"   内参 [fx,fy,cx,cy] = {intr2[0].tolist()}")
    print(f"   sx={r2x:.4f} sy={r2y:.4f} 各向异性={r2x / r2y:.4f}")
    chk("旧口径确实各向异性（≠1）", abs(r2x / r2y - 1.0) > 0.1, f"sx/sy={r2x / r2y:.4f}")
    chk("两条路径像素不同", float(np.abs(imgs[0].numpy() - imgs2[0].numpy()).max()) > 0.01,
        f"max|Δ|={float(np.abs(imgs[0].numpy() - imgs2[0].numpy()).max()):.4f}")

    print("\n" + "=" * 60)
    if fails:
        print(f"❌ {len(fails)} 项未通过：")
        for f in fails:
            print(f"   - {f}")
        return 1
    print("🎉 resize_cover 分支端到端正确，且与 _prep 逐位一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

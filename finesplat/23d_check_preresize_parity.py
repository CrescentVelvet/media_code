#!/usr/bin/env python3
"""23d_check_preresize_parity.py — 预缩产物 vs 原生产物：走训练 loader 的路径后是否逐位相同。

对同一场景的两份产物（原生 1920×1080 与 23 号 --preresize 768 的 768²），各取 N 帧，
分别按 loader 的 `_load_frame_image_and_intrinsics` 同款步骤处理：
    _resize_to_cover(im, size, size) → K = [fx,fy,cx,cy]·[sw/ow, sh/oh, sw/ow, sh/oh]
    → _center_square_crop(im, K, size)
然后断言：像素 ndarray 逐位相同、内参逐位相同，且预缩 json 里写的 fx/fy/cx/cy == 该内参。
任何一项不等 = 预缩产物与训练口径不一致，E8 不能用它。

必须用**训练 env 的 python** 跑（PIL 版本一致）。用法：
  python 23d_check_preresize_parity.py --loader-repo /data/00950754/repos/2Xplat \
      --native-root /data/sata/00950754/dl3dv/dl3dv_2k_fs/train \
      --pre-root    /data/sata/00950754/dl3dv/dl3dv_2k_fs_768/train \
      --scene <id> [--size 768] [--n 6]
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def loader_path(repo: str, path: str, frame: dict, size: int):
    import numpy as np
    from PIL import Image
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.utils.dataset_utils import _resize_to_cover, _center_square_crop
    im, ow, oh, sw, sh = _resize_to_cover(Image.open(path), size, size)
    K = np.array([frame["fx"], frame["fy"], frame["cx"], frame["cy"]], dtype=np.float64)
    K = K * np.array([sw / ow, sh / oh, sw / ow, sh / oh])
    im, K = _center_square_crop(im, K, size)
    return np.asarray(im), K


def main() -> int:
    ap = argparse.ArgumentParser(description="预缩产物与原生产物的 loader 口径逐位对拍")
    ap.add_argument("--loader-repo", required=True)
    ap.add_argument("--native-root", required=True, help="原生产物根（含 <scene>/）")
    ap.add_argument("--pre-root", required=True, help="预缩产物根（含 <scene>/）")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    import numpy as np
    jn = json.load(open(os.path.join(a.native_root, a.scene, "opencv_cameras.json"), encoding="utf-8"))
    jp = json.load(open(os.path.join(a.pre_root, a.scene, "opencv_cameras.json"), encoding="utf-8"))
    if int(jp.get("preresize", 0)) != a.size:
        print(f"❌ 预缩 json 的 preresize={jp.get('preresize')} != {a.size}")
        return 1
    fn, fp = jn["frames"], jp["frames"]
    if len(fn) != len(fp):
        print(f"❌ 帧数不同：原生 {len(fn)} vs 预缩 {len(fp)}")
        return 1
    bad = 0
    for i in range(min(a.n, len(fn))):
        pn = os.path.join(a.native_root, a.scene, fn[i]["file_path"])
        pp = os.path.join(a.pre_root, a.scene, fp[i]["file_path"])
        im_n, K_n = loader_path(a.loader_repo, pn, fn[i], a.size)
        im_p, K_p = loader_path(a.loader_repo, pp, fp[i], a.size)
        pix_ok = im_n.shape == im_p.shape and np.array_equal(im_n, im_p)
        K_ok = np.array_equal(K_n, K_p)
        json_ok = all(abs(fp[i][k] - K_p[j]) < 1e-12 for j, k in enumerate(("fx", "fy", "cx", "cy")))
        print(f"  frame {i}: pix_equal={pix_ok} intr_equal={K_ok} json_intr_match={json_ok} "
              f"shape={im_p.shape} K={np.round(K_p, 3).tolist()}")
        if not (pix_ok and K_ok and json_ok):
            bad += 1
    print("✅ 预缩产物与原生产物经 loader 后逐位相同" if not bad else f"❌ {bad} 帧不一致")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

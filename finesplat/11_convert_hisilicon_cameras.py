"""把端侧管线的 `*_stage1_cameras.json` 转成 FineSplat 的 `cameras.json`。

两套格式的差别只有「c2w 怎么摆」：

  端侧（`da3_human/46_audit_stage1_cameras.py:69-77` 的读法，本脚本沿用）
      {"viewCount": 10, "imageWidth": 704, "imageHeight": 704,
       "views": [{"fx":…, "fy":…, "cx":…, "cy":…,
                  "position": [x,y,z], "rotation3x3": [9 个数, 行主序]}]}

  FineSplat（官方 `save_scene_cameras` 导出，`ext_dataset.PosedDataset` 读的那个）
      {"image_size": 704,
       "context": {"c2w": [4×4…], "fxfycxcy": [[fx,fy,cx,cy]…]},
       "target":  {"c2w": [...],    "fxfycxcy": [...]}}

两处容易出错，都在这里钉死：

1. **`rotation3x3` 是 c2w 的旋转，但为 OpenGL 约定（相机 +z 朝后），必须翻到 OpenCV。**
   判据是可验证的量：`dot(R[:,2], C/|C|)`。相机在物体外侧，若 +z 指向物体则为 OpenCV
   （点积 ≈ −1），若背离则为 OpenGL（≈ +1）。实测端侧 JSON 为 **+0.96～+1.00**，
   而 FineSplat 官方导出的 cameras.json 为 **−0.71～−0.96**——差一个 `diag(1,-1,-1)`。
   仓库里 `splatanything/36_extract_hisilicon.py:135-137` 早就把变量叫 `c2w_gl` 并
   `@ FLIP_CV`，本脚本对齐它。漏了这一步的表现很有迷惑性：指标掉到 15 dB、
   `tokens visible` 从 5.7 掉到 1.7（点云被渲到相机背后），看起来像"模型不行"。
2. **尺度要归一化到 `max|C|=1`。** FineSplat 训练时按 `input_c2ws[:, :3, 3].abs().max()`
   做尺度归一（`stage1.py` 的 `scene_scale`），位姿-free 分支自己会做；位姿给定的分支
   **不会**，直接吃给进来的数。原始 `|C|` 约 1.4～1.85，不归一化就与 unposed 分支差
   一次缩放，两边指标不可比。`--no-normalize` 可关掉，仅用于验证这个假设。

自一致口径（`target` = `context`）是因为端侧样例只给了这一批拍摄图，没有独立留出集；
要留出评测得另外切目录并分两次给相机。

    python 11_convert_hisilicon_cameras.py \
        --json  .../case1_nopose_stage1_cameras.json \
        --images .../case1_nopose_recentered/images \
        --out   ~/output/finesplat_results/case1_posed_cameras.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def _natural_key(name: str):
    import re

    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _list_images(directory: str) -> list[str]:
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
    names = [n for n in os.listdir(directory) if n.lower().endswith(exts)]
    return sorted(names, key=_natural_key)


def convert(json_path: str, images_dir: str | None, normalize: bool) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        blob = json.load(f)

    views = blob["views"]
    w, h = int(blob["imageWidth"]), int(blob["imageHeight"])
    if w != h:
        # square_crop 会按短边裁，内参在这里改了反而对不上；明确拒绝而不是悄悄错
        sys.exit(f"❌ 只支持方图输入（当前 {w}×{h}）；非方图请在数据集层裁剪后再传")

    # OpenGL(c2w, +z 朝后) → OpenCV(c2w, +z 朝前)；只翻 y/z 两轴，平移不受影响
    flip = np.diag([1.0, -1.0, -1.0, 1.0])

    c2w = np.zeros((len(views), 4, 4), dtype=np.float64)
    intr = np.zeros((len(views), 4), dtype=np.float64)
    dots = []
    for i, v in enumerate(views):
        R = np.asarray(v["rotation3x3"], dtype=np.float64).reshape(3, 3)
        C = np.asarray(v["position"], dtype=np.float64)
        if abs(np.linalg.det(R) - 1.0) > 1e-4 or np.abs(R @ R.T - np.eye(3)).max() > 1e-4:
            sys.exit(f"❌ view {i} 的 rotation3x3 不是 SO(3) 旋转（det={np.linalg.det(R):.6f}）")
        gl = np.eye(4)
        gl[:3, :3] = R
        gl[:3, 3] = C
        cv = gl @ flip
        c2w[i] = cv
        intr[i] = [v["fx"], v["fy"], v["cx"], v["cy"]]
        dots.append(float(np.dot(cv[:3, 2], C / np.linalg.norm(C))))

    # 自检：翻转后每台相机的 +z 都应指向物体（点积为负），与官方 cameras.json 同号
    if max(dots) > -0.2:
        sys.exit(f"❌ 翻转后仍有相机 +z 背离物体（点积最大 {max(dots):+.3f}），约定判断可能有误")

    scale = 1.0
    if normalize:
        # 只有平移被缩放，旋转与内参不变——等价于把整个世界缩小 s 倍
        scale = float(np.abs(c2w[:, :3, 3]).max())
        if scale <= 0:
            sys.exit("❌ 相机中心全在原点，无法归一化")
        c2w[:, :3, 3] /= scale
        intr[:, :4] /= 1.0  # 内参与场景尺度无关，显式写出来免得后人以为漏了

    if images_dir:
        names = _list_images(images_dir)
        if len(names) != len(views):
            sys.exit(
                f"❌ 图片 {len(names)} 张与相机 {len(views)} 个不一致；"
                "端侧 JSON 的 views 顺序必须与目录里的自然序一一对应"
            )

    block = {
        "c2w": c2w.tolist(),
        "fxfycxcy": intr.tolist(),
    }
    return {
        "image_size": w,          # 内参对应的图像边长；PosedDataset 按 resize_h/此值缩放内参
        "note": "hisilicon stage1 cameras; rotation3x3 = c2w(OpenGL), flipped to OpenCV",
        "scale_applied": scale,
        "facing_dot": dots,
        "context": block,
        "target": {"c2w": [row[:] for row in block["c2w"]],
                   "fxfycxcy": [row[:] for row in block["fxfycxcy"]]},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", required=True, help="端侧 *_stage1_cameras.json")
    p.add_argument("--out", required=True, help="输出的 FineSplat cameras.json")
    p.add_argument("--images", default="", help="可选：顺便校验图片张数与相机数一致")
    p.add_argument("--no-normalize", action="store_true",
                   help="不把 max|C| 归一到 1（只用于验证尺度假设，不要用于正式对比）")
    args = p.parse_args()

    out = convert(args.json, args.images or None, not args.no_normalize)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    n = len(out["context"]["c2w"])
    c = np.asarray(out["context"]["c2w"])
    print(f"✅ {n} 个相机 → {args.out}")
    print(f"   内参 {out['image_size']}² 基准，fx={out['context']['fxfycxcy'][0][0]:.2f} "
          f"cx={out['context']['fxfycxcy'][0][2]:.2f}")
    print(f"   尺度缩放 s={out['scale_applied']:.6f} → max|C|={np.abs(c[:, :3, 3]).max():.6f}")
    print(f"   相机中心模长 {np.linalg.norm(c[:, :3, 3], axis=1).min():.3f}～"
          f"{np.linalg.norm(c[:, :3, 3], axis=1).max():.3f}")
    d = np.asarray(out["facing_dot"])
    print(f"   朝向自检 dot(R[:,2], C/|C|) = {d.min():+.3f}～{d.max():+.3f}"
          f"（官方口径约为负 = 相机 +z 指物体）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

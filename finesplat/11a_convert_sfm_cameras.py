"""把 COLMAP SfM 结果 `cameras.npz` 转成 FineSplat 的 `cameras.json`。

与 `11_convert_hisilicon_cameras.py` 的差别（**不要直接复用那个脚本**）：

1. **不需要翻轴。** `sfm_export.export_result()` 写出的 `c2w` 已经是 OpenCV 约定
   （`c2w[:3,:3] = R.T`、`c2w[:3,3] = -R.T @ t`，`convention` 字段里也自证了
   `"OpenCV x-right y-down z-forward"`）。11 脚本吃的是端侧 `rotation3x3` 的 OpenGL 表示，
   才需要 `@ diag(1,-1,-1)`；这里再翻一次会把整个重建镜像掉。
2. **不能套 `dots > -0.2` 自检。** 那条断言假设世界原点在物体中心，而 COLMAP 的世界原点由
   初始影像对决定，实测这批数据 `dot(R[:,2], C/|C|)` 从 `-0.99` 到 `+0.95` 都有，断言必然误杀。
   这里改成只报统计，不判死。
3. **`max|C|` 归一默认关。** `PosedDataset` 自己会调官方
   `GeometryBackbone._shared_scene_normalization`（均值平移 + 平均相机朝向 + `max|t|` 归一），
   再做一次 `max|C|=1` 是重复归一且与官方顺序不一致。`--normalize` 保留只为复现 11 脚本的历史口径。

视角顺序：SfM 的 `names` 已实测与 `images/` 目录自然序一致（只有 case14 缺一帧），
用 `--images` 传目录可强制校验；不一致直接报错而不是悄悄错位——错位的表现是 PSNR 掉到
十几 dB，看着像"位姿质量差"，实际是喂错了视角。

    python 11a_convert_sfm_cameras.py \
        --npz   .../case1_nopose_recentered/colmap_sfm_results/cameras.npz \
        --images .../case1_nopose_recentered/images \
        --out   .../case1_nopose_recentered/finesplat/case1_sfm_cameras.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def _natural_key(name: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _list_images(directory: str) -> list[str]:
    names = [n for n in os.listdir(directory) if n.lower().endswith(_IMAGE_EXTS)]
    return sorted(names, key=_natural_key)


def convert(npz_path: str, images_dir: str | None, normalize: bool,
            allow_partial: bool = False) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    for key in ("names", "c2w", "intrinsics"):
        if key not in d.files:
            sys.exit(f"❌ {npz_path} 缺字段 {key!r}（有：{', '.join(d.files)}）")

    names = [str(n) for n in d["names"]]
    c2w = np.asarray(d["c2w"], dtype=np.float64)
    K = np.asarray(d["intrinsics"], dtype=np.float64)
    if c2w.shape[1:] != (4, 4) or K.shape[1:] != (3, 3):
        sys.exit(f"❌ c2w/K 形状异常：{c2w.shape} / {K.shape}")

    conv = str(d["convention"]) if "convention" in d.files else "?"
    if "opencv" not in conv.lower():
        sys.exit(f"❌ convention 不是 OpenCV，不敢直接搬：{conv!r}")

    # 刚体性自检：SfM 位姿应当是 det(R)=1 的正交阵
    R = c2w[:, :3, :3]
    det = np.linalg.det(R)
    orth = np.abs(np.einsum("nij,nkj->nik", R, R) - np.eye(3)[None]).max()
    if np.abs(det - 1.0).max() > 1e-3 or orth > 1e-3:
        sys.exit(f"❌ 旋转不是 SO(3)：det 偏差 {np.abs(det - 1).max():.2e}，正交偏差 {orth:.2e}")

    # 与 images/ 目录对齐（顺序 + 帧数）
    n_img = None
    if images_dir:
        files = _list_images(images_dir)
        n_img = len(files)
        if names != files:
            missing_in_dir = [n for n in names if n not in set(files)]
            if missing_in_dir:
                sys.exit(f"❌ SfM 的 {len(missing_in_dir)} 个视角不在 {images_dir} 里，"
                         f"例：{missing_in_dir[:3]}")
            # names 是 files 的子集（注册不全）：保持 files 的自然序，只保留已注册的
            order = [files.index(n) for n in names]
            if order != sorted(order):
                sys.exit(f"❌ SfM 视角顺序与目录自然序不一致：{order}")
            if n_img != len(names):
                if not allow_partial:
                    sys.exit(
                        f"❌ SfM 只注册 {len(names)}/{n_img} 帧。FineSplat 的 PosedDataset "
                        "要求相机数与图片数严格相等；要么 --allow-partial 生成子集清单，"
                        "要么用 SfM 目录自己的 images 子集另建一个 case。"
                    )
                print(f"⚠️ SfM 只注册 {len(names)}/{n_img} 帧，按 --allow-partial 生成"
                      f"仅含这 {len(names)} 帧的清单（调用方需保证图片目录同步裁剪）")

    intr = np.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], axis=1)  # fx,fy,cx,cy

    scale = 1.0
    if normalize:
        scale = float(np.abs(c2w[:, :3, 3]).max())
        if scale <= 0:
            sys.exit("❌ 相机中心全在原点，无法归一化")
        c2w = c2w.copy()
        c2w[:, :3, 3] /= scale

    # image_size：内参对应的基准边长。COLMAP 用原图（这批是 704²），若给了目录就按实际尺寸覆盖
    image_size = 704
    if images_dir:
        try:
            from PIL import Image
            with Image.open(os.path.join(images_dir, _list_images(images_dir)[0])) as im:
                w, h = im.size
            if w != h:
                sys.exit(f"❌ 只支持方图（当前 {w}×{h}）")
            image_size = w
        except ImportError:
            pass

    dots = [float(np.dot(c2w[i, :3, 2], c2w[i, :3, 3] / (np.linalg.norm(c2w[i, :3, 3]) + 1e-12)))
            for i in range(len(c2w))]
    block = {"c2w": c2w.tolist(), "fxfycxcy": intr.tolist()}
    return {
        "image_size": image_size,
        "note": "COLMAP SfM cameras (already OpenCV); no axis flip applied",
        "source": os.path.abspath(npz_path),
        "convention": conv,
        "scale_applied": scale,
        "facing_dot": dots,
        "registered": len(names),
        "total_images": n_img,
        "names": names,
        "context": block,
        "target": {"c2w": [row[:] for row in block["c2w"]],
                   "fxfycxcy": [row[:] for row in block["fxfycxcy"]]},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True, help="colmap_sfm_results/cameras.npz")
    p.add_argument("--out", required=True, help="输出的 FineSplat cameras.json")
    p.add_argument("--images", default="", help="图片目录，用于校验顺序与帧数")
    p.add_argument("--normalize", action="store_true",
                   help="把 max|C| 归一到 1（PosedDataset 自己会做官方归一，通常不需要）")
    p.add_argument("--allow-partial", action="store_true",
                   help="SfM 注册不全时仍输出（调用方需同步裁剪图片目录）")
    args = p.parse_args()

    out = convert(args.npz, args.images or None, args.normalize, args.allow_partial)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    c = np.asarray(out["context"]["c2w"])
    d = np.asarray(out["facing_dot"])
    print(f"✅ {out['registered']}/{out['total_images'] or out['registered']} 帧 → {args.out}")
    print(f"   基准边长 {out['image_size']}，fx={out['context']['fxfycxcy'][0][0]:.2f} "
          f"fy={out['context']['fxfycxcy'][0][1]:.2f} "
          f"cx={out['context']['fxfycxcy'][0][2]:.2f} cy={out['context']['fxfycxcy'][0][3]:.2f}")
    print(f"   尺度 s={out['scale_applied']:.6f} → max|C|={np.abs(c[:, :3, 3]).max():.6f}，"
          f"|C| {np.linalg.norm(c[:, :3, 3], axis=1).min():.3f}～"
          f"{np.linalg.norm(c[:, :3, 3], axis=1).max():.3f}")
    print(f"   朝向 dot(R[:,2], C/|C|) = {d.min():+.3f}～{d.max():+.3f}"
          f"（SfM 世界原点任意，此值仅作记录，不作断言）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""把 stage1_views.json 用例转成 43/72/82 与 B000 都能直接读取的评测目录。

2026-12-30 对「前馈式测试物体/人像用例数据」核对的特殊口径：
  - 图片为 720x960，K704 已对应 cover-resize + 中心裁 704²；
    这批导出中 K704[3] 固定为 0，是平方裁图的占位值，cy 必须回退为 cx。
  - 这批 stage1_views.json 的 w2c 与其 c2w 不互逆（520 个视角中 519 个不一致）；
    c2w 的朝向自检与实测 PSNR 均支持 c2w，w2c 统一改为 inv(c2w)。

输出与 43/72/82 的 CAT 目录约定一致：
  <out>/<split>/<case_id>_nopose_recentered/
    images/view_00.png ... view_09.png
    cameras_mvp.json        # 43/72/82 使用的 w2c + K704
    b000_cameras.json       # B000 run_video_to_3dgs.py 使用的 c2w + K704
    case_meta.json          # 原始目录、原图名、校验与修正记录
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def crop_cover_square(img: Image.Image, size: int = 704) -> Image.Image:
    """复刻 2Xplat _resize_to_cover + _center_square_crop，避免退化到 JPEG 二次压缩。"""
    w, h = img.size
    scale = max(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x0, y0 = (nw - size) // 2, (nh - size) // 2
    return img.crop((x0, y0, x0 + size, y0 + size))


def _parse_k704(raw: list[float]) -> tuple[float, float, float, float, bool]:
    if len(raw) not in (4, 9):
        raise ValueError(f"K704 应为 4/9 元素，实际 {len(raw)}")
    if len(raw) == 9:
        vals = [float(raw[0]), float(raw[4]), float(raw[2]), float(raw[5])]
    else:
        vals = [float(x) for x in raw]
    fx, fy, cx, cy = vals
    fixed = False
    # 这批导出把中心裁图的 cy 写成 0；cx≈352 才是平方图的中心。
    if not np.isfinite(cy) or cy <= 1.0:
        cy = cx
        fixed = True
    return fx, fy, cx, cy, fixed


def convert_split(src_root: Path, dst_split: Path) -> list[dict]:
    dirs = sorted(p for p in src_root.iterdir() if p.is_dir())
    if not dirs:
        raise RuntimeError(f"{src_root} 下没有用例目录")

    records: list[dict] = []
    for idx, src in enumerate(dirs, 1):
        case_id = f"case{idx:03d}"
        case_name = f"{case_id}_nopose_recentered"
        case_dir = dst_split / case_name
        img_dir = case_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        views_path = src / "stage1_views.json"
        if not views_path.is_file():
            raise FileNotFoundError(f"缺 stage1_views.json: {src}")
        with views_path.open(encoding="utf-8") as f:
            views = json.load(f).get("views", [])
        if len(views) != 10:
            raise ValueError(f"{src}: 期望 10 个视角，实际 {len(views)}")

        frames = []
        c2w_list = []
        intr_list = []
        src_names = []
        w2c_errs = []
        cy_fixed_n = 0
        facing_dots = []
        for i, v in enumerate(views):
            src_img = src / "images" / v["img"]
            if not src_img.is_file():
                raise FileNotFoundError(f"缺输入图: {src_img}")
            out_name = f"view_{i:02d}.png"
            with Image.open(src_img) as im:
                crop_cover_square(im.convert("RGB"), 704).save(img_dir / out_name)

            c2w = np.asarray(v["c2w"], dtype=np.float64).reshape(4, 4)
            given_w2c = np.asarray(v["w2c"], dtype=np.float64).reshape(4, 4)
            if not np.isfinite(c2w).all():
                raise ValueError(f"{src} view {i}: c2w 含非有限值")
            det = float(np.linalg.det(c2w[:3, :3]))
            if abs(det - 1.0) > 1e-3:
                raise ValueError(f"{src} view {i}: c2w 旋转 det={det}")
            w2c = np.linalg.inv(c2w)
            w2c_errs.append(float(np.abs(w2c - given_w2c).max()))

            center = c2w[:3, 3]
            norm_c = float(np.linalg.norm(center))
            if norm_c > 1e-8:
                facing_dots.append(float(np.dot(c2w[:3, 2], center / norm_c)))

            fx, fy, cx, cy, fixed = _parse_k704(v["K704"])
            cy_fixed_n += int(fixed)
            frames.append({
                "file_path": f"images/{out_name}",
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "h": 704, "w": 704,
                "w2c": w2c.tolist(),
            })
            c2w_list.append(c2w.tolist())
            intr_list.append([fx, fy, cx, cy])
            src_names.append(v["img"])

        # 不把 dot(R[:,2], C/|C|) 当作硬校验：旧 v2 的相机绕物体居中时可作启发式，
        # 这批人像含小弧段/长焦采集，平均相机位置不等于物体中心，+z 可以背离原点而仍指向物体。
        # 真正的一致性检查是 c2w 为 SO(3)，以及 w2c 由 inv(c2w) 生成。

        with (case_dir / "cameras_mvp.json").open("w", encoding="utf-8", newline="\n") as f:
            json.dump({
                "scene_name": case_name,
                "note": "stage1_views converted by 83_prepare_feedforward_dataset.py; "
                        "c2w authoritative, w2c=inv(c2w), K704 cy fallback=cx",
                "frames": frames,
            }, f, ensure_ascii=False, indent=2)

        with (case_dir / "b000_cameras.json").open("w", encoding="utf-8", newline="\n") as f:
            json.dump({
                "c2w": c2w_list,
                "intrinsics": intr_list,
                "imageWidth": 704,
                "imageHeight": 704,
            }, f, ensure_ascii=False, indent=2)

        flags = []
        if "不可用" in src.name or "可删除" in src.name:
            flags.append("source_marked_unusable")
        if "不作为正式用例" in src.name:
            flags.append("source_not_formal")
        meta = {
            "case_id": case_id,
            "case_name": case_name,
            "source_dir": str(src),
            "source_images": src_names,
            "n_views": len(views),
            "image_size": [704, 704],
            "k704_cy_fallback_count": cy_fixed_n,
            "given_w2c_max_abs_diff": max(w2c_errs) if w2c_errs else 0.0,
            "w2c_source": "inverse(c2w)",
            "facing_dot_min": min(facing_dots) if facing_dots else None,
            "facing_dot_max": max(facing_dots) if facing_dots else None,
            "origin_facing_bad_count": sum(1 for x in facing_dots if x > -0.2),
            "flags": flags,
        }
        with (case_dir / "case_meta.json").open("w", encoding="utf-8", newline="\n") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        records.append({
            "split": dst_split.name,
            "case_id": case_id,
            "case_name": case_name,
            "source_name": src.name,
            "source_dir": str(src),
            "out_dir": str(case_dir),
            "n_views": len(views),
            "cy_fallback_count": cy_fixed_n,
            "w2c_override": max(w2c_errs) > 1e-4 if w2c_errs else False,
            "w2c_max_abs_diff": max(w2c_errs) if w2c_errs else 0.0,
            "origin_facing_bad_count": sum(1 for x in facing_dots if x > -0.2),
            "flags": flags,
        })
        print(f"✅ [{dst_split.name}] {case_id} ← {src.name} | "
              f"w2c_override={records[-1]['w2c_override']} cy_fixed={cy_fixed_n}")
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-root", required=True, type=Path)
    ap.add_argument("--portrait-root", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    all_records = []
    for split, src in (("object", args.object_root), ("portrait", args.portrait_root)):
        if not src.is_dir():
            sys.exit(f"❌ 缺数据根: {src}")
        all_records.extend(convert_split(src, args.out_root / split))

    manifest = {
        "generator": "hisilicon_bench/83_prepare_feedforward_dataset.py",
        "prepared_root": str(args.out_root),
        "splits": {
            "object": sum(1 for x in all_records if x["split"] == "object"),
            "portrait": sum(1 for x in all_records if x["split"] == "portrait"),
        },
        "cases": all_records,
    }
    with (args.out_root / "manifest.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n🎉 准备完成：object={manifest['splits']['object']} "
          f"portrait={manifest['splits']['portrait']} → {args.out_root}")
    print(f"   manifest: {args.out_root / 'manifest.json'}")
    print(f"   总视角: {sum(x['n_views'] for x in all_records)}")


if __name__ == "__main__":
    main()

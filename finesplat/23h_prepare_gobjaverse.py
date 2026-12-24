# 23h_prepare_gobjaverse.py — G-Objaverse Human-Shape（H100）→ E6-2 训练契约（含背景合成）。
#
# 输入（DATASETS.md §6d）：<src>/<分片>/<id>/<id>/campos_512_v4/<00–39>/
#   NNNNN.png（512² RGBA）、NNNNN_nd.exr（4 通道：ch0–2 法线，ch3 = z 深度，背景 0）、NNNNN.json（Blender 相机）
#
# 输出（与 81 号同契约）：
#   <out>/<id>/opencv_cameras.json        frames: file_path / depth_path / w,h / fx,fy,cx,cy / w2c / bg_path
#   <out>/<id>/images/<view>.jpg          合成背景后的 RGB（512²，JPEG q95）
#   <out>/<id>/depth/frame.<view>.npy     float16 射线距离，规范化单位；无效 = 0
#   <out>/lists/train.txt、<out>/split_report.csv
#
# 口径（E6-2 §1.4 ⑧）：
#   · 相机 Blender→OpenCV：R_c2w 列 = [x, −y, −z]，t = origin；fx = fy = 256 / tan(x_fov/2)，cx = cy = 256。
#     对拍：bbox 中心 (0,0,0) 投影应落在图像中心附近，偏差 > 8 px 记 WARN 并写进报告。
#   · 深度 ch3 是 Blender Z pass（沿光轴 z）→ 射线距离；valid = alpha>0 & depth>0；深度跳变远侧腐蚀 n px。
#   · 背景（2026-12-23 峰哥定）：转换时从 DL3DV 随机抽帧，cover-resize 到 512²，按 alpha 合成，json 记 bg_path。
#   · 尺度是规范化的（物体包围盒 ≈1、相机距离 ≈1.7），非米制；E6 基线相对损失可直接用。
#   · 读 EXR：cv2 需 OPENCV_IO_ENABLE_OPENEXR=1，本脚本在 import cv2 前设置。
#
# 用法（H100 登录节点先对拍，全量用 CPU 作业）：
#   python finesplat/23h_prepare_gobjaverse.py --src /data/sata/00950754/datasets/gobjaverse/data \
#       --out /data/sata/00950754/datasets/gobjaverse_fs \
#       --bg-glob '/data/sata/00950754/dl3dv/dl3dv_960_fs/train/*/images_8/*.jpg' --limit 3
#   可选：--shards <逗号分隔分片>  --erode-px 1  --bg-count 2000  --seed 777
#   断点续跑：--skip-existing —— <out>/<id>/opencv_cameras.json 已存在的物体不再转换（它是每个物体最后写出的文件，
#   存在即完整），但仍计入清单与报告（reason=existing）。进程被杀后用同一命令加该选项重跑即可只补剩余物体。
from __future__ import annotations

import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # 必须在 import cv2 之前

import argparse
import csv
import glob
import json
import math
import random
import sys
import time

import cv2
import numpy as np

from importlib import util as _ilu

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = _ilu.spec_from_file_location("_p23g", os.path.join(_HERE, "23g_prepare_blendedmvs.py"))
_p23g = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_p23g)
z_to_ray, erode_far_side = _p23g.z_to_ray, _p23g.erode_far_side


def cam_blender_to_cv(j: dict):
    """返回 w2c(4×4)、内参；并把 bbox 中心投到像素坐标供对拍。"""
    x, y, z = (np.array(j[k], dtype=np.float64) for k in ("x", "y", "z"))
    t = np.array(j["origin"], dtype=np.float64)
    R_c2w = np.stack([x, -y, -z], axis=1)        # OpenCV：右 = x，下 = −y，前 = −z
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = R_c2w, t
    w2c = np.linalg.inv(c2w)
    fx = fy = 256.0 / math.tan(float(j["x_fov"]) / 2.0)
    bbox = np.array(j["bbox"], dtype=np.float64)
    center = bbox.mean(axis=0)
    p = w2c @ np.append(center, 1.0)
    u = fx * p[0] / p[2] + 256.0
    v = fy * p[1] / p[2] + 256.0
    return w2c, fx, fy, (float(u), float(v))


def cover_resize(img, size=512):
    h, w = img.shape[:2]
    s = size / min(h, w)
    img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return img[top:top + size, left:left + size]


def convert_object(obj_view_dir: str, out_root: str, bg_paths, erode_px: int, rng, depth_size: int = 256) -> dict:
    oid = os.path.basename(os.path.dirname(os.path.dirname(obj_view_dir.rstrip("/"))))
    views = sorted(d for d in glob.glob(os.path.join(obj_view_dir, "*")) if os.path.isdir(d))
    if len(views) < 2:
        return {"object": oid, "status": "skip", "reason": f"视角不足({len(views)})", "frames": len(views)}
    od = os.path.join(out_root, oid)
    os.makedirs(os.path.join(od, "images"), exist_ok=True)
    os.makedirs(os.path.join(od, "depth"), exist_ok=True)
    frames, vfr, p50, warns = [], [], [], []
    for vd in views:
        vid = os.path.basename(vd)
        try:
            j = json.load(open(os.path.join(vd, f"{vid}.json")))
            w2c, fx, fy, (u, v) = cam_blender_to_cv(j)
            nd = cv2.imread(os.path.join(vd, f"{vid}_nd.exr"), cv2.IMREAD_UNCHANGED)
            rgba = cv2.imread(os.path.join(vd, f"{vid}.png"), cv2.IMREAD_UNCHANGED)
            if nd is None or rgba is None:
                raise RuntimeError("EXR 或 PNG 读取失败（检查 OPENCV_IO_ENABLE_OPENEXR）")
            if nd.ndim != 3 or nd.shape[2] < 4:
                raise RuntimeError(f"_nd.exr 通道数 {nd.shape}")
            if abs(u - 256) > 8 or abs(v - 256) > 8:
                warns.append(f"{vid}: bbox 中心投影 ({u:.0f},{v:.0f}) 偏离图像中心")
            z = nd[..., 3].astype(np.float32)
            alpha = rgba[..., 3].astype(np.float32) / 255.0
            z[~np.isfinite(z)] = 0.0
            z[(z <= 0) | (alpha <= 0)] = 0.0
            z = erode_far_side(z, erode_px)
            ray = z_to_ray(z, fx, fy, 256.0, 256.0)
            ray[ray <= 0] = 0.0
            if depth_size != 512:
                # 写入量是转换瓶颈（共享盘写回节流）：深度按 NEAREST 缩到 depth_size 存盘。
                # 加载器按 npy 自身形状 cover-resize 到训练分辨率，不要求与图像同尺寸。
                ray = cv2.resize(ray, (depth_size, depth_size), interpolation=cv2.INTER_NEAREST)
            npy = os.path.join(od, "depth", f"frame.{int(vid):08d}.npy")
            np.save(npy, ray.astype(np.float16))
            bg_path = rng.choice(bg_paths)
            bg = cv2.imread(bg_path, cv2.IMREAD_COLOR)
            if bg is None:
                raise RuntimeError(f"背景读取失败 {bg_path}")
            bg = cover_resize(bg)
            # cv2 读写的都是 BGR，前景与背景保持同一通道顺序直接合成
            fg = rgba[..., :3].astype(np.float32)
            a = alpha[..., None]
            comp = fg * a + bg.astype(np.float32) * (1.0 - a)
            img_out = os.path.join(od, "images", f"{vid}.jpg")
            cv2.imwrite(img_out, np.clip(comp, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
            vv = ray[ray > 0]
            vfr.append(float((ray > 0).mean()))
            if vv.size:
                p50.append(float(np.median(vv)))
            frames.append({
                "file_path": os.path.abspath(img_out), "depth_path": os.path.abspath(npy),
                "w": 512, "h": 512, "fx": float(fx), "fy": float(fy), "cx": 256.0, "cy": 256.0,
                "w2c": w2c.tolist(), "bg_path": os.path.abspath(bg_path),
            })
        except Exception as e:  # noqa: BLE001 — 单视角失败记录，继续
            warns.append(f"{vid}: {type(e).__name__}: {e}")
    if len(frames) < 2:
        return {"object": oid, "status": "skip", "reason": "可用视角不足", "frames": len(frames), "warn": "; ".join(warns)[:300]}
    with open(os.path.join(od, "opencv_cameras.json"), "w", encoding="utf-8") as f:
        # 加载器读 data_json["scene_name"]（与 81 号契约一致；此前写成 "scene" 会在首样本 KeyError）。
        json.dump({"scene_name": oid, "frames": frames}, f, indent=1)
    return {"object": oid, "status": "ok" if not warns else "warn", "frames": len(frames),
            "valid_frac": float(np.mean(vfr)), "depth_p50": float(np.median(p50)) if p50 else float("nan"),
            "warn": "; ".join(warns)[:300]}


def main() -> int:
    ap = argparse.ArgumentParser(description="G-Objaverse Human-Shape → E6-2 训练契约（含背景合成）")
    ap.add_argument("--src", required=True, help="gobjaverse/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bg-glob", default="", help="背景帧 glob（小范围用；全盘 glob 在 HDD 上很慢）")
    ap.add_argument("--bg-root", default="", help="DL3DV train 根目录（推荐）：按场景目录抽样，每场景取 images_4 的第一帧")
    ap.add_argument("--bg-count", type=int, default=2000, help="从 glob 结果里随机抽多少帧作背景池")
    ap.add_argument("--limit", type=int, default=0, help="每个分片只取前 N 个物体（0 = 全量）；配合 --shards 做小样")
    ap.add_argument("--shards", default="", help="逗号分隔的分片名")
    ap.add_argument("--erode-px", type=int, default=1)
    ap.add_argument("--depth-size", type=int, default=256, help="深度 npy 边长（512 = 原生；256 写入量降至 1/4）")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--skip-existing", action="store_true", help="跳过 <out>/<id>/opencv_cameras.json 已存在的物体（断点续跑）")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if a.bg_root:
        scene_dirs = sorted(d for d in glob.glob(os.path.join(a.bg_root, "*", "")))
        rng.shuffle(scene_dirs)
        bg_all = []
        for sd in scene_dirs:
            first = sorted(glob.glob(os.path.join(sd, "images_4", "*.png")))[:1]
            if first:
                bg_all.append(first[0])
            if len(bg_all) >= a.bg_count:
                break
    else:
        bg_all = sorted(glob.glob(a.bg_glob, recursive=True))
    if not bg_all:
        sys.exit(f"❌ 背景池为空: {a.bg_root or a.bg_glob}")
    bg_pool = rng.sample(bg_all, min(a.bg_count, len(bg_all)))
    shards = sorted(glob.glob(os.path.join(a.src, "*", "")))
    if a.shards:
        want = set(a.shards.split(","))
        shards = [s for s in shards if os.path.basename(s.rstrip("/")) in want]
    objs = []
    for sh in shards:
        found = sorted(glob.glob(os.path.join(sh, "*", "*", "campos_512_v4")))
        objs.extend(found[: a.limit] if a.limit else found)
    os.makedirs(os.path.join(a.out, "lists"), exist_ok=True)
    print(f"🚀 [23h] G-Objaverse → {a.out}  分片 {len(shards)}  物体 {len(objs)}  背景池 {len(bg_pool)}  腐蚀 {a.erode_px} px")
    rows, ok_list, t0 = [], [], time.time()

    def progress(i: int) -> None:
        if i % 100 == 0 or i == len(objs):
            print(f"  [{i}/{len(objs)}] ok={sum(x['status']=='ok' for x in rows)} warn={sum(x['status']=='warn' for x in rows)} "
                  f"skip={sum(x['status']=='skip' for x in rows)} fail={sum(x['status']=='fail' for x in rows)}  {time.time()-t0:.0f}s")

    for i, o in enumerate(objs, 1):
        oid = os.path.basename(os.path.dirname(os.path.dirname(o)))
        existing = os.path.join(a.out, oid, "opencv_cameras.json")
        if a.skip_existing and os.path.isfile(existing):
            try:
                with open(existing, encoding="utf-8") as f:
                    nfr = len(json.load(f)["frames"])
            except Exception:  # noqa: BLE001
                nfr = -1
            rows.append({"object": oid, "status": "ok", "frames": nfr, "reason": "existing"})
            ok_list.append(os.path.abspath(existing))
            progress(i)
            continue
        try:
            r = convert_object(o, a.out, bg_pool, a.erode_px, rng, a.depth_size)
        except Exception as e:  # noqa: BLE001
            r = {"object": os.path.basename(os.path.dirname(os.path.dirname(o))), "status": "fail", "reason": f"{type(e).__name__}: {e}"}
        rows.append(r)
        if r["status"] in ("ok", "warn"):
            ok_list.append(os.path.abspath(os.path.join(a.out, r["object"], "opencv_cameras.json")))
        progress(i)
    with open(os.path.join(a.out, "lists", "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(ok_list) + ("\n" if ok_list else ""))
    keys = ["object", "status", "frames", "valid_frac", "depth_p50", "reason", "warn"]
    with open(os.path.join(a.out, "split_report.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"✅ 清单 {len(ok_list)} 物体 → {a.out}/lists/train.txt")
    n_warn = sum(x["status"] == "warn" for x in rows)
    if n_warn:
        print(f"⚠️ {n_warn} 个物体有告警（相机对拍偏差或单视角失败），见 split_report.csv 的 warn 列")
    print("🎉 [23h] Done." if ok_list else "❌ [23h] 没有成功物体")
    return 0 if ok_list else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# 23g_prepare_blendedmvs.py — BlendedMVS（plus）→ E6-2 训练契约（opencv_cameras.json + 射线距离 npy）。
#
# 输入（H100，DATASETS.md §6c）：<src>/<scene>/{blended_images/NNNNNNNN.jpg, rendered_depth_maps/NNNNNNNN.pfm,
#   cams/NNNNNNNN_cam.txt}。`_masked.jpg` 变体不用。
# 输出（与 81 号 Hypersim 产物同契约，加载器与 12d 不改）：
#   <out>/<scene>/opencv_cameras.json       frames: file_path(源 jpg 绝对路径，不复制)/w/h/fx/fy/cx/cy/w2c/depth_path
#   <out>/<scene>/depth/frame.NNNNNNNN.npy  float16，射线距离，场景单位；无效像素 = 0
#   <out>/lists/train.txt                   每行一个 json 绝对路径（92 号 --part 直接用）
#   <out>/split_report.csv                  每场景：帧数、有效像素占比、深度 p50/p95、基线、d_n 估算
#
# 口径（E6-2 §1.4 ⑦）：
#   · 深度是 MVS 网格渲染的 z 深度，与相机同一场景坐标系但非米制（各场景 SfM 任意尺度）。
#     不做中位数/MAD 重标：深度与位姿同乘常数，d_n = 深度/输入基线 不变，E6 的基线相对损失自动约掉。
#   · z → 射线距离：dist = z·sqrt(1 + x² + y²)，x=(u−cx)/fx，y=(v−cy)/fy。
#   · 相机 txt 含 extrinsic / intrinsic 标签行：取前 3 个「3 数行」为 K，前 3 个「4 数行」为 world→cam 外参。
#   · valid = depth>0 & finite；深度跳变处只把远侧（背景侧）腐蚀 n px（默认 1），近侧保留（E6 §11.2）。
#   · 图像直接引用源路径（104 GB 不复制）。
#
# 用法（H100 登录节点，CPU）：
#   python finesplat/23g_prepare_blendedmvs.py --src /data/sata/00950754/datasets/blendedmvs/data/plus \
#       --out /data/sata/00950754/datasets/blendedmvs_fs --limit 3      # 先转 3 个场景对拍
#   python finesplat/23g_prepare_blendedmvs.py --src ... --out ...      # 全量
#   可选：--erode-px 1  --seed 777  --scenes <逗号分隔场景 id>
# 转完：82 号（--out 指向本输出）+ 01g（清单 depth_path 抽查）。
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
import time

import numpy as np


def read_pfm(path: str) -> np.ndarray:
    """PFM float32：头 Pf / 宽高 / scale（负 = 小端），数据自底向上存储，需 flipud。"""
    with open(path, "rb") as f:
        tag = f.readline().strip()
        if tag not in (b"Pf", b"PF"):
            sys.exit(f"❌ 不是 PFM: {path} (tag={tag!r})")
        w, h = (int(x) for x in f.readline().split())
        scale = float(f.readline().strip())
        data = np.frombuffer(f.read(), dtype="<f4" if scale < 0 else ">f4")
    if data.size != w * h * (3 if tag == b"PF" else 1):
        sys.exit(f"❌ PFM 大小不符: {path}")
    img = data.reshape(h, w) if tag == b"Pf" else data.reshape(h, w, 3)[..., 0]
    return np.flipud(img.copy()).astype(np.float32)


def read_cam(path: str):
    """返回 K(3×3) 与 world→cam 的 4×4 w2c，跳过 extrinsic/intrinsic 标签行。"""
    rows = [[float(x) for x in line.split()] for line in open(path, encoding="utf-8")
            if line.strip() and line.strip()[0] in "-0123456789"]
    k_rows = [r for r in rows if len(r) == 3][:3]
    m_rows = [r for r in rows if len(r) == 4][:3]
    if len(k_rows) != 3 or len(m_rows) != 3:
        sys.exit(f"❌ 相机文件解析失败: {path}")
    w2c = np.eye(4)
    w2c[:3, :] = np.array(m_rows, dtype=np.float64)
    return np.array(k_rows, dtype=np.float64), w2c


def z_to_ray(z: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """沿光轴的 z 深度 → 射线距离（逐像素向量化）。"""
    h, w = z.shape
    x = (np.arange(w, dtype=np.float32)[None, :] - cx) / fx
    y = (np.arange(h, dtype=np.float32)[:, None] - cy) / fy
    return (z * np.sqrt(1.0 + x * x + y * y)).astype(np.float32)


def erode_far_side(d: np.ndarray, n: int) -> np.ndarray:
    """深度跳变处只把远侧置 0（跳变 = 相邻像素相对差 > 5%），远侧再向背景扩 n−1 px；近侧一律保留。"""
    valid = (d > 0) & np.isfinite(d)
    far = np.zeros_like(valid)
    thr = 0.05
    # 纵向
    a = np.diff(d, axis=0)
    m = np.minimum(d[:-1, :], d[1:, :])
    jump = (np.abs(a) > thr * np.maximum(m, 1e-6)) & valid[:-1, :] & valid[1:, :]
    far[:-1, :] |= jump & (a < 0)   # 上一行更远
    far[1:, :] |= jump & (a > 0)    # 下一行更远
    # 横向
    a = np.diff(d, axis=1)
    m = np.minimum(d[:, :-1], d[:, 1:])
    jump = (np.abs(a) > thr * np.maximum(m, 1e-6)) & valid[:, :-1] & valid[:, 1:]
    far[:, :-1] |= jump & (a < 0)
    far[:, 1:] |= jump & (a > 0)
    for _ in range(max(0, n - 1)):
        far = far | np.roll(far, 1, 0) | np.roll(far, -1, 0) | np.roll(far, 1, 1) | np.roll(far, -1, 1)
    out = d.copy()
    out[far] = 0.0
    return out


def convert_scene(scene_dir: str, out_root: str, erode_px: int) -> dict:
    sid = os.path.basename(scene_dir.rstrip("/"))
    img_dir, dep_dir, cam_dir = (os.path.join(scene_dir, x) for x in ("blended_images", "rendered_depth_maps", "cams"))
    ids_img = {os.path.basename(p).split(".")[0] for p in glob.glob(os.path.join(img_dir, "*.jpg"))
               if not p.endswith("_masked.jpg")}
    ids_dep = {os.path.basename(p).split(".")[0] for p in glob.glob(os.path.join(dep_dir, "*.pfm"))}
    ids_cam = {os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(cam_dir, "*_cam.txt"))}
    ids = sorted(ids_img & ids_dep & ids_cam)
    if len(ids) < 2:
        return {"scene": sid, "status": "skip", "reason": f"三件套对不齐，可用帧 {len(ids)}", "frames": len(ids)}
    od = os.path.join(out_root, sid)
    dd = os.path.join(od, "depth")
    os.makedirs(dd, exist_ok=True)
    frames, vfr, p50, p95, centers = [], [], [], [], []
    for fid in ids:
        K, w2c = read_cam(os.path.join(cam_dir, f"{fid}_cam.txt"))
        fx, fy, cx, cy = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        d = read_pfm(os.path.join(dep_dir, f"{fid}.pfm"))
        d[~np.isfinite(d)] = 0.0
        d[d <= 0] = 0.0
        d = erode_far_side(d, erode_px)
        ray = z_to_ray(d, fx, fy, cx, cy)
        ray[ray <= 0] = 0.0
        npy = os.path.join(dd, f"frame.{int(fid):08d}.npy")
        np.save(npy, ray.astype(np.float16))
        v = ray[ray > 0]
        vfr.append(float((ray > 0).mean()))
        if v.size:
            p50.append(float(np.median(v)))
            p95.append(float(np.percentile(v, 95)))
        centers.append(-w2c[:3, :3].T @ w2c[:3, 3])
        frames.append({
            "file_path": os.path.abspath(os.path.join(img_dir, f"{fid}.jpg")),
            "depth_path": os.path.abspath(npy),
            "w": int(d.shape[1]), "h": int(d.shape[0]),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "w2c": w2c.tolist(),
        })
    with open(os.path.join(od, "opencv_cameras.json"), "w", encoding="utf-8") as f:
        # 加载器读 data_json["scene_name"]（与 81 号契约一致；此前写成 "scene" 会在首样本 KeyError）。
        # frame_window_mode=random：无序视角场景级开关，2Xplat 补丁 [exp448-random-view] 读取。
        json.dump({"scene_name": sid, "frame_window_mode": "random", "frames": frames}, f, indent=1)
    C = np.array(centers)
    # d_n 粗估：深度中位 / 全帧两两最大距离。82 号按真实 10 输入窗口重算为准。
    baseline = float(np.max(np.linalg.norm(C[:, None] - C[None], axis=-1))) if len(C) > 1 else float("nan")
    return {"scene": sid, "status": "ok", "frames": len(frames),
            "valid_frac": float(np.mean(vfr)), "depth_p50": float(np.median(p50)) if p50 else float("nan"),
            "depth_p95": float(np.median(p95)) if p95 else float("nan"), "baseline_max": baseline,
            "d_n_est": float(np.median(p50) / baseline) if p50 and baseline > 0 else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser(description="BlendedMVS → E6-2 训练契约")
    ap.add_argument("--src", required=True, help="blendedmvs/data/plus")
    ap.add_argument("--out", required=True, help="输出根目录")
    ap.add_argument("--limit", type=int, default=0, help="只转前 N 个场景（0 = 全量）")
    ap.add_argument("--scenes", default="", help="逗号分隔的场景 id，优先于 --limit")
    ap.add_argument("--erode-px", type=int, default=1)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    if not os.path.isdir(a.src):
        sys.exit(f"❌ --src 不存在: {a.src}")
    scenes = sorted(glob.glob(os.path.join(a.src, "*", "")))
    if a.scenes:
        want = set(a.scenes.split(","))
        scenes = [s for s in scenes if os.path.basename(s.rstrip("/")) in want]
    elif a.limit:
        scenes = scenes[: a.limit]
    os.makedirs(os.path.join(a.out, "lists"), exist_ok=True)
    print(f"🚀 [23g] BlendedMVS → {a.out}  场景 {len(scenes)}  腐蚀 {a.erode_px} px")
    rows, ok_list, t0 = [], [], time.time()
    for i, s in enumerate(scenes, 1):
        try:
            r = convert_scene(s, a.out, a.erode_px)
        except Exception as e:  # noqa: BLE001 — 单场景失败记录后继续
            r = {"scene": os.path.basename(s.rstrip("/")), "status": "fail", "reason": f"{type(e).__name__}: {e}"}
        rows.append(r)
        if r["status"] == "ok":
            ok_list.append(os.path.abspath(os.path.join(a.out, r["scene"], "opencv_cameras.json")))
        if i % 50 == 0 or i == len(scenes):
            print(f"  [{i}/{len(scenes)}] ok={sum(x['status']=='ok' for x in rows)} "
                  f"skip={sum(x['status']=='skip' for x in rows)} fail={sum(x['status']=='fail' for x in rows)}  "
                  f"{time.time()-t0:.0f}s")
    with open(os.path.join(a.out, "lists", "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(ok_list) + ("\n" if ok_list else ""))
    keys = ["scene", "status", "frames", "valid_frac", "depth_p50", "depth_p95", "baseline_max", "d_n_est", "reason"]
    with open(os.path.join(a.out, "split_report.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    dn = np.array([r["d_n_est"] for r in rows if r["status"] == "ok" and math.isfinite(r.get("d_n_est", float("nan")))])
    print(f"✅ 清单 {len(ok_list)} 场景 → {a.out}/lists/train.txt")
    if dn.size:
        print(f"   d_n 粗估 med {np.median(dn):.2f}，<1 占比 {float((dn < 1).mean()):.2f}（82 号按真实窗口重算为准）")
    n_fail = sum(x["status"] == "fail" for x in rows)
    print("🎉 [23g] Done." if n_fail == 0 else f"⚠️ [23g] 完成，{n_fail} 个场景失败，见 split_report.csv")
    return 0 if ok_list else 1


if __name__ == "__main__":
    sys.exit(main())

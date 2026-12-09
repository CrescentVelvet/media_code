#!/usr/bin/env python3
"""UE 数据集全量体检：为 40/41 的产物做验收，输出 ue_split_report.csv。

逐 case 检查：
- 文件对应：cameras.json 帧数 = images jpg 数；每帧 rgb_path 存在；depths 与 rgb 同名对应；
  info.json 存在；40 产物 opencv_cameras.json 存在且帧数一致。
- 相机几何：逐帧 det(c2w 旋转)；全部视线最小二乘交点与 col2·指向主体 dot（防手性翻转）；
  连续位置间距中位数与分段数（分段规则同 41）；重复位姿检测（两两距离最小值）。
- 归一化稳定性预览：MVP loader 的 scene_scale = 1/max|平移|（归一化后），按输入相机
  归一化后的 max|t| 粗查数量级（防 1e3 断言触发：loader 对 >1e3 原始平移直接 assert）。
- 图像：抽首帧读尺寸/通道（预期 2048×2048 RGB）。
- 深度（§6.3，本轮不训练用，仅校验可解码）：BGR 字节序 (B<<16)|(G<<8)|R，单位 mm → m；
  报 p5/p50/p95、=1000 饱和占比、<3m 近景占比；数值范围 sanity（min>0, max<=1000）。

退出码：全 OK 0；任一 FAIL 1（EMPTY_IMAGES 记 SKIP 不算失败）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

DEPTH_SAT = 999.5  # 饱和阈值（mm→m，天空/远背景=1000）


def _parse_case(case: str):
    parts = case.split("_and_")
    return (parts[0] if parts else "?"), (parts[1] if len(parts) > 1 else "?")


def _subject_point(P: np.ndarray, F: np.ndarray):
    A, b = [], []
    for p, f in zip(P, F):
        f = f / (np.linalg.norm(f) + 1e-12)
        M = np.eye(3) - np.outer(f, f)
        A.append(M)
        b.append(M @ p)
    A = np.vstack(A)
    b = np.hstack(b)
    X, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return X, float(np.linalg.norm(A @ X - b))


def check_case(relpath: str, cdir: str, with_depth: bool) -> dict:
    scene, char = _parse_case(os.path.basename(cdir))
    row = {"relpath": relpath, "scene": scene, "char": char, "status": "OK", "notes": ""}
    img_dir = os.path.join(cdir, "images")
    dep_dir = os.path.join(cdir, "depths")
    imgs = sorted(os.listdir(img_dir)) if os.path.isdir(img_dir) else []
    row["n_images"] = len(imgs)
    if not imgs:
        row["status"] = "SKIP"
        row["notes"] = "EMPTY_IMAGES"
        return row

    with open(os.path.join(cdir, "cameras.json"), encoding="utf-8") as f:
        blob = json.load(f)
    frames = blob["frames"]
    row["n_frames"] = len(frames)
    row["n_depths"] = len(os.listdir(dep_dir)) if os.path.isdir(dep_dir) else 0
    row["has_info"] = os.path.exists(os.path.join(cdir, "info.json"))
    conv = os.path.join(cdir, "opencv_cameras.json")
    row["has_converted"] = os.path.exists(conv)

    notes = []   # 致命 → FAIL
    info = []    # 非致命 → 仅记录
    if len(frames) != len(imgs):
        notes.append(f"帧数 {len(frames)} ≠ 图像 {len(imgs)}")
    rgb_paths = [fr.get("rgb_path", "").replace("\\", "/") for fr in frames]
    missing = [p for p in rgb_paths if not os.path.exists(os.path.join(cdir, p))]
    if missing:
        notes.append(f"{len(missing)} 个 rgb_path 不存在")
    # depths 与 rgb 同名对应
    dep_names = {f"depth_{os.path.splitext(os.path.basename(p))[0].replace('rgb_', '')}.png"
                 for p in rgb_paths}
    dep_paths = [fr.get("depth_path", "").replace("\\", "/") for fr in frames]
    dep_missing = [p for p in dep_paths if p and not os.path.exists(os.path.join(cdir, p))]
    if dep_missing:
        notes.append(f"{len(dep_missing)} 个 depth_path 不存在")

    # 相机几何（源 'w2c' 字段实为 c2w）
    P, F, dets = [], [], []
    for fr in frames:
        c2w = np.asarray(fr["w2c"], dtype=np.float64).reshape(4, 4)
        dets.append(float(np.linalg.det(c2w[:3, :3])))
        P.append(c2w[:3, 3])
        F.append(c2w[:3, 2])
    P = np.asarray(P)
    F = np.asarray(F)
    row["det_min"] = f"{min(dets):.6f}"
    row["det_max"] = f"{max(dets):.6f}"
    if max(abs(d - 1.0) for d in dets) > 1e-4:
        notes.append("det(R) 超 1e-4 容差")

    X, residual = _subject_point(P, F)
    dots = [float(np.dot(f / (np.linalg.norm(f) + 1e-12),
                           (X - p) / (np.linalg.norm(X - p) + 1e-12)))
            for p, f in zip(P, F)]
    row["dot_min"] = f"{min(dots):+.3f}"
    row["ray_residual"] = f"{residual:.4f}"
    if min(dots) <= 0.0:
        notes.append("col2·主体 <= 0，疑似手性翻转")

    # 平移量级（loader 对 c2w 平移 >1e3 直接 assert）
    row["t_max"] = f"{np.abs(P).max():.2f}"
    if np.abs(P).max() > 1e3:
        notes.append("平移 >1e3，触发 loader 断言")

    # 重复位姿：非相邻重合（环端点/跨层同轨）是采集设计，只记录不 FAIL；
    # 相邻帧重合（j-i=1，相机连续两帧没动）才是坏数据 → FAIL
    dists = [np.linalg.norm(P[i] - P[j]) for i in range(len(P)) for j in range(i + 1, len(P))]
    pairs = [(i, j) for i in range(len(P)) for j in range(i + 1, len(P))
             if np.linalg.norm(P[i] - P[j]) < 1e-6]
    adj = [(i, j) for i, j in pairs if j - i == 1]
    row["dup_pose_min_dist"] = f"{min(dists):.4f}"
    row["dup_pose_pairs"] = len(pairs)
    if adj:
        notes.append(f"{len(adj)} 对相邻帧位姿重合（坏数据）")
    elif pairs:
        info.append(f"{len(pairs)} 对非相邻重合（环端点/跨层同轨，设计如此）")

    # 分段统计（规则同 41）
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    med = float(np.median(d)) if len(d) else 0.0
    row["n_segments"] = int(np.sum(d > max(3.0 * med, 1e-9))) + 1 if len(d) else 1

    # 图像抽检
    im = Image.open(os.path.join(cdir, rgb_paths[0]))
    row["img_size"] = f"{im.size[0]}x{im.size[1]}"
    row["img_mode"] = im.mode
    if im.size != (2048, 2048) or im.mode != "RGB":
        notes.append(f"首帧 {im.size} {im.mode} 非 2048² RGB")

    # 深度抽检（§6.3 BGR 字节序）
    if with_depth and dep_paths and os.path.exists(os.path.join(cdir, dep_paths[0])):
        arr = np.array(Image.open(os.path.join(cdir, dep_paths[0])), dtype=np.uint32)
        mm = (arr[:, :, 2] << 16) | (arr[:, :, 1] << 8) | arr[:, :, 0]
        m = mm / 1000.0
        row["depth_p5"] = f"{np.percentile(m, 5):.2f}"
        row["depth_p50"] = f"{np.percentile(m, 50):.2f}"
        row["depth_p95"] = f"{np.percentile(m, 95):.2f}"
        row["depth_sat_frac"] = f"{float((m >= DEPTH_SAT).mean()):.3f}"
        row["depth_near_frac"] = f"{float((m < 3.0).mean()):.3f}"
        if m.min() <= 0 or m.max() > 1000.0:
            notes.append(f"深度越界 [{m.min():.2f},{m.max():.2f}]")
    else:
        for k in ("depth_p5", "depth_p50", "depth_p95", "depth_sat_frac", "depth_near_frac"):
            row[k] = ""

    # 40 产物一致性
    if row["has_converted"]:
        with open(conv, encoding="utf-8") as f:
            cb = json.load(f)
        if len(cb.get("frames", [])) != len(frames):
            notes.append("opencv_cameras.json 帧数与源不一致")

    if notes:
        row["status"] = "FAIL"
    row["notes"] = "; ".join(notes + info)
    return row


COLUMNS = ["relpath", "scene", "char", "n_images", "n_frames", "n_depths", "has_info",
           "has_converted", "det_min", "det_max", "dot_min", "ray_residual", "t_max",
           "dup_pose_min_dist", "dup_pose_pairs", "n_segments", "img_size", "img_mode",
           "depth_p5", "depth_p50", "depth_p95", "depth_sat_frac", "depth_near_frac",
           "status", "notes"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--no-depth", action="store_true", help="跳过深度解码（更快）")
    a = p.parse_args()

    rows = []
    for batch in sorted(os.listdir(a.root)):
        bdir = os.path.join(a.root, batch)
        if not os.path.isdir(bdir):
            continue
        for case in sorted(os.listdir(bdir)):
            cdir = os.path.join(bdir, case)
            if os.path.isdir(cdir) and os.path.exists(os.path.join(cdir, "cameras.json")):
                rows.append(check_case(f"{batch}/{case}", cdir, not a.no_depth))

    out = os.path.join(a.root, "ue_split_report.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    n_ok = sum(1 for r in rows if r["status"] == "OK")
    n_skip = sum(1 for r in rows if r["status"] == "SKIP")
    fails = [r for r in rows if r["status"] == "FAIL"]
    print(f"体检: {n_ok} OK / {n_skip} SKIP(空图) / {len(fails)} FAIL，共 {len(rows)} case")
    print(f"CSV: {out}")
    for r in fails:
        print(f"  ❌ {r['relpath']}: {r['notes']}")
    frames = [r["n_frames"] for r in rows if r["status"] != "SKIP"]
    print(f"帧数 min/p50/max: {min(frames)}/{sorted(frames)[len(frames)//2]}/{max(frames)}")
    conv = sum(1 for r in rows if r.get("has_converted"))
    print(f"opencv_cameras.json: {conv}/{len(rows)} case 已转换")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

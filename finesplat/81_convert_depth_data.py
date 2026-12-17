#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""81_convert_depth_data.py — Hypersim → 2Xplat opencv_cameras.json + 深度 npy。

E6 §8 步骤 1。依据：§3.3（尺度对齐/S1 预平移）、§3.4（编排层规格）、§4.0（过滤硬约束）、
§4.1（已验收实测：RAY_DISTANCE，零换算）。

三条过滤硬约束（§4.0）：
  1. 只取官方 split CSV 中 included_in_public_release==True 的帧（逐帧粒度）；
  2. 跳过 released 有效帧 <41 的短轨迹（官方共 11 条，本地 7 条）；
  3. train/val/test 用官方场景粒度划分（场景内一致率 100%，无泄露风险）。

转换口径：
  - 深度：scene_cam_XX_geometry_hdf5/frame.IIII.depth_meters.hdf5（官方实测为
    ray distance，与 2Xplat dist=sigmoid*max_dist 语义一致，零换算）→ float16 npy
    （NaN=无效像素；float16 相对精度 ~1e-3，对 L1 深度监督无影响，体积减半）。
  - 图像：scene_cam_XX_final_preview/frame.IIII.tonemap.jpg（官方 tonemapped 预览），
    file_path 写绝对路径（不复制图像，json 只在黄区本机用）。
  - 位姿：_detail/cam_XX 的 keyframe positions/orientations（OpenGL cam→world）
    → OpenCV（右乘 diag(1,-1,-1)，84 号对拍残差 0 验证）→ 米制（×meters_per_asset_unit）
    → S1 预平移（以本轨迹 released 帧相机质心为原点；只平移不缩放）→ w2c 4x4。
  - 内参：官方固定 1024x768 FoV 60°，fx=fy=512/tan(30°)≈886.23，cx=512，cy=384。
  - 每序列写 split_report.csv：max(abs(t))、scale_f(=1/max|t|，scene_scale=1 口径)、
    归一化深度 p5/p50/p95（= 原始分位 × scale_f）——82 号验收 p5>0.2 / p95<100。

输出布局：
  <out>/lists/{train,val,test}.txt   （行 = ../jsons/<scene>__<cam>.json）
  <out>/jsons/<scene>__<cam>.json    （scene_name=<scene>_<cam>，frames 如上）
  <out>/depth/<scene>/<cam>/frame.IIII.npy
  <out>/split_report.csv

用法：
  python finesplat/81_convert_depth_data.py \
      --dataset-root ~/w00950754/dataset/Hypersim_incomplete \
      --out ~/w00950754/dataset/Hypersim_e6_converted [--min-frames 41] [--seed 777] \
      [--report-only]（跳过 hdf5 读取与 npy 写出，只重建 json+report）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 官方固定内参（1024x768，FoV 60°，方形像素）
H0, W0 = 768, 1024
FX = (W0 / 2.0) / math.tan(math.radians(30.0))   # ≈886.2287
FY, CX, CY = FX, W0 / 2.0, H0 / 2.0

# OpenGL→OpenCV 相机系转换（84 号对拍残差 0 验证）
GL2CV = np.diag([1.0, -1.0, -1.0])


def _git_head():
    try:
        return subprocess.run(
            ["git", "-C", SCRIPT_DIR, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        return ""


def log(msg):
    print(msg, flush=True)


def _read_hdf5(path):
    """读 Hypersim HDF5（官方约定：单 dataset，key='dataset'）。"""
    import h5py
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        key = "dataset" if "dataset" in keys else keys[0]
        return f[key][()]


def parse_mpa(meta_scene_csv):
    """读 metadata_scene.csv 的 meters_per_asset_unit。

    官方格式是 KV 两列（parameter_name,parameter_value），兼容宽表兜底
    （2026-12-16 84 号修复同款逻辑——别再用列名查行值）。
    """
    mpa = None
    with open(meta_scene_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = {(h or "").strip() for h in (reader.fieldnames or [])}
        wide_keys = [k for k in ("meters_per_asset_unit", "MetersPerAssetUnit")
                     if k in fields]
        for row in reader:
            if wide_keys:
                for k in wide_keys:
                    v = (row.get(k) or "").strip()
                    if v:
                        mpa = float(v)
                        break
            else:
                name = (row.get("parameter_name") or "").strip().lower()
                if name == "meters_per_asset_unit":
                    mpa = float((row.get("parameter_value") or "").strip())
            if mpa is not None:
                break
    if mpa is None:
        raise ValueError(f"{meta_scene_csv}: 无 meters_per_asset_unit")
    return mpa


def parse_split_csv(split_csv):
    """解析官方 split CSV（schema 已实测核实）。

    返回:
      scene_split: {scene: 'train'|'val'|'test'}（只含 released 场景）
      released: {(scene, cam): set(frame_id)}
      flagged_rows: {(scene, cam): 行数}  报告用（本地含 flagged 帧时计数）
    """
    scene_split = {}
    released = {}
    flagged_rows = {}
    with open(split_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = {(h or "").strip() for h in (reader.fieldnames or [])}
        need = {"scene_name", "camera_name", "frame_id",
                "included_in_public_release", "split_partition_name"}
        if not need.issubset(fields):
            raise ValueError(f"split CSV 列名不符（缺 {sorted(need - fields)}）")
        for row in reader:
            s = (row.get("scene_name") or "").strip()
            c = (row.get("camera_name") or "").strip()
            if not s or not c:
                continue
            key = (s, c)
            if (row.get("included_in_public_release") or "").strip() == "True":
                released.setdefault(key, set()).add(int(row["frame_id"]))
                scene_split[s] = (row.get("split_partition_name") or "").strip()
            else:
                flagged_rows[key] = flagged_rows.get(key, 0) + 1
    return scene_split, released, flagged_rows


def _scan_scene(sdir):
    """扫场景目录：{cam: geo_dir}（scene_cam_XX_geometry_hdf5）。"""
    img_dir = os.path.join(sdir, "images")
    out = {}
    if not os.path.isdir(img_dir):
        return out
    for tname in sorted(os.listdir(img_dir)):
        if tname.startswith("scene_cam_") and tname.endswith("_geometry_hdf5"):
            cam = tname[len("scene_"):-len("_geometry_hdf5")]
            out[cam] = os.path.join(img_dir, tname)
    return out


def convert_track(scene, cam, geo_dir, scene_dir, frame_ids, mpa,
                  out_root, min_frames, report_only, rng, warn):
    """单轨迹转换。返回 (report_row | None, warn_notes)。"""
    notes = []
    detail_cam = os.path.join(scene_dir, "_detail", cam)
    pos_f = os.path.join(detail_cam, "camera_keyframe_positions.hdf5")
    ori_f = os.path.join(detail_cam, "camera_keyframe_orientations.hdf5")
    idx_f = os.path.join(detail_cam, "camera_keyframe_frame_indices.hdf5")
    for f in (pos_f, ori_f, idx_f):
        if not os.path.isfile(f):
            notes.append(f"{scene}/{cam}: 缺 {os.path.basename(f)}，跳过轨迹")
            return None, notes
    cam_pos = _read_hdf5(pos_f).astype(np.float64)      # (N,3) asset units
    cam_ori = _read_hdf5(ori_f).astype(np.float64)      # (N,3,3) OpenGL cam->world
    frame_idx = _read_hdf5(idx_f).astype(np.int64)      # (N,) frame 编号
    if not (len(cam_pos) == len(cam_ori) == len(frame_idx)):
        notes.append(f"{scene}/{cam}: keyframe 数组长度不一致，跳过轨迹")
        return None, notes

    # 帧筛选：released ∩ depth 文件在盘 ∩ preview 在盘 ∩ keyframe 可匹配
    prev_dir = os.path.join(scene_dir, "images", f"scene_{cam}_final_preview")
    picked = []          # (frame_id, keyframe k, depth_file, preview_file)
    n_no_depth = n_no_prev = n_no_kf = 0
    for fid in sorted(frame_ids):
        depth_file = os.path.join(geo_dir, f"frame.{fid:04d}.depth_meters.hdf5")
        if not os.path.isfile(depth_file):
            n_no_depth += 1
            continue
        prev_file = os.path.join(prev_dir, f"frame.{fid:04d}.tonemap.jpg")
        if not os.path.isfile(prev_file):
            n_no_prev += 1
            continue
        hits = np.nonzero(frame_idx == fid)[0]
        if len(hits) == 0:
            n_no_kf += 1
            continue
        picked.append((fid, int(hits[0]), depth_file, prev_file))
    if n_no_depth:
        notes.append(f"{scene}/{cam}: {n_no_depth} released 帧缺 depth 文件")
    if n_no_prev:
        notes.append(f"{scene}/{cam}: {n_no_prev} released 帧缺 tonemap 预览")
    if n_no_kf:
        notes.append(f"{scene}/{cam}: {n_no_kf} released 帧无 keyframe 匹配")
    if len(picked) < min_frames:
        notes.append(f"{scene}/{cam}: 有效帧 {len(picked)} < {min_frames}，跳过（官方短轨迹）")
        return None, notes

    # 位姿：米制 + S1 预平移（本轨迹 released 帧相机质心为原点）
    ks = [k for _fid, k, _df, _pf in picked]
    C = cam_pos[ks] * mpa                                # (M,3) meters
    centroid = C.mean(axis=0)
    C_c = C - centroid                                   # S1 预平移（只平移不缩放）
    R = cam_ori[ks] @ GL2CV                              # OpenCV cam->world
    max_abs_t = float(np.linalg.norm(C_c, axis=1).max())
    scale_f = 1.0 / max(max_abs_t, 1e-9)                 # scene_scale=1 口径

    # 深度逐帧转换 + 分位数蓄水池采样
    depth_dir = os.path.join(out_root, "depth", scene, cam)
    if not report_only:
        os.makedirs(depth_dir, exist_ok=True)
    reservoir = []
    n_bad_depth = 0
    for fid, _k, depth_file, _pf in picked:
        if report_only:
            continue
        d = _read_hdf5(depth_file)
        d = np.asarray(d, dtype=np.float32)
        if d.shape != (H0, W0):
            n_bad_depth += 1
            continue
        valid = np.isfinite(d) & (d > 0)
        if valid.any():
            flat = d[valid]
            take = min(4096, flat.size)
            reservoir.append(rng.choice(flat, size=take, replace=False))
        npy_path = os.path.join(depth_dir, f"frame.{fid:04d}.npy")
        np.save(npy_path, d.astype(np.float16))
    if n_bad_depth:
        notes.append(f"{scene}/{cam}: {n_bad_depth} 帧 depth shape 异常（仍写 npy）")

    p5 = p50 = p95 = None
    if reservoir:
        allv = np.concatenate(reservoir)
        p5, p50, p95 = (float(np.percentile(allv, q)) for q in (5, 50, 95))
    elif report_only:
        # report-only 模式没有重读 hdf5，分位留空（82 号不依赖 81 重算时给 WARN）
        notes.append(f"{scene}/{cam}: report-only 模式无深度分位")

    # json frames
    frames = []
    for (fid, k, _df, prev_file), c, r in zip(picked, C_c, R):
        Rt = r.T
        w2c = np.eye(4)
        w2c[:3, :3] = Rt
        w2c[:3, 3] = -(Rt @ c)
        frames.append({
            "file_path": os.path.abspath(prev_file),
            "depth_path": os.path.abspath(
                os.path.join(depth_dir, f"frame.{fid:04d}.npy")),
            # 与 DL3DV json（23c）schema 对齐：h/w 加载器不读，仅供门 3 分辨率提示
            "w": int(W0), "h": int(H0),
            "fx": FX, "fy": FY, "cx": CX, "cy": CY,
            "w2c": w2c.tolist(),
        })

    row = {
        "scene": scene, "cam": cam,
        "n_frames": len(picked),
        "max_abs_t": round(max_abs_t, 4),
        "scale_f": round(scale_f, 6),
        "depth_p5": None if p5 is None else round(p5, 4),
        "depth_p50": None if p50 is None else round(p50, 4),
        "depth_p95": None if p95 is None else round(p95, 4),
        "norm_p5": None if p5 is None else round(p5 * scale_f, 4),
        "norm_p50": None if p50 is None else round(p50 * scale_f, 4),
        "norm_p95": None if p95 is None else round(p95 * scale_f, 4),
        "n_no_depth": n_no_depth, "n_no_prev": n_no_prev, "n_no_kf": n_no_kf,
        "json": os.path.join(out_root, "jsons", f"{scene}__{cam}.json"),
        "scene_name": f"{scene}_{cam}",
    }
    return (row, frames), notes


def main():
    ap = argparse.ArgumentParser(description="Hypersim → 2Xplat 转换（E6 §8 步骤1）")
    ap.add_argument("--dataset-root", required=True, help="Hypersim 原始数据根目录")
    ap.add_argument("--out", required=True, help="转换输出根目录")
    ap.add_argument("--min-frames", type=int, default=41,
                    help="轨迹有效帧下限（E6 窗口 (40,75) 口径）")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--report-only", action="store_true",
                    help="跳过 hdf5 读取与 npy 写出，只重建 json+report（深度分位留空）")
    args = ap.parse_args()

    log("🔧 81_convert_depth_data — Hypersim → 2Xplat 转换（E6 §8 步骤1）")
    head = _git_head()
    if head:
        log(f"  HEAD: {head}")
    log(f"  📁 数据集: {args.dataset_root}")
    log(f"  💾 输出: {args.out}")

    split_csv = os.path.join(
        args.dataset_root, "metadata_images_split_scene_v1.csv")
    if not os.path.isfile(split_csv):
        log(f"❌ 缺 split CSV: {split_csv}")
        sys.exit(1)
    scene_split, released, _flagged = parse_split_csv(split_csv)
    log(f"  📋 split CSV: {len(scene_split)} 公开场景, "
        f"{len(released)} released 相机轨迹")

    os.makedirs(os.path.join(args.out, "jsons"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "lists"), exist_ok=True)
    rng = np.random.default_rng(args.seed)

    def warn(msg):
        log(f"    ⚠️ {msg}")

    report = []
    lists = {"train": [], "val": [], "test": []}
    n_skip_outside_csv = 0
    scenes = sorted(d for d in os.listdir(args.dataset_root)
                    if os.path.isdir(os.path.join(args.dataset_root, d))
                    and d.startswith("ai_"))
    for si, scene in enumerate(scenes):
        sdir = os.path.join(args.dataset_root, scene)
        if scene not in scene_split:
            n_skip_outside_csv += 1
            continue
        mpa_f = os.path.join(sdir, "_detail", "metadata_scene.csv")
        if not os.path.isfile(mpa_f):
            warn(f"{scene}: 缺 metadata_scene.csv，跳过场景")
            continue
        mpa = parse_mpa(mpa_f)
        for cam, geo_dir in _scan_scene(sdir).items():
            frame_ids = released.get((scene, cam))
            if not frame_ids:
                continue  # 全 flagged 相机轨迹（0 released 帧）——过滤硬约束①
            out, notes = convert_track(
                scene, cam, geo_dir, sdir, frame_ids, mpa,
                args.out, args.min_frames, args.report_only, rng, warn)
            for n in notes:
                warn(n)
            if out is None:
                continue
            row, frames = out
            row["split"] = scene_split[scene]
            json_path = row["json"]
            with open(json_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump({"scene_name": row["scene_name"], "frames": frames},
                          f, ensure_ascii=False)
            report.append(row)
            lists[row["split"]].append(os.path.join("..", "jsons",
                                                    f"{scene}__{cam}.json"))
        if (si + 1) % 50 == 0 or si + 1 == len(scenes):
            log(f"  … {si + 1}/{len(scenes)} 场景，已转换 {len(report)} 轨迹")

    # lists
    for name in ("train", "val", "test"):
        with open(os.path.join(args.out, "lists", f"{name}.txt"),
                  "w", encoding="utf-8", newline="\n") as f:
            for p in sorted(lists[name]):
                f.write(p + "\n")

    # split_report.csv
    cols = ["scene", "cam", "split", "n_frames", "max_abs_t", "scale_f",
            "depth_p5", "depth_p50", "depth_p95", "norm_p5", "norm_p50",
            "norm_p95", "n_no_depth", "n_no_prev", "n_no_kf", "json", "scene_name"]
    with open(os.path.join(args.out, "split_report.csv"),
              "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in sorted(report, key=lambda r: (r["scene"], r["cam"])):
            w.writerow(row)

    # 汇总
    log("")
    log("─" * 78)
    by_split = {k: len(v) for k, v in lists.items()}
    log(f"📊 转换完成: {len(report)} 轨迹 "
        f"（train={by_split['train']} val={by_split['val']} test={by_split['test']}）")
    log(f"    场景外 CSV 跳过: {n_skip_outside_csv} 个场景")
    n_frames_total = sum(r["n_frames"] for r in report)
    log(f"    总帧数: {n_frames_total}")
    bad_p5 = [r for r in report if r["norm_p5"] is not None and r["norm_p5"] < 0.2]
    bad_p95 = [r for r in report if r["norm_p95"] is not None and r["norm_p95"] > 100]
    if bad_p5:
        log(f"    ⚠️ norm_p5<0.2 轨迹 {len(bad_p5)} 条（示例 {[ (r['scene'], r['cam']) for r in bad_p5[:3]]}）→ 82 号复核")
    if bad_p95:
        log(f"    ⚠️ norm_p95>100 轨迹 {len(bad_p95)} 条 → 82 号复核")
    if not bad_p5 and not bad_p95:
        log("    ✅ 全部轨迹 norm_p5≥0.2 且 norm_p95≤100（scale_f_full 口径）")
    log(f"    📄 报告: {os.path.join(args.out, 'split_report.csv')}")
    log("─" * 78)
    log("🎉 Done. 下一步跑 82_check_scale_alignment 验收（窗口模拟 + 视差）")


if __name__ == "__main__":
    main()

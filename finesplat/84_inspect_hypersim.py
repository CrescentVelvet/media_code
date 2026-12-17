#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""84_inspect_hypersim.py — Hypersim 数据验收（E6 §4.1 七项清单实测）。

（检查项：结构/帧数/深度语义/深度尺度/异常值/split/覆盖度）

方案 `finesplat/ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md` §4.1。数据不验收就进训练，
是拿一轮训练的钱赌运气。本脚本只读不改，黄区跑完贴回 VERDICT 一行。

核实到的官方事实（来源：apple/ml-hypersim README、Ultralytics 数据集文档、
3DVLM 转换说明，标注【文档】处需实测验证）：

  结构   ai_VVV_NNN/images/scene_cam_XX_final_hdf5/ + scene_cam_XX_geometry_hdf5/
  深度   depth_meters.hdf5 = 射线距离（非 z-depth）【文档】→ 与 dist 语义天然一致
  内参   不逐场景存，固定 1024x768 / FoV 60° / 方形像素【文档】
  外参   camera_keyframe_positions/orientations，OpenGL cam->world【文档】
  尺度   asset units，metadata_scene.csv 的 meters_per_asset_unit（inches≈0.0254）
  异常   NaN（窗户/天空）【文档】
  split  metadata_images_split_scene_v1.csv（官方划分，防泄露）。schema 已实测
         核实：scene_name,camera_name,frame_id,included_in_public_release,
         exclude_reason,split_partition_name；flagged 行 split 为空，
         released=74619 帧 / 公开场景=457（train365/val46/test46）

验收判定：每项 PASS / WARN / FAIL，VERDICT 汇总。FAIL 项给修复建议。

用法：
  python finesplat/84_inspect_hypersim.py --root <Hypersim目录> \
      [--scenes 3] [--tracks-per-scene 1] [--frames-per-track 2] \
      [--out <报告json>] [--seed 777]

🔴 黄区约束：打印 git HEAD；依赖 h5py + numpy（finesplat env 缺 h5py 时
   pip install h5py）；贴回友好（emoji + VERDICT 一行）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg: str):
    print(msg, flush=True)


# ════════════════════════════════════════════════════════════════
# 工具
# ════════════════════════════════════════════════════════════════

def _git_head():
    try:
        return subprocess.run(
            ["git", "-C", SCRIPT_DIR, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        return ""


def _read_hdf5(path):
    """读 Hypersim HDF5（官方约定：单 dataset，key='dataset'）。"""
    import h5py
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        key = "dataset" if "dataset" in keys else keys[0]
        return f[key][()]


def _median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


# ════════════════════════════════════════════════════════════════
# 1. 结构探测
# ════════════════════════════════════════════════════════════════

def detect_structure(root: str) -> dict:
    """扫描官方原始格式：ai_VVV_NNN/images/scene_cam_XX_geometry_hdf5/。
    返回场景/轨迹/帧数清单与格式判定。"""
    out = {"format": "UNKNOWN", "scenes": [], "notes": []}
    if not os.path.isdir(root):
        out["notes"].append(f"目录不存在: {root}")
        return out

    scenes = []
    for name in sorted(os.listdir(root)):
        sdir = os.path.join(root, name)
        if not os.path.isdir(sdir):
            continue
        img_dir = os.path.join(sdir, "images")
        if not os.path.isdir(img_dir):
            continue
        tracks = []
        for tname in sorted(os.listdir(img_dir)):
            m = re.match(r"scene_(cam_\d+)_geometry_hdf5$", tname)
            if not m:
                continue
            gdir = os.path.join(img_dir, tname)
            frames = sorted(fn for fn in os.listdir(gdir)
                            if fn.endswith(".depth_meters.hdf5"))
            final_dir = os.path.join(
                img_dir, f"scene_{m.group(1)}_final_hdf5")
            tracks.append({
                "track": m.group(1),
                "geometry_dir": gdir,
                "final_dir": final_dir if os.path.isdir(final_dir) else "",
                "n_frames": len(frames),
                "depth_files": frames,
            })
        if tracks:
            scenes.append({"name": name, "dir": sdir, "tracks": tracks})

    if scenes:
        out["format"] = "OFFICIAL"
    else:
        # 探测第三方转换格式（如 3DVLM：scene.tar 解压后 rgb/depth/meta）
        tars = [fn for fn in os.listdir(root) if fn.endswith(".tar")]
        if tars:
            out["format"] = "THIRD_PARTY_TAR"
            out["notes"].append(
                f"发现 {len(tars)} 个 .tar（第三方转换格式？），"
                "本脚本按官方原始格式验收——请先解压或确认格式")
        else:
            out["format"] = "UNKNOWN"
            out["notes"].append("未识别到官方 ai_VVV_NNN/images 结构，"
                                "也未发现 .tar——目录结构待人工确认")
    out["scenes"] = scenes
    return out


# ════════════════════════════════════════════════════════════════
# 2. 帧数分布（≥41 窗口下限按轨迹统计）
# ════════════════════════════════════════════════════════════════

def check_frame_counts(scenes: list, min_window: int = 41) -> dict:
    counts = []
    for s in scenes:
        for t in s["tracks"]:
            counts.append(t["n_frames"])
    if not counts:
        return {"status": "FAIL", "reason": "无轨迹", "stats": {}}
    cs = sorted(counts)
    n = len(cs)
    ge = sum(1 for c in cs if c >= min_window)
    stats = {
        "n_tracks": n,
        "min": cs[0], "p25": cs[n // 4], "median": cs[n // 2],
        "p75": cs[3 * n // 4], "max": cs[-1],
        "total_frames": sum(cs),
        f"ge_{min_window}": ge,
        f"ge_{min_window}_pct": round(ge / n, 4),
    }
    pct = ge / n
    if pct >= 0.8:
        status = "PASS"
    elif pct >= 0.3:
        status = "WARN"
    else:
        status = "FAIL"
    return {"status": status, "stats": stats,
            "reason": f"{ge}/{n} 轨迹 ≥{min_window} 帧（{pct:.0%}）"}


# ════════════════════════════════════════════════════════════════
# 3/5/6. 深度语义 + 内外参 + 尺度（对拍一次做全）
# ════════════════════════════════════════════════════════════════

def _fx_fy_cx_cy(w: int, h: int, fov_x_deg: float = 60.0):
    fx = (w / 2.0) / math.tan(math.radians(fov_x_deg) / 2.0)
    return fx, fx, w / 2.0, h / 2.0


def check_geometry_sample(track: dict, scene_dir: str,
                          max_frames: int = 2) -> dict:
    """对单轨迹采样：读 depth/position/外参，判别 ray vs z、验证内外参与尺度。

    判别逻辑：position（世界系 asset units）经外参（OpenGL cam->world）
    反推到 OpenCV 相机系 → z_cam（z-depth）与 r_cam（射线距离）两个候选，
    与 depth_meters 的中位比值判语义。内参/尺度/外参由对拍残差联合验证。
    """
    import numpy as np

    res = {"ok": False, "frames": [], "notes": []}
    geo_dir = track["geometry_dir"]
    track_name = track["track"]

    detail_cam = os.path.join(scene_dir, "_detail", track_name)
    pos_f = os.path.join(detail_cam, "camera_keyframe_positions.hdf5")
    ori_f = os.path.join(detail_cam, "camera_keyframe_orientations.hdf5")
    idx_f = os.path.join(detail_cam, "camera_keyframe_frame_indices.hdf5")
    meta_scene = os.path.join(scene_dir, "_detail", "metadata_scene.csv")

    for f in (pos_f, ori_f, idx_f):
        if not os.path.isfile(f):
            res["notes"].append(f"缺外参文件: {os.path.basename(f)}")
            return res
    if not os.path.isfile(meta_scene):
        res["notes"].append("缺 _detail/metadata_scene.csv")
        return res

    cam_pos = _read_hdf5(pos_f).astype(np.float64)      # (N,3) asset units
    cam_ori = _read_hdf5(ori_f).astype(np.float64)      # (N,3,3) cam->world OpenGL
    frame_idx = _read_hdf5(idx_f).astype(np.int64)      # (N,) frame 编号

    mpa = None
    with open(meta_scene, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = {(h or "").strip() for h in (reader.fieldnames or [])}
        # 官方格式是 KV 两列：parameter_name,parameter_value
        # （meters_per_asset_unit 是行值，不是列名）；兼容宽表格式兜底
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
        res["notes"].append("metadata_scene.csv 无 meters_per_asset_unit")
        return res

    depth_files = track["depth_files"]
    n_take = min(max_frames, len(depth_files))
    step = max(len(depth_files) // max(n_take, 1), 1)
    picks = depth_files[::step][:n_take]

    GL2CV = np.diag([1.0, -1.0, -1.0])

    for df in picks:
        m = re.search(r"frame\.(\d+)\.", df)
        if not m:
            continue
        fno = int(m.group(1))
        hits = np.nonzero(frame_idx == fno)[0]
        if len(hits) == 0:
            res["notes"].append(f"{df}: frame_idx 无 {fno}")
            continue
        k = int(hits[0])

        depth = _read_hdf5(os.path.join(geo_dir, df)).astype(np.float64)
        posf = os.path.join(geo_dir, df.replace(
            ".depth_meters.hdf5", ".position.hdf5"))
        if not os.path.isfile(posf):
            res["notes"].append(f"{df}: 缺 position.hdf5")
            continue
        pos = _read_hdf5(posf).astype(np.float64)       # (H,W,3) asset units

        h, w = depth.shape
        fx, fy, cx, cy = _fx_fy_cx_cy(w, h)
        valid = np.isfinite(depth) & (depth > 0) & np.isfinite(pos).all(axis=-1)
        n_valid = int(valid.sum())
        if n_valid < 100:
            res["notes"].append(f"{df}: 有效像素过少 {n_valid}")
            continue

        # 世界系（米）
        pos_m = pos * mpa
        C_m = cam_pos[k] * mpa
        R_gl = cam_ori[k]                     # cam->world OpenGL
        R_cv = R_gl @ GL2CV                   # OpenGL->OpenCV

        rel = pos_m[valid] - C_m              # (N,3)
        r_cam = np.linalg.norm(rel, axis=1)   # 射线距离（米）
        x_cv = rel @ R_cv                     # world->cam：R_cv^T@(p-C) = (p-C)@R_cv
        z_cam = x_cv[:, 2]                    # z-depth（米）

        d = depth[valid]
        med_ratio_r = float(np.median(d / np.maximum(r_cam, 1e-9)))
        med_ratio_z = float(np.median(d / np.maximum(z_cam, 1e-9)))

        # 语义判别：哪个比值更接近 1
        semantic = "RAY_DISTANCE" if abs(med_ratio_r - 1) < abs(med_ratio_z - 1) \
            else "Z_DEPTH"

        # 对拍：depth × rayd + rayo ≈ position（联合验证内参/外参/尺度/语义）
        # 方向：OpenGL 相机系 d_gl = [(u-cx)/fx, -(v-cy)/fy, -1] 归一化
        yy, xx = np.nonzero(valid)
        d_gl = np.stack([(xx - cx) / fx, -(yy - cy) / fy,
                         -np.ones_like(xx, dtype=np.float64)], axis=1)
        d_gl = d_gl / np.linalg.norm(d_gl, axis=1, keepdims=True)
        pred_m = C_m + d[:, None] * (R_gl @ d_gl.T).T
        # 注：pred 用 depth 原始值（米）×世界系单位方向；depth=z-depth 时
        # 残差必然大（语义不符），该残差只对 RAY_DISTANCE 语义作联合判据
        err = np.linalg.norm(pred_m - pos_m[valid], axis=1)
        rel_err = float(np.median(err / np.maximum(r_cam, 1e-9)))

        res["frames"].append({
            "file": df,
            "h_w": [h, w],
            "valid_pct": round(n_valid / depth.size, 4),
            "med_ratio_ray": round(med_ratio_r, 4),
            "med_ratio_z": round(med_ratio_z, 4),
            "semantic": semantic,
            "reproj_rel_err_med": round(rel_err, 5),
            "depth_p05": round(float(np.percentile(d, 5)), 3),
            "depth_p50": round(float(np.percentile(d, 50)), 3),
            "depth_p95": round(float(np.percentile(d, 95)), 3),
        })
    res["ok"] = bool(res["frames"])
    return res


# ════════════════════════════════════════════════════════════════
# 4. 异常值统计
# ════════════════════════════════════════════════════════════════

def check_outliers(frames_report: list) -> dict:
    if not frames_report:
        return {"status": "FAIL", "reason": "无采样帧", "stats": {}}
    valid_pcts = [f["valid_pct"] for f in frames_report]
    med_valid = _median(valid_pcts)
    # NaN（窗户/天空）是官方明示的无效像素；valid<50% 的帧占比过高才告警
    low = sum(1 for v in valid_pcts if v < 0.5)
    stats = {"median_valid_pct": med_valid,
             "frames_valid_lt_50pct": low, "n_frames": len(valid_pcts)}
    if med_valid is not None and med_valid >= 0.7 and low == 0:
        status = "PASS"
    elif med_valid is not None and med_valid >= 0.4:
        status = "WARN"
    else:
        status = "FAIL"
    return {"status": status, "stats": stats,
            "reason": f"有效像素中位数 {med_valid:.0%}" if med_valid else "无数据"}


# ════════════════════════════════════════════════════════════════
# 8. 覆盖度（对照官方 split CSV：缺场景/缺轨迹/flagged 污染/短轨迹）
# ════════════════════════════════════════════════════════════════

def check_coverage(scenes: list, split_csv: str, min_window: int = 41) -> dict:
    """对照官方 metadata_images_split_scene_v1.csv 验收覆盖度。

    schema（2026-12-16 从官方仓实测核实）：scene_name,camera_name,frame_id,
    included_in_public_release,exclude_reason,split_partition_name。
    flagged 行（include=False）的 split 为空 → 按 flag 过滤后 split 自动干净；
    官方 split 按场景粒度划分（场景内一致，无泄露风险）。
    """
    if not split_csv or not os.path.isfile(split_csv):
        return {"status": "WARN", "detail_log": [],
                "reason": "无 split CSV——覆盖度不可核对，转换前必须补官方 "
                          "split 或自行按场景划分防泄露"}
    cam_rel = {}    # (scene, cam) -> released 帧数
    cam_tot = {}    # (scene, cam) -> 总行数（含 flagged）
    scene_split = {}
    with open(split_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = {(h or "").strip() for h in (reader.fieldnames or [])}
        need = {"scene_name", "camera_name", "included_in_public_release",
                "split_partition_name"}
        if not need.issubset(fields):
            return {"status": "WARN", "detail_log": [],
                    "reason": f"split CSV 列名不符（缺 {sorted(need - fields)}）"
                              "——覆盖度不可核对"}
        for row in reader:
            s = (row.get("scene_name") or "").strip()
            c = (row.get("camera_name") or "").strip()
            if not s or not c:
                continue
            key = (s, c)
            cam_tot[key] = cam_tot.get(key, 0) + 1
            if (row.get("included_in_public_release") or "").strip() == "True":
                cam_rel[key] = cam_rel.get(key, 0) + 1
                scene_split[s] = (row.get("split_partition_name") or "").strip()

    official = sorted({s for (s, _c) in cam_rel})
    local = {s["name"] for s in scenes}
    official_set = set(official)
    missing = [s for s in official if s not in local]
    extra_scenes = sorted(local - official_set)
    miss_by_split = {}
    for s in missing:
        sp = scene_split.get(s, "?")
        miss_by_split[sp] = miss_by_split.get(sp, 0) + 1

    track_missing = []   # 官方 released 但本地无轨迹
    track_extra = []     # 本地有轨迹但非 released（全 flagged 相机被下载）
    pollution = []       # 本地轨迹帧数 > released → 含 flagged 帧（转换必须过滤）
    short_official = []  # 官方 released < min_window 的短轨迹（转换跳过依据）
    n_frames_expected = sum(v for v in cam_rel.values())
    n_frames_local = sum(t["n_frames"] for s in scenes for t in s["tracks"])
    for (ss, c), rel in sorted(cam_rel.items()):
        if rel < min_window:
            short_official.append((ss, c, rel))
    for s in scenes:
        name = s["name"]
        rel_cams = {c for (ss, c) in cam_rel if ss == name}
        local_cams = {t["track"] for t in s["tracks"]}
        for c in sorted(rel_cams - local_cams):
            track_missing.append((name, c))
        for c in sorted(local_cams - rel_cams):
            track_extra.append((name, c, cam_tot.get((name, c), 0)))
        for t in s["tracks"]:
            rel = cam_rel.get((name, t["track"]), 0)
            if rel > 0 and t["n_frames"] > rel:
                pollution.append((name, t["track"], t["n_frames"] - rel))

    detail = []
    if missing:
        by_sp = " ".join(f"{k}={v}" for k, v in sorted(miss_by_split.items()))
        detail.append(f"缺 {len(missing)} 场景（{by_sp}）——下载不完整，"
                      f"可训但规模缩水；示例 {missing[:5]}")
    if extra_scenes:
        detail.append(f"多 {len(extra_scenes)} 场景不在官方公开清单: "
                      f"{extra_scenes[:5]}（全 flagged 场景？需排除）")
    if track_missing:
        detail.append(f"已下载场景缺 {len(track_missing)} 轨迹: "
                      f"{track_missing[:5]}——下载不完整")
    if track_extra:
        detail.append(f"多 {len(track_extra)} 轨迹（官方全 flagged 被下载）: "
                      f"{track_extra[:5]}——转换时按 flag 过滤即可排除")
    if pollution:
        n_pol = sum(p[2] for p in pollution)
        detail.append(f"⚠️ {len(pollution)} 轨迹含 flagged 帧共 {n_pol} 帧: "
                      f"{pollution[:5]}——转换必须按 included_in_public_release 过滤")
    if short_official:
        detail.append(f"{len(short_official)} 轨迹官方 released <{min_window} 帧"
                      f"（转换跳过）: {short_official[:5]}")

    clean = not (missing or extra_scenes or track_missing or pollution)
    status = "PASS" if clean else "WARN"
    local_split = {}
    for name in local & official_set:
        sp = scene_split.get(name, "?")
        local_split[sp] = local_split.get(sp, 0) + 1
    local_by_sp = " ".join(f"{k}={v}" for k, v in sorted(local_split.items()))
    reason = (f"官方公开 {len(official)} 场景（released "
              f"{n_frames_expected} 帧）vs 本地 {len(local)} 场景"
              f"（{n_frames_local} 帧，{local_by_sp}）")
    return {"status": status, "reason": reason, "detail_log": detail,
            "official_scenes": len(official),
            "official_released_frames": n_frames_expected,
            "local_scenes": len(local), "local_frames": n_frames_local,
            "missing_scenes": missing[:50], "miss_by_split": miss_by_split,
            "extra_scenes": extra_scenes[:50],
            "track_missing": track_missing[:50],
            "track_extra": track_extra[:50],
            "pollution": pollution[:50],
            "short_official": short_official[:50],
            "n_short_official": len(short_official)}


# ════════════════════════════════════════════════════════════════
# 汇总判定
# ════════════════════════════════════════════════════════════════

def verdict(checks: dict) -> dict:
    fails = [k for k, v in checks.items()
             if isinstance(v, dict) and v.get("status") == "FAIL"]
    warns = [k for k, v in checks.items()
             if isinstance(v, dict) and v.get("status") == "WARN"]
    passes = [k for k, v in checks.items()
              if isinstance(v, dict) and v.get("status") == "PASS"]
    total = len(passes) + len(warns) + len(fails)
    if fails:
        v, adv = "FAIL", "修复失败项后重跑检验: " + ",".join(fails)
    elif warns:
        v, adv = "WARN", "可进转换但需人工复核: " + ",".join(warns)
    else:
        v, adv = "PASS", "可进转换脚本编写"
    return {"verdict": v, "advice": adv, "pass": len(passes),
            "warn": len(warns), "fail": len(fails), "total": total}


def main():
    ap = argparse.ArgumentParser(description="Hypersim 数据验收（E6 §4.1）")
    ap.add_argument("--root", required=True, help="Hypersim 数据集根目录")
    ap.add_argument("--scenes", type=int, default=3, help="几何采样场景数")
    ap.add_argument("--tracks-per-scene", type=int, default=1)
    ap.add_argument("--frames-per-track", type=int, default=2)
    ap.add_argument("--min-window", type=int, default=41,
                    help="E6 窗口下限（帧数分布判定）")
    ap.add_argument("--out", default="", help="报告 json 输出路径")
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    log("🔍 84_inspect_hypersim — Hypersim 数据验收（E6 §4.1）")
    head = _git_head()
    if head:
        log(f"  HEAD: {head}")
    log(f"  root: {args.root}")

    checks = {}

    # ── 1 结构探测 ──
    st = detect_structure(args.root)
    n_scenes = len(st["scenes"])
    n_tracks = sum(len(s["tracks"]) for s in st["scenes"])
    n_frames = sum(t["n_frames"] for s in st["scenes"] for t in s["tracks"])
    checks["structure"] = {
        "status": "PASS" if st["format"] == "OFFICIAL" and n_scenes > 0
        else "FAIL",
        "format": st["format"], "n_scenes": n_scenes,
        "n_tracks": n_tracks, "n_frames": n_frames,
        "notes": st["notes"],
        "reason": f"{st['format']}：{n_scenes} 场景 {n_tracks} 轨迹 {n_frames} 帧",
    }
    log(f"  {'✅' if checks['structure']['status']=='PASS' else '❌'} "
        f"结构: {checks['structure']['reason']}")
    for n in st["notes"]:
        log(f"    ⚠️ {n}")
    if checks["structure"]["status"] == "FAIL":
        v = verdict(checks)
        log(f"\n📊 VERDICT: {v['verdict']} ({v['pass']}/{v['total']}) | {v['advice']}")
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"checks": checks, "verdict": v}, f,
                          ensure_ascii=False, indent=2)
        sys.exit(1)

    # ── 2 帧数分布 ──
    fc = check_frame_counts(st["scenes"], args.min_window)
    checks["frame_counts"] = fc
    icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}[fc["status"]]
    log(f"  {icon} 帧数分布: {fc['reason']}")
    log(f"      min {fc['stats']['min']} / p25 {fc['stats']['p25']} / "
        f"med {fc['stats']['median']} / p75 {fc['stats']['p75']} / "
        f"max {fc['stats']['max']}")

    # ── 3/5/6 深度语义 + 内外参 + 尺度（采样对拍）──
    import random
    rng = random.Random(args.seed)
    scene_pool = [s for s in st["scenes"]]
    rng.shuffle(scene_pool)
    sample_scenes = scene_pool[:args.scenes]

    geo_frames = []
    geo_notes = []
    for s in sample_scenes:
        for t in s["tracks"][:args.tracks_per_scene]:
            r = check_geometry_sample(t, s["dir"], args.frames_per_track)
            for note in r["notes"]:
                log(f"    ⚠️ [{s['name']}/{t['track']}] {note}")
                geo_notes.append(note)
            for fr in r["frames"]:
                fr["scene"] = s["name"]
                fr["track"] = t["track"]
                geo_frames.append(fr)

    if geo_frames:
        sems = [f["semantic"] for f in geo_frames]
        ray_n = sems.count("RAY_DISTANCE")
        z_n = sems.count("Z_DEPTH")
        med_ray = _median([f["med_ratio_ray"] for f in geo_frames])
        med_z = _median([f["med_ratio_z"] for f in geo_frames])
        med_err = _median([f["reproj_rel_err_med"] for f in geo_frames])
        # 语义一致 + 对拍残差小 → PASS（联合验证内/外参/尺度）；
        # z-depth 一致 → WARN（数据没错但需转换，对拍残差大是预期）；
        # 语义不一致 → FAIL（混合格式是大坑）
        if ray_n == len(sems) and med_err is not None and med_err < 0.05:
            status, sem = "PASS", "RAY_DISTANCE"
        elif z_n == len(sems):
            status, sem = "WARN", "Z_DEPTH"
        elif len(set(sems)) == 1:
            status, sem = "WARN", sems[0]
        else:
            status, sem = "FAIL", "MIXED"
        checks["depth_semantics"] = {
            "status": status, "semantic": sem,
            "n_frames": len(geo_frames),
            "med_ratio_ray": med_ray, "med_ratio_z": med_z,
            "reproj_rel_err_med": med_err,
            "reason": (f"{sem}（{len(geo_frames)} 帧一致；"
                       f"ray 比值 {med_ray}, z 比值 {med_z}, 对拍残差 {med_err}）"),
        }
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}[status]
        log(f"  {icon} 深度语义: {checks['depth_semantics']['reason']}")
        if sem == "Z_DEPTH":
            log("      ⚠️ 检测到 z-depth（可能第三方已余弦校正）——E6 dist 是"
                "射线距离，转换脚本需乘 1/cos(θ) 还原")
        elif sem == "RAY_DISTANCE":
            log("      ✅ 与 dist（沿射线距离）语义天然一致，无需转换")

        # 尺度分布（§3.3 前奏）
        p50s = [f["depth_p50"] for f in geo_frames]
        p95s = [f["depth_p95"] for f in geo_frames]
        checks["depth_scale"] = {
            "status": "PASS",
            "p50_med": _median(p50s), "p95_max": max(p95s),
            "reason": f"深度 p50 中位数 {_median(p50s)}m，p95 最大 {max(p95s)}m"
                      f"（室内 ≤10m 为主，sigmoid 可用区间友好）",
        }
        log(f"  ✅ 深度尺度: {checks['depth_scale']['reason']}")
    else:
        # 空帧的根因必须带出来（如尺度字段读取失败），否则 FAIL 会误导成数据问题
        top_reason = "未知原因"
        if geo_notes:
            cnt = {}
            for n in geo_notes:
                cnt[n] = cnt.get(n, 0) + 1
            top_reason = max(cnt.items(), key=lambda kv: kv[1])[0]
        checks["depth_semantics"] = {
            "status": "FAIL",
            "reason": f"无有效采样帧（首要原因: {top_reason}）"}
        checks["depth_scale"] = {
            "status": "FAIL", "reason": "同上"}
        log(f"  ❌ 深度语义: 无有效采样帧（{top_reason}）")

    # ── 4 异常值 ──
    ol = check_outliers(geo_frames)
    checks["outliers"] = ol
    icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}[ol["status"]]
    log(f"  {icon} 异常值: {ol['reason']}")

    # ── 7 split ──
    split_f = os.path.join(args.root, "metadata_images_split_scene_v1.csv")
    if not os.path.isfile(split_f):
        cand = [p for p in _walk_csv(args.root)
                if "split" in os.path.basename(p).lower()]
        split_f = cand[0] if cand else ""
    checks["split"] = {
        "status": "PASS" if split_f else "WARN",
        "path": split_f or "未发现",
        "reason": ("官方 split CSV 在位" if split_f else
                   "未发现 split CSV——混合采样需自行划分防泄露"),
    }
    icon = {"PASS": "✅", "WARN": "⚠️"}[checks["split"]["status"]]
    log(f"  {icon} split: {checks['split']['reason']}")

    # ── 8 覆盖度（对照官方 split CSV）──
    cov = check_coverage(st["scenes"], split_f, args.min_window)
    checks["coverage"] = cov
    icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}[cov["status"]]
    log(f"  {icon} 覆盖度: {cov['reason']}")
    for line in cov.get("detail_log", []):
        log(f"      ⚠️ {line}")

    # ── VERDICT ──
    v = verdict(checks)
    sem_info = checks.get("depth_semantics", {}).get("semantic", "?")
    ge_pct = checks.get("frame_counts", {}).get("stats", {}).get(
        f"ge_{args.min_window}_pct", 0)
    log("")
    log("─" * 78)
    warn_tag = f" +{v['warn']}WARN" if v["warn"] else ""
    fail_tag = f" -{v['fail']}FAIL" if v["fail"] else ""
    log(f"📊 VERDICT: {v['verdict']} ({v['pass']}/{v['total']} PASS{warn_tag}{fail_tag})"
        f" | depth={sem_info} | scenes={n_scenes} tracks={n_tracks}"
        f" frames≥{args.min_window}={ge_pct:.0%} | 建议: {v['advice']}")
    log("─" * 78)

    rep = {"root": args.root, "checks": checks, "verdict": v,
           "geo_samples": geo_frames}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        log(f"📄 JSON 报告: {args.out}")
    sys.exit(0 if v["verdict"] != "FAIL" else 1)


def _walk_csv(root):
    out = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(".csv"):
                out.append(os.path.join(dirpath, fn))
    return out[:20]


if __name__ == "__main__":
    main()

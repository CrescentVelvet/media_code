#!/usr/bin/env python3
# 23j_prepare_wildrgbd.py — WildRGB-D 解压包 → E6-2 训练契约（带深度）。
#
# 输入（dubai_h100/17 号解压产物，两种布局都兼容）：
#   <src>/<cat>/<cat>/scenes/scene_XXX/（旧布局） 或  <src>/<cat>/scenes/scene_XXX/（新布局）
#   rgb/NNNNN.png 480×640 · depth/NNNNN.png（int32 PNG，毫米，0 = 无效）· masks/NNNNN.png（0/255 前景）
#   cam_poses.txt：每行「帧号 + 16 个数」= 4×4 **c2w**（OpenCV 手性）；metadata：JSON {w,h,K(行主序 3×3)}
#   nvs_list.json（<cat>/<cat>/nvs_list.json 或 <cat>/nvs_list.json）：{train:[...], val:[...]}（官方 NVS 划分）
#
# 划分口径（2026-12-29 修正）：**只认 nvs_list.json 的显式名单**——
#   train = nvs_list.json["train"] ∩ 目录实际存在；val = ["val"] ∩ 目录实际存在；
#   其余目录（官方 nvs_list.json 未列入）一律进 unlisted（写 lists/unlisted*.txt，只供独立审计，**不进 train/val**）。
#   不再把「不在 val 里」的场景默认当 train（实测多类有 10–57 个未列入官方的场景，如 bottle 56、cup 57、bucket 52、razor 51）。
#   覆盖审计写 <out>/lists/split_coverage.csv（每类：目录实际数 / train_file / val_file / in_dir / unlisted / missing）。
#
# 位姿口径（2026-12-26 实测 razor 4 个场景）：按 c2w 解释、背景点跨帧投影到另一帧深度图的内点率在 3/4 场景明显高于
#   按 w2c 解释（如 scene_100：0.36 vs 0.07）；OpenGL 手性的两种变体在 15 帧后内点率归零 → 排除。
#   ⚠️ ARKit 里程计漂移让远帧对的绝对内点率只有 0.25–0.36，判据不算锐：若 82 号 / 冒烟出现系统性几何偏差，
#   第一个复核点就是这里（改成 np.linalg.inv 即可对照）。深度是平面 z（按射线解释内点率 ≈0，已排除）。
#
# 输出（与 81 / 23g / 23h / 23i 同契约）：
#   <out>/<cat>/<scene>/opencv_cameras.json   scene_name = wildrgbd__<cat>__<scene>；frames: file_path(源 png 绝对路径，不复制) /
#                                             depth_path(相对) / w,h / fx,fy,cx,cy / w2c = inv(c2w)
#   <out>/<cat>/<scene>/depth/frame.XXXXX.npy  float16 射线距离（米），无效 = 0；XXXXX = 源帧号（抽帧后仍保留源编号）
#   <out>/lists/{train,val,unlisted}.txt（分片并行时带分片号 *_kofn.txt，由 18 号合并）；<out>/split_report.csv；lists/split_coverage.csv
#
# 深度处理（E6-2 §1.4 ②③④）：valid = depth>0 & 前景 mask & depth<0.95·max_dist；LiDAR 原分辨率 256×192 被放大到 480×640
#   （≈1.9×），所以远侧腐蚀默认 2 px（≈1 个 LiDAR 像素），在 480×640 上做；z → 射线距离 dist = z·‖K⁻¹[u,v,1]‖。
#   不做平面拟合筛点（§1.4 ④ 已否决）；噪声用 --audit 单独出报告。
#
# 帧抽取：--frame-stride 默认 3（每场景 355 帧 → 118 帧）。loader 的 (40,75) 视频窗口在抽帧后对应 120–225 个源帧，
#   10 输入 + 10 target 的视角跨度反而更合理；全帧保留会让深度 npy 从 ≈1.9 TB 涨到 5.8 TB，没有收益。
#
# 用法（H100 登录节点，CPU；按 --cats / --shard 分份并行，--skip-existing 重跑只补失败）：
#   python finesplat/23j_prepare_wildrgbd.py --src <datasets/wildrgbd/data> --out <datasets/wildrgbd_fs> --limit 3
#   python finesplat/23j_prepare_wildrgbd.py --src ... --out ... --cats razor --shard 0/8 --skip-existing
#   python finesplat/23j_prepare_wildrgbd.py --src ... --audit 5      # 噪声审计（不转换）：每类抽 5 个场景
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util as _ilu
import json
import os
import sys
import time

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = _ilu.spec_from_file_location("_p23g", os.path.join(_HERE, "23g_prepare_blendedmvs.py"))
_p23g = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_p23g)
z_to_ray, erode_far_side = _p23g.z_to_ray, _p23g.erode_far_side


def cat_scenes_dir(src: str, cat: str) -> str:
    """WildRGB-D 两种解压布局：旧 <cat>/<cat>/scenes 与新版 <cat>/scenes。"""
    for cand in (os.path.join(src, cat, cat, "scenes"), os.path.join(src, cat, "scenes")):
        if os.path.isdir(cand):
            return cand
    return ""


def cat_split_file(src: str, cat: str) -> str:
    """官方 NVS 划分文件 nvs_list.json（两种布局都找）。
    ⚠️ 不拿 camera_eval_list.json 当 train/val 划分：它的 train/val 是相机评测口径（如 razor 380/163），与 NVS 划分不同。"""
    for cand in (os.path.join(src, cat, cat, "nvs_list.json"),
                 os.path.join(src, cat, "nvs_list.json")):
        if os.path.isfile(cand):
            return cand
    return ""


def _scene_from_entry(x) -> str:
    """'scenes/scene_000' / 'scene_000' → 'scene_000'（nvs_list.json 条目规范化）。"""
    if isinstance(x, dict):
        for k in ("scene", "scene_id", "name", "path"):
            if k in x:
                x = x[k]
                break
    if not isinstance(x, str):
        return ""
    parts = [p for p in x.replace("\\", "/").split("/") if p]
    for p in parts:
        if p.startswith("scene_"):
            return p
    return parts[-1] if parts else ""


def load_nvs_split(src: str, cat: str):
    """读官方 nvs_list.json → (train_set, val_set)；无该文件时返回 (None, None)（该类别全部进 unlisted）。"""
    p = cat_split_file(src, cat)
    if not p:
        return None, None
    d = json.load(open(p, encoding="utf-8"))
    tr = {_scene_from_entry(x) for x in d.get("train", [])}
    va = {_scene_from_entry(x) for x in d.get("val", [])}
    tr.discard("")
    va.discard("")
    return tr, va


def build_split_maps(src: str, cats: list):
    """每类：目录实际 scene_* → train/val/unlisted 的映射 + 覆盖审计行 + 布局标签。
    只有 nvs_list.json 显式列出的场景进 train/val；其余进 unlisted（不默认算训练数据）。"""
    split_maps, layout_map, audit = {}, {}, []
    for c in cats:
        tr, va = load_nvs_split(src, c)
        sd = cat_scenes_dir(src, c)
        layout = "old" if os.path.isdir(os.path.join(src, c, c, "scenes")) else "new"
        layout_map[c] = layout
        names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(sd, "scene_*")))
        smap = {}
        for sc in names:
            if tr is not None and sc in tr:
                smap[sc] = "train"
            elif tr is not None and sc in va:
                smap[sc] = "val"
            else:
                smap[sc] = "unlisted"
        split_maps[c] = smap
        audit.append({
            "cat": c, "layout": layout, "scenes_in_dir": len(names),
            "nvs_train_file": "" if tr is None else len(tr),
            "nvs_val_file": "" if va is None else len(va),
            "train_in_dir": sum(1 for v in smap.values() if v == "train"),
            "val_in_dir": sum(1 for v in smap.values() if v == "val"),
            "unlisted_in_dir": sum(1 for v in smap.values() if v == "unlisted"),
            "missing_in_dir": "" if tr is None else len((tr | va) - set(names)),
            "overlap_train_val": "" if tr is None else len(tr & va),
            "note": "NO nvs_list.json → all unlisted" if tr is None else "",
        })
    return split_maps, layout_map, audit


def discover_categories(src: str) -> list:
    out = []
    for cat in sorted(os.listdir(src)):
        if cat.startswith("."):
            continue  # 跳过 18 号 rsync 的临时目录 .copy_<cat> 等隐藏项
        if os.path.isdir(os.path.join(src, cat)) and cat_scenes_dir(src, cat):
            out.append(cat)
    return out


def load_scene(scene_dir: str):
    md = json.load(open(os.path.join(scene_dir, "metadata"), encoding="utf-8"))
    K = np.array(md["K"], dtype=np.float64).reshape(3, 3)
    rows = [l.split() for l in open(os.path.join(scene_dir, "cam_poses.txt"), encoding="utf-8") if l.strip()]
    c2w = np.array([[float(x) for x in r[1:]] for r in rows], dtype=np.float64).reshape(-1, 4, 4)
    ids = [int(r[0]) for r in rows]
    return K, int(md["w"]), int(md["h"]), c2w, ids


def fg_points(z: np.ndarray, m: np.ndarray, K: np.ndarray, stride_px: int = 6):
    """前景有效像素的反投影（齐次，4×N），供审计用。"""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    ok = (z > 0) & m
    ys, xs = np.nonzero(ok)
    ys, xs, zz = ys[::stride_px], xs[::stride_px], z[ys[::stride_px], xs[::stride_px]]
    return np.stack([(xs - cx) / fx * zz, (ys - cy) / fy * zz, zz, np.ones_like(zz)])


def audit_scene(scene_dir: str, K: np.ndarray, c2w: np.ndarray, ids: list) -> dict:
    """E6-2 §1.4 ④ 的噪声审计：只统计不筛选。
    hole：前景里深度为 0 的占比；repeat：相邻帧前景点投到下一帧与该帧深度的相对误差（噪声的直接量度）；
    plane：前景点 RANSAC 主平面残差（物体非平面时偏大，仅作记录）；conf：发布包是否带逐像素置信度图。"""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    holes, reps, planar = [], [], []
    rnd = np.random.RandomState(0)
    step = max(1, len(ids) // 6)
    for k in range(0, len(ids) - 1, step):
        z0 = np.asarray(Image.open(os.path.join(scene_dir, "depth", f"{ids[k]:05d}.png"))).astype(np.float32) / 1000.0
        m0 = np.asarray(Image.open(os.path.join(scene_dir, "masks", f"{ids[k]:05d}.png"))) > 0
        z1 = np.asarray(Image.open(os.path.join(scene_dir, "depth", f"{ids[k + 1]:05d}.png"))).astype(np.float32) / 1000.0
        holes.append(float(((z0 == 0) & m0).sum() / max(1, int(m0.sum()))))
        if not m0.any():
            continue
        X = fg_points(z0, m0, K)
        W = c2w[k] @ X
        X1 = np.linalg.inv(c2w[k + 1]) @ W
        zz = X1[2]
        u = np.round(X1[0] / np.maximum(zz, 1e-6) * fx + cx).astype(int)
        v = np.round(X1[1] / np.maximum(zz, 1e-6) * fy + cy).astype(int)
        inw = (u >= 0) & (u < z1.shape[1]) & (v >= 0) & (v < z1.shape[0]) & (zz > 0)
        u, v, zz = u[inw], v[inw], zz[inw]
        has = z1[v, u] > 0
        if has.sum() > 50:
            rel = np.abs(z1[v, u] - zz)[has] / zz[has]
            reps.append((float(np.median(rel)), float(np.percentile(rel, 90))))
        P = W[:3].T[::7]
        if len(P) > 30:
            best = None
            for _ in range(40):
                i = rnd.choice(len(P), 3)
                p0, p1, p2 = P[i]
                nrm = np.cross(p1 - p0, p2 - p0)
                nn = np.linalg.norm(nrm)
                if nn < 1e-6:
                    continue
                nrm /= nn
                d = np.abs((P - p0) @ nrm)
                inl = int((d < 0.01).sum())
                if best is None or inl > best[0]:
                    best = (inl, d)
            planar.append((float(np.median(best[1])), float(np.percentile(best[1], 90))))
    conf = bool(glob.glob(os.path.join(scene_dir, "**", "*confid*"), recursive=True))
    r50 = [r[0] for r in reps]
    r90 = [r[1] for r in reps]
    return {"hole_frac": float(np.mean(holes)) if holes else float("nan"),
            "repeat_rel_p50": float(np.median(r50)) if r50 else float("nan"),
            "repeat_rel_p90": float(np.median(r90)) if r90 else float("nan"),
            "plane_res_p50_m": float(np.median([p[0] for p in planar])) if planar else float("nan"),
            "plane_res_p90_m": float(np.median([p[1] for p in planar])) if planar else float("nan"),
            "has_confidence_map": conf}


def convert_scene(scene_dir: str, cat: str, out_root: str, stride: int, erode_px: int, max_dist: float, depth_size: int) -> dict:
    scene = os.path.basename(scene_dir.rstrip("/"))
    sid = f"wildrgbd__{cat}__{scene}"
    K, W, H, c2w, ids = load_scene(scene_dir)
    fx, fy, cx, cy = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    od = os.path.join(out_root, cat, scene)
    os.makedirs(os.path.join(od, "depth"), exist_ok=True)
    frames, vfr, p50, holes = [], [], [], []
    for k, fid in enumerate(ids):
        if k % stride:
            continue
        rgb = os.path.abspath(os.path.join(scene_dir, "rgb", f"{fid:05d}.png"))
        dp = os.path.join(scene_dir, "depth", f"{fid:05d}.png")
        mp = os.path.join(scene_dir, "masks", f"{fid:05d}.png")
        if not os.path.isfile(rgb):
            raise FileNotFoundError(f"缺 RGB {rgb}")
        depth_rel = ""
        if os.path.isfile(dp) and os.path.isfile(mp):
            z = np.asarray(Image.open(dp)).astype(np.float32) / 1000.0
            m = np.asarray(Image.open(mp)) > 0
            if z.shape != (H, W):
                raise ValueError(f"深度 {z.shape} ≠ 画面 {(H, W)}")
            fg_n = int(m.sum())
            holes.append(float(((z == 0) & m).sum() / fg_n) if fg_n else 0.0)
            z[~np.isfinite(z)] = 0.0
            z[(z <= 0) | (z >= 0.95 * max_dist) | ~m] = 0.0        # 前景 mask 外、无效、超量程一律不监督
            z = erode_far_side(z, erode_px)
            ray = z_to_ray(z, fx, fy, cx, cy)
            ray[ray <= 0] = 0.0
            if depth_size and ray.shape[1] != depth_size:
                ray = np.array(Image.fromarray(ray, mode="F").resize((depth_size, round(depth_size * H / W)), Image.NEAREST), dtype=np.float32)
                ray[ray <= 0] = 0.0
            npy = os.path.join(od, "depth", f"frame.{fid:05d}.npy")
            np.save(npy, ray.astype(np.float16))
            depth_rel = os.path.relpath(npy, od)
            vfr.append(float((ray > 0).mean()))
            v = ray[ray > 0]
            if v.size:
                p50.append(float(np.median(v)))
        frames.append({
            "file_path": rgb, "depth_path": depth_rel, "w": W, "h": H,
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "w2c": np.linalg.inv(c2w[k]).tolist(),
        })
    if len(frames) < 2:
        return {"scene": sid, "status": "skip", "reason": f"帧数不足({len(frames)})"}
    with open(os.path.join(od, "opencv_cameras.json"), "w", encoding="utf-8") as f:
        json.dump({"scene_name": sid, "source": os.path.abspath(scene_dir),
                   "note": "WildRGB-D；cam_poses.txt 按 c2w(OpenCV) 解释，已取逆；深度 mm→z→射线距离；"
                           f"valid = fg mask & z>0 & z<0.95*{max_dist}，远侧腐蚀 {erode_px}px；frame stride {stride}",
                   "frames": frames}, f, indent=1)
    return {"scene": sid, "status": "ok", "frames": len(frames),
            "valid_frac": float(np.mean(vfr)) if vfr else 0.0,
            "depth_p50": float(np.median(p50)) if p50 else float("nan"),
            "hole_frac": float(np.mean(holes)) if holes else float("nan"),
            "reason": ""}


def existing_json(scene_dir: str, cat: str, out_root: str) -> str:
    scene = os.path.basename(scene_dir.rstrip("/"))
    jp = os.path.join(out_root, cat, scene, "opencv_cameras.json")
    if not os.path.isfile(jp):
        return ""
    try:
        d = json.load(open(jp, encoding="utf-8"))
        ok = all((not fr.get("depth_path")) or os.path.isfile(os.path.join(os.path.dirname(jp), fr["depth_path"])) for fr in d["frames"])
        return jp if ok else ""
    except Exception:  # noqa: BLE001 — 残缺 json 视为未完成
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="WildRGB-D → E6-2 训练契约")
    ap.add_argument("--src", required=True, help="datasets/wildrgbd/data（<cat>/scenes 或 <cat>/<cat>/scenes）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cats", default="", help="逗号分隔的类别（默认全部已解压）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--frame-stride", type=int, default=3)
    ap.add_argument("--erode-px", type=int, default=2)
    ap.add_argument("--max-dist", type=float, default=500.0)
    ap.add_argument("--depth-size", type=int, default=0, help="深度 npy 宽度（0 = 原生 480×640）")
    ap.add_argument("--shard", default="", help="k/n：只处理 scenes[k::n]")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--audit", type=int, default=0, help=">0：每类抽 N 个场景做噪声审计并退出（不转换）")
    a = ap.parse_args()
    if not os.path.isdir(a.src):
        sys.exit(f"❌ --src 不存在: {a.src}")
    all_cats = discover_categories(a.src)
    cats = [c for c in all_cats if not a.cats or c in set(a.cats.split(","))]
    split_maps, layout_map, audit_rows = build_split_maps(a.src, cats)
    scenes = [(c, os.path.join(cat_scenes_dir(a.src, c), sc)) for c in cats for sc in sorted(split_maps[c])]
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        scenes = scenes[k::n]
    if a.reverse:
        scenes = scenes[::-1]
    if a.limit:
        scenes = scenes[: a.limit]
    os.makedirs(os.path.join(a.out, "lists"), exist_ok=True)
    # 划分覆盖审计（每类：目录实际数 / nvs train,val / 落入 train,val / unlisted / 名单缺目录）
    audit_cols = ["cat", "layout", "scenes_in_dir", "nvs_train_file", "nvs_val_file", "train_in_dir",
                  "val_in_dir", "unlisted_in_dir", "missing_in_dir", "overlap_train_val", "note"]
    with open(os.path.join(a.out, "lists", "split_coverage.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=audit_cols)
        w.writeheader()
        w.writerows(audit_rows)
    n_old = sum(1 for c in cats if layout_map.get(c) == "old")
    print(f"🚀 [23j] WildRGB-D → {a.out}  cats {len(cats)}  scenes {len(scenes)}  stride {a.frame_stride}  "
          f"erode {a.erode_px}px  layouts old/new={n_old}/{len(cats) - n_old}")

    if a.audit:
        rnd = np.random.RandomState(0)
        rows = []
        for c in cats:
            ss = sorted(glob.glob(os.path.join(cat_scenes_dir(a.src, c), "scene_*")))
            pick = [ss[i] for i in sorted(rnd.choice(len(ss), min(a.audit, len(ss)), replace=False))] if ss else []
            for s in pick:
                K, W, H, c2w, ids = load_scene(s)
                r = audit_scene(s, K, c2w, ids)
                r.update({"cat": c, "scene": os.path.basename(s)})
                rows.append(r)
                print(f"  {c}/{os.path.basename(s)}  hole {r['hole_frac']:.3f}  repeat p50/p90 {r['repeat_rel_p50']:.4f}/{r['repeat_rel_p90']:.4f}  "
                      f"plane p50/p90 {r['plane_res_p50_m']:.3f}/{r['plane_res_p90_m']:.3f} m  conf {r['has_confidence_map']}")
        keys = ["cat", "scene", "hole_frac", "repeat_rel_p50", "repeat_rel_p90", "plane_res_p50_m", "plane_res_p90_m", "has_confidence_map"]
        out_csv = os.path.join(a.out, "lists", "noise_audit.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})
        print(f"✅ 审计 {len(rows)} 个场景 → {out_csv}")
        return 0

    rows, train, val, unlisted, t0 = [], [], [], [], time.time()
    for i, (c, s) in enumerate(scenes, 1):
        sid = f"wildrgbd__{c}__{os.path.basename(s)}"
        done = existing_json(s, c, a.out) if a.skip_existing else ""
        if done:
            r = {"scene": sid, "status": "skip", "reason": "已存在且完好，跳过（计入清单）"}
        else:
            try:
                r = convert_scene(s, c, a.out, a.frame_stride, a.erode_px, a.max_dist, a.depth_size)
            except Exception as e:  # noqa: BLE001 — 单场景失败记录后继续
                r = {"scene": sid, "status": "fail", "reason": f"{type(e).__name__}: {e}"}
        for k in ("frames", "valid_frac", "depth_p50", "hole_frac"):
            r.setdefault(k, "")
        sc = os.path.basename(s)
        split = split_maps.get(c, {}).get(sc, "unlisted")
        r["split"] = split
        rows.append(r)
        jp = done or os.path.abspath(os.path.join(a.out, c, sc, "opencv_cameras.json"))
        if r["status"] in ("ok", "warn") or (r["status"] == "skip" and done):
            # 只按 nvs_list.json 显式名单入 train/val；未列入官方的场景只进 unlisted（独立审计）
            {"train": train, "val": val, "unlisted": unlisted}[split].append(jp)
        if i % 10 == 0 or i == len(scenes):
            cnt = {k: sum(x["status"] == k for x in rows) for k in ("ok", "skip", "fail")}
            print(f"  [{i}/{len(scenes)}] ok={cnt['ok']} skip={cnt['skip']} fail={cnt['fail']}  {time.time()-t0:.0f}s")
    # 分片并行时各写各的清单 / 报告（文件名带分片号），由 dubai_h100/18 号合并；单进程时直接写 train.txt / val.txt
    tag = f"_{a.shard.replace('/', 'of')}" if a.shard else ""
    for name, lst in (("train", train), ("val", val), ("unlisted", unlisted)):
        if lst:
            with open(os.path.join(a.out, "lists", f"{name}{tag}.txt"), "w", encoding="utf-8") as f:
                f.write("".join(p + "\n" for p in lst))
    keys = ["scene", "split", "status", "frames", "valid_frac", "depth_p50", "hole_frac", "reason"]
    rep = os.path.join(a.out, f"split_report{tag}.csv")
    with open(rep, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    for x in rows:
        if x["status"] == "fail":
            print(f"  ❌ {x['scene']}: {x['reason']}")
    vf = np.array([r["valid_frac"] for r in rows if r["status"] == "ok"])
    msg = f"✅ 清单 train {len(train)} val {len(val)} unlisted {len(unlisted)} → lists/{{train,val,unlisted}}{tag}.txt"
    if vf.size:
        msg += f"；深度有效像素占比 med {np.median(vf):.3f}"
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())

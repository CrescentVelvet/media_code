#!/usr/bin/env python3
# 23k_prepare_mvhumannet.py — MVHumanNet++（16 机位多视角人体）→ E6-2 训练契约（RGB + 绝对深度）。
#
# 输入（dubai_h100/33_mvhumannet_extract.sh 解压产物）：
#   <root>/main/<split>/<id>/images/cam_XX/<frame>.jpg   1024×1024 RGB（每序列通常 0025…1500 共 60 帧 + A-pose，如 A-3380）
#   <root>/main/<split>/<id>/masks/cam_XX/<frame>.png    前景 mask（二值；0=背景）
#   <root>/main/<split>/<id>/cameras/cam_XX/camera.npz   intrinsic (3×3) + extrinsic (3×4, OpenCV world→camera，待审计确认)
#   <root>/depth/data_lg/mvhuman_absdepth/<id>/depths/cam_XX/<frame>.exr   float32 绝对深度（1024×1024；OPENCV_IO_ENABLE_OPENEXR=1）
#   （normal / openpose / smplx 本转换不用）
#
# 场景切分（关键）：**每个 (id, frame) 时间点 = 一个场景，16 个机位为 16 帧**；json 顶层写 "frame_window_mode":"random"。
#   原因：人体在动，只有同一时间点 16 机位才几何一致；若按 id 做一个 976 帧场景走默认视频窗口 (40,75)，
#   一个窗口会跨 2.5–4.7 个时间点（各 0.42 s），输入/目标不含同一姿态，破坏多视角几何。
#   16 帧 ≥ max(input 10, target 15)（E6-2 配置 target_has_input=true，random 模式要求满足）；
#   想用 target_has_input=false 时需要 10+10=20 帧，本数据单时间点只有 16 机位，会触发 loader 断言，故保持 true。
#
# 输出（与 81 / 23g / 23h / 23i / 23j / 23f 同契约）：
#   <out>/<split>/<id>__<frame>/opencv_cameras.json   scene_name = mvhumannet__<split>__<id>__<frame>；
#       frame_window_mode="random"；frames (16 个，cam_00..15): file_path(源 jpg 绝对路径) / depth_path(相对) / w,h=1024 / fx,fy,cx,cy / w2c(4×4)
#   <out>/<split>/<id>__<frame>/depth/cam_XX_<frame>.npy   float16 射线距离（米），无效=0；默认 NEAREST 缩到 768×768（= loader 对该源会做的缩放）
#   <out>/lists/{train,test}.txt（分片时 *_kofn.txt，由 dubai_h100/34 号 merge）
#
# 深度口径（2026-12-31 实测确认）：
#   - 用 MVHumanNet++ 深度 102703 与 100846 的 16 机位相机（同 10xxxx 布局，相机刚性同型）做相邻机位重投影：
#     extrinsic 按 **OpenCV world→camera**、深度按 **平面 z** 时，中位相对误差 0.0011–0.0035、88–96% <2%；
#     按 ray 解释 0.005–0.006、in2 83–90%；按 c2w 解释 0.017–0.070、12–55% → **w2c(OpenCV) + 平面 z 确认**。
#   - exr = 1024² float32 绝对平面 z（米，背景 0；有效像素约 7%），需 z→ray 后存 float16。
#   - valid = mask>0 & isfinite & depth>0 & depth<0.95*max_dist；排除背景（mask 之外）；不额外做 LiDAR 式大腐蚀
#     （源 1024² 高分辨率，loader 会在训练网格做 2px 腐蚀）。
#   - z → 射线距离 dist = z·‖K⁻¹[u,v,1]‖（若审计判定 ray 则跳过此步）；float16 npy。
#   - 输出深度默认 --depth-size 768（1024→768 的 PIL NEAREST 与 loader 对 1024 npy 的缩放逐像素一致；
#     存 768² 比 1024² 省约 44% 磁盘；要保留 1024² 传 --depth-size 1024 或 0）。
#
# 用法（H100 登录节点，CPU；16 分片）：
#   python finesplat/23k_prepare_mvhumannet.py --root <datasets/mvhumannet_pp/extracted> --out <datasets/mvhumannet_fs> --audit 3
#   python finesplat/23k_prepare_mvhumannet.py --root ... --out ... --splits train --shard 0/16 --skip-existing
#   python finesplat/23k_prepare_mvhumannet.py --root ... --out ... --splits test --shard 0/16 --skip-existing
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util as _ilu
import json
import os
import shutil
import sys
import time

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # 必须在 import cv2 之前（2Xplat env 的 OpenCV EXR codec 默认禁用）

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(2)  # 16 分片并行时避免 OpenCV 按 192 核开线程池

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = _ilu.spec_from_file_location("_p23g", os.path.join(_HERE, "23g_prepare_blendedmvs.py"))
_p23g = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_p23g)
z_to_ray, erode_far_side = _p23g.z_to_ray, _p23g.erode_far_side

IMG_W = IMG_H = 1024
N_CAMS = 16


def depth_root_for(root: str, sid: str) -> str:
    return os.path.join(root, "depth", "data_lg", "mvhuman_absdepth", sid, "depths")


def load_camera(path: str):
    z = np.load(path, allow_pickle=False)
    K = z["intrinsic"].astype(np.float64).reshape(3, 3)
    E = z["extrinsic"].astype(np.float64).reshape(3, 4)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3] = E
    return K, w2c


def read_exr_depth(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError(f"读取 EXR 失败: {path}")
    if im.ndim == 3:
        im = im[..., 0]
    return im.astype(np.float32, copy=False)


def read_mask(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        im = np.array(Image.open(path))
    if im.ndim == 3:
        im = im[..., 0]
    # 实测 mask 为 0..255 软前景（非严格二值）：>0 视为前景；深度背景本身为 0，边缘交给 loader 2px 腐蚀
    return im > 0


def discover_scenes(root: str, splits: list, ids_filter: set):
    """枚举 (split, sid, frame_name)；返回 scenes、缺 depth id、空 id 统计。"""
    scenes = []
    missing_depth = []
    for split in splits:
        mroot = os.path.join(root, "main", split)
        if not os.path.isdir(mroot):
            continue
        for sid in sorted(os.listdir(mroot)):
            if ids_filter and sid not in ids_filter:
                continue
            sdir = os.path.join(mroot, sid)
            c0 = os.path.join(sdir, "images", "cam_00")
            if not os.path.isdir(c0):
                continue
            if not os.path.isdir(depth_root_for(root, sid)):
                missing_depth.append(f"{split}/{sid}")
                continue
            frames = sorted(os.path.splitext(f)[0] for f in os.listdir(c0) if f.lower().endswith(".jpg"))
            for fr in frames:
                scenes.append((split, sid, fr))
    return scenes, missing_depth


def frame_paths(root: str, split: str, sid: str, fr: str, ci: int):
    cam = f"cam_{ci:02d}"
    rgb = os.path.join(root, "main", split, sid, "images", cam, fr + ".jpg")
    mask = os.path.join(root, "main", split, sid, "masks", cam, fr + ".jpg")
    if not os.path.isfile(mask):
        mask = os.path.join(root, "main", split, sid, "masks", cam, fr + ".png")
    cam_npz = os.path.join(root, "main", split, sid, "cameras", cam, "camera.npz")
    dep = os.path.join(depth_root_for(root, sid), cam, fr + ".exr")
    return rgb, mask, cam_npz, dep


def existing_scene(out_root: str, split: str, sid: str, fr: str) -> str:
    od = os.path.join(out_root, split, f"{sid}__{fr}")
    jp = os.path.join(od, "opencv_cameras.json")
    if not os.path.isfile(jp):
        return ""
    try:
        d = json.load(open(jp, encoding="utf-8"))
        ok = len(d.get("frames", [])) >= 2 and all(
            (not x.get("depth_path")) or os.path.isfile(os.path.join(od, x["depth_path"])) for x in d["frames"])
        return jp if ok else ""
    except Exception:  # noqa: BLE001
        return ""


def convert_scene(root: str, out_root: str, split: str, sid: str, fr: str, depth_sem: str,
                  max_dist: float, depth_size: int, erode_px: int, rgb_size: int) -> dict:
    od = os.path.join(out_root, split, f"{sid}__{fr}")
    ddir = os.path.join(od, "depth"); rdir = os.path.join(od, "rgb")
    os.makedirs(ddir, exist_ok=True); os.makedirs(rdir, exist_ok=True)
    rs = int(rgb_size) if rgb_size else IMG_W
    frames, vfr, p50, holes = [], [], [], []
    for ci in range(N_CAMS):
        rgb, maskp, cam_npz, exr = frame_paths(root, split, sid, fr, ci)
        for p in (rgb, cam_npz, exr):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"缺 {p}")
        # mask 缺失时退化为全 True（深度自带背景 0）；正常全量转换时 mask 已解压出来会强制使用
        has_mask = os.path.isfile(maskp)
        K, w2c = load_camera(cam_npz)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        # 源解压在登录节点本地盘（/data/sata），算机节点看不到：RGB 必须落到共享盘产物目录。
        # 默认预缩到 768×768（源 1024²；训练输入 768²，loader 不再每轮 LANCZOS 重采样）。
        out_rgb = os.path.join(rdir, f"cam_{ci:02d}_{fr}.jpg")
        if rs != IMG_W:
            Image.open(rgb).convert("RGB").resize((rs, rs), Image.LANCZOS).save(out_rgb, quality=95, subsampling=0)
        else:
            shutil.copyfile(rgb, out_rgb)
        sk = rs / float(IMG_W)
        z = read_exr_depth(exr)
        m = read_mask(maskp) if has_mask else np.ones((IMG_H, IMG_W), dtype=bool)
        if z.shape != (IMG_H, IMG_W) or m.shape != (IMG_H, IMG_W):
            raise ValueError(f"深度/mask 尺寸 {z.shape}/{m.shape} != {(IMG_H, IMG_W)}")
        zvalid = np.isfinite(z) & (z > 0) & (z < 0.95 * max_dist)
        fg = m
        holes.append(float(((~zvalid) & fg).sum() / max(1, int(fg.sum()))))
        d = z.copy()
        d[~(fg & zvalid)] = 0.0
        if erode_px > 0:
            d = erode_far_side(d, erode_px)
        if depth_sem == "z":
            ray = z_to_ray(d, fx, fy, cx, cy)
        else:
            ray = d
        ray[ray <= 0] = 0.0
        if depth_size and ray.shape[0] != depth_size:
            ray = np.array(Image.fromarray(ray, mode="F").resize((depth_size, depth_size), Image.NEAREST), dtype=np.float32)
            ray[ray <= 0] = 0.0
        vf = float((ray > 0).mean())
        vfr.append(vf)
        vv = ray[ray > 0]
        if vv.size:
            p50.append(float(np.median(vv)))
        npy = os.path.join(ddir, f"cam_{ci:02d}_{fr}.npy")
        np.save(npy, ray.astype(np.float16))
        frames.append({
            "file_path": os.path.abspath(out_rgb), "depth_path": os.path.relpath(npy, od).replace(os.sep, "/"),
            "w": rs, "h": rs, "fx": fx * sk, "fy": fy * sk, "cx": cx * sk, "cy": cy * sk,
            "w2c": w2c.tolist(),
        })
    jp = os.path.join(od, "opencv_cameras.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({
            "scene_name": f"mvhumannet__{split}__{sid}__{fr}",
            "source": os.path.abspath(os.path.join(root, "main", split, sid)),
            "frame_window_mode": "random",
            "note": ("MVHumanNet++ 单时间点 16 机位场景（同 id 同 frame，姿态一致）；extrinsic 视为 OpenCV world→camera；"
                     f"RGB 落盘 {rs}²（源 1024² 预缩，K 同比缩放）；depth_sem={depth_sem}, valid=mask & depth>0 & depth<0.95*{max_dist}；"
                     f"depth npy {depth_size}² float16 射线距离（米），无效=0"),
            "frames": frames,
        }, f, indent=1)
    return {"scene": f"{sid}__{fr}", "split": split, "status": "ok", "frames": len(frames),
            "valid_frac": float(np.mean(vfr)) if vfr else 0.0,
            "depth_p50": float(np.median(p50)) if p50 else float("nan"),
            "hole_frac": float(np.mean(holes)) if holes else float("nan")}


def _audit_pair(z0, z1, K0, K1, rel, sem):
    """把 cam0 深度反投影、用 rel(cam0→cam1) 投到 cam1，与 z1 比较。返回 (median_rel, in2%, n)。"""
    ys, xs = np.nonzero(z0 > 0)
    if len(ys) < 200:
        return None
    st = max(1, len(ys) // 20000)
    ys, xs = ys[::st], xs[::st]
    d0 = z0[ys, xs].astype(np.float64)
    x0 = (xs - K0[0, 2]) / K0[0, 0]
    y0 = (ys - K0[1, 2]) / K0[1, 1]
    if sem == "ray":
        r = np.sqrt(1.0 + x0 * x0 + y0 * y0)
        X = np.stack([d0 * x0 / r, d0 * y0 / r, d0 / r], axis=1)
    else:
        X = np.stack([d0 * x0, d0 * y0, d0], axis=1)
    X1 = X @ rel[:3, :3].T + rel[:3, 3]
    zc = X1[:, 2]
    ok = zc > 1e-6
    u = K1[0, 0] * X1[:, 0] / np.maximum(zc, 1e-9) + K1[0, 2]
    v = K1[1, 1] * X1[:, 1] / np.maximum(zc, 1e-9) + K1[1, 2]
    ui = np.round(u).astype(int); vi = np.round(v).astype(int)
    h1, w1 = z1.shape
    ok &= (ui >= 0) & (ui < w1) & (vi >= 0) & (vi < h1)
    if int(ok.sum()) < 100:
        return None
    meas = z1[vi[ok], ui[ok]].astype(np.float64)
    if sem == "ray":
        pred = np.linalg.norm(X1[ok], axis=1)
    else:
        pred = zc[ok]
    good = meas > 0
    if int(good.sum()) < 100:
        return None
    rel_err = np.abs(pred[good] - meas[good]) / meas[good]
    return float(np.median(rel_err)), float((rel_err < 0.02).mean()), int(good.sum())


def audit_scenes(root: str, splits: list, n: int, ids_filter: set, max_dist: float):
    scenes, _ = discover_scenes(root, splits, ids_filter)
    if not scenes:
        print("❌ 没有可审计场景（需要 main 与 depth 都解压出同一个 id）")
        return 0
    pick = scenes[:: max(1, len(scenes) // max(1, n))][:n]
    print(f"🔍 [23k] 审计 {len(pick)} 个单时间点场景：跨机位重投影（w2c=cv / c2w / w2c-gl，深度 z vs ray）")
    agg = {}
    for split, sid, fr in pick:
        try:
            cams = []
            for ci in (0, 1, 5, 10, 15):
                _, maskp, cam_npz, exr = frame_paths(root, split, sid, fr, ci)
                K, w2c = load_camera(cam_npz)
                z = read_exr_depth(exr)
                m = read_mask(maskp)
                z = z.copy(); z[~(m & (z > 0) & (z < 0.95 * max_dist))] = 0
                cams.append((ci, K, w2c, z))
            # 重新按 cam 索引查
            by = {ci: (K, w2c, z) for ci, K, w2c, z in cams}
            pairs = [(0, 1), (0, 5), (0, 10), (0, 15)]
            for conv in ("w2c_cv", "c2w_cv", "w2c_gl", "c2w_gl"):
                for sem in ("z", "ray"):
                    vals = []
                    for a, b in pairs:
                        Ka, Wa, za = by[a]; Kb, Wb, zb = by[b]
                        if conv == "w2c_cv":
                            Ca, Cb = np.linalg.inv(Wa), np.linalg.inv(Wb)
                        elif conv == "c2w_cv":
                            Ca, Cb = Wa, Wb
                        elif conv == "w2c_gl":
                            D = np.diag([1.0, -1.0, -1.0, 1.0])
                            Ca, Cb = np.linalg.inv(Wa @ D), np.linalg.inv(Wb @ D)
                        else:  # c2w_gl: 视 W 已 c2w(opengl?) 用 D 调相机轴
                            D = np.diag([1.0, -1.0, -1.0, 1.0])
                            Ca, Cb = Wa @ D, Wb @ D
                        rel = np.linalg.inv(Cb) @ Ca
                        r = _audit_pair(za, zb, Ka, Kb, rel, sem)
                        if r is not None:
                            vals.append(r)
                    if vals:
                        med = float(np.median([x[0] for x in vals]))
                        in2 = float(np.mean([x[1] for x in vals]))
                        agg.setdefault((conv, sem), []).append((med, in2))
            print(f"  {split}/{sid}/{fr}: pairs done")
        except Exception as e:  # noqa: BLE001
            print(f"  ⚠️ {split}/{sid}/{fr}: {type(e).__name__}: {e}")
    print("── 汇总（跨场景/帧对的中位）──")
    ranked = sorted(((float(np.median([x[0] for x in v])), float(np.mean([x[1] for x in v])), k) for k, v in agg.items()))
    for med, in2, (conv, sem) in ranked:
        print(f"  {conv:8s} {sem:3s}: median_rel={med:.4f}  in2%={in2*100:5.1f}%")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="MVHumanNet++ → E6-2 训练契约")
    ap.add_argument("--root", required=True, help="datasets/mvhumannet_pp/extracted（含 main/、depth/）")
    ap.add_argument("--out", required=True, help="datasets/mvhumannet_fs")
    ap.add_argument("--splits", default="train", help="逗号分隔：train,test（默认 train；test 官方仅评测用）")
    ap.add_argument("--ids", default="", help="逗号分隔 id 过滤（冒烟用）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个场景")
    ap.add_argument("--shard", default="", help="k/n：scenes[k::n]")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--max-dist", type=float, default=10.0, help="深度有效上限（米），>0.95×max 置无效")
    ap.add_argument("--depth-size", type=int, default=768, help="深度 npy 边长（默认 768；1024=不缩；0=不缩）")
    ap.add_argument("--rgb-size", type=int, default=768, help="落盘 RGB 边长（默认 768 预缩；1024/0=复制原图 1024²）")
    ap.add_argument("--depth-semantics", choices=["z", "ray"], default="z", help="源 exr 深度语义（实测为 z；默认 z，--audit 可复验）")
    ap.add_argument("--erode-px", type=int, default=0, help="转换阶段远侧腐蚀（默认 0：高分辨率深度交给 loader 2px 腐蚀）")
    ap.add_argument("--audit", type=int, default=0, help=">0：抽 N 个场景做跨机位重投影审计（测 z/ray 与位姿约定）后退出")
    a = ap.parse_args()
    splits = [x.strip() for x in a.splits.split(",") if x.strip()]
    ids_filter = {x.strip() for x in a.ids.split(",") if x.strip()}

    if a.audit:
        return audit_scenes(a.root, splits, a.audit, ids_filter, a.max_dist)

    if not os.path.isdir(a.root):
        sys.exit(f"❌ --root 不存在: {a.root}")
    os.makedirs(os.path.join(a.out, "lists"), exist_ok=True)
    scenes, missing_depth = discover_scenes(a.root, splits, ids_filter)
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        scenes = scenes[k::n]
    if a.limit:
        scenes = scenes[:a.limit]
    print(f"🚀 [23k] MVHumanNet++ → {a.out}  splits={splits}  scenes {len(scenes)}  depth_sem={a.depth_semantics}  "
          f"rgb_size={a.rgb_size}  depth_size={a.depth_size}  max_dist={a.max_dist}  missing_depth_ids={len(missing_depth)}", flush=True)

    rows = []
    lists = {s: [] for s in splits}
    t0 = time.time()
    for i, (split, sid, fr) in enumerate(scenes, 1):
        done = existing_scene(a.out, split, sid, fr) if a.skip_existing else ""
        if done:
            r = {"scene": f"{sid}__{fr}", "split": split, "status": "skip", "reason": "已存在且完好，跳过"}
            jp = done
        else:
            try:
                r = convert_scene(a.root, a.out, split, sid, fr, a.depth_semantics, a.max_dist, a.depth_size, a.erode_px, a.rgb_size)
            except Exception as e:  # noqa: BLE001
                r = {"scene": f"{sid}__{fr}", "split": split, "status": "fail", "frames": 0,
                     "valid_frac": "", "depth_p50": "", "hole_frac": "", "reason": f"{type(e).__name__}: {e}"}
            jp = os.path.join(a.out, split, f"{sid}__{fr}", "opencv_cameras.json")
        rows.append(r)
        if r["status"] in ("ok", "skip"):
            lists[split].append(os.path.abspath(jp))
        if i % 50 == 0 or i == len(scenes):
            cnt = {k: sum(x["status"] == k for x in rows) for k in ("ok", "skip", "fail")}
            print(f"  [{i}/{len(scenes)}] ok={cnt['ok']} skip={cnt['skip']} fail={cnt['fail']}  {time.time()-t0:.0f}s", flush=True)

    tag = f"_{a.shard.replace('/', 'of')}" if a.shard else ""
    for split in splits:
        if lists[split]:
            with open(os.path.join(a.out, "lists", f"{split}{tag}.txt"), "w", encoding="utf-8") as f:
                f.write("".join(p + "\n" for p in lists[split]))
    keys = ["scene", "split", "status", "frames", "valid_frac", "depth_p50", "hole_frac", "reason"]
    rep = os.path.join(a.out, f"split_report{tag}.csv")
    with open(rep, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    fails = [x for x in rows if x["status"] == "fail"]
    for x in fails[:20]:
        print(f"  ❌ {x['scene']}: {x['reason']}")
    vf = np.array([float(r["valid_frac"]) for r in rows if r["status"] == "ok" and r.get("valid_frac") not in ("", None)])
    msg = "✅ 清单 " + " ".join(f"{s} {len(lists[s])}" for s in splits) + f"  fail {len(fails)} → lists/*{tag}.txt"
    if vf.size:
        msg += f"；深度有效占比 med {np.median(vf):.3f}"
    print(msg, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
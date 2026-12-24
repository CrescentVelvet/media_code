#!/usr/bin/env python3
# 23i_prepare_ue_depth.py — UE 渲染包（H100 布局，含 24-bit 深度）→ E6-2 训练契约（带深度）。
#
# 输入（DATASETS.md §3；原始布局 <root>/<archive>/<case>/{images/rgb_XXX.jpg, depths/depth_XXX.png,
#   cameras.json, info.json}）：
#   cameras.json：{w, h, fl_x, fl_y, cx, cy, k1, k2, frames:[{rgb_path, depth_path, mask_path, w2c}]}
#   ⚠️ 字段名 w2c 的内容实际是 **c2w**（OpenCV 手性，det=+1，第 2 列为前向；91 组核对：108 条视线交于
#   (0,0,1.5)，见 UE_DATA_EXPERIMENT.md §6.1）。本脚本取逆得到真 w2c，不做轴翻转、不做归一化（loader 算）。
#   depths/depth_XXX.png：2048² RGB 8-bit PNG，24-bit 打包毫米 mm = (B<<16)|(G<<8)|R（B 高位），
#   平面 z 深度，1000 m 为远景背景。
#
# 输出（与 81 / 23g / 23h 同契约，拍平）：
#   <out>/<archive>__<case>/opencv_cameras.json   frames: file_path / depth_path / w,h / fx,fy,cx,cy / w2c
#     file_path = 源 jpg 绝对路径（同 23g，不复制 8 万张图；loader 按 w/h 做 cover-resize）
#   <out>/<archive>__<case>/depth/frame.XXXXX.npy float16 射线距离（米），无效 = 0
#   <out>/lists/train.txt、<out>/split_report.csv
#
# 画幅（2026-12-24 定，默认**不裁**）：417 组与 91 组同一契约——全幅 2048²，loader cover-resize 到训练边长
#   （768² 下人物约 375 px 高）。23a 的「顶部头肩方窗」是 224 时代另一批样本的结论（头顶 y≈113），
#   417 组目检人物在**下半部居中**（头顶 y≈1040/2048），顶部裁剪会把人物裁掉。需要裁时用
#   --crop-size S 取**底部居中**方窗 [x0=(W−S)/2, y0=H−S]，内参 cx−=x0, cy−=y0，深度同窗。
#
# 深度存盘（--depth-size，默认 1024；0 = 原生 2048）：loader 对深度做 NEAREST 重采样到训练网格并在网格上
#   腐蚀 2 px，存 2048 没有信息增益、写入量却 ×4（≈670 GB）；按 NEAREST 缩到 1024 存（≈165 GB，同 23h 的
#   --depth-size 思路）。腐蚀在源分辨率做（默认 2 px，缩存后仍 ≥1 px），再做缩放。
#
# 深度处理（E6-2 §1.4 ①③）：z → 射线距离 dist = z·sqrt(1+x²+y²)；valid = 0 < dist < 0.95·max_dist（1000 m 远景剔除）
#   且与 RGB 同窗；深度跳变处只把远侧腐蚀 n px（默认 1，复用 23g 的 erode_far_side）。
#
# 用法（H100 登录节点，CPU）：
#   python finesplat/23i_prepare_ue_depth.py --src <datasets/ue_20261214_417> --out <datasets/ue_417_fs> --limit 3
#   python finesplat/23i_prepare_ue_depth.py --src ... --out ... --skip-existing  # 全量（可按 --archives 分份并行；重跑只补失败 case）
#   可选：--crop-size 1024（0 = 不裁，默认）--depth-size 1024（0 = 原生）--erode-px 2 --max-dist 500
#         --archives a,b --frame-window-mode random（缺省 video，E6-2 §7 定 UE 用 (40,75) 视频窗口）
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util as _ilu
import json
import math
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


def load_depth_z(path: str) -> np.ndarray:
    """24-bit 打包毫米 → 米制 z 深度（float32）。PIL 读出来是 RGB，R 低位、B 高位。"""
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint32)
    mm = (a[..., 2] << 16) | (a[..., 1] << 8) | a[..., 0]
    return (mm.astype(np.float32)) / 1000.0


def _ray_at(z: np.ndarray, r: int, c: int, k: int = 4) -> float:
    """(r,c) 附近 (2k+1)² 窗内有效深度的中位数；无有效值返回 0。"""
    if z is None:
        return 0.0
    p = z[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1]
    v = p[p > 0]
    return float(np.median(v)) if v.size else 0.0


def center_spread(c2ws: list, zs: list, fx: float, fy: float, cx: float, cy: float, n: int = 8) -> float:
    """跨帧视线汇聚诊断（23a「108 条视线交于一点」的深度版）：每帧取光轴中心像素的射线距离，按 c2w 反投影，
    返回这些点的最大两两距离（米）。环绕人像且构图稳定时应 < ~1 m；镜头大幅运动、部分帧中心落在远景时
    会到几十米——所以只作报告列，不作警告/失败判据（口径对错以 RGB/深度叠加目检为准）。"""
    idx = np.linspace(0, len(c2ws) - 1, min(n, len(c2ws))).astype(int)
    pts = []
    for i in idx:
        d = _ray_at(zs[i], int(round(cy)), int(round(cx)))
        if d <= 0:
            continue
        r = np.array([(cx - cx) / fx, (cy - cy) / fy, 1.0]); r /= np.linalg.norm(r)
        pts.append(c2ws[i][:3, 3] + c2ws[i][:3, :3] @ (r * d))
    if len(pts) < 2:
        return float("nan")
    P = np.stack(pts)
    return float(np.linalg.norm(P[:, None] - P[None], axis=-1).max())


def convert_case(case_dir: str, archive: str, out_root: str, crop: int, depth_size: int, erode_px: int,
                 max_dist: float, window_mode: str) -> dict:
    case = os.path.basename(case_dir.rstrip("/"))
    sid = f"{archive}__{case}"
    cam = json.load(open(os.path.join(case_dir, "cameras.json"), encoding="utf-8"))
    W0, H0 = int(cam["w"]), int(cam["h"])
    fx, fy, cx0, cy0 = (float(cam[k]) for k in ("fl_x", "fl_y", "cx", "cy"))
    x0, y0 = (max(0, (W0 - crop) // 2), max(0, H0 - crop)) if crop else (0, 0)
    S = crop if crop else min(W0, H0)
    if crop and (W0 < S or H0 < S):
        return {"scene": sid, "status": "skip", "reason": f"画面 {W0}x{H0} 小于裁剪 {S}"}
    cx, cy = cx0 - x0, cy0 - y0
    od = os.path.join(out_root, sid)
    os.makedirs(os.path.join(od, "depth"), exist_ok=True)

    frames, vfr, p50, notes = [], [], [], []
    c2ws, zs_raw = [], []
    for fr in cam["frames"]:
        fid = os.path.splitext(os.path.basename(fr["rgb_path"]))[0].split("_")[-1]   # 'rgb_007' → '007'
        c2w = np.array(fr["w2c"], dtype=np.float64)           # 字段名骗人：内容是 c2w
        if abs(np.linalg.det(c2w[:3, :3]) - 1.0) > 1e-6:
            notes.append(f"{fid}: det(R)≠+1，疑非 c2w")
        w2c = np.linalg.inv(c2w)
        img_src = os.path.abspath(os.path.join(case_dir, fr["rgb_path"]))
        if not os.path.isfile(img_src):
            raise FileNotFoundError(f"缺 RGB {img_src}")
        with Image.open(img_src) as im:
            w_img, h_img = im.size
        if (w_img, h_img) != (W0, H0):
            notes.append(f"{fid}: 图像 {w_img}x{h_img} ≠ cameras.json {W0}x{H0}")
        dp = os.path.join(case_dir, fr.get("depth_path") or f"depths/depth_{fid}.png")
        z = None
        if os.path.isfile(dp):
            try:
                z = load_depth_z(dp)
            except OSError as e:  # SATA 坏块（Errno 5）：该帧按无深度处理，不废整个 case；报告里列出以便补传
                notes.append(f"{fid}: 深度读失败 {type(e).__name__}，该帧无深度")
                z = None
        elif fr.get("depth_path"):
            notes.append(f"{fid}: 深度文件缺失，该帧无深度")
        if crop:
            box = (x0, y0, x0 + S, y0 + S)
            if z is not None:
                z = z[y0:y0 + S, x0:x0 + S]
        c2ws.append(c2w)
        zs_raw.append(z)
        depth_rel = ""
        if z is not None:
            z[~np.isfinite(z)] = 0.0
            z[(z <= 0) | (z >= 0.95 * max_dist)] = 0.0          # 1000 m 远景背景无效
            z = erode_far_side(z, erode_px)
            ray = z_to_ray(z, fx, fy, cx, cy)
            ray[ray <= 0] = 0.0
            if depth_size and ray.shape[0] != depth_size:
                # 与 loader 同款 NEAREST：不插值出混合像素；loader 之后按自身形状再重采样
                ray = np.array(Image.fromarray(ray, mode="F").resize((depth_size, depth_size), Image.NEAREST),
                               dtype=np.float32)
                ray[ray <= 0] = 0.0
            npy = os.path.join(od, "depth", f"frame.{int(fid):05d}.npy")
            np.save(npy, ray.astype(np.float16))
            depth_rel = os.path.relpath(npy, od)
            vfr.append(float((ray > 0).mean()))
            v = ray[ray > 0]
            if v.size:
                p50.append(float(np.median(v)))
        frames.append({
            "file_path": img_src,
            "depth_path": depth_rel,
            "w": int(S if crop else W0), "h": int(S if crop else H0),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "w2c": w2c.tolist(),
        })
    if len(frames) < 2:
        return {"scene": sid, "status": "skip", "reason": f"帧数不足({len(frames)})"}
    spread = center_spread(c2ws, zs_raw, fx, fy, cx, cy)
    with open(os.path.join(od, "opencv_cameras.json"), "w", encoding="utf-8") as f:
        out = {"scene_name": sid,
               "note": "UE 417 带 24-bit 米制深度；cameras.json 的 w2c 实为 c2w，已取逆；"
                       f"crop={S} bottom-center" if crop else "crop=none (full frame, loader cover-resize)",
               "depth_note": f"ray distance (m) float16, size {depth_size or 'native'}; "
                             f"far>=0.95*{max_dist} invalid; far-side erode {erode_px}px at source res",
               "source": os.path.abspath(case_dir)}
        if window_mode != "video":
            out["frame_window_mode"] = window_mode
        out["frames"] = frames
        json.dump(out, f, indent=1)
    return {"scene": sid, "status": "warn" if notes else "ok", "frames": len(frames),
            "valid_frac": float(np.mean(vfr)) if vfr else 0.0,
            "depth_p50": float(np.median(p50)) if p50 else float("nan"),
            "center_spread_m": spread,
            "reason": "; ".join(notes)[:200]}


def existing_json(case_dir: str, archive: str, out_root: str) -> str:
    """--skip-existing：json 在且帧数与源一致、深度 npy 都在 → 跳过（重跑只补失败/中断的 case）。
    产物可以落在 out_root 或它的兄弟分片目录（<ue_out>/part_*/<sid>）——重跑时换分片数不必重转已完成的 case。"""
    sid = f"{archive}__{os.path.basename(case_dir.rstrip('/'))}"
    cands = [os.path.join(out_root, sid)] + glob.glob(os.path.join(os.path.dirname(out_root.rstrip("/")), "part_*", glob.escape(sid)))
    od = next((c for c in cands if os.path.isfile(os.path.join(c, "opencv_cameras.json"))), cands[0])
    jp = os.path.join(od, "opencv_cameras.json")
    if not os.path.isfile(jp):
        return ""
    try:
        n_src = len(json.load(open(os.path.join(case_dir, "cameras.json"), encoding="utf-8"))["frames"])
        d = json.load(open(jp, encoding="utf-8"))
        ok = len(d["frames"]) == n_src and all(
            (not fr.get("depth_path")) or os.path.isfile(os.path.join(od, fr["depth_path"])) for fr in d["frames"])
        return jp if ok else ""
    except Exception:  # noqa: BLE001 — 残缺 json 视为未完成
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="UE 417（含 24-bit 深度）→ E6-2 训练契约")
    ap.add_argument("--src", required=True, help="datasets/ue_20261214_417（含 <archive>/<case>）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--archives", default="", help="逗号分隔的 archive 目录名（分份并行用）")
    ap.add_argument("--shard", default="", help="k/n：本进程只转 cases[k::n]（archive 内再分片并行）")
    ap.add_argument("--reverse", action="store_true", help="倒序处理（尾段加速：与正向进程在同一分片上相向而行，靠 --skip-existing 汇合）")
    ap.add_argument("--limit", type=int, default=0, help="只转前 N 个 case（0 = 全量）")
    ap.add_argument("--crop-size", type=int, default=0, help="底部居中方窗边长；0 = 不裁（默认，同 91 组全幅）")
    ap.add_argument("--depth-size", type=int, default=1024, help="深度 npy 边长（NEAREST 缩存）；0 = 原生 2048")
    ap.add_argument("--erode-px", type=int, default=2, help="源分辨率上远侧腐蚀像素数（默认 2，缩存后 ≥1）")
    ap.add_argument("--max-dist", type=float, default=500.0)
    ap.add_argument("--frame-window-mode", default="video", choices=["video", "random"],
                    help="写入 json 顶层 frame_window_mode（random = 无序视角采样补丁）；默认 video")
    ap.add_argument("--skip-existing", action="store_true", help="已完成且完好的 case 跳过（重跑/重试用）")
    a = ap.parse_args()
    if not os.path.isdir(a.src):
        sys.exit(f"❌ --src 不存在: {a.src}")
    if a.crop_size and a.crop_size != a.depth_size and a.depth_size > a.crop_size:
        a.depth_size = a.crop_size
    archives = sorted(d for d in glob.glob(os.path.join(a.src, "*_archive")) if os.path.isdir(d))
    if a.archives:
        want = set(a.archives.split(","))
        archives = [d for d in archives if os.path.basename(d) in want]
    cases = [(os.path.basename(arch), c) for arch in archives for c in sorted(glob.glob(os.path.join(arch, "*", "")))
             if os.path.isfile(os.path.join(c, "cameras.json"))]
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        cases = cases[k::n]
    if a.reverse:
        cases = cases[::-1]
    if a.limit:
        cases = cases[: a.limit]
    os.makedirs(os.path.join(a.out, "lists"), exist_ok=True)
    print(f"🚀 [23i] UE 417 → {a.out}  archive {len(archives)}  case {len(cases)}  crop {a.crop_size}  "
          f"depth-size {a.depth_size}  erode {a.erode_px} px  window {a.frame_window_mode}  skip-existing {a.skip_existing}")
    rows, ok_list, t0 = [], [], time.time()
    for i, (arch, c) in enumerate(cases, 1):
        sid = f"{arch}__{os.path.basename(c.rstrip('/'))}"
        done_json = existing_json(c, arch, a.out) if a.skip_existing else ""
        if done_json:
            r = {"scene": sid, "status": "skip", "reason": "已存在且完好，跳过（计入清单）"}
        else:
            try:
                r = convert_case(c, arch, a.out, a.crop_size, a.depth_size, a.erode_px, a.max_dist, a.frame_window_mode)
            except Exception as e:  # noqa: BLE001 — 单 case 失败（含 SATA 读错误）记录后继续
                r = {"scene": sid, "status": "fail", "reason": f"{type(e).__name__}: {e}"}
        for k in ("frames", "valid_frac", "depth_p50", "center_spread_m"):
            r.setdefault(k, "")
        rows.append(r)
        # skip-existing 跳过的 case 已在上次运行成功，同样计入清单；真 skip（帧数不足等）没有 json，不计
        if r["status"] in ("ok", "warn"):
            ok_list.append(os.path.abspath(os.path.join(a.out, sid, "opencv_cameras.json")))
        elif r["status"] == "skip" and done_json:
            ok_list.append(os.path.abspath(done_json))
        if i % 5 == 0 or i == len(cases):
            cnt = {s: sum(x["status"] == s for x in rows) for s in ("ok", "warn", "skip", "fail")}
            print(f"  [{i}/{len(cases)}] ok={cnt['ok']} warn={cnt['warn']} skip={cnt['skip']} fail={cnt['fail']}  {time.time()-t0:.0f}s")
    fails = [x for x in rows if x["status"] == "fail"]
    for x in fails:
        print(f"  ❌ {x['scene']}: {x['reason']}")
    with open(os.path.join(a.out, "lists", "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(ok_list) + ("\n" if ok_list else ""))
    keys = ["scene", "status", "frames", "valid_frac", "depth_p50", "center_spread_m", "reason"]
    with open(os.path.join(a.out, "split_report.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    vf = np.array([r["valid_frac"] for r in rows if r["status"] in ("ok", "warn")])
    print(f"✅ 清单 {len(ok_list)} case → {a.out}/lists/train.txt"
          + (f"；深度有效像素占比 med {np.median(vf):.3f}" if vf.size else ""))
    print("🎉 [23i] Done." if ok_list else "❌ [23i] 没有成功 case")
    return 0 if ok_list else 1


if __name__ == "__main__":
    sys.exit(main())

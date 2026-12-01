#!/usr/bin/env python3
"""23a_prepare_ue.py — UE 批量渲染包 → FineSplat 官方训练契约（头肩裁剪版）。

与 23_prepare_dl3dv.py 的关系：**同一个输出契约**（`opencv_cameras.json` + `images_8/`），
只是输入换成 UE 渲染包，且多了一步「头肩裁剪」——这一步不是可选项，是精度前提。

输入（每个资产一个目录，`_19` 是渲染输出子目录，自动发现）：
  <root>/<asset>/_19/cam_000/FinalImage/frame_0000.png          2048×2048 RGBA
  <root>/<asset>/_19/cam_000/FinalImageHumanMask/frame_0000.png 二值 0/255
  <root>/<asset>/_19/cam_000/FinalImageDepths/frame_0000.png    16bit，单位 mm
  <root>/<asset>/_19/cam_000/cameras/frame_0000.json            {width,height,K,c2w,w2c}
  cam_001/002/003 是 wide/main/tele 三个**同位置定焦**机位，各只有 1 帧 —— 无法成多视角桶，
  本脚本不导出（评测时想要细节对照位可单独取用）。

为什么必须裁剪（2026-12-01 实测 e883… 样本族）：
  2048² 原画幅里人像只占 6.5~11.8%，头部宽度仅 267px ≈ 画幅 13%；
  整帧缩到 224² 训练分辨率后头部只剩 ~29px，五官学不到。
  按头肩固定窗裁到 ~680² 再存 512²，头部 224² 口径下 ~85px。

为什么是**固定窗**而不是逐帧裁：实测头部中心在 138 帧轨迹内漂移 <5px
  （cx 1020~1028, cy 113~117 相对 bbox 顶），固定窗能保证各视角主点一致；
  逐帧裁会让主点逐帧漂移，破坏「静态针孔相机」假设。

输出：
  <out>/<split>/<asset>/opencv_cameras.json   契约同 23 号（frames: file_path/w/h/fx/fy/cx/cy/w2c）
  <out>/<split>/<asset>/images_8/frame_XXXXX.png
  <out>/<split>/<asset>/masks/frame_XXXXX.png          （--no-masks 可关）
  <out>/<split>/<asset>/scene_meta.json        裁剪窗/头部框/深度统计/可用桶（评测 ROI 用）
  <out>/<split>_scenes.txt                     成功资产 id，一行一个

用法：
  python 23a_prepare_ue.py --verify                       # 单资产几何自检（重投影闭环）
  python 23a_prepare_ue.py --src /data/00950754/datasets/ue53_portrait \
      --out /data/sata/00950754/ue/ue53_fs --split train --limit 3        # 试转 3 个
  python 23a_prepare_ue.py --src ... --out ... --workers 8                # 全量（断点续跑）

依赖 Pillow + numpy（finesplat env 已装）。逐资产断点续跑：json 存在且帧数一致即跳过。
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.exit("❌ 需要 Pillow（finesplat env 已装）：pip install pillow")

IMG_DIR = "images_8"
MASK_DIR = "masks"
# 头高 ≈ bbox 高度 1/6：从人像 bbox 顶端往下切这一段，其宽度即头宽。
# 该比例是「头-shoulder 裁剪」的经验锚点，宁可略大（把脖子带进来）也不要切掉头顶。
HEAD_BAND_FRAC = 1.0 / 6.0


# ---------------------------------------------------------------- 通用小工具
def _even8(x: float) -> int:
    n = int(round(x))
    n -= n % 8
    return max(n, 8)


def _det3(R: np.ndarray) -> float:
    return float(np.linalg.det(R))


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _load_bucket_fn():
    """复用 19_convert_train_data.usable_buckets，避免两处桶门槛表各写一份。"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "19_convert_train_data.py")
    if not os.path.isfile(p):
        return None
    spec = importlib.util.spec_from_file_location("_conv19", p)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return getattr(mod, "usable_buckets", None)


# ---------------------------------------------------------------- 输入发现
def discover_assets(root: str) -> list[tuple[str, str]]:
    """返回 [(asset_id, cam000_dir)]。

    子目录命名不统一（实测有 `_19` / `Et_19` 两种），所以不写死名字：
    依次试 <asset>/ 本身与 <asset>/*/ 两层，取第一个含 cam_000/cameras 的目录。
    """
    out: list[tuple[str, str]] = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        cands = [d]
        try:
            cands += [os.path.join(d, s) for s in sorted(os.listdir(d)) if os.path.isdir(os.path.join(d, s))]
        except OSError:
            pass
        hit = None
        for cand in cands:
            cam = os.path.join(cand, "cam_000")
            if os.path.isdir(os.path.join(cam, "cameras")):
                hit = cam
                break
        if hit:
            out.append((name, hit))
        else:
            print(f"⚠️ 跳过 {name}：两层内找不到 cam_000/cameras（不是 UE 渲染包？）")
    return out


def read_cameras(cam_dir: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(cam_dir, "cameras", "*.json")))
    if not files:
        sys.exit(f"❌ {cam_dir}/cameras 下没有 json")
    frames = []
    for i, f in enumerate(files):
        j = load_json(f)
        frames.append({
            "idx": i,
            "K": np.asarray(j["K"], dtype=np.float64),
            "w2c": np.asarray(j["w2c"], dtype=np.float64),
            "w": int(j["width"]),
            "h": int(j["height"]),
            "frame": int(j.get("frame", i)),
        })
    return frames


def _img_paths(cam_dir: str, sub: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(cam_dir, sub, "*.png")))
    return files


# ---------------------------------------------------------------- 几何自检
def check_geo(frames: list[dict], cam_dir: str, sample: int = 6) -> dict:
    """三条判据：det(R)=+1、主点贴在画面中心、mask 质心落在 +z 方向。

    第三条是关键——它同时钉住 w2c 手性与相机轴向（OpenCV: x右 y下 z前）。
    实测 dot ≈ 0.94（质心略低于光轴，符合人像取景）。阈值放到 0.5 是为了容忍头部偏离光轴。
    """
    idx = np.linspace(0, len(frames) - 1, min(sample, len(frames))).round().astype(int)
    masks = _img_paths(cam_dir, "FinalImageHumanMask")
    depths = _img_paths(cam_dir, "FinalImageDepths")
    dots, depth_med = [], []
    for i in idx:
        fr = frames[int(i)]
        R = fr["w2c"][:3, :3]
        det = _det3(R)
        if abs(det - 1.0) > 1e-4:
            sys.exit(f"❌ frame {fr['idx']} det(R)={det:.6f} ≠ +1（w2c 不是合法旋转）")
        K = fr["K"]
        if abs(K[0, 2] - fr["w"] / 2.0) > 0.02 * fr["w"] or abs(K[1, 2] - fr["h"] / 2.0) > 0.02 * fr["h"]:
            sys.exit(f"❌ frame {fr['idx']} 主点 ({K[0,2]:.1f},{K[1,2]:.1f}) 不在画面中心——内参口径可能不是原图")
        if not masks:
            continue
        m = np.asarray(Image.open(masks[fr["idx"]]))[..., 0] > 127
        if not m.any():
            continue
        ys, xs = np.nonzero(m)
        u, v = float(xs.mean()), float(ys.mean())
        d_mm = float("nan")
        if depths:
            dd = np.asarray(Image.open(depths[fr["idx"]])).astype(np.float32)
            d_mm = float(dd[int(v), int(u)])
            depth_med.append(d_mm)
        d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        d /= np.linalg.norm(d)
        dots.append(float((R @ d) @ R[:, 2]))
    if dots and min(dots) < 0.5:
        sys.exit(f"❌ mask 质心方向与相机 +z 夹角异常（min dot={min(dots):.3f}）——w2c 手性/轴向不对")
    return {
        "dot_z_min": round(min(dots), 4) if dots else None,
        "depth_mm_median_median": round(float(np.median(depth_med)), 1) if depth_med else None,
    }


# ---------------------------------------------------------------- 裁剪窗
def head_stats(cam_dir: str, frames: list[dict], sample: int = 12) -> dict:
    """在若干帧上量头部：bbox 顶端往下 1/6 带内的 mask 宽度与质心（原图坐标）。"""
    masks = _img_paths(cam_dir, "FinalImageHumanMask")
    if len(masks) != len(frames):
        sys.exit(f"❌ mask 帧数 {len(masks)} != 相机帧数 {len(frames)}")
    idx = np.linspace(0, len(frames) - 1, min(sample, len(frames))).round().astype(int)
    head_w, cxs, cys, body_tops, body_hs = [], [], [], [], []
    for i in idx:
        m = np.asarray(Image.open(masks[int(i)]))[..., 0] > 127
        if not m.any():
            continue
        ys, xs = np.nonzero(m)
        top, bot = int(ys.min()), int(ys.max())
        h = bot - top
        band = m[top: top + max(int(round(h * HEAD_BAND_FRAC)), 8), :]
        yy, xx = np.nonzero(band)
        if xx.size == 0:
            continue
        head_w.append(float(xx.max() - xx.min()))
        cxs.append(float(xx.mean()))
        cys.append(float(top + yy.mean()))          # 绝对坐标（之前打印的是相对量，别再踩）
        body_tops.append(float(top))
        body_hs.append(float(h))
    if not head_w:
        sys.exit("❌ 所有采样帧 mask 为空——数据不对")
    return {
        "head_w_px": head_w,
        "head_cx": cxs,
        "head_cy": cys,
        "body_top": body_tops,
        "body_h": body_hs,
    }


def compute_crop(st: dict, W: int, H: int, crop_scale: float, head_top_frac: float,
                 min_size: int) -> dict:
    """固定窗：宽 = crop_scale × 头宽 p90，头部质心放在窗内 head_top_frac 高度处。"""
    hw = float(np.percentile(st["head_w_px"], 90))
    cx = float(np.median(st["head_cx"]))
    cy = float(np.median(st["head_cy"]))
    size = _even8(crop_scale * hw)
    size = max(min_size, min(size, min(W, H)))
    x0 = int(round(cx - size / 2.0))
    y0 = int(round(cy - head_top_frac * size))
    x0 = max(0, min(x0, W - size))
    y0 = max(0, min(y0, H - size))
    # 覆盖检查：固定窗必须把每帧的头部整块包住（包不住就说明轨迹漂移超过了窗，要放大）
    uncovered = 0
    for hcx, hcy, hw_i in zip(st["head_cx"], st["head_cy"], st["head_w_px"]):
        if not (x0 <= hcx - hw_i / 2 and hcx + hw_i / 2 <= x0 + size
                and y0 <= hcy - hw_i / 2 and hcy + hw_i / 2 <= y0 + size):
            uncovered += 1
    return {
        "x0": x0, "y0": y0, "size": size,
        "head_w_px_p90": round(hw, 1),
        "head_cx_med": round(cx, 1), "head_cy_med": round(cy, 1),
        "head_top_frac": head_top_frac,
        "covered_frames": len(st["head_cx"]) - uncovered,
        "sampled_frames": len(st["head_cx"]),
    }


# ---------------------------------------------------------------- 单资产转换
def convert_asset(args_tuple) -> tuple[str, str, str]:
    asset_id, cam_dir, out_root, split, opt = args_tuple
    out_scene = os.path.join(out_root, split, asset_id)
    json_path = os.path.join(out_scene, "opencv_cameras.json")
    frames = read_cameras(cam_dir)

    if os.path.isfile(json_path):
        try:
            prev = load_json(json_path)
            if len(prev.get("frames", [])) == len(frames):
                return asset_id, "skip", f"{len(frames)} 帧已存在"
        except Exception:  # noqa: BLE001 —— 坏 json 直接重转
            pass

    if opt["dry"]:
        return asset_id, "dry", f"{len(frames)} 帧"

    geo = check_geo(frames, cam_dir)
    W, H = frames[0]["w"], frames[0]["h"]
    if any(f["w"] != W or f["h"] != H for f in frames):
        sys.exit(f"❌ {asset_id} 分辨率不一致（多机位混在一个轨迹里了？）")
    crop = compute_crop(head_stats(cam_dir, frames), W, H,
                        opt["crop_scale"], opt["head_top_frac"], opt["min_size"])

    imgs = _img_paths(cam_dir, "FinalImage")
    masks = _img_paths(cam_dir, "FinalImageHumanMask")
    if len(imgs) != len(frames):
        sys.exit(f"❌ {asset_id} 图像帧数 {len(imgs)} != 相机数 {len(frames)}")

    os.makedirs(os.path.join(out_scene, IMG_DIR), exist_ok=True)
    if opt["masks"]:
        os.makedirs(os.path.join(out_scene, MASK_DIR), exist_ok=True)

    x0, y0, size = crop["x0"], crop["y0"], crop["size"]
    out_size = opt["size"]
    s = out_size / float(size)          # 裁剪窗 → 存盘尺寸的缩放
    box = (x0, y0, x0 + size, y0 + size)

    out_frames = []
    for i, fr in enumerate(frames):
        dst_name = "frame_%05d.png" % i
        with Image.open(imgs[i]) as im:
            im.convert("RGB").crop(box).resize((out_size, out_size), Image.LANCZOS).save(
                os.path.join(out_scene, IMG_DIR, dst_name), optimize=True)
        if opt["masks"] and masks:
            with Image.open(masks[i]) as mk:
                mk.convert("L").crop(box).resize((out_size, out_size), Image.NEAREST).save(
                    os.path.join(out_scene, MASK_DIR, dst_name), optimize=True)
        K = fr["K"].copy()
        # 裁剪只平移主点、不换焦距；再按存盘缩放（等比）
        K[0, 2] -= x0
        K[1, 2] -= y0
        K = K * s
        K[2, 2] = 1.0
        out_frames.append({
            "file_path": f"{IMG_DIR}/{dst_name}",
            "w": out_size,
            "h": out_size,
            "fx": round(float(K[0, 0]), 6),
            "fy": round(float(K[1, 1]), 6),
            "cx": round(float(K[0, 2]), 6),
            "cy": round(float(K[1, 2]), 6),
            "w2c": [[round(float(v), 9) for v in row] for row in fr["w2c"].tolist()],
        })

    dump_json(json_path, {"scene_name": asset_id, "frames": out_frames})

    bucket_fn = _load_bucket_fn()
    buckets = None
    if bucket_fn is not None:
        try:
            buckets = list(bucket_fn(len(frames)))
        except Exception:  # noqa: BLE001
            buckets = None
    dump_json(os.path.join(out_scene, "scene_meta.json"), {
        "asset": asset_id,
        "source_cam_dir": cam_dir,
        "n_frames": len(frames),
        "src_wh": [W, H],
        "crop": crop,
        "out_size": out_size,
        "head_w_px_out": round(crop["head_w_px_p90"] * s, 1),
        "head_w_px_at_224": round(crop["head_w_px_p90"] * s * 224.0 / out_size, 1),
        "geom": geo,
        "usable_buckets": buckets,
        "note": "masks/ 与 scene_meta.json 仅供评测 ROI，不进训练契约；训练只读 opencv_cameras.json + images_8/",
    })
    return asset_id, "ok", f"{len(frames)} 帧 crop={size}→{out_size} 头宽@224={crop['head_w_px_p90']*s*224.0/out_size:.0f}px"


# ---------------------------------------------------------------- 自检（几何闭环）
def verify_geometry(src: str, out_root: str, opt: dict) -> int:
    """跨帧投影闭环：第 i 帧头部 3D 点投影到第 j 帧，落点必须落在 j 帧人像 mask 内。

    为什么不用「原图质心 vs 裁剪后质心」：裁剪窗口会切掉身体，质心随裁剪漂移，
    那个判据本身就不成立（实测偏 200~300px 全是它造成的假阳性）。
    跨帧投影才是真判据——位姿手性/轴向错、内参口径错、裁剪偏移错，都会让落点飞出 mask。
    """
    assets = discover_assets(src)
    if not assets:
        print("❌ 没发现资产目录")
        return 1
    asset_id, cam_dir = assets[0]
    aid, status, detail = convert_asset((asset_id, cam_dir, out_root, "train", {**opt, "dry": False}))
    if status not in ("ok", "skip"):
        print(f"❌ 转换失败：{status} {detail}")
        return 1
    scene = os.path.join(out_root, "train", asset_id)
    frames_src = read_cameras(cam_dir)
    frames_out = load_json(os.path.join(scene, "opencv_cameras.json"))["frames"]
    masks_src = _img_paths(cam_dir, "FinalImageHumanMask")
    depths_src = _img_paths(cam_dir, "FinalImageDepths")

    idx = list(np.linspace(0, len(frames_src) - 1, 6).round().astype(int))
    out_masks = {}
    for i in idx:
        p = os.path.join(scene, MASK_DIR, "frame_%05d.png" % int(i))
        out_masks[int(i)] = np.asarray(Image.open(p)) > 127

    def head_point(i: int):
        """第 i 帧：源图头部带质心 + 该像素深度 → 世界点（轴向 z，单位 m）。"""
        fr = frames_src[i]
        K = fr["K"]
        m = np.asarray(Image.open(masks_src[i]))[..., 0] > 127
        ys, xs = np.nonzero(m)
        top = int(ys.min())
        band = m[top: top + max(int(round((ys.max() - top) * HEAD_BAND_FRAC)), 8), :]
        yy, xx = np.nonzero(band)
        hu, hv = float(xx.mean()), float(top + yy.mean())
        z = float(np.asarray(Image.open(depths_src[i])).astype(np.float32)[int(hv), int(hu)]) / 1000.0
        Xc = np.array([(hu - K[0, 2]) / K[0, 0] * z, (hv - K[1, 2]) / K[1, 1] * z, z])
        R, t = fr["w2c"][:3, :3], fr["w2c"][:3, 3]
        return -R.T @ t + R.T @ Xc

    hit, total, worst = 0, 0, 0.0
    for i in idx:
        Xw = head_point(int(i))
        for j in idx:
            if int(j) == int(i):
                continue
            fo = frames_out[int(j)]
            R, t = np.asarray(fo["w2c"])[:3, :3], np.asarray(fo["w2c"])[:3, 3]
            Xc = R @ Xw + t
            if Xc[2] <= 0:
                print(f"⚠️ 帧 {i}→{j} 落在相机背后（位姿可疑）")
                total += 1
                continue
            K = np.array([[fo["fx"], 0, fo["cx"]], [0, fo["fy"], fo["cy"]], [0, 0, 1]])
            p = K @ Xc
            u, v = p[0] / p[2], p[1] / p[2]
            total += 1
            mj = out_masks[int(j)]
            ui, vi = int(round(u)), int(round(v))
            inside = (0 <= ui < mj.shape[1] and 0 <= vi < mj.shape[0])
            if inside and mj[max(vi - 2, 0): vi + 3, max(ui - 2, 0): ui + 3].any():
                hit += 1
            else:
                worst = max(worst, float(np.hypot(u - 256, v - 256)))
    rate = hit / total if total else 0.0
    print(f"🔁 跨帧投影：{hit}/{total} 个落点命中目标帧人像 mask（2px 容差）")
    if rate < 0.85:
        print(f"❌ 命中率 {rate:.0%} < 85% —— 位姿/内参/裁剪至少一处口径错（最远偏离中心 {worst:.0f}px）")
        return 1
    print("✅ verify 通过")
    return 0


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="UE 渲染包 → FineSplat 训练契约（头肩裁剪）")
    ap.add_argument("--src", default="/data/00950754/datasets/ue53_portrait")
    ap.add_argument("--out", default="/data/sata/00950754/ue/ue53_fs")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--size", type=int, default=512, help="存盘边长（默认 512；训练会再缩到 224）")
    ap.add_argument("--crop-scale", type=float, default=2.6, help="窗宽 = 该系数 × 头宽 p90")
    ap.add_argument("--head-top-frac", type=float, default=0.30, help="头部质心在窗内的高度占比")
    ap.add_argument("--min-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-masks", action="store_true", help="不导出裁剪后的 mask（省 IO）")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    opt = {
        "size": args.size,
        "crop_scale": args.crop_scale,
        "head_top_frac": args.head_top_frac,
        "min_size": args.min_size,
        "masks": not args.no_masks,
        "dry": args.dry,
    }
    if args.verify:
        return verify_geometry(args.src, args.out, opt)

    assets = discover_assets(args.src)
    if args.limit:
        assets = assets[: args.limit]
    if not assets:
        print(f"❌ {args.src} 下没有可用资产")
        return 1
    print(f"🚀 UE→FineSplat：{len(assets)} 个资产 → {args.out}/{args.split}/  "
          f"crop_scale={args.crop_scale} size={args.size} workers={args.workers}")

    os.makedirs(os.path.join(args.out, args.split), exist_ok=True)
    jobs = [(aid, cam, args.out, args.split, opt) for aid, cam in assets]

    ok_ids, fails = [], []
    if args.workers <= 1:
        results = [convert_asset(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(convert_asset, j): j[0] for j in jobs}
            for fu in as_completed(futs):
                results.append(fu.result())

    for aid, st, detail in results:
        if st in ("ok", "skip", "dry"):
            ok_ids.append(aid)
            print(f"  {'✅' if st == 'ok' else '⏭️'} {aid}  {detail}")
        else:
            fails.append((aid, detail))
            print(f"  ❌ {aid}  {detail}")

    lst = os.path.join(args.out, f"{args.split}_scenes.txt")
    if ok_ids and not args.dry:
        with open(lst, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(sorted(ok_ids)) + "\n")
        print(f"✅ {args.split}_scenes.txt: {len(ok_ids)} 个 → {lst}")
    if fails:
        print(f"⚠️ 失败 {len(fails)} 个：{fails[:5]}")
        return 1
    print("🎉 Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

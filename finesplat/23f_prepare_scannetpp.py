#!/usr/bin/env python3
# 23f_prepare_scannetpp.py — ScanNet++（iPhone RGB + LiDAR depth）→ E6-2 训练契约（带深度）。
#
# 输入：<src>/<scene_id>/iphone/{rgb.mkv, rgb_mask.mkv, depth.bin, pose_intrinsic_imu.json}
#   - rgb.mkv / rgb_mask.mkv：1920×1440 @60fps；视频第 n 帧 ↔ JSON 键 frame_{n:06d} ↔ depth.bin 第 n 条记录
#   - depth.bin：每条 = 4 字节小端长度 + LZ4 block；解出 192×256 uint16（毫米）→ ÷1000 米
#     （官方 iphone.prepare_iphone_data 同款解码；LZ4 失败时回退 zlib float32 米）。2K/960P 无此格式。
#   - pose_intrinsic_imu.json：每帧 {pose(原始 ARKit c2w), aligned_pose(对齐 mesh 尺度 c2w), intrinsic(1920×1440 RGB K), ...}
#
# 位姿/深度口径（2026-12-29 场景 00777c41d4 实测）：
#   - aligned_pose 是 c2w、OpenCV 手性（x 右 y 下 z 前）、mesh 米制；跨帧重投影深度中位相对误差 0.37%（0→120 帧，
#     2 s）；w2c 解释或翻转手性均明显变差 → 写 w2c = inv(aligned_pose)。
#   - 深度是平面 z（按射线距离解释误差 ~9% 已排除）；深度图 192×256 与 RGB 同 FOV（1/7.5），
#     K_depth = S K_rgb S^-1（S=256/1920=192/1440）；z → 射线距离 dist = z·‖K_depth^-1[u,v,1]‖。
#   - 备注：iphone/colmap 的 919 帧 OPENCV 位姿带 k1/k2/p1/p2 畸变，但跨帧深度一致性并不优于 aligned_pose +
#     ARKit 针孔内参（实测同量级、略抖），所以本版用更简单的 aligned_pose 路线；colmap 路线留下次再议。
#
# 输出（与 81 / 23g / 23h / 23i / 23j 同契约）：
#   <out>/<scene_id>/opencv_cameras.json   scene_name = scannetpp__<scene_id>；frames: file_path(本产物 rgb/*.jpg 绝对路径) /
#       depth_path(相对) / w,h / fx,fy,cx,cy / w2c
#   <out>/<scene_id>/rgb/frame.XXXXXX.jpg   从 mkv 解出的选定帧；默认预缩到 1024×768（4:3，768² 训练的 cover/crop 几何）
#   <out>/<scene_id>/depth/frame.XXXXXX.npy float16 射线距离（米），无效 = 0；保持 LiDAR 原生 256×192（4:3 与 RGB 一致）
#   <out>/lists/{train,val,test}.txt（分片时 *_kofn.txt，由 19 号 merge）；<out>/split_report.csv
#
# ⚠️ nvs_test 的 50 个场景官方不提供 depth.bin：自动降级为 RGB-only（depth_path=""），只进 test 列表；\n#   nvs_sem_train(856) / nvs_sem_val(50) 全部有 depth.bin。\n#\n# 深度处理（E6-2 §1.4 ②③④）：valid = mask>127 & z>0 & z<0.95·max_dist；远侧腐蚀默认 1 px（在 256×192 上，≈1 个
#   LiDAR 像素，也≈768 训练网格的 4 px；loader 之后仍会在训练网格再做 2 px 远侧腐蚀）。不做平面拟合筛点。
#
# 帧抽取：--frame-stride 默认 10（10,110 帧 → 1,011 帧/场景，等效 6 fps）；全帧 1 万帧/场景会让 RGB 解码与落盘
#   翻 10 倍且视角冗余，没有收益。RGB 默认 --rgb-width 1024（=768 训练时 cover-resize 后的实际输入，loader 直接
#   裁 768×768，不再每轮重采样）；要更高分辨率（2K）训练时必须重跑到新的 --out 目录并传 --rgb-width 1920（源上限\n#   1920×1440，不到 2K；重跑会按 --rgb-width/1920 重算 json 的 K）；深度 npy 是 LiDAR 原生 256×192，与 RGB 预缩无关。
#
# 用法（H100 登录节点，CPU；--shard k/n 分片并行，--skip-existing 只补失败）：
#   python finesplat/23f_prepare_scannetpp.py --src <datasets/scannetpp_raw/data> --out <datasets/scannetpp_fs> --limit 1
#   python finesplat/23f_prepare_scannetpp.py --src ... --out ... --shard 0/16 --skip-existing
#   python finesplat/23f_prepare_scannetpp.py --src ... --out ... --audit 3    # 对已转换产物做一致性抽检
from __future__ import annotations

import argparse
import csv
import importlib.util as _ilu
import json
import os
import sys
import time
import zlib

import cv2
import numpy as np

# 分片并行时避免 OpenCV 默认按节点核数（192）开线程池，16 进程会严重超订
cv2.setNumThreads(2)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = _ilu.spec_from_file_location("_p23g", os.path.join(_HERE, "23g_prepare_blendedmvs.py"))
_p23g = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_p23g)
z_to_ray, erode_far_side = _p23g.z_to_ray, _p23g.erode_far_side

# ScanNet++ iPhone 原始分辨率（文档 + 场景 00777c41d4 实测）
RGB_W, RGB_H = 1920, 1440
DEPTH_W, DEPTH_H = 256, 192

try:
    import lz4.block as _lz4_block
except Exception:  # noqa: BLE001 — twoxplat env 未装 lz4 时走纯 Python 回退
    _lz4_block = None


def _lz4_py(src: bytes, usize: int) -> bytes:
    """纯 Python LZ4 block 解压（兜底用；已与 lz4.block 对齐验证）。"""
    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        token = src[i]
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        out += src[i:i + lit]
        i += lit
        if i >= n:
            break
        off = src[i] | (src[i + 1] << 8)
        i += 2
        mlen = token & 15
        if mlen == 15:
            while True:
                b = src[i]
                i += 1
                mlen += b
                if b != 255:
                    break
        mlen += 4
        start = len(out) - off
        if off >= mlen:
            out += out[start:start + mlen]
        else:
            for k in range(mlen):
                out.append(out[start + k])
    if len(out) != usize:
        raise ValueError(f"LZ4 解压长度 {len(out)} != {usize}")
    return bytes(out)


def lz4_decompress(src: bytes, usize: int) -> bytes:
    if _lz4_block is not None:
        return _lz4_block.decompress(src, uncompressed_size=usize)
    return _lz4_py(src, usize)


def decode_depth_record(data: bytes) -> np.ndarray:
    """depth.bin 单条记录 → 米制平面 z（192×256 float32）。LZ4→uint16 mm；zlib→float32 m。"""
    try:
        raw = lz4_decompress(data, DEPTH_W * DEPTH_H * 2)
        return np.frombuffer(raw, dtype=np.uint16).reshape(DEPTH_H, DEPTH_W).astype(np.float32) * 0.001
    except Exception:  # noqa: BLE001 — 回退官方 zlib float32 分支
        raw = zlib.decompress(data, wbits=-zlib.MAX_WBITS)
        return np.frombuffer(raw, dtype=np.float32).reshape(DEPTH_H, DEPTH_W).copy()


def read_ids(path: str) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out


def load_splits(splits_dir: str) -> dict:
    """官方划分：nvs_sem_train / nvs_sem_val / nvs_test → {scene_id: train|val|test}。"""
    mapping = {}
    for split, fn in (("train", "nvs_sem_train.txt"), ("val", "nvs_sem_val.txt"), ("test", "nvs_test.txt")):
        p = os.path.join(splits_dir, fn)
        if os.path.isfile(p):
            for sid in read_ids(p):
                mapping[sid] = split
    return mapping


def existing_json(out_root: str, sid: str) -> str:
    """已存在且所有 file_path / depth_path 完好的 json 才视为完成。"""
    jp = os.path.join(out_root, sid, "opencv_cameras.json")
    if not os.path.isfile(jp):
        return ""
    try:
        d = json.load(open(jp, encoding="utf-8"))
        fr = d.get("frames", [])
        if len(fr) < 2:
            return ""
        for x in fr:
            if not os.path.isfile(x.get("file_path", "")):
                return ""
            rel = x.get("depth_path") or ""
            if rel and not os.path.isfile(os.path.join(os.path.dirname(jp), rel)):
                return ""
        return jp
    except Exception:  # noqa: BLE001 — 残缺 json 视为未完成
        return ""


def convert_scene(scene_dir: str, sid: str, out_root: str, stride: int, erode_px: int,
                  max_dist: float, rgb_width: int) -> dict:
    ip = os.path.join(scene_dir, "iphone")
    rgb_mkv = os.path.join(ip, "rgb.mkv")
    mask_mkv = os.path.join(ip, "rgb_mask.mkv")
    depth_bin = os.path.join(ip, "depth.bin")
    pose_json = os.path.join(ip, "pose_intrinsic_imu.json")
    # nvs_test 的 50 个场景官方不提供 depth.bin（也没有 LiDAR 深度）；这些场景自动降级为 RGB-only
    # （depth_path=""，只用于 RGB 评测/查看），train/val 的 906 个场景都有 depth.bin。
    has_depth = os.path.isfile(depth_bin)
    for p in ([rgb_mkv, mask_mkv, pose_json] + ([depth_bin] if has_depth else [])):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"缺 {p}")
    pj = json.load(open(pose_json, encoding="utf-8"))
    fid_keys = {}
    for k in pj.keys():
        if k.startswith("frame_"):
            try:
                fid_keys[int(k[6:])] = k
            except ValueError:
                pass
    ids = sorted(fid_keys)
    sel = ids[::max(1, stride)]
    if len(sel) < 2:
        return {"scene": sid, "status": "skip", "frames": 0, "valid_frac": 0.0,
                "depth_p50": float("nan"), "hole_frac": float("nan"), "sec": 0.0, "reason": "帧数不足"}
    rw = int(rgb_width) if rgb_width and rgb_width > 0 else RGB_W
    rh = int(round(rw * RGB_H / RGB_W))
    od = os.path.join(out_root, sid)
    rgb_dir = os.path.join(od, "rgb")
    ddir = os.path.join(od, "depth")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(ddir, exist_ok=True)
    cap = cv2.VideoCapture(rgb_mkv)
    capm = cv2.VideoCapture(mask_mkv)
    if not cap.isOpened() or not capm.isOpened():
        cap.release()
        capm.release()
        raise RuntimeError("cv2 打不开 rgb.mkv / rgb_mask.mkv")
    df = open(depth_bin, "rb") if has_depth else None
    want = set(sel)
    maxid = sel[-1]
    frames, vfr, p50, holes = [], [], [], []
    t0 = time.time()
    try:
        for fi in range(maxid + 1):
            n = 0
            if has_depth:
                hdr = df.read(4)
                if len(hdr) < 4:
                    raise EOFError(f"depth.bin 在帧 {fi} 提前结束（需要到 {maxid}）")
                n = int.from_bytes(hdr, "little")
            ok1 = cap.grab()
            okm = capm.grab()
            if fi not in want:
                if has_depth:
                    df.seek(n, 1)
                continue
            if not ok1 or not okm:
                raise RuntimeError(f"mkv 在帧 {fi} 读取失败（rgb={ok1} mask={okm}）")
            z = None
            if has_depth:
                data = df.read(n)
                if len(data) != n:
                    raise EOFError(f"depth.bin 帧 {fi} 数据不完整（{len(data)}/{n}）")
                z = decode_depth_record(data)
            ok1, rgb = cap.retrieve()
            okm, mask = capm.retrieve()
            if not ok1 or not okm:
                raise RuntimeError(f"mkv retrieve 失败（帧 {fi}）")
            if rgb.shape[0] != RGB_H or rgb.shape[1] != RGB_W:
                raise ValueError(f"RGB 帧尺寸 {rgb.shape[:2]} != {(RGB_H, RGB_W)}")
            mask_gray = mask[..., 0] if mask.ndim == 3 else mask
            if (rw, rh) != (RGB_W, RGB_H):
                rgb_out = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)
            else:
                rgb_out = rgb
            jpg = os.path.join(rgb_dir, f"frame.{fi:06d}.jpg")
            if not cv2.imwrite(jpg, rgb_out, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise IOError(f"写 JPG 失败: {jpg}")
            key = fid_keys[fi]
            K = np.asarray(pj[key]["intrinsic"], dtype=np.float64).reshape(3, 3)
            c2w = np.asarray(pj[key]["aligned_pose"], dtype=np.float64).reshape(4, 4)
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            depth_rel = ""
            if has_depth:
                sdx = DEPTH_W / RGB_W
                sdy = DEPTH_H / RGB_H
                fx_d, fy_d, cx_d, cy_d = fx * sdx, fy * sdy, cx * sdx, cy * sdy
                mask_d = cv2.resize(mask_gray, (DEPTH_W, DEPTH_H), interpolation=cv2.INTER_NEAREST)
                mm = mask_d > 127
                zvalid = np.isfinite(z) & (z > 0) & (z < 0.95 * max_dist)
                holes.append(float(((~zvalid) & mm).sum() / max(1, int(mm.sum()))))
                z[~(mm & zvalid)] = 0.0
                z = erode_far_side(z, erode_px)
                ray = z_to_ray(z, fx_d, fy_d, cx_d, cy_d)
                ray[ray <= 0] = 0.0
                vf = float((ray > 0).mean())
                vfr.append(vf)
                vv = ray[ray > 0]
                if vv.size:
                    p50.append(float(np.median(vv)))
                if vf > 0:
                    npy = os.path.join(ddir, f"frame.{fi:06d}.npy")
                    np.save(npy, ray.astype(np.float16))
                    depth_rel = os.path.relpath(npy, od).replace(os.sep, "/")
            sx = rw / RGB_W
            sy = rh / RGB_H
            frames.append({
                "file_path": os.path.abspath(jpg), "depth_path": depth_rel,
                "w": rw, "h": rh,
                "fx": fx * sx, "fy": fy * sy, "cx": cx * sx, "cy": cy * sy,
                "w2c": np.linalg.inv(c2w).tolist(),
            })
    finally:
        if df is not None:
            df.close()
        cap.release()
        capm.release()
    if len(frames) < 2:
        return {"scene": sid, "status": "skip", "frames": len(frames), "valid_frac": 0.0,
                "depth_p50": float("nan"), "hole_frac": float("nan"), "sec": round(time.time() - t0, 1),
                "reason": "有效帧不足"}
    jp = os.path.join(od, "opencv_cameras.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({
            "scene_name": sid, "source": os.path.abspath(scene_dir),
            "note": ("ScanNet++ iPhone；aligned_pose 按 c2w(OpenCV，mesh 米制) 已取逆；ARKit intrinsic × "
                     f"{rw}/{RGB_W}；" + (
                         f"深度 256×192 平面 z→射线距离；valid=mask>127 & 0<z<0.95*{max_dist}，远侧腐蚀 {erode_px}px；"
                         if has_depth else "无 depth.bin（nvs_test），RGB-only，depth_path 留空；") +
                     f"frame stride {stride}（源帧号保留）"),
            "frames": frames,
        }, f, indent=1)
    return {"scene": sid, "status": "ok", "frames": len(frames),
            "valid_frac": float(np.mean(vfr)) if vfr else 0.0,
            "depth_p50": float(np.median(p50)) if p50 else float("nan"),
            "hole_frac": float(np.mean(holes)) if holes else float("nan"),
            "sec": round(time.time() - t0, 1), "reason": ""}


def audit_scene(jp: str) -> list:
    """对已转换场景做跨帧重投影：A 帧有效像素按射线距离反投影 → B 帧投影 → 比 B 帧实测射线距离。"""
    d = json.load(open(jp, encoding="utf-8"))
    fr = d["frames"]
    n = len(fr)
    base = os.path.dirname(jp)
    offsets = sorted(set([1, max(1, n // 10)]))
    pairs = [(0, min(n - 1, o)) for o in offsets] + [(n // 2, min(n - 1, n // 2 + max(1, n // 10)))]
    out = []
    for ia, ib in pairs:
        if ia == ib:
            continue
        fa, fb = fr[ia], fr[ib]
        if not fa.get("depth_path") or not fb.get("depth_path"):
            continue
        da = np.load(os.path.join(base, fa["depth_path"])).astype(np.float32)
        db = np.load(os.path.join(base, fb["depth_path"])).astype(np.float32)
        ys, xs = np.nonzero(da > 0)
        if len(ys) < 100:
            continue
        st = max(1, len(ys) // 12000)
        ys, xs = ys[::st], xs[::st]
        dv = da[ys, xs].astype(np.float64)
        # json 里的 K 是 RGB 落盘分辨率（1024×768）的；深度 npy 是原生 256×192，要按同一比例缩 K
        Ha, Wa = da.shape
        Hb, Wb = db.shape
        ka_s, ka_sy = Wa / float(fa["w"]), Ha / float(fa["h"])
        kb_s, kb_sy = Wb / float(fb["w"]), Hb / float(fb["h"])
        Ka = np.array([[fa["fx"] * ka_s, 0.0, fa["cx"] * ka_s],
                       [0.0, fa["fy"] * ka_sy, fa["cy"] * ka_sy], [0.0, 0.0, 1.0]])
        Kb = np.array([[fb["fx"] * kb_s, 0.0, fb["cx"] * kb_s],
                       [0.0, fb["fy"] * kb_sy, fb["cy"] * kb_sy], [0.0, 0.0, 1.0]])
        dirs = np.stack([(xs - Ka[0, 2]) / Ka[0, 0],
                         (ys - Ka[1, 2]) / Ka[1, 1],
                         np.ones_like(xs, dtype=np.float64)], axis=-1)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        Xa = dirs * dv[:, None]
        Wa, Wb = np.array(fa["w2c"], dtype=np.float64), np.array(fb["w2c"], dtype=np.float64)
        Ra, ta = Wa[:3, :3], Wa[:3, 3]
        Rb, tb = Wb[:3, :3], Wb[:3, 3]
        Xw = (Xa - ta) @ Ra  # (Ra^T (p - ta))^T
        Xb = Xw @ Rb.T + tb
        z = Xb[:, 2]
        okz = z > 1e-6
        u = Kb[0, 0] * Xb[:, 0] / np.maximum(z, 1e-9) + Kb[0, 2]
        v = Kb[1, 1] * Xb[:, 1] / np.maximum(z, 1e-9) + Kb[1, 2]
        H, W = db.shape
        ui = np.round(u).astype(int)
        vi = np.round(v).astype(int)
        inb = okz & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        if int(inb.sum()) < 50:
            continue
        meas = db[vi[inb], ui[inb]]
        pred = np.linalg.norm(Xb[inb], axis=1)
        good = meas > 0
        if int(good.sum()) < 50:
            continue
        rel = np.abs(pred[good] - meas[good]) / meas[good]
        out.append({"pair": f"{ia}->{ib}", "n": int(good.sum()),
                    "med": float(np.median(rel)),
                    "in2": float((rel < 0.02).mean()), "in5": float((rel < 0.05).mean())})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="ScanNet++（iPhone RGB + LiDAR depth）→ E6-2 训练契约")
    ap.add_argument("--src", required=True, help="datasets/scannetpp_raw/data（每场景一个 <scene_id>/iphone）")
    ap.add_argument("--out", required=True, help="datasets/scannetpp_fs")
    ap.add_argument("--scenes-file", default="", help="可选：只处理该文件列出的场景（一行一个 scene_id）")
    ap.add_argument("--splits-dir", default="", help="可选：splits 目录（默认 <src>/../splits）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个场景（冒烟）")
    ap.add_argument("--frame-stride", type=int, default=10, help="在 JSON 帧序列上抽帧步长（源帧号保留）")
    ap.add_argument("--erode-px", type=int, default=1, help="远侧腐蚀像素（在 256×192 深度网格上）")
    ap.add_argument("--max-dist", type=float, default=10.0, help="最大有效深度（米），>0.95×max 置无效")
    ap.add_argument("--rgb-width", type=int, default=1024, help="落盘 RGB 宽度（默认 1024×768；0/1920=原分辨率）")
    ap.add_argument("--shard", default="", help="k/n：只处理 scenes[k::n]")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--audit", type=int, default=0, help=">0：对已转换的 N 个场景做跨帧重投影抽检并退出")
    a = ap.parse_args()
    if not os.path.isdir(a.src):
        sys.exit(f"❌ --src 不存在: {a.src}")
    os.makedirs(os.path.join(a.out, "lists"), exist_ok=True)

    if a.audit:
        cands = []
        for sid in sorted(os.listdir(a.out)):
            jp = os.path.join(a.out, sid, "opencv_cameras.json")
            if os.path.isfile(jp):
                cands.append(jp)
        if not cands:
            sys.exit(f"❌ --audit 找不到已转换场景: {a.out}")
        pick = [cands[i] for i in np.linspace(0, len(cands) - 1, min(a.audit, len(cands))).astype(int)]
        rows = []
        print(f"🔍 [23f] 抽检 {len(pick)} 个已转换场景（跨帧重投影，射线距离；中位相对误差）")
        for jp in pick:
            sid = os.path.basename(os.path.dirname(jp))
            rs = audit_scene(jp)
            for r in rs:
                r["scene"] = sid
                rows.append(r)
                print(f"  {sid:22s} {r['pair']:10s} n={r['n']:6d} med {r['med']:.4f} <2% {r['in2'] * 100:4.1f}% "
                      f"<5% {r['in5'] * 100:4.1f}%")
            if not rs:
                print(f"  {sid}: ⚠️ 无可用帧对")
        keys = ["scene", "pair", "n", "med", "in2", "in5"]
        out_csv = os.path.join(a.out, "lists", "reproj_audit.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})
        if rows:
            med = float(np.median([r["med"] for r in rows]))
            print(f"✅ 审计 {len(pick)} 场景 / {len(rows)} 对：med {med:.4f} → {out_csv}")
        return 0

    splits_dir = a.splits_dir or os.path.join(os.path.dirname(os.path.abspath(a.src.rstrip("/"))), "splits")
    sp_map = load_splits(splits_dir) if os.path.isdir(splits_dir) else {}
    if a.scenes_file:
        scenes = [s for s in read_ids(a.scenes_file) if os.path.isdir(os.path.join(a.src, s, "iphone"))]
    else:
        scenes = [s for s in sorted(os.listdir(a.src)) if os.path.isdir(os.path.join(a.src, s, "iphone"))]
    if a.shard:
        try:
            k, n = (int(x) for x in a.shard.split("/"))
        except Exception:
            sys.exit(f"❌ --shard 格式应为 k/n: {a.shard}")
        if not (0 <= k < n):
            sys.exit(f"❌ --shard 越界: {a.shard}")
        scenes = scenes[k::n]
    if a.reverse:
        scenes = scenes[::-1]
    if a.limit:
        scenes = scenes[:a.limit]
    print(f"🚀 [23f] ScanNet++ → {a.out}  scenes {len(scenes)}  stride {a.frame_stride}  erode {a.erode_px}px  "
          f"rgb_width {a.rgb_width}  max_dist {a.max_dist}  HEAD={os.popen('git -C ' + repr(os.path.dirname(_HERE)) + ' rev-parse --short HEAD 2>/dev/null').read().strip() or 'na'}", flush=True)

    rows, train, val, test, t0 = [], [], [], [], time.time()
    for i, sid in enumerate(scenes, 1):
        jp_done = existing_json(a.out, sid) if a.skip_existing else ""
        if jp_done:
            r = {"scene": sid, "status": "skip", "reason": "已存在且完好，跳过（计入清单）"}
            jp = jp_done
        else:
            try:
                r = convert_scene(os.path.join(a.src, sid), sid, a.out, a.frame_stride, a.erode_px, a.max_dist, a.rgb_width)
            except Exception as e:  # noqa: BLE001 — 单场景失败记录后继续
                r = {"scene": sid, "status": "fail", "frames": 0, "valid_frac": "", "depth_p50": "",
                     "hole_frac": "", "sec": "", "reason": f"{type(e).__name__}: {e}"}
            jp = os.path.join(a.out, sid, "opencv_cameras.json")
        split = sp_map.get(sid, "train")
        r["split"] = split
        for k in ("frames", "valid_frac", "depth_p50", "hole_frac", "sec"):
            r.setdefault(k, "")
        rows.append(r)
        if r["status"] in ("ok", "warn", "skip"):
            {"train": train, "val": val, "test": test}[split].append(os.path.abspath(jp))
        print(f"  [{i}/{len(scenes)}] {sid} {r['status']:4s} split={split} frames={r.get('frames', '')} "
              f"sec={r.get('sec', '')} valid={r.get('valid_frac', '') if r.get('valid_frac', '') == '' else format(r['valid_frac'], '.3f')} "
              f"{r.get('reason', '')}", flush=True)

    tag = f"_{a.shard.replace('/', 'of')}" if a.shard else ""
    for name, lst in (("train", train), ("val", val), ("test", test)):
        if lst:
            with open(os.path.join(a.out, "lists", f"{name}{tag}.txt"), "w", encoding="utf-8") as f:
                f.write("".join(p + "\n" for p in lst))
    keys = ["scene", "split", "status", "frames", "valid_frac", "depth_p50", "hole_frac", "sec", "reason"]
    rep = os.path.join(a.out, f"split_report{tag}.csv")
    with open(rep, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    for x in rows:
        if x["status"] == "fail":
            print(f"  ❌ {x['scene']}: {x['reason']}")
    ok = [r for r in rows if r["status"] == "ok"]
    vf = np.array([float(r["valid_frac"]) for r in ok if r.get("valid_frac") not in ("", None) and float(r["valid_frac"]) > 0])
    msg = f"✅ 清单 train {len(train)} val {len(val)} test {len(test)} → lists/*{tag}.txt；用时 {time.time() - t0:.0f}s"
    if vf.size:
        msg += f"；深度有效占比 med {np.median(vf):.3f}"
    print(msg, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
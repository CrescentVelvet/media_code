#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""67_render_stage1_video.py — 用自训 1-a 权重对海思 v2 样例做前馈重建并渲染轨迹视频。

## 为什么不能直接套 07_render_path.py

07 走的是 FineSplat 的 `GaussianRenderer.render` + PLY + cameras.json。自训 1-a 有两个
不兼容点：

1. **权重是 MVPModel，不是 Stage1Model。** ema 有 228 个 tensor、顶层是
   `stage1.* / gaussian_decoder.* / dpt_head.*`，**没有 `pose_regressor`**
   （官方 `stage1_from_finesplat_224res.pt` 有 685 个）。`Stage1Model.load_ckpt` 用
   `strict=False` 读它会**加载 0 个参数且不报错**。所以只能走 `build_model()` +
   `load_ema_weights()`，而这两者要求配置是 **MVP 训练 yaml**（`train_stage: 1`），
   不是 FineSplat 的 eval yaml。
2. **没有位姿分支。** 1-a 是纯 appearance backbone，位姿是训练时当输入喂进去的
   （`mvp.py` 的 `forward` 直接吃 `input_data_dict["c2w"]`）。所以 `pred_pose_pred_intr`
   这条路不存在，必须给外部位姿（海思用端侧 `*_stage1_cameras.json`）。

因此本脚本不复用 PLY 往返，而是照 `54_gauss_stats.py:53-79` 在
`mvp_mod.GaussianRenderer.apply` 外面套捕获壳，拿到高斯后逐帧调
`MVPModel.render_one()`——这是与评测 PNG 逐像素一致的那条光栅化路径。

## 两处口径钉子（错了会静默错，不报错）

- **OpenGL → OpenCV**：海思 `rotation3x3` 是 OpenGL 约定的 c2w（`dot(R[:,2], C/|C|)`
  实测 +0.96～+1.00）。不翻 `diag(1,-1,-1,1)` 会整体反 180°，旧记录 15.48 dB（正常 22.8）。
  `11_convert_hisilicon_cameras.py` 早就钉过这一步，这里复刻同一个判据并在翻错时退出。
- **规范系**：照 `evaluate_stage1_native.py:519-533` 逐行等价，
  `w2a = inverse(_build_avg_camera_frame(c2w))` → `c2w_n = w2a @ c2w` →
  `sf = 1/(scene_scale * max|t|)` → `t *= sf`。高斯就活在这个系里，渲染用同一组相机。

## 轨迹

用户口径：**统一沿相机序列平滑推进**（不闭环、不环绕）。10 个 context 机位按拍摄
顺序串成开曲线，位置用 Catmull-Rom（端点复制定切线），朝向 SLERP。正放 + 倒放拼成
可循环短片，避免首尾硬切。

## 用法

    python 67_render_stage1_video.py --ckpt <ema.pt> --case-dir <caseN_nopose_recentered> \
        --out <目录> [--size 448] [--fps 24] [--frames-per-seg 12]

## 产出

    <out>/frames/frame_XXXX.png
    <out>/walkthrough.mp4
    <out>/run.json           参数、耗时（秒/帧）、高斯数、自一致 PSNR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

FLIP_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def list_images(directory: str) -> list[str]:
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
    names = [n for n in os.listdir(directory) if n.lower().endswith(exts)]
    return sorted(names, key=_natural_key)


def load_hisilicon_cameras(json_path: str):
    """端侧 `*_stage1_cameras.json` → (c2w(N,4,4) OpenCV, intr(N,4), meta)。

    `rotation3x3` 是 OpenGL 约定的 c2w，必须右乘 `diag(1,-1,-1,1)` 翻到 OpenCV。
    翻错的表现很有迷惑性：PSNR 掉到 15 dB、点云被渲到相机背后，看起来像"模型不行"。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        blob = json.load(f)
    views = blob["views"]
    w, h = int(blob["imageWidth"]), int(blob["imageHeight"])
    if w != h:
        sys.exit(f"❌ 只支持方图（当前 {w}×{h}）")

    n = len(views)
    c2w = np.zeros((n, 4, 4), dtype=np.float64)
    intr = np.zeros((n, 4), dtype=np.float64)
    dots = []
    for i, v in enumerate(views):
        R = np.asarray(v["rotation3x3"], dtype=np.float64).reshape(3, 3)
        C = np.asarray(v["position"], dtype=np.float64)
        if abs(np.linalg.det(R) - 1.0) > 1e-4 or np.abs(R @ R.T - np.eye(3)).max() > 1e-4:
            sys.exit(f"❌ view {i} 的 rotation3x3 不是 SO(3)（det={np.linalg.det(R):.6f}）")
        gl = np.eye(4)
        gl[:3, :3] = R
        gl[:3, 3] = C
        cv = gl @ FLIP_CV
        c2w[i] = cv
        intr[i] = [v["fx"], v["fy"], v["cx"], v["cy"]]
        dots.append(float(np.dot(cv[:3, 2], C / np.linalg.norm(C))))

    if max(dots) > -0.2:
        sys.exit(f"❌ 翻转后仍有相机 +z 背离物体（点积最大 {max(dots):+.3f}），约定判断有误")

    meta = {
        "source": os.path.basename(json_path),
        "n_views": n,
        "image_size": w,
        "facing_dot": [round(d, 4) for d in dots],
        "source_indices": blob.get("sourceIndices"),
    }
    return c2w, intr, meta


def build_avg_camera_frame(c2w: np.ndarray) -> np.ndarray:
    """官方 `_build_avg_camera_frame` 的 numpy 复刻（Gram-Schmidt，逐行等价）。"""
    position_avg = c2w[:, :3, 3].mean(0)
    fwd = c2w[:, :3, 2].mean(0)
    fwd = fwd / np.linalg.norm(fwd)
    down_raw = c2w[:, :3, 1].mean(0)
    down = down_raw - down_raw.dot(fwd) * fwd
    down = down / np.linalg.norm(down)
    right = np.cross(down, fwd)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2], out[:3, 3] = right, down, fwd, position_avg
    return out


def normalize_poses(c2w: np.ndarray, scene_scale: float = 1.0):
    """照 evaluate_stage1_native.py:519-533 逐行等价地重建规范系。

    高斯就在这个坐标系里生成；渲染相机若不在同一系，画面会整体偏/缩。
    返回 (c2w_n, sf, w2a)。
    """
    w2a = np.linalg.inv(build_avg_camera_frame(c2w))
    c2w_n = np.einsum("ij,njk->nik", w2a, c2w)
    scale = 1.0 / (scene_scale * np.abs(c2w_n[:, :3, 3]).max())
    c2w_n[:, :3, 3] *= scale
    return c2w_n, scale, w2a


def _install_capture():
    """在 MVP 的 `GaussianRenderer.apply` 外套一层，截获送进光栅化前的高斯参数。

    照抄 `54_gauss_stats.py:53-79`。捕获到的量就是 `render_one` 要吃的：
      opacity —— 已加 `opacity_bias`、**未 sigmoid**（(N,1,1)，render_one 交给 fork 自己激活）
      scale   —— log 尺度（已加 `scale_bias`、按 `scale_max` 截断）
      rotation—— 未归一化（render_one 内部 `F.normalize`）
    返回 (captured, restore)。
    """
    import model.mvp as mvp_mod

    captured = {}
    orig_apply = mvp_mod.GaussianRenderer.apply

    class _Capture:
        def __init__(self, *a, **kw):
            captured["xyz"] = a[0].detach().clone()
            captured["feature"] = a[1].detach().clone()
            captured["scale"] = a[2].detach().clone()
            captured["rotation"] = a[3].detach().clone()
            captured["opacity"] = a[4].detach().clone()
            captured["t_c2w"] = a[5].detach().clone()
            captured["t_intr"] = a[6].detach().clone()
            self._out = orig_apply(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._out, name)

        def __iter__(self):
            return iter(self._out)

        def __getitem__(self, i):
            return self._out[i]

    mvp_mod.GaussianRenderer.apply = _Capture

    def restore():
        mvp_mod.GaussianRenderer.apply = orig_apply

    return captured, restore


def run_forward(model, mcfg, images, intr, c2w_n, device):
    """单次前向：喂 context 图 + 规范系相机，返回 (render, captured)。

    `target` 用 context 自身（自一致），这样 `render` 就是 10 个输入视角的重建，
    可与既有 `s1_p` 评测 PNG 直接对拍。
    """
    import torch

    h = int(mcfg.data.resize_h)
    w = int(mcfg.data.get("resize_w", h))

    def pack(imgs, ks, cs):
        return {
            "image": torch.from_numpy(np.stack(imgs)).float()[None].to(device),
            "fxfycxcy": torch.from_numpy(ks.astype(np.float32))[None].to(device),
            "c2w": torch.from_numpy(cs.astype(np.float32))[None].to(device),
        }

    inp = pack(images, intr, c2w_n)
    tgt = pack(images, intr, c2w_n)   # 自一致：target = context

    with torch.no_grad():
        out = model(inp, tgt)
    return out["render"], {
        "H": h, "W": w,
    }


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """3×3 → 单位四元数 (w,x,y,z)。"""
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s]
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s]
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s]
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(theta)
    return (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / s


def catmull_rom(p0, p1, p2, p3, t: float):
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def build_open_path(c2ws: np.ndarray, frames_per_seg: int):
    """沿相机序列的**开链**平滑推进（不闭环）。

    和 `07` 的差别就在端点：那里用 `(i-1)%n` / `(i+1)%n` 闭环，末端会从最后一个机位
    跳回第一个，对"没拍过那一侧"的场景就是大洞。这里端点复制自身做切线外推，
    路径严格止于首尾机位。
    """
    n = len(c2ws)
    centers = c2ws[:, :3, 3].astype(np.float64)
    quats = [rotmat_to_quat(c2ws[i, :3, :3]) for i in range(n)]
    for i in range(1, n):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]

    frames = []
    for i in range(n - 1):
        p0 = centers[i - 1] if i - 1 >= 0 else centers[i]
        p1, p2 = centers[i], centers[i + 1]
        p3 = centers[i + 2] if i + 2 < n else centers[i + 1]
        q1, q2 = quats[i], quats[i + 1]
        for k in range(frames_per_seg):
            t = k / frames_per_seg
            u = t * t * (3 - 2 * t)          # smoothstep：每段两端速度为 0，不抖
            frames.append((catmull_rom(p0, p1, p2, p3, u),
                           quat_to_rotmat(slerp(q1, q2, u)), i))
    frames.append((centers[-1].copy(), quat_to_rotmat(quats[-1]), n - 2))
    return frames


def render_frames(model, mcfg, captured, path, intr_n, size, out_frames, device, log=True):
    """沿轨迹逐帧调 `render_one`。返回每帧耗时列表。

    `render_one(xyz, feature, scale, rotation, opacity, test_c2w, test_intr, W, H,
    sh_degree, near_plane, far_plane, sh_degree_opacity)`——末尾参数是
    `sh_degree_opacity`（opacity 也走 SH），与 FineSplat 版签名不同，别混用。
    """
    import torch
    import imageio.v2 as imageio

    g = mcfg.model.gaussians
    xyz = captured["xyz"][0]            # (N,3)
    feature = captured["feature"][0]    # (N,K,3)
    scale = captured["scale"][0]        # (N,3) log
    rotation = captured["rotation"][0]  # (N,4)
    opacity = captured["opacity"][0]    # (N,1,1)

    fx, fy, cx, cy = (float(v) for v in intr_n[0])
    s = size / float(mcfg.data.resize_h)
    test_intr = torch.tensor([fx * s, fy * s, cx * s, cy * s],
                             dtype=torch.float32, device=device)

    out_frames.mkdir(parents=True, exist_ok=True)
    for f in out_frames.glob("frame_*.png"):
        f.unlink()

    times = []
    total = len(path)
    step = max(total // 10, 1)
    with torch.no_grad():
        for idx, (center, R, seg) in enumerate(path):
            t0 = time.time()
            c2w = torch.eye(4, device=device)
            c2w[:3, :3] = torch.from_numpy(R).float().to(device)
            c2w[:3, 3] = torch.from_numpy(center).float().to(device)
            img = model.render_one(
                xyz, feature, scale, rotation, opacity,
                c2w, test_intr, size, size,
                int(g.sh_degree), float(g.near_plane), float(g.far_plane),
                int(g.opacity_degree),
            )[0].clamp(0, 1)
            arr = (img.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            imageio.imwrite(out_frames / f"frame_{idx:04d}.png", arr)
            times.append(time.time() - t0)
            if log and idx % step == 0:
                print(f"    🖼  {idx + 1}/{total} seg={seg} "
                      f"C=({center[0]:+.2f},{center[1]:+.2f},{center[2]:+.2f})")
    return times


def write_video(frames_dir: Path, mp4: Path, fps: int, bitrate: str = "8M",
                pingpong: bool = True) -> int:
    """H.264 / yuv420p / faststart。pingpong=True 时正放+倒放，首尾不硬切、可循环。"""
    import imageio.v2 as imageio
    import imageio_ffmpeg

    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        sys.exit("❌ 没有帧可写")
    seq = list(pngs) + (list(reversed(pngs[:-1])) if pingpong else [])
    writer = imageio.get_writer(
        str(mp4), fps=fps, codec="libx264", quality=None, bitrate=bitrate,
        ffmpeg_log_level="error", macro_block_size=1,
        output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    try:
        for p in seq:
            writer.append_data(imageio.imread(p))
    finally:
        writer.close()
    print(f"    ffmpeg: {imageio_ffmpeg.get_ffmpeg_exe()}")
    return len(seq)


def sha256_full(path: str) -> str:
    """全量 sha256。**不要用 sha256_partial**——2026-12-07 踩过：它只算
    「大小 + 首 16MB + 尾 16MB」，115K 中间第 15 个块坏了照样报通过。"""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--case-dir", required=True, help="caseN_nopose_recentered")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--config", default=os.path.join(
        SCRIPT_DIR, "configs/stage1/app_backbone_pretrain.server.yaml"))
    ap.add_argument("--mvp-repo", default="/mnt/c/code/MVP")
    ap.add_argument("--cam-json", default="", help="默认自动找 *_stage1_cameras.json")
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--frames-per-seg", type=int, default=12)
    ap.add_argument("--bitrate", default="8M")
    ap.add_argument("--expect-sha256", default="", help="全量 sha256 前缀，不符则退出")
    ap.add_argument("--ref-rendering", default="", help="评测 rendering 目录，用于对拍")
    args = ap.parse_args()

    import torch

    for k in ("ckpt", "case_dir", "out", "config", "mvp_repo"):
        setattr(args, k, os.path.abspath(os.path.expanduser(getattr(args, k))))

    # ---- 0. 权重完整性（全量 sha256）
    real = sha256_full(args.ckpt)
    print(f"🔐 ckpt sha256 = {real}")
    if args.expect_sha256 and not real.startswith(args.expect_sha256):
        sys.exit(f"❌ sha256 不匹配（期望前缀 {args.expect_sha256}）")

    # ---- 1. 图与相机
    images_dir = os.path.join(args.case_dir, "images")
    names = list_images(images_dir)
    cam_json = args.cam_json
    if not cam_json:
        cands = [p for p in Path(args.case_dir).glob("*_stage1_cameras.json")]
        if len(cands) != 1:
            sys.exit(f"❌ 需要恰好一份 *_stage1_cameras.json，实际 {len(cands)} 份")
        cam_json = str(cands[0])
    c2w, intr, cam_meta = load_hisilicon_cameras(cam_json)
    if len(names) != len(c2w):
        sys.exit(f"❌ 图片 {len(names)} 张 ≠ 相机 {len(c2w)} 个")

    # ---- 2. 规范系
    c2w_n, sf, _ = normalize_poses(c2w, float(1.0))

    print(f"🚀 [67] {os.path.basename(args.case_dir)}")
    print(f"  📷 相机   : {os.path.basename(cam_json)}（{len(c2w)} 视角，翻转自检 "
          f"dot={min(cam_meta['facing_dot']):+.3f}～{max(cam_meta['facing_dot']):+.3f}）")
    print(f"  📁 图片   : {len(names)} 张")
    print(f"  📐 规范系 : max|t| → 1（sf={sf:.6f}）")
    print(f"  🎥 渲染   : {args.size}² @ {args.fps} fps，"
          f"{args.frames_per_seg} 帧/段 × {len(c2w) - 1} 段")

    # ---- 3. 模型 + 权重（必须 MVP 训练 yaml + build_model/load_ema_weights）
    from evaluate_stage1_native import build_model, load_ema_weights

    sys.path.insert(0, args.mvp_repo)
    captured, restore = _install_capture()
    try:
        model, mcfg, meta = build_model(args.config, args.mvp_repo)
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        step = load_ema_weights(model, ck)
        dev = torch.device("cuda")
        # ⚠️ 不能写成 model.to(dev).eval()：MVPModel 重写了 train() 且**不返回 self**
        # （model/mvp.py:296-300），nn.Module.eval() 直接 return self.train(False)，
        # 于是链式调用会把 model 变成 None，下一行就 TypeError: NoneType not callable。
        model = model.to(dev)
        model.eval()
        print(f"  🏋️ 权重   : step={step}, sh_degree={meta['sh_degree']}, "
              f"tensor={meta['state_dict_n']}")

        # ---- 4. 预处理 + 单次前向
        fs_repo = os.environ.get("FINESPLAT_REPO", os.path.expanduser("~/repos/FineSplat"))
        if fs_repo not in sys.path:
            sys.path.insert(0, fs_repo)
        from src.utils.dataset_utils import _prepare_image_and_intrinsics
        import PIL.Image as Image

        # ⚠️ 内参必须来自相机 JSON，**不能**用 `[max(h,w), max(h,w), w/2, h/2]` 推算。
        # 推算值在 704→224 下得 fx=224，而端侧 JSON 的真实焦距折算后是 218.44，
        # 差 2.5% —— 实测只这一项就把与评测 PNG 的对拍从 ~30 dB 打到 21.1 dB。
        # 这里把 JSON 原始内参（704² 基准）交给官方预处理函数，它会随 resize 同步缩放。
        imgs, ks = [], []
        h = int(mcfg.data.resize_h)
        for i, nm in enumerate(names):
            with Image.open(os.path.join(images_dir, nm)) as im:
                im = im.convert("RGB")
                img_t, k = _prepare_image_and_intrinsics(
                    im, intr[i].astype(np.float32), h,
                    int(mcfg.data.get("resize_w", h)),
                    bool(mcfg.data.get("square_crop", True)),
                    str(mcfg.data.get("resize_mode", "lanczos")))
            imgs.append(img_t.numpy())
            ks.append(k)
        intr_n = np.asarray(ks, dtype=np.float32)
        print(f"  🔭 内参   : fx={intr_n[0, 0]:.2f} fy={intr_n[0, 1]:.2f} "
              f"cx={intr_n[0, 2]:.2f} cy={intr_n[0, 3]:.2f}（{h}² 基准）")

        t0 = time.time()
        render, shape = run_forward(model, mcfg, imgs, intr_n, c2w_n, dev)
        fwd_sec = time.time() - t0
        if not torch.isfinite(render).all():
            sys.exit("❌ 渲染含 NaN/Inf")

        # ---- 4b. 自一致指标：render 就是 10 个 context 视角的重建，
        #      与输入图（作为 target）逐视角算 PSNR。这是判断"自训权重在这份数据上
        #      到底什么水平"的依据，也是与旧权重 s1_p（官方权重 28.09 dB）的可比口径。
        gt = torch.from_numpy(np.stack(imgs)).float().to(dev)      # (V,3,H,W)
        r01 = render[0].clamp(0, 1)
        pv = []
        for i in range(r01.shape[0]):
            mse = float(((r01[i] - gt[i]) ** 2).mean())
            pv.append(10 * math.log10(1.0 / max(mse, 1e-12)))
        self_psnr = float(np.mean(pv))
        print(f"  📊 自一致 : PSNR {self_psnr:.3f} dB（逐视角 "
              f"{min(pv):.2f}～{max(pv):.2f}）")
        g = captured
        n_gauss = int(g["xyz"].shape[2] if g["xyz"].dim() == 4 else g["xyz"].shape[1])
        print(f"  🧩 高斯   : {n_gauss:,}（前向 {fwd_sec:.1f}s）")

        # ---- 5. 轨迹渲染
        frames_dir = Path(args.out) / "frames"
        path = build_open_path(c2w_n, args.frames_per_seg)
        print(f"  🛤  轨迹   : {len(path)} 帧（开链推进，端点不外推）")
        times = render_frames(model, mcfg, g, path, intr_n, args.size,
                             frames_dir, dev)

        # ---- 5b. 链路自校验：224² 渲第 0 号 context 视角，与**本轮前向**的渲染对拍。
        #
        # ⚠️ 不要拿旧 `s1_p/rendering/0.png` 当参照：那是**官方权重**
        # （stage1_from_finesplat_224res.pt，e2e 微调过）渲的，与自训 120K 是两个模型。
        # 实测两者互差只有 21.1 dB——不是链路错，是权重不同。用它当判据会误判。
        # 真正该锁的是「render_one 单帧渲 ≡ forward 批量渲」，同一权重下应几乎重合；
        # 差得多才说明相机/内参/规范系在两条路径上不一致。传 --ref-rendering 时
        # 额外记录与官方图的差值，作为"两模型差距"参考，不参与判定。
        check = None
        if args.ref_rendering:
            import imageio.v2 as imageio
            import torch as _t
            fx, fy, cx, cy = (float(v) for v in intr_n[0])
            k224 = _t.tensor([fx, fy, cx, cy], dtype=_t.float32, device=dev)
            c2w0 = _t.eye(4, device=dev)
            c2w0[:3, :3] = _t.from_numpy(c2w_n[0, :3, :3]).float()
            c2w0[:3, 3] = _t.from_numpy(c2w_n[0, :3, 3]).float()
            with _t.no_grad():
                img0 = model.render_one(
                    g["xyz"][0], g["feature"][0], g["scale"][0],
                    g["rotation"][0], g["opacity"][0],
                    c2w0, k224, 224, 224,
                    int(mcfg.model.gaussians.sh_degree),
                    float(mcfg.model.gaussians.near_plane),
                    float(mcfg.model.gaussians.far_plane),
                    int(mcfg.model.gaussians.opacity_degree),
                )[0].clamp(0, 1)
            single = img0.cpu().numpy()

            # (a) 硬判据：单帧渲 vs 批量渲（同权重，必须几乎重合）
            #     render_one 出 (H,W,3)，forward 出 (3,H,W)，先统一到 HWC 再比
            batch0 = r01[0].permute(1, 2, 0).cpu().numpy()
            mse_same = float(((single - batch0) ** 2).mean())
            psnr_same = 10 * math.log10(1.0 / max(mse_same, 1e-12))

            # (b) 参考量：与官方权重的渲染差多少（不是判据）
            ref_dir = Path(args.ref_rendering)
            refs = sorted(ref_dir.glob("*.png"))
            psnr_official = None
            if refs:
                ref = imageio.imread(refs[0]).astype(np.float64) / 255.0
                if ref.shape == single.shape:
                    m = float(((single - ref) ** 2).mean())
                    psnr_official = round(10 * math.log10(1.0 / max(m, 1e-12)), 3)

            check = {
                "psnr_single_vs_batch": round(psnr_same, 3),
                "verdict": "PASS" if psnr_same > 40 else "CHECK",
                "psnr_vs_official_weight_render": psnr_official,
                "note": ("psnr_single_vs_batch 是同权重下 render_one 与 forward 的一致性，"
                         ">40dB 才算链路一致；psnr_vs_official 只反映两模型差距，不作判据"),
            }
            print(f"  🔍 链路   : 单帧渲 vs 批量渲 {psnr_same:.2f} dB "
                  f"({'PASS' if psnr_same > 40 else '需检查'})"
                  + (f"；vs 官方权重渲染 {psnr_official:.2f} dB（仅参考）"
                     if psnr_official else ""))
    finally:
        restore()

    sec_per_frame = float(np.mean(times[1:])) if len(times) > 1 else float(times[0])

    # ---- 6. 视频
    mp4 = Path(args.out) / "walkthrough.mp4"
    n_written = write_video(frames_dir, mp4, args.fps, args.bitrate, pingpong=True)
    mb = mp4.stat().st_size / 1e6

    # ---- 7. 记录
    run = {
        "case": os.path.basename(args.case_dir),
        "ckpt": args.ckpt,
        "ckpt_sha256": real,
        "step": int(step) if str(step).isdigit() else step,
        "n_views": len(c2w),
        "n_gaussians": n_gauss,
        "sh_degree": meta["sh_degree"],
        "self_consistency_psnr": round(self_psnr, 3),
        "self_consistency_per_view": [round(v, 3) for v in pv],
        "normalize_scale": sf,
        "render_size": args.size,
        "fps": args.fps,
        "frames_per_seg": args.frames_per_seg,
        "n_frames_unique": len(times),
        "n_frames_video": n_written,
        "forward_sec": round(fwd_sec, 2),
        "render_sec_per_frame": round(sec_per_frame, 3),
        "render_sec_total": round(float(np.sum(times)), 2),
        "mp4_mb": round(mb, 2),
        "camera_meta": cam_meta,
        "check": check,
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "run.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(run, f, ensure_ascii=False, indent=2)

    print(f"🎉 Done: {mp4}（{n_written} 帧 @ {args.fps} fps，{mb:.1f} MB）")
    print(f"  ⏱  渲染 {sec_per_frame:.3f} s/帧（{len(times)} 帧共 "
          f"{float(np.sum(times)):.1f}s），前向 {fwd_sec:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

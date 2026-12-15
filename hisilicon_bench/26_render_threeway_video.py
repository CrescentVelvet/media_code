#!/usr/bin/env python3
"""三方模型沿同一套开链相机轨迹渲染对比视频（主观指标）。

## 轨迹口径
与 `finesplat/67_render_stage1_video.py` 完全同一套：
- 10 个 context 机位按拍摄顺序串成**开链**（不闭环），端点复制自身做切线外推
- 位置 Catmull-Rom（含 smoothstep 缓动，段两端速度为 0）
- 朝向 SLERP（统一到同一半球，走短弧）
- 正放 + 倒放拼接成可循环短片，首尾不硬切

**三方用同一份 c2w 序列**（从同一份 cameras.json 读），保证轨迹逐帧一致；
内参按各自 image_size 归一化后再缩放到统一渲染分辨率，所以画面构图一致。

## 为什么读 PLY 而不是重跑推理
三方的 PLY 都已存在（hisi 是端侧产物，fs_s1_p 是官方 224 权重产物，fs448 是 448 权重产物）。
沿轨迹渲染只是「同一份高斯换个相机看」，不需要再前向一遍，也避免重复推理引入差异。
PLY 与 cameras.json 同处归一化场景坐标系（见 07_render_path.py 头注释），可直接用。

## 用法
    python 26_render_threeway_video.py --out <dir> [--size 704] [--fps 24] [--frames-per-seg 12]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

# 三个模型的 PLY / cameras.json 来源（相对 case 目录）
ARMS = {
    "hisi":     ("{case}_nopose_recentered/{case}_nopose_recentered_stage1_recentered.ply", None),
    "fs224":    ("{case}_nopose_recentered/finesplat/s1_p/000001_{case}/point_cloud.ply",
                 "{case}_nopose_recentered/finesplat/s1_p/000001_{case}/cameras.json"),
    "fs448":    ("", ""),   # 由 --fs448-root 拼，见 resolve_arms
    "b002":     ("", ""),   # 由 --b002-ply-root 拼（裸 PLY，相机借 fs448 的），见 resolve_arms
}


def resolve_arms(case, data_root, fs448_root, b002_ply_root=None,
                 b003_root=None):
    """返回 {arm: (ply_path, cameras_json_or_None)}。

    hisi 的相机不走 cameras.json 而是 stage1_cameras.json（海思原始格式），
    所以这里返回 None，交由调用方用 hisi_cameras() 现算 —— 与 01_render_case.py 一致。

    b002（896² 增训）这批只有裸 PLY，**没有 cameras.json**。它的点云与 fs448/fs224
    同处 FineSplat 归一化系（质心差 < 0.03，见 36_render_b002_704.py 头注释的实测表），
    所以相机直接借 fs448 的同名 cameras.json —— 同一批 10 个 context 机位、同一坐标系。

    b003（448²/p8/gpp64 消融）**不能借 fs448 的相机**：它的 PLY 活在 2Xplat 归一化系，
    相机要传 `cameras_mvp.json`，由 `arm_c2w_intr` 的 b003 分支现算（见该函数 docstring）。
    """
    cd = os.path.join(data_root, f"{case}_nopose_recentered")
    fs448_cam = os.path.join(fs448_root, case, f"000001_{case}", "cameras.json")
    out = {
        # 海思：端侧 stage1 产物，文件名 <case>_nopose_stage1_recentered.ply
        "hisi": (os.path.join(cd, f"{case}_nopose_stage1_recentered.ply"), None),
        "fs224": (os.path.join(cd, "finesplat/s1_p", f"000001_{case}", "point_cloud.ply"),
                  os.path.join(cd, "finesplat/s1_p", f"000001_{case}", "cameras.json")),
        "fs448": (os.path.join(fs448_root, case, f"000001_{case}", "point_cloud.ply"),
                  fs448_cam),
    }
    if b002_ply_root:
        out["b002"] = (os.path.join(b002_ply_root, f"{case}_nopose_recentered_hr896.ply"),
                       fs448_cam)
    if b003_root:
        # 43 号（72 号）导出名是 `<label>_<case>_nopose_rec.ply` —— 场景名被截断到 16 字符
        # （`sname[:16]`），所以**不能硬编码完整名**，用通配取唯一匹配。
        # 🔴 label 不一定是 b003（B004 的 label 是 `b004_e4_40k`），所以按 `*_<case>_*.ply`
        #    通配而不是 `b003_<case>_*.ply`（2026-12-15 修，否则 b004 找不到 PLY）。
        hits = sorted(glob.glob(os.path.join(b003_root, case, f"*_{case}_*.ply")))
        if not hits:
            sys.exit(f"❌ {case}: 在 {b003_root}/{case}/ 找不到 *_{case}_*.ply"
                     f"（先跑 43_batch_b003.sh）")
        out["b003"] = (hits[0], os.path.join(cd, "cameras_mvp.json"))
    out["_case_dir"] = cd
    return out


def rotmat_to_quat(R):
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


def quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0, q1, t):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(theta)
    return (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / s


def catmull_rom(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def build_open_path(c2ws, frames_per_seg):
    """开链推进（照 67_render_stage1_video.build_open_path 逐行等价）。

    端点复制自身做切线外推，路径严格止于首尾机位 —— 不闭环，避免"没拍过那一侧"的大洞。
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
            u = t * t * (3 - 2 * t)
            frames.append((catmull_rom(p0, p1, p2, p3, u),
                           quat_to_rotmat(slerp(q1, q2, u)), i))
    frames.append((centers[-1].copy(), quat_to_rotmat(quats[-1]), n - 2))
    return frames


def arm_c2w_intr(arm, cam_json, case_dir, S):
    """取某个 arm 自己坐标系下的 (c2w[N,4,4], intr[N,4], base_size, 来源名)。

    ⚠️ 三方不共用控制点：hisi 的 PLY 活在海思端侧坐标系，fs 的 PLY 活在
    FineSplat 归一化坐标系，两者原点/尺度不同（01_render_case.py 各读各的相机就是这个原因）。
    拿 fs 的 c2w 去渲 hisi 的 PLY 会整体错位。所以每个 arm 用**自己**的相机建轨迹，
    视觉轨迹等价（同一批 10 机位、同一插值规则），但各自在自己的系里。

    ⚠️ hisi 必须复用 01_render_case.hisi_cameras()，**不要自己推**：
    平移项是 `-(D_FLIP @ R.T) @ t`，右边**没有** D_FLIP；写成
    `-(D_FLIP @ R.T @ D_FLIP) @ t` 会整体错位（本轮实测踩过，画面只剩墙面）。

    🔴 **b003 走第三条系**（2026-12-14）：它的 PLY 活在 **2Xplat 归一化系**
    （`w2a = inv(_build_avg_camera_frame(c2w_in))` + 平移乘 `1/(scene_scale×max|t|)`），
    与 FineSplat 系**不通用** —— 借 fs448 的 cameras.json 会整体错位。
    所以 cam_json 传的是 `cameras_mvp.json`，这里走 `cams_from_mvp_json()` 现算。
    """
    from importlib import import_module
    _r = import_module("01_render_case")

    if arm == "b003":
        return _b003_c2w_intr(cam_json, S)

    if cam_json and os.path.exists(cam_json):
        with open(cam_json, encoding="utf-8") as f:
            d = json.load(f)
        c2ws = np.asarray(d["context"]["c2w"], dtype=np.float64)
        return c2ws, np.asarray(d["context"]["fxfycxcy"], dtype=np.float64), \
            float(d["image_size"]), os.path.basename(cam_json)

    return hisi_c2w_intr_base(case_dir, _r, S)


def _b003_c2w_intr(cam_json, S):
    """b003 / b004 的相机：复用 73 号的 `cams_from_mvp_json()`（世界上只需一份正确实现）。

    为什么不自己写：`w2a = inv(_build_avg_camera_frame(c2w_in))` 里的
    `_build_avg_camera_frame` 用 Gram-Schmidt 建正交基，自己重写必然漂移，
    而且错了不报错、只会让画面整体错位（PLAYBOOK §1.2 同类坑）。

    🔴 **yaml 必须跟着 arm 走**（2026-12-15）：B004 是 depth3x（6/12/24 层），
    传基线 yaml 会让 `scene_scale` 等键取错值。用 `FLOP_CONFIG` env 覆盖，
    默认仍是 B003 的基线 yaml（向后兼容）。
    """
    import importlib.util
    mc = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(mc, "finesplat", "73_interp_fourway_video.py")
    spec = importlib.util.spec_from_file_location("_s73", p)
    s73 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s73)
    cfg = os.environ.get(
        "FLOP_CONFIG",
        os.path.join(mc, "finesplat", "configs", "stage1",
                     "exp448_p8_gpp64_2xplat.yaml"))
    repo = os.environ.get("REPO", "/mnt/c/code/2Xplat")
    return s73.cams_from_mvp_json(cam_json, repo, cfg)


def hisi_c2w_intr_base(case_dir, _r, S):
    """复用主榜已验证的 hisi_cameras()，返回 (c2w, intr@base, base, 来源名)。"""
    vm, Ks, names, W, H = _r.hisi_cameras(case_dir, S)
    if vm is None:
        return None, None, None, "stage1_cameras.json"
    c2ws = np.stack([np.linalg.inv(m).astype(np.float64) for m in vm])
    # hisi_cameras(case_dir, S) 已把内参缩到 S；调用方会再乘 S/base，所以这里反推回 base
    ks = np.array([[K[0][0] * W / S, K[1][1] * W / S,
                    K[0][2] * W / S, K[1][2] * W / S] for K in Ks], dtype=np.float64)
    return c2ws, ks, float(W), "stage1_cameras.json"


def render_arm(arm, ply, cam_json, case_dir, frames_per_seg, S, frames_dir, device,
               skip_if_complete=0):
    """沿该 arm 自己的开链轨迹渲染。返回 (帧数, 轨迹帧数)。

    skip_if_complete>0 时：帧目录里 PNG 数已达该值就**跳过光栅化**，直接复用。
    用于「三个旧 arm 已渲过、只补新 arm」的场景（省 3/4 时间）。
    判据是**帧数**而非目录存在 —— 中途失败会留下半截帧，只判存在会静默复用残缺序列。
    """
    import torch
    import imageio.v2 as imageio
    from importlib import import_module

    _r = import_module("01_render_case")
    load_ply = _r.load_ply
    from gsplat import rasterization

    if not os.path.exists(ply):
        print(f"  ⚠️  {arm}: 缺 PLY {ply}")
        return 0, 0

    c2ws, ks, base, cam_src = arm_c2w_intr(arm, cam_json, case_dir, S)
    if c2ws is None:
        print(f"  ⚠️  {arm}: 无相机来源")
        return 0, 0
    if base is None:
        base = float(c2ws.shape[0] and 704)

    # 内参：从 base 缩到 S。hisi 的 c2w 未做归一化，fs 的已归一化，各自在自己的系里一致
    sc = S / float(base)
    fx, fy, cx, cy = (float(v) * sc for v in ks[0][:4])
    Kmat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    path = build_open_path(c2ws, frames_per_seg)

    frames_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(frames_dir.glob("frame_*.png"))
    if skip_if_complete and len(existing) >= skip_if_complete:
        print(f"  ♻️  {arm}: 复用已有 {len(existing)} 帧（跳过光栅化）")
        return len(existing), len(path)

    means, scales, quats, opacities, colors, deg = load_ply(ply)
    dev = device
    M = torch.from_numpy(means).to(dev)
    Q = torch.from_numpy(quats).to(dev)
    SC = torch.from_numpy(scales).to(dev)
    OP = torch.from_numpy(opacities).to(dev)
    CO = torch.from_numpy(colors).to(dev)
    K = torch.from_numpy(Kmat).to(dev)[None]      # (1,3,3)

    frames_dir.mkdir(parents=True, exist_ok=True)
    for f in frames_dir.glob("frame_*.png"):
        f.unlink()
    n = 0
    with torch.no_grad():
        for idx, (center, R, seg) in enumerate(path):
            # c2w -> w2c（gsplat 吃 w2c）
            R_t = torch.from_numpy(R).float().to(dev)
            C_t = torch.from_numpy(center).float().to(dev)
            w2c = torch.eye(4, device=dev)
            w2c[:3, :3] = R_t.T
            w2c[:3, 3] = -R_t.T @ C_t
            rc, ra, _ = rasterization(
                means=M, quats=Q, scales=SC, opacities=OP, colors=CO,
                viewmats=w2c[None], Ks=K, width=S, height=S,
                sh_degree=deg, render_mode="RGB", packed=False,
            )
            img = rc[0].clamp(0, 1)
            a = ra[0]
            img = (img + (1.0 - a) * 1.0).clamp(0, 1)   # alpha 合成白底，与主榜口径一致
            arr = (img.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            imageio.imwrite(frames_dir / f"frame_{idx:04d}.png", arr)
            n += 1
    print(f"  ✅ {arm}: {n} 帧 | gauss={len(means):,} | cam={cam_src}（base {base:.0f}² → {S}²）")
    return n, len(path)


def write_video(frames_dir, mp4, fps, crf=20, preset="slow", pingpong=True):
    """把帧序列编码成 mp4。

    用 CRF 而不是恒定码率：本轮实测（case1/fs448，109 帧 704²）——
      8 Mbps 恒定码率  9.02 MB
      CRF 18           0.99 MB  video-PSNR 40.43 dB
      CRF 20           0.78 MB  video-PSNR 39.89 dB
      CRF 22           0.63 MB  video-PSNR 39.28 dB
    3DGS 渲染画面平滑、帧间连贯，8 Mbps 有约 9 倍冗余。默认 CRF 20：视频自身
    失真 39.9 dB，远高于肉眼可辨阈值，也远高于三方 PSNR 差距（~1.7 dB）的判读
    需求；38 页 PPT 从 972 MB 降到约 100 MB。要更高保真用 --crf 18。
    """
    import imageio.v2 as imageio
    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        return 0
    seq = list(pngs) + (list(reversed(pngs[:-1])) if pingpong else [])
    writer = imageio.get_writer(
        str(mp4), fps=fps, codec="libx264", quality=None,
        ffmpeg_params=["-crf", str(crf), "-preset", preset],
        ffmpeg_log_level="error", macro_block_size=1,
        output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    try:
        for p in seq:
            writer.append_data(imageio.imread(p))
    finally:
        writer.close()
    return len(seq)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="case1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    ap.add_argument("--fs448-root", default="/mnt/d/output/results/hisilicon_bench/fs448")
    ap.add_argument("--b002-ply-root", default="",
                    help="896² 增训（B002）裸 PLY 目录；给了才渲染 b002 arm")
    ap.add_argument("--b003-root", default="",
                    help="B003（448²/p8/gpp64 消融）产物根（43 号的输出）；"
                         "给了才渲染 b003 arm。⚠️ 它的相机走 cameras_mvp.json "
                         "+ 2Xplat 归一化，**不是** fs448")
    ap.add_argument("--size", type=int, default=704)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--frames-per-seg", type=int, default=12)
    ap.add_argument("--arms", default="hisi,fs224,fs448")
    # 编码质量：CRF 越小越清晰、体积越大。实测 704²/24fps 下
    # CRF 18→1.0MB/40.4dB、20→0.78MB/39.9dB、22→0.63MB/39.3dB。
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--preset", default="slow", help="libx264 preset，slow 已足够快")
    ap.add_argument("--reuse-frames", action="store_true",
                    help="帧目录已满 %d 帧则跳过光栅化（只补新 arm 时用，省 3/4 时间）"
                         % ((10 - 1) * 12 + 1))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    arms = resolve_arms(args.case, args.data_root, args.fs448_root,
                        args.b002_ply_root or None,
                        args.b003_root or None)
    case_dir = arms.pop("_case_dir")
    want = args.arms.split(",")

    # 轨迹控制点只用于打印统计；每个 arm 实际用自己坐标系下的 c2w（见 arm_c2w_intr 注释）
    ref_cam = None
    for k in ("fs224", "fs448", "hisi"):
        if k in want and arms.get(k) and arms[k][1] and os.path.exists(arms[k][1]):
            ref_cam = arms[k][1]
            break
    if ref_cam:
        with open(ref_cam, encoding="utf-8") as f:
            d = json.load(f)
        n_ctrl = len(d["context"]["c2w"])
        print(f"🛤  轨迹控制点: {n_ctrl} 个 context 机位（各 arm 用自己坐标系，插值规则相同）")
    else:
        from importlib import import_module
        _r2 = import_module("01_render_case")
        vm, _, _, W, _ = _r2.hisi_cameras(case_dir, args.size)
        n_ctrl = len(vm) if vm is not None else 0
        print(f"🛤  轨迹控制点: stage1_cameras.json（{n_ctrl} 机位）")

    n_frames = (n_ctrl - 1) * args.frames_per_seg + 1 if n_ctrl >= 2 else 0
    print(f"🚀 [26] {args.case} 三方轨迹对比")
    print(f"  🎥 {args.size}² @ {args.fps} fps，{args.frames_per_seg} 帧/段 × {n_ctrl-1} 段"
          f" = {n_frames} 帧（正放+倒放 = {n_frames*2-1} 帧）")
    print(f"  🛤  开链 Catmull-Rom + SLERP，端点复制切线，不闭环")

    index = {}
    for arm in want:
        if arm not in arms:
            print(f"  ⚠️  未知 arm: {arm}")
            continue
        ply, cam_json = arms[arm]
        fd = out / arm / "frames"
        n, nt = render_arm(arm, ply, cam_json, case_dir, args.frames_per_seg,
                           args.size, fd, "cuda",
                           skip_if_complete=(n_frames if args.reuse_frames else 0))
        if n:
            mp4 = out / arm / "walkthrough.mp4"
            nv = write_video(fd, mp4, args.fps, crf=args.crf, preset=args.preset)
            index[arm] = {"mp4": str(mp4), "frames": n, "video_frames": nv,
                          "ply": ply, "cameras": cam_json, "size": args.size,
                          "fps": args.fps, "frames_per_seg": args.frames_per_seg}

    meta = {
        "case": args.case, "size": args.size, "fps": args.fps,
        "frames_per_seg": args.frames_per_seg,
        "n_control_points": n_ctrl,
        "n_frames_unique": n_frames,
        "trajectory": "open-chain Catmull-Rom + SLERP (same as finesplat/67), end-point tangent extrapolation, pingpong loop",
        "note": "每个 arm 用自己坐标系下的 c2w（hisi 端侧系 vs FineSplat 归一化系不通用）",
        "arms": index,
    }
    with open(out / "trajectory.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n🎉 Done: {out}（{len(index)} 个 arm）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

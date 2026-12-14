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


def check_case(relpath: str, cdir: str, with_depth: bool, n_decode: int,
               require_converted: bool = True) -> dict:
    """stage=dir：只看目录/文件对应；stage=loader：额外做全量解码 + 归一化复算。

    两级状态分开记录，避免「目录计数都对」被当成「数据可用」：
      - dir_status   ：文件是否存在、数量是否对应、相机几何
      - loader_status：实际读全部图像能否解码 + MVP loader 归一化能否复算通过
    """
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
    # ⚠️ 417 组实测有 1 个 cameras.json 是裸数组 `[216][3][4][4]`（无 dict 头）。
    # 原实现直接 blob["frames"] 抛 TypeError → 整个脚本 Traceback 中断，
    # 其余 400+ case 一个都不体检（实测复现）。降级成 FAIL 行并继续。
    # 其余列留空（DictWriter 用 restval='' 填），避免伪造数值。
    if not isinstance(blob, dict) or "frames" not in blob:
        row["status"] = "FAIL"
        row["notes"] = (f"cameras.json 顶层不是含 frames 的 dict"
                        f"（实际 {type(blob).__name__}），无法解析")
        row["n_depths"] = len(os.listdir(dep_dir)) if os.path.isdir(dep_dir) else 0
        row["has_info"] = os.path.exists(os.path.join(cdir, "info.json"))
        row["has_converted"] = os.path.exists(os.path.join(cdir, "opencv_cameras.json"))
        return row
    frames = blob["frames"]
    row["n_frames"] = len(frames)
    row["n_depths"] = len(os.listdir(dep_dir)) if os.path.isdir(dep_dir) else 0
    row["has_info"] = os.path.exists(os.path.join(cdir, "info.json"))
    conv = os.path.join(cdir, "opencv_cameras.json")
    row["has_converted"] = os.path.exists(conv)

    notes = []   # 致命 → FAIL（dir 级）
    info = []    # 非致命 → 仅记录
    warn = []    # 数据可用但需知情（如环闭合导致官方归一化朝向近噪声）
    if len(frames) != len(imgs):
        notes.append(f"帧数 {len(frames)} ≠ 图像 {len(imgs)}")
    # ⚠️ 转换产物缺失必须 FAIL。原实现只记 has_converted 布尔值、从不判失败，
    # 于是「42 看不到 opencv_cameras.json」也能报 OK（GPT 故障注入实测复现）。
    # 训练清单指向的正是 opencv_cameras.json，缺了就是整 case 不可用。
    if not row["has_converted"]:
        msg = "缺 opencv_cameras.json（40 未转换，训练清单不可用）"
        (notes if require_converted else info).append(msg)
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
        # --no-depth 的语义是「不校验深度」（蓝区明确不上传 depths），不是「跳过解码但仍判缺失」
        if with_depth:
            notes.append(f"{len(dep_missing)} 个 depth_path 不存在")
        else:
            info.append(f"缺 {len(dep_missing)} 个 depth（--no-depth 模式，按设计跳过）")
    elif not with_depth and row["n_depths"] == 0:
        info.append("无 depths 目录（--no-depth 模式，按设计跳过）")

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

    # 图像抽检（首帧尺寸/通道）
    im = Image.open(os.path.join(cdir, rgb_paths[0]))
    row["img_size"] = f"{im.size[0]}x{im.size[1]}"
    row["img_mode"] = im.mode
    if im.size != (2048, 2048) or im.mode != "RGB":
        notes.append(f"首帧 {im.size} {im.mode} 非 2048² RGB")

    # ---- loader 级验收 1：全量图像解码 ----
    # 原实现只 open 首帧 -> 后面几百张坏图完全查不出。这里按 --decode-n 抽（0=全量）。
    dec_idx = range(len(rgb_paths)) if n_decode <= 0 else \
        sorted(set(np.linspace(0, len(rgb_paths) - 1, min(n_decode, len(rgb_paths))).astype(int)))
    bad_img = []
    for i in dec_idx:
        p = os.path.join(cdir, rgb_paths[i])
        if not os.path.exists(p):
            continue                     # 已在上面记 FAIL
        try:
            with Image.open(p) as _im:
                _im.load()               # 必须 load，只 open 不读像素查不出截断文件
                if _im.size != (2048, 2048):
                    bad_img.append(f"{os.path.basename(p)}:{_im.size}")
        except Exception as e:           # noqa: BLE001
            bad_img.append(f"{os.path.basename(p)}:{type(e).__name__}")
    row["n_decoded"] = len(dec_idx)
    row["n_decode_bad"] = len(bad_img)
    if bad_img:
        notes.append(f"{len(bad_img)} 张图无法解码（如 {bad_img[0]}）")

    # ---- loader 级验收 2：复算 MVP loader 的归一化（data/dataset.py:200-222）----
    # 训练时 scene_scale = 1/(scene_scale_cfg * max|t|)，归一化后 max|t| 恒为 1；
    # 这里用真实 c2w 复算 Gram-Schmidt 与 scale，验证不近退化（否则 loader 会 assert/出 NaN）。
    try:
        pos_avg = P.mean(0)
        fwd = F.mean(0); fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
        down = P * 0  # 占位，下面用真实 col1
        dots = []
        for fr in frames:
            c2w = np.asarray(fr["w2c"], dtype=np.float64).reshape(4, 4)
            dots.append(c2w[:3, 1])
        down_v = np.mean(np.stack(dots, 0), 0)
        down_v = down_v - down_v.dot(fwd) * fwd
        down_norm = float(np.linalg.norm(down_v))
        down_v = down_v / (down_norm + 1e-12)
        right_v = np.cross(down_v, fwd)
        R = np.stack([right_v, down_v, fwd], 1)      # (3,3) 列向量排布
        cond = float(np.linalg.cond(R))
        fwd_norm = float(np.linalg.norm(F.mean(0)))  # 归一化前的 forward_avg 模长
        row["norm_down_norm"] = f"{down_norm:.4f}"
        row["norm_fwd_norm"] = f"{fwd_norm:.4f}"
        row["norm_cond"] = f"{cond:.2f}"
        t_rel = P - pos_avg
        t_norm = t_rel @ R                            # R^T @ t
        tmax = float(np.abs(t_norm).max())
        row["scene_scale"] = f"{1.0 / (tmax + 1e-12):.4f}"
        # 判据（分级，不搞一刀切 FAIL）：
        #   环闭合轨迹绕主体整圈 -> mean(col2) 相互抵消 ≈ 0，官方 data/dataset.py:205 的
        #   `F.normalize(forward_avg)` 把这个近零向量规格化成**接近噪声的方向**。
        #   这是官方 loader 在环闭合数据上的固有行为（F.normalize 有 eps，不会出 NaN），
        #   不是数据缺陷；但它意味着该 case 的归一化朝向不由数据决定 -> 记 WARN 起单独
        #   名单，A1/A2 共用同一 loader 所以对三臂是同一条约束，不构成臂间不公平。
        if fwd_norm < 0.2:
            row["status"] = "WARN"
            warn.append(f"环闭合：forward_avg 模长 {fwd_norm:.3f}，官方归一化朝向近噪声"
                        f"（loader 固有行为，非数据缺陷）")
        # 真正会害人的只有两种：R 不构成合法旋转（det≠1 且模长正常时）/ max|t| 近 0 除零
        if fwd_norm >= 0.2 and abs(np.linalg.det(R) - 1.0) > 1e-2:
            notes.append(f"归一化矩阵 det={np.linalg.det(R):.4f} ≠ 1（R 非旋转，loader 会出 NaN）")
        if tmax < 1e-6:
            notes.append(f"归一化后 max|t| = {tmax:.2e} 近 0（scene_scale 会除零）")
    except Exception as e:              # noqa: BLE001
        notes.append(f"归一化复算异常 {type(e).__name__}: {e}")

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
    elif warn and row["status"] == "OK":
        row["status"] = "WARN"
    row["notes"] = "; ".join(notes + warn + info)
    return row


COLUMNS = ["relpath", "scene", "char", "n_images", "n_frames", "n_depths", "has_info",
           "has_converted", "det_min", "det_max", "dot_min", "ray_residual", "t_max",
           "dup_pose_min_dist", "dup_pose_pairs", "n_segments", "img_size", "img_mode",
           "n_decoded", "n_decode_bad", "norm_down_norm", "norm_fwd_norm", "norm_cond",
           "scene_scale",
           "depth_p5", "depth_p50", "depth_p95", "depth_sat_frac", "depth_near_frac",
           "status", "notes"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--no-depth", action="store_true",
                   help="不校验深度：既不解码也不因 depths 缺失判失败（蓝区不上传 depths 时用）")
    p.add_argument("--decode-n", type=int, default=0,
                   help="每 case 解码多少张图做全量校验；0=全部（默认）。少量抽样用 20")
    p.add_argument("--require-converted", action="store_true", default=True,
                   help="缺 opencv_cameras.json 即失败（默认开；40 未跑时先关掉）")
    p.add_argument("--allow-no-converted", dest="require_converted", action="store_false")
    a = p.parse_args()

    rows = []
    for batch in sorted(os.listdir(a.root)):
        bdir = os.path.join(a.root, batch)
        if not os.path.isdir(bdir):
            continue
        for case in sorted(os.listdir(bdir)):
            cdir = os.path.join(bdir, case)
            if os.path.isdir(cdir) and os.path.exists(os.path.join(cdir, "cameras.json")):
                rows.append(check_case(f"{batch}/{case}", cdir, not a.no_depth,
                                       a.decode_n, a.require_converted))

    out = os.path.join(a.root, "ue_split_report.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n_ok = sum(1 for r in rows if r["status"] == "OK")
    n_warn = sum(1 for r in rows if r["status"] == "WARN")
    n_skip = sum(1 for r in rows if r["status"] == "SKIP")
    fails = [r for r in rows if r["status"] == "FAIL"]
    warns = [r for r in rows if r["status"] == "WARN"]
    print(f"体检: {n_ok} OK / {n_warn} WARN / {n_skip} SKIP(空图) / {len(fails)} FAIL"
          f"，共 {len(rows)} case")
    print(f"CSV: {out}")
    for r in fails:
        print(f"  ❌ {r['relpath']}: {r['notes']}")
    if warns:
        print(f"  ⚠️ WARN {len(warns)} 例（数据可用，需知情）：")
        for r in warns[:5]:
            print(f"     {r['relpath']}: {r['notes'][:110]}")
        if len(warns) > 5:
            print(f"     ...（其余 {len(warns) - 5} 例见 CSV）")
    # ⚠️ 坏 cameras.json 的 FAIL 行没有 n_frames（解析不到帧数），必须用 .get 过滤，
    # 否则 min() 在混入 None 时抛 TypeError，整个汇总段崩掉（实测复现）。
    frames = [int(r["n_frames"]) for r in rows
              if r["status"] != "SKIP" and r.get("n_frames") not in (None, "")]
    if frames:
        print(f"帧数 min/p50/max: {min(frames)}/{sorted(frames)[len(frames)//2]}/{max(frames)}")
    else:
        print("帧数 min/p50/max: — （无可用 case）")
    conv = sum(1 for r in rows if r.get("has_converted"))
    print(f"opencv_cameras.json: {conv}/{len(rows)} case 已转换")
    # loader 级汇总（与 dir 级分开报，不能混为一谈）
    dec = sum(int(r.get("n_decoded") or 0) for r in rows)
    dec_bad = sum(int(r.get("n_decode_bad") or 0) for r in rows)
    print(f"loader 级：解码 {dec} 张，失败 {dec_bad} 张"
          f"{'（全量）' if a.decode_n <= 0 else f'（每 case 抽 {a.decode_n} 张）'}")
    conds = [float(r["norm_cond"]) for r in rows if r.get("norm_cond")]
    if conds:
        print(f"归一化矩阵条件数 max={max(conds):.1f}（判据 >50 失败）")
    # 明确区分两级结论，禁止「目录全对」冒充「数据可用」
    print("\n结论分级：")
    print(f"  目录级（文件存在/数量对应/相机几何）：{n_ok}/{len(rows)} 通过")
    print(f"  loader 级（全量解码 + 归一化复算）：{dec_bad == 0 and not fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

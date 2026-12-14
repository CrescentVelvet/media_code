#!/usr/bin/env python3
"""把 UE 渲染数据的 cameras.json 转成 MVP 官方 opencv_cameras.json（写回各 case 目录）。

硬约束（finesplat/ADAPT_UE_PORTRAIT_448.md §6.1，已实测钉死）：

1. UE cameras.json 的 "w2c" 字段**实际存的是 c2w**（108 条视线最小二乘交点残差=0，
   col2 指向主体 dot≈+0.999）。MVP data/dataset.py process_frames 读 frame["w2c"]
   后 np.linalg.inv 当 c2w 用 → 本脚本**必须先求逆再写入**，否则被二次求逆全部翻转。
2. UE 已是 OpenCV 手性（det(R)=1、col1=世界+Y=图像 down、col2=forward），**不要翻轴**。
3. 不做任何归一化/尺度缩放：MVP loader 在 _get_views 里现算（position_avg /
   Gram-Schmidt / scene_scale=1/max|t|），喂原始值，重复归一化会二次缩放。
4. file_path 相对 json 所在目录（= case 目录），沿用源 rgb_path（images/rgb_XXX.jpg）。
   输出 json 直接写进 case 目录，与官方 DL3DV 布局一致（scene 目录内 json + images/）。
   源 cameras.json / info.json / images / depths 一律不动，只新增 opencv_cameras.json。

自检（任一 case 失败即汇总报错退出，不写坏 json）：
- 每帧 det(c2w 旋转) ≈ 1（loader 有 allclose(det,1) 硬断言）；
- 全部视线最小二乘交点为主体点，col2·(主体-相机) > 0（防手性翻转）；
- 每帧 rgb_path 在磁盘上存在。

用法：
  python 40_convert_ue_cameras.py --root "D:/dataset/训练数据/UE-20261208-91组"
  python 40_convert_ue_cameras.py --root ... --only "03560274_20261207/AbandonedPowerPlant_and_Ada_..."
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

OUT_NAME = "opencv_cameras.json"


def _iter_cases(root: str):
    """yield (relpath '<batch>/<case>', abspath)，按排序顺序，跳过非 case 目录。"""
    for batch in sorted(os.listdir(root)):
        bdir = os.path.join(root, batch)
        if not os.path.isdir(bdir):
            continue
        for case in sorted(os.listdir(bdir)):
            cdir = os.path.join(bdir, case)
            if os.path.isdir(cdir) and os.path.exists(os.path.join(cdir, "cameras.json")):
                yield f"{batch}/{case}", cdir


def _subject_point(positions: np.ndarray, forwards: np.ndarray):
    """全部视线（原点 P、方向 f）的最小二乘交点。返回 (X, residual)。"""
    A, b = [], []
    for p, f in zip(positions, forwards):
        f = f / (np.linalg.norm(f) + 1e-12)
        M = np.eye(3) - np.outer(f, f)
        A.append(M)
        b.append(M @ p)
    A = np.vstack(A)
    b = np.hstack(b)
    X, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return X, float(np.linalg.norm(A @ X - b))


def convert_case(relpath: str, cdir: str) -> dict:
    """转换单个 case。返回 status dict（含 ok/err），成功时已写出 opencv_cameras.json。"""
    st = {"case": relpath, "ok": False, "err": "", "n_frames": 0,
          "det_min": None, "det_max": None, "dot_min": None, "residual": None}
    src_json = os.path.join(cdir, "cameras.json")
    img_dir = os.path.join(cdir, "images")
    if not os.path.isdir(img_dir) or not any(os.listdir(img_dir)):
        st["err"] = "EMPTY_IMAGES"
        return st
    with open(src_json, encoding="utf-8") as f:
        blob = json.load(f)
    # 顶层不是 dict（实测 417 组有 1 个裸数组 `[216][3][4][4]`）→ 记错误、跳过该 case，
    # 不让它把整批转换打断。
    if not isinstance(blob, dict):
        st["err"] = f"顶层不是 dict（实际 {type(blob).__name__}），无 fl_x/frames"
        return st
    for key in ("fl_x", "fl_y", "cx", "cy", "h", "w", "frames"):
        if key not in blob:
            st["err"] = f"缺顶层字段 {key}"
            return st

    frames_in = blob["frames"]
    positions, forwards, frames_out, dets = [], [], [], []
    for i, fr in enumerate(frames_in):
        c2w = np.asarray(fr["w2c"], dtype=np.float64).reshape(4, 4)
        if np.abs(c2w[3] - np.array([0.0, 0.0, 0.0, 1.0])).max() > 1e-6:
            st["err"] = f"frame {i} 底行非 [0,0,0,1]"
            return st
        R = c2w[:3, :3]
        det = float(np.linalg.det(R))
        dets.append(det)
        if abs(det - 1.0) > 1e-4:
            st["err"] = f"frame {i} det(R)={det:.8f} 非 SO(3)"
            return st
        rgb = fr.get("rgb_path", "")
        if not rgb or not os.path.exists(os.path.join(cdir, rgb)):
            st["err"] = f"frame {i} rgb_path 缺失或文件不存在: {rgb!r}"
            return st
        positions.append(c2w[:3, 3])
        forwards.append(c2w[:3, 2])
        w2c = np.linalg.inv(c2w)
        frames_out.append({
            "file_path": rgb.replace("\\", "/"),
            "fx": float(blob["fl_x"]), "fy": float(blob["fl_y"]),
            "cx": float(blob["cx"]), "cy": float(blob["cy"]),
            "h": int(blob["h"]), "w": int(blob["w"]),
            "w2c": w2c.tolist(),
        })

    P = np.asarray(positions)
    F = np.asarray(forwards)
    X, residual = _subject_point(P, F)
    dots = []
    for p, f in zip(P, F):
        v = X - p
        dots.append(float(np.dot(f / (np.linalg.norm(f) + 1e-12),
                                  v / (np.linalg.norm(v) + 1e-12))))
    dot_min = min(dots)
    if dot_min <= 0.0:
        st["err"] = (f"col2·指向主体 最小 {dot_min:+.3f} <= 0，"
                     f"疑似手性翻转（§6.1），拒绝写入")
        return st

    batch, case = relpath.split("/", 1)
    out = {
        "scene_name": f"{batch}__{case}",
        "note": ("UE cameras.json converted for MVP; source 'w2c' field was actually c2w "
                 "(OpenCV chirality, det=1, col2 forward). Inverted to真 w2c; no axis flip, "
                 "no normalization (loader computes it). See finesplat/ADAPT_UE_PORTRAIT_448.md §6.1."),
        "facing_dot_check": {
            "subject_point": [float(x) for x in X],
            "ray_residual": residual,
            "dot_min": dot_min, "dot_max": max(dots),
        },
        "frames": frames_out,
    }
    out_path = os.path.join(cdir, OUT_NAME)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False)

    st.update(ok=True, n_frames=len(frames_out),
              det_min=min(dets), det_max=max(dets),
              dot_min=dot_min, residual=residual)
    return st


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="UE 数据集根目录（含 4 个批次目录）")
    p.add_argument("--only", default="", help="只转某个 case（'<batch>/<case>'）")
    p.add_argument("--allow-partial", action="store_true",
                   help="有 case 失败也返回 0（默认返回 1，提醒有 case 需处理）。"
                        "注意：无论是否加这个开关，**成功的 case 都会照常写出**——"
                        "失败只影响退出码，不会回滚已写的产物")
    a = p.parse_args()

    root = a.root
    if not os.path.isdir(root):
        sys.exit(f"❌ 数据集根目录不存在: {root}")

    results = []
    for relpath, cdir in _iter_cases(root):
        if a.only and relpath != a.only:
            continue
        st = convert_case(relpath, cdir)
        results.append(st)
        tag = "✅" if st["ok"] else ("⚠️ " if st["err"] == "EMPTY_IMAGES" else "❌")
        print(f"{tag} {relpath}: frames={st['n_frames']}"
              + (f" det[{st['det_min']:.6f},{st['det_max']:.6f}]"
                 f" dot_min={st['dot_min']:+.3f} res={st['residual']:.4f}" if st["ok"] else f" {st['err']}"))

    if not results:
        sys.exit("❌ 没有匹配到任何 case（检查 --root / --only）")
    ok = sum(1 for s in results if s["ok"])
    skip = sum(1 for s in results if s["err"] == "EMPTY_IMAGES")
    bad = [s for s in results if not s["ok"] and s["err"] != "EMPTY_IMAGES"]
    print(f"\n汇总: {ok} 转换成功 / {skip} 空图跳过 / {len(bad)} 失败，共 {len(results)} case")
    if bad:
        # ⚠️ 实测澄清（2026-12-14）：本脚本是**逐 case 写盘**，失败只影响该 case，
        # 已成功的 case 产物照常存在。旧文档写成「整批一个都不写」是错的——
        # 那会把「有 1 个坏 case」误判成「417 个全白跑」。
        for s in bad:
            print(f"  ❌ {s['case']}: {s['err']}")
        print(f"\n  ✅ 其余 {ok} 个 case 的 opencv_cameras.json 已写出，可直接用。")
        print(f"  处理上面 {len(bad)} 个坏 case 后重跑本脚本即可（幂等，已转的会重写一遍）。")
        print(f"  或加 --allow-partial 让退出码为 0（不推荐：会掩盖坏 case）。")
        return 0 if a.allow_partial else 1
    print(f"🎉 opencv_cameras.json 已写入各 case 目录（{ok} 份）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

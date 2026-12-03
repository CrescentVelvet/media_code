#!/usr/bin/env python3
"""24_audit_dl3dv_pose.py — DL3DV 位姿约定审计（只读，不写任何数据）。

回答一个具体问题：**FineSplat 是不是对 DL3DV 位姿做了 OpenGL→OpenCV 换基？
自己拿原始 DL3DV 直接训练会不会因为漏这一步而重影？**

三个独立判据（都不依赖作者说法，纯数值）：

  P1 原始 zip 的 `transforms.json` 顶层的 `transform_matrix` 是 c2w 还是 w2c、
     是 OpenGL(+z 朝后) 还是 OpenCV(+z 朝前)
       —— 判据 `dot(cam_+z, 相机→场景质心)`：>0 朝内 = OpenCV，<0 朝外 = OpenGL
  P2 现网产物 `opencv_cameras.json` 是否**逐位**等于 `inv(A4 @ T @ C)`
       —— 同时比对 `inv(A4 @ T)`（漏相机侧翻转）作为反事实
  P3 训练侧归一化能不能吸收这两类变换
       —— 直接调用官方 `_normalize_poses_to_input_frame` 实测
          * 世界侧左乘（A4 有无/对错）会被完全吸收 → 不影响渲染
          * 相机侧右乘（C 翻转）**吸收不掉** → 每个相机朝向反 180°

结论口径（2026-12-03 实测）：
  原始 transform_matrix = OpenGL c2w；现网产物 15/15 场景逐位 = inv(A4 @ T @ C)；
  P3 证明 C 这一步不能省，省了所有前景点 z 变负（45/45 采样点落到相机背后）。

用法（服务器，finesplat env）：
    python 24_audit_dl3dv_pose.py --raw-root /data/sata/.../DL3DV-ALL-480P \\
        --fs-root /data/sata/.../dl3dv_480_fs --n 15
    python 24_audit_dl3dv_pose.py --scan-only --n 300   # 只扫产物（不读 zip）
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# 23 号脚本里钉死的两个变换（见 23_prepare_dl3dv.py:49-53）
APPLIED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=np.float64)
A4 = np.eye(4)
A4[:3, :3] = APPLIED
C_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
VOLS = ["1K", "2K", "3K", "4K", "5K", "6K", "7K", "8K", "9K", "10K", "11K"]


# ---------------------------------------------------------------- 几何判据
def facing(c2w: np.ndarray) -> float:
    """dot(相机 +z, 相机→场景质心)，中位数。

    符号约定（相机在场景外侧环视/前进）：
      +1 ≈ 相机 +z 指向场景内部 → OpenCV（+z 朝前）
      -1 ≈ 相机 +z 背离场景     → OpenGL（+z 朝后）
    注意：只在「相机围绕场景」时严格；纯前进式拍摄会偏向 0，需看 P2 逐位对拍。
    """
    C = c2w[:, :3, 3]
    z = c2w[:, :3, 2]
    d = C.mean(0)[None, :] - C
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return float(np.median(np.einsum("ij,ij->i", z, d)))


def find_zip(raw_root: str, sid: str) -> str | None:
    for v in VOLS:
        p = os.path.join(raw_root, v, sid + ".zip")
        if os.path.isfile(p):
            return p
    return None


def load_raw(zip_path: str) -> tuple[np.ndarray, dict]:
    """从原始 zip 读 transforms.json，返回 (transform_matrix 栈, 顶层 dict)。"""
    with zipfile.ZipFile(zip_path) as zf:
        tf = [n for n in zf.namelist() if n.endswith("transforms.json")]
        if not tf:
            raise ValueError("no transforms.json")
        raw = json.loads(zf.read(tf[0]))
    T = np.stack([np.array(f["transform_matrix"], dtype=np.float64) for f in raw["frames"]])
    return T, raw


def _diff(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    return (float(np.abs(A[:, :3, :3] - B[:, :3, :3]).max()),
            float(np.abs(A[:, :3, 3] - B[:, :3, 3]).max()))


# ---------------------------------------------------------------- P1 + P2
def p1_p2_one(args: tuple[str, str]) -> dict:
    """单场景：核对原始 c2w 约定 + 与产物逐位对拍。"""
    sid, raw_root = args
    out: dict = {"sid": sid}
    zp = find_zip(raw_root, sid)
    if zp is None:
        out["err"] = "zip not found"
        return out
    try:
        T, raw = load_raw(zp)
    except Exception as e:
        out["err"] = f"zip: {type(e).__name__}: {e}"
        return out
    # P1：原始 c2w 朝向 + applied_transform 是否在场
    raw_c2w = T.copy()
    out["raw_facing"] = facing(raw_c2w)
    out["raw_has_applied"] = "applied_transform" in raw
    out["raw_applied"] = raw.get("applied_transform")
    out["n_raw"] = int(len(T))
    return out


def p2_one(args: tuple[str, str, str]) -> dict:
    """单场景：产物 vs 两个候选式子逐位对拍。"""
    sid, raw_root, fs_root = args
    out: dict = {"sid": sid}
    zp = find_zip(raw_root, sid)
    jp = os.path.join(fs_root, "train", sid, "opencv_cameras.json")
    if zp is None or not os.path.isfile(jp):
        out["err"] = "missing zip or json"
        return out
    try:
        T, _ = load_raw(zp)
        with open(jp, encoding="utf-8") as f:
            got = np.array([x["w2c"] for x in json.load(f)["frames"]])
    except Exception as e:
        out["err"] = f"{type(e).__name__}: {e}"
        return out
    if got.shape != T.shape:
        out["err"] = f"frame count {len(T)} vs {len(got)}"
        return out
    Wc = np.linalg.inv(A4 @ T @ C_FLIP)
    Wc[:, 3] = (0, 0, 0, 1)
    Wn = np.linalg.inv(A4 @ T)
    Wn[:, 3] = (0, 0, 0, 1)
    rc, tc = _diff(Wc, got)
    rn, tn = _diff(Wn, got)
    out.update({"n": int(len(got)), "rc": rc, "tc": tc, "rn": rn, "tn": tn,
                "hit_with_C": rc < 1e-9 and tc < 1e-9,
                "hit_without_C": rn < 1e-9 and tn < 1e-9})
    return out


# ---------------------------------------------------------------- P3
def p3_absorption(fs_repo: str | None) -> dict:
    """实测官方归一化对世界侧/相机侧变换的吸收能力。"""
    if not fs_repo or not os.path.isdir(fs_repo):
        return {"skipped": True}
    if fs_repo not in sys.path:
        sys.path.insert(0, fs_repo)
    import torch
    from src.utils.dataset_utils import _normalize_poses_to_input_frame

    def norm(c2w: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(c2w).float()
        a, _ = _normalize_poses_to_input_frame(t.clone(), t.clone(), 1.0)
        return a.numpy()

    def ang_max(A: np.ndarray, B: np.ndarray) -> float:
        best = 0.0
        for i in range(len(A)):
            R = A[i, :3, :3] @ B[i, :3, :3].T
            best = max(best, float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))))
        return best

    # 造 6 个环视相机（OpenCV c2w）
    rng = np.random.default_rng(0)
    n = 6
    c2w = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        a = 2 * np.pi * i / n
        c2w[i, :3, :3] = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0],
                                   [-np.sin(a), 0, np.cos(a)]])
        c2w[i, :3, 3] = [3 * np.sin(a), 0.3 * rng.standard_normal(), -3 * np.cos(a)]

    c2w_gl = c2w.copy()                       # 漏 C：相机局部 y/z 反
    c2w_gl[:, :3, :3] = c2w[:, :3, :3] @ C_FLIP[:3, :3]
    c2w_perm = c2w.copy()                     # 漏 A4：世界侧 permute
    c2w_perm[:, :3, :3] = np.einsum("ij,njk->nik", APPLIED, c2w[:, :3, :3])
    c2w_perm[:, :3, 3] = np.einsum("ij,nj->ni", APPLIED, c2w[:, :3, 3])

    a_cv, a_gl, a_pm = norm(c2w), norm(c2w_gl), norm(c2w_perm)
    return {
        "skipped": False,
        "world_side_rot_deg": ang_max(a_cv, a_pm),   # ≈0 → 世界侧被吸收
        "cam_side_rot_deg": ang_max(a_cv, a_gl),     # ≈180 → 相机侧吸收不掉
        "cam_side_trans": float(np.abs(a_cv[:, :3, 3] - a_gl[:, :3, 3]).max()),
    }


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="/data/sata/00950754/dl3dv/DL3DV-ALL-480P")
    ap.add_argument("--fs-root", default="/data/sata/00950754/dl3dv/dl3dv_480_fs")
    ap.add_argument("--finesplat-repo", default="",
                    help="FineSplat 仓根（跑 P3）；不给则跳过 P3")
    ap.add_argument("--n", type=int, default=15, help="P2 抽样场景数")
    ap.add_argument("--scan-only", action="store_true", help="只扫产物朝向，不读 zip（可大样本）")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    train_dir = os.path.join(args.fs_root, "train")
    scenes = sorted(s for s in os.listdir(train_dir)
                    if os.path.isdir(os.path.join(train_dir, s)))
    if not scenes:
        print(f"❌ 没有场景目录: {train_dir}")
        return 1
    random.seed(args.seed)
    print(f"产物场景 {len(scenes)} 个 @ {train_dir}")

    fails = []

    if args.scan_only:
        print(f"\n{'='*76}\nP1' 产物位姿朝向扫描（{min(args.n, len(scenes))} 场景）\n{'='*76}")
        pick = random.sample(scenes, min(args.n, len(scenes)))

        def _scan(sid):
            jp = os.path.join(train_dir, sid, "opencv_cameras.json")
            try:
                with open(jp, encoding="utf-8") as f:
                    fr = json.load(f)["frames"]
                W = np.stack([np.array(x["w2c"], dtype=np.float64) for x in fr])
                c2w = np.linalg.inv(W)
                return sid, facing(c2w), float(np.linalg.det(W[:, :3, :3]).mean()), len(fr)
            except Exception as e:
                return sid, None, None, f"{type(e).__name__}"

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(_scan, pick))
        vals = [r[1] for r in res if r[1] is not None]
        dets = [r[2] for r in res if r[2] is not None]
        print(f"  dot(cam_+z, →质心) med {np.median(vals):+.3f} "
              f"min {min(vals):+.3f} max {max(vals):+.3f}")
        print(f"  det(w2c R) ∈ [{min(dets):.6f}, {max(dets):.6f}]")
        print(f"  ⚠️ 此判据只在「相机围绕场景」时严格；纯前进拍摄会偏向 0。")
        print(f"     决定性判据请看 P2 逐位对拍。")
        return 0

    # ---- P1：原始 c2w 约定
    print(f"\n{'='*76}\nP1 原始 zip 的 transform_matrix 约定（{args.n} 场景）\n{'='*76}")
    pick = random.sample(scenes, min(args.n * 3, len(scenes)))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        p1 = list(ex.map(p1_p2_one, [(s, args.raw_root) for s in pick]))
    p1 = [r for r in p1 if "err" not in r][: args.n]
    if not p1:
        print("  ❌ 一个都没读到")
        return 1
    fac = np.array([r["raw_facing"] for r in p1])
    has_ap = sum(r["raw_has_applied"] for r in p1)
    print(f"  dot(cam_+z, →质心) med {np.median(fac):+.3f} min {fac.min():+.3f} max {fac.max():+.3f}")
    print(f"  → {'OpenGL(+z 朝后)' if np.median(fac) < 0 else 'OpenCV(+z 朝前)'}")
    print(f"  顶层带 applied_transform: {has_ap}/{len(p1)}")
    for r in p1[:3]:
        print(f"    {r['sid'][:12]}… n={r['n_raw']:<4} facing {r['raw_facing']:+.3f} "
              f"applied={r['raw_applied']}")
    if not (np.median(fac) < 0):
        fails.append("P1 原始 c2w 不是 OpenGL")

    # ---- P2：产物逐位对拍
    print(f"\n{'='*76}\nP2 产物 vs 候选式子逐位对拍（{args.n} 场景）\n{'='*76}")
    print(f"{'scene':<14}{'n':>5}{'C式 rot':>11}{'C式 tr':>10}{'无C rot':>11}{'无C tr':>10}  判定")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        p2 = list(ex.map(p2_one, [(s, args.raw_root, args.fs_root) for s in pick]))
    p2 = [r for r in p2 if "err" not in r][: args.n]
    hit_c = hit_n = 0
    for r in p2:
        hit_c += r["hit_with_C"]
        hit_n += r["hit_without_C"]
        tag = "✅C式" if r["hit_with_C"] else ("⚠️无C式" if r["hit_without_C"] else "❌都不匹配")
        print(f"  {r['sid'][:12]}…{r['n']:>5}{r['rc']:>11.1e}{r['tc']:>10.1e}"
              f"{r['rn']:>11.1e}{r['tn']:>10.1e}  {tag}")
    print(f"\n  逐位匹配 inv(A4@T@C): {hit_c}/{len(p2)}")
    print(f"  逐位匹配 inv(A4@T)  : {hit_n}/{len(p2)}")
    if hit_c != len(p2):
        fails.append(f"P2 产物与 inv(A4@T@C) 不完全一致 ({hit_c}/{len(p2)})")
    if hit_n:
        fails.append("P2 有场景同时匹配「漏 C」式子，判别力不足")

    # ---- P3：归一化吸收
    print(f"\n{'='*76}\nP3 训练侧归一化对两类变换的吸收\n{'='*76}")
    p3 = p3_absorption(args.finesplat_repo)
    if p3.get("skipped"):
        print("  ⏭️ 跳过（未给 --finesplat-repo）")
    else:
        print(f"  世界侧左乘（漏 A4）后归一化旋转差 {p3['world_side_rot_deg']:.4f}° "
              f"→ {'被完全吸收，不影响渲染' if p3['world_side_rot_deg'] < 0.01 else '未被吸收'}")
        print(f"  相机侧右乘（漏 C）后归一化旋转差 {p3['cam_side_rot_deg']:.4f}° "
              f"平移差 {p3['cam_side_trans']:.3e}")
        print(f"  → {'相机侧翻转吸收不掉，漏掉会让每个相机朝向反 180°' if p3['cam_side_rot_deg'] > 1 else '相机侧也被吸收（需复查）'}")
        if p3["cam_side_rot_deg"] < 1:
            fails.append("P3 相机侧翻转竟被归一化吸收，与预期不符")
        if p3["world_side_rot_deg"] > 0.01:
            fails.append("P3 世界侧变换未被归一化吸收，与预期不符")

    print(f"\n{'='*76}")
    if fails:
        print("❌ AUDIT FAIL")
        for f in fails:
            print(f"   - {f}")
        return 1
    print("✅ AUDIT PASS：原始 c2w 为 OpenGL；产物逐位 = inv(A4@T@C)；")
    print("   C 翻转不可缺少（归一化吸收不掉相机侧变换）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

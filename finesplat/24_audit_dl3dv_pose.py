#!/usr/bin/env python3
"""24_audit_dl3dv_pose.py — DL3DV 位姿约定审计（只读，不写任何数据）。

回答：**原始 DL3DV 的位姿是什么约定？FineSplat 该做什么转换？不做会怎样？**

  P1 原始 zip 的 transform_matrix 是 c2w 还是 w2c、OpenGL 还是 OpenCV
  P2 现网产物是否**逐位**等于 inv(A4 @ T @ C)；给出 inv(A4 @ T) 作反事实
  P3 漏掉这两个因子分别会怎样（不靠"归一化旋转差多少度"断言）：
      P3a 世界侧左乘（A4）应被 per-scene 归一化消去 —— 先验证平均相机系是
          合法旋转（det/正交），退化就不下结论
      P3b 相机侧右乘（C）：**相机中心不变**，但每个相机的 y/z 轴反了，
          于是 (a) 相对旋转变成 C·R_rel·C（会变，不是不变），
          (b) 同一像素的世界射线方向整体反（中心像素正好 180°）。
          用 (b) 作判据：它与平均相机系、场景布局都无关，且是"漏了就必错"的量。

P3b 是"漏了会重影但不报错"的机制：`w2c_bad = C @ w2c_ok`，所以任何在正确相机系
里 z>0 的点，在错误相机系里 z<0（落到相机背后）。渲染器按已知外参去投，前景全部
被裁掉或投到镜像位置，与 GT 对不上 —— loss 能降、不 NaN，但学不到几何。

用法（服务器，finesplat env）：
    python 24_audit_dl3dv_pose.py --n 15 \\
        --finesplat-repo /data/00950754/repos/FineSplat
    python 24_audit_dl3dv_pose.py --scan-only --n 300   # 只扫产物

退出码：0 = 已请求项全部验证通过且覆盖完整；1 = 有失败/覆盖不完整/未验证。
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

APPLIED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=np.float64)
A4 = np.eye(4)
A4[:3, :3] = APPLIED
C_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
VOLS = ["1K", "2K", "3K", "4K", "5K", "6K", "7K", "8K", "9K", "10K", "11K"]


class Report:
    """请求集合 → verified/failed 记账。零通过、有失败、请求数不符都算不完整。"""

    def __init__(self, label: str, requested: list[str]) -> None:
        self.label = label
        self.requested = list(requested)
        self.rows: list[dict] = []
        self.failed: list[tuple[str, str]] = []

    def add(self, row: dict) -> None:
        if "err" in row:
            self.failed.append((row["sid"], str(row["err"])))
        else:
            self.rows.append(row)

    def summary(self) -> str:
        return (f"{self.label}: requested={len(self.requested)} "
                f"verified={len(self.rows)} failed={len(self.failed)}")

    def coverage_ok(self) -> bool:
        return (len(self.rows) > 0 and not self.failed
                and len(self.rows) + len(self.failed) == len(self.requested))


def facing(c2w: np.ndarray) -> float:
    """dot(相机 +z, 相机→场景质心) 中位数。**仅作启发式，不作验收判据。**

    相机环绕场景时 +1≈朝内(OpenCV)、-1≈朝外(OpenGL)；但纯前进式拍摄会趋近 0，
    且"相机中心均值"不等于场景中心。结论靠 P2 逐位对拍。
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


# ---------------------------------------------------------------- worker（模块顶层才可 pickle）
def p1_one(args: tuple[str, str]) -> dict:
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
    out["raw_facing"] = facing(T)
    out["raw_has_applied"] = "applied_transform" in raw
    out["raw_applied"] = raw.get("applied_transform")
    out["n_raw"] = int(len(T))
    return out


def p2_one(args: tuple[str, str, str]) -> dict:
    sid, raw_root, fs_root = args
    out: dict = {"sid": sid}
    zp = find_zip(raw_root, sid)
    jp = os.path.join(fs_root, "train", sid, "opencv_cameras.json")
    if zp is None:
        out["err"] = "zip not found"
        return out
    if not os.path.isfile(jp):
        out["err"] = f"json not found: {jp}"
        return out
    try:
        T, _ = load_raw(zp)
        with open(jp, encoding="utf-8") as f:
            got = np.array([x["w2c"] for x in json.load(f)["frames"]])
    except Exception as e:
        out["err"] = f"{type(e).__name__}: {e}"
        return out
    if got.shape != T.shape:
        out["err"] = f"frame count raw={len(T)} out={len(got)}"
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


def scan_one(args: tuple[str, str]) -> dict:
    sid, train_dir = args
    out: dict = {"sid": sid}
    jp = os.path.join(train_dir, sid, "opencv_cameras.json")
    if not os.path.isfile(jp):
        out["err"] = "json not found"
        return out
    try:
        with open(jp, encoding="utf-8") as f:
            fr = json.load(f)["frames"]
        W = np.stack([np.array(x["w2c"], dtype=np.float64) for x in fr])
    except Exception as e:
        out["err"] = f"{type(e).__name__}: {e}"
        return out
    c2w = np.linalg.inv(W)
    out.update({"facing": facing(c2w),
                "det_mean": float(np.linalg.det(W[:, :3, :3]).mean()),
                "n": int(len(fr))})
    return out


# ---------------------------------------------------------------- P3
def _avg_frame_legality(c2w: np.ndarray, build_avg, torch) -> dict:
    """平均相机系是不是合法旋转。退化时不能拿它下任何结论。"""
    avg = build_avg(torch.from_numpy(c2w).float())
    R = avg[:3, :3].numpy()
    return {"det": float(np.linalg.det(R)),
            "orth": float(np.abs(R @ R.T - np.eye(3)).max())}


def p3_case(c2w: np.ndarray, deps: dict) -> dict:
    """P3a + P3b，输入真实 context 相机（OpenCV c2w）。"""
    torch = deps["torch"]
    build_avg = deps["build_avg"]
    normalize = deps["normalize"]

    n = len(c2w)
    c2w_bad = c2w.copy()
    c2w_bad[:, :3, :3] = c2w[:, :3, :3] @ C_FLIP[:3, :3]   # 漏 C

    res: dict = {}
    leg = _avg_frame_legality(c2w, build_avg, torch)
    res["avg_det"], res["avg_orth"] = leg["det"], leg["orth"]

    # ---- P3a：世界侧左乘是否被归一化消去
    perm = c2w.copy()
    perm[:, :3, :3] = np.einsum("ij,njk->nik", APPLIED, c2w[:, :3, :3])
    perm[:, :3, 3] = np.einsum("ij,nj->ni", APPLIED, c2w[:, :3, 3])
    a0 = normalize(torch.from_numpy(c2w).float()).numpy()
    a1 = normalize(torch.from_numpy(perm).float()).numpy()
    res["world_t"] = float(np.abs(a0[:, :3, 3] - a1[:, :3, 3]).max())
    res["world_r"] = float(np.abs(a0[:, :3, :3] - a1[:, :3, :3]).max())

    # ---- P3b-1：相机中心是否变化 + 相对旋转的变换形式
    # c2w_bad = c2w @ C ⇒ R_bad = R C，t 不变（C 无平移）
    # ⇒ inv(c2w_bad[0]) @ c2w_bad[1] = C^T inv(c2w[0]) c2w[1] C = C·R_rel·C（C 自逆）
    # 所以相对旋转会变（不是不变），但相机中心逐位不变。
    res["center_diff"] = float(np.abs(c2w[:, :3, 3] - c2w_bad[:, :3, 3]).max())
    rel_ok = np.linalg.inv(c2w[0]) @ c2w[1]
    rel_bd = np.linalg.inv(c2w_bad[0]) @ c2w_bad[1]
    res["rel_pose_diff"] = float(np.abs(rel_ok - rel_bd).max())
    # 与理论式 C·R_rel·C 的一致性（应为 0）
    res["rel_formula_diff"] = float(np.abs(rel_bd - C_FLIP @ rel_ok @ C_FLIP).max())

    # ---- P3b-2：同一像素的光线方向（与布局、与平均相机系都无关）
    # 归一化相机坐标取中心+四角，d_cam=[x,y,1]，世界方向 = R_c2w @ d_cam
    angs = []
    center_angs = []
    pixels = [(0.0, 0.0), (-0.35, -0.35), (0.35, -0.35), (-0.35, 0.35), (0.35, 0.35)]
    for i in range(n):
        R = c2w[i, :3, :3]
        Rb = c2w_bad[i, :3, :3]
        for px, py in pixels:
            d = np.array([px, py, 1.0])
            r1, r2 = R @ d, Rb @ d
            cs = float(np.dot(r1, r2) / (np.linalg.norm(r1) * np.linalg.norm(r2)))
            a = float(np.degrees(np.arccos(np.clip(cs, -1, 1))))
            angs.append(a)
            if px == 0.0 and py == 0.0:
                center_angs.append(a)
    res["ray_min"] = float(np.min(angs))
    res["ray_med"] = float(np.median(angs))
    res["ray_max"] = float(np.max(angs))
    res["ray_center_med"] = float(np.median(center_angs))
    return res


def load_official_deps(finesplat_repo: str) -> dict | None:
    """导入官方归一化函数；失败返回 None（P3 判为未验证，不是通过）。"""
    if not finesplat_repo or not os.path.isdir(finesplat_repo):
        return None
    if finesplat_repo not in sys.path:
        sys.path.insert(0, finesplat_repo)
    try:
        import torch
        from src.utils.dataset_utils import (
            _build_avg_camera_frame, _normalize_poses_to_input_frame)
    except Exception as e:
        print(f"  attn: cannot import official helpers: {type(e).__name__}: {e}")
        return None

    def normalize(t):
        a, _ = _normalize_poses_to_input_frame(t.clone(), t.clone(), 1.0)
        return a

    return {"torch": torch, "build_avg": _build_avg_camera_frame, "normalize": normalize}


def real_contexts(train_dir: str, scenes: list[str], k: int) -> list[tuple[str, np.ndarray]]:
    """取若干真实场景的 context 相机（等间距 6 帧）。"""
    out = []
    for sid in scenes:
        if len(out) >= k:
            break
        jp = os.path.join(train_dir, sid, "opencv_cameras.json")
        if not os.path.isfile(jp):
            continue
        try:
            with open(jp, encoding="utf-8") as f:
                fr = json.load(f)["frames"]
        except Exception:
            continue
        if len(fr) < 6:
            continue
        idx = np.linspace(0, len(fr) - 1, 6).round().astype(int)
        W = np.stack([np.array(fr[i]["w2c"], dtype=np.float64) for i in idx])
        out.append((sid, np.linalg.inv(W)))
    return out


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="/data/sata/00950754/dl3dv/DL3DV-ALL-480P")
    ap.add_argument("--fs-root", default="/data/sata/00950754/dl3dv/dl3dv_480_fs")
    ap.add_argument("--finesplat-repo", default="",
                    help="FineSplat 仓根（跑 P3）；不给则 P3 判为未验证")
    ap.add_argument("--n", type=int, default=15, help="P1/P2 抽样场景数")
    ap.add_argument("--p3-scenes", type=int, default=4, help="P3 用几个真实场景")
    ap.add_argument("--scan-only", action="store_true",
                    help="只扫产物（不读 zip、不做 P2/P3）")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    if args.n <= 0:
        print("ERROR: --n must be > 0")
        return 1
    if args.workers <= 0:
        print("ERROR: --workers must be > 0")
        return 1

    train_dir = os.path.join(args.fs_root, "train")
    if not os.path.isdir(train_dir):
        print(f"ERROR: no product dir: {train_dir}")
        return 1
    scenes = sorted(s for s in os.listdir(train_dir)
                    if os.path.isdir(os.path.join(train_dir, s)))
    if not scenes:
        print(f"ERROR: no scene dir under {train_dir}")
        return 1
    random.seed(args.seed)
    n_pick = min(args.n, len(scenes))
    pick = random.sample(scenes, n_pick)
    print(f"product scenes: {len(scenes)} @ {train_dir}")
    print(f"requested: {n_pick} (seed={args.seed})")

    fails: list[str] = []

    # ---- scan-only
    if args.scan_only:
        print(f"\n{'='*78}\nS product pose scan ({n_pick} scenes, NOT an acceptance test)\n{'='*78}")
        rep = Report("scan", pick)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for row in ex.map(scan_one, [(s, train_dir) for s in pick]):
                rep.add(row)
        print(f"  {rep.summary()}")
        for sid, why in rep.failed[:10]:
            print(f"    FAIL {sid[:12]}... {why}")
        if not rep.rows:
            print("ERROR: zero readable scene, no conclusion possible")
            return 1
        fac = np.array([r["facing"] for r in rep.rows])
        dets = np.array([r["det_mean"] for r in rep.rows])
        print(f"  dot(cam_+z, ->centroid) med {np.median(fac):+.3f} "
              f"min {fac.min():+.3f} max {fac.max():+.3f}")
        print(f"  det(w2c R) in [{dets.min():.6f}, {dets.max():.6f}]")
        print("  NOTE dot is a trajectory-dependent heuristic (forward-walking -> 0),")
        print("       det~1 only proves a legal rotation; NEITHER proves OpenCV/OpenGL.")
        print("       Decisive test is P2 bitwise compare (drop --scan-only).")
        return 0 if rep.coverage_ok() else 1

    # ---- P1
    print(f"\n{'='*78}\nP1 raw transform_matrix convention ({n_pick} scenes)\n{'='*78}")
    rep1 = Report("P1", pick)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for row in ex.map(p1_one, [(s, args.raw_root) for s in pick]):
            rep1.add(row)
    print(f"  {rep1.summary()}")
    for sid, why in rep1.failed[:10]:
        print(f"    FAIL {sid[:12]}... {why}")
    if rep1.rows:
        fac = np.array([r["raw_facing"] for r in rep1.rows])
        has_ap = sum(r["raw_has_applied"] for r in rep1.rows)
        aps = {json.dumps(r["raw_applied"]) for r in rep1.rows}
        print(f"  dot(cam_+z, ->centroid) med {np.median(fac):+.3f} "
              f"min {fac.min():+.3f} max {fac.max():+.3f}  (heuristic only)")
        print(f"  applied_transform present: {has_ap}/{len(rep1.rows)}; "
              f"distinct values {len(aps)}")
        for a in list(aps)[:3]:
            print(f"    {a}")
    if not rep1.coverage_ok():
        fails.append(f"P1 incomplete ({rep1.summary()})")

    # ---- P2 (decisive)
    print(f"\n{'='*78}\nP2 product vs candidate formulas, bitwise ({n_pick} scenes)\n{'='*78}")
    rep2 = Report("P2", pick)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for row in ex.map(p2_one, [(s, args.raw_root, args.fs_root) for s in pick]):
            rep2.add(row)
    print(f"  {rep2.summary()}")
    print(f"{'scene':<14}{'n':>5}{'withC rot':>11}{'withC tr':>10}"
          f"{'noC rot':>11}{'noC tr':>10}  verdict")
    hit_c = hit_n = 0
    for r in rep2.rows:
        hit_c += r["hit_with_C"]
        hit_n += r["hit_without_C"]
        tag = "OK-C" if r["hit_with_C"] else ("WARN-noC" if r["hit_without_C"] else "MISMATCH")
        print(f"  {r['sid'][:12]}...{r['n']:>5}{r['rc']:>11.1e}{r['tc']:>10.1e}"
              f"{r['rn']:>11.1e}{r['tn']:>10.1e}  {tag}")
    for sid, why in rep2.failed[:10]:
        print(f"  FAIL {sid[:12]}... {why}")
    n_rows = len(rep2.rows)
    print(f"\n  bitwise match inv(A4@T@C): {hit_c}/{n_rows}")
    print(f"  bitwise match inv(A4@T)  : {hit_n}/{n_rows}")
    if not rep2.coverage_ok():
        fails.append(f"P2 incomplete ({rep2.summary()})")
    if n_rows and hit_c != n_rows:
        fails.append(f"P2: {n_rows - hit_c} scene(s) != inv(A4@T@C)")
    if hit_n:
        fails.append(f"P2: {hit_n} scene(s) also match the no-C formula")

    # ---- P3
    print(f"\n{'='*78}\nP3 effect of dropping each factor (real context cameras)\n{'='*78}")
    deps = load_official_deps(args.finesplat_repo)
    if deps is None:
        print("  SKIPPED/unverified (need --finesplat-repo with official dataset_utils)")
        fails.append("P3 not executed (must not count as pass)")
    else:
        ctxs = real_contexts(train_dir, pick + [s for s in scenes if s not in pick],
                            args.p3_scenes)
        if not ctxs:
            print("  FAIL: no real context cameras available")
            fails.append("P3 no real context cameras")
        else:
            print(f"  using {len(ctxs)} real scene(s), 6 evenly spaced frames each")
            for sid, c2w in ctxs:
                r = p3_case(c2w, deps)
                legal = abs(r["avg_det"] - 1) < 1e-3 and r["avg_orth"] < 1e-3
                print(f"\n  {sid[:12]}... avg_frame det={r['avg_det']:.6f} "
                      f"orth={r['avg_orth']:.2e}  "
                      f"{'legal rotation OK' if legal else 'DEGENERATE -> no conclusion'}")
                if not legal:
                    fails.append(f"P3 {sid[:12]}: avg_frame degenerate, cannot conclude")
                    continue
                ok_a = r["world_t"] < 1e-4 and r["world_r"] < 1e-4
                print(f"    P3a world-side left-mult: t_diff {r['world_t']:.2e} "
                      f"r_diff {r['world_r']:.2e}  "
                      f"{'-> cancelled out' if ok_a else '-> NOT cancelled'}")
                if not ok_a:
                    fails.append(f"P3a {sid[:12]}: world-side not cancelled")
                print(f"    P3b camera center diff {r['center_diff']:.2e} "
                      f"{'-> unchanged (C has no translation)' if r['center_diff'] < 1e-9 else '-> CHANGED'}")
                print(f"    P3b rel pose diff {r['rel_pose_diff']:.2e} "
                      f"(theory C*R_rel*C, residual {r['rel_formula_diff']:.2e}) "
                      f"{'-> matches theory' if r['rel_formula_diff'] < 1e-9 else '-> FORMULA MISMATCH'}")
                print(f"    P3b ray angle (same pixel, correct vs missing-C): "
                      f"min {r['ray_min']:.2f}deg med {r['ray_med']:.2f}deg "
                      f"max {r['ray_max']:.2f}deg;  center pixel {r['ray_center_med']:.2f}deg")
                if r["center_diff"] > 1e-9:
                    fails.append(f"P3b {sid[:12]}: camera center changed (should not)")
                if r["rel_formula_diff"] > 1e-9:
                    fails.append(f"P3b {sid[:12]}: rel pose != C*R_rel*C")
                if r["ray_center_med"] < 179.0:
                    fails.append(f"P3b {sid[:12]}: center ray flip {r['ray_center_med']:.2f}deg != 180")

    print(f"\n{'='*78}")
    if fails:
        print("AUDIT FAIL")
        for f in fails:
            print(f"   - {f}")
        return 1
    print("AUDIT PASS")
    print("  raw c2w is OpenGL; product == inv(A4@T@C) bitwise;")
    print("  A4 is cancelled by per-scene normalization;")
    print("  C is NOT: dropping it keeps camera centers and pixel count identical but")
    print("  reverses every view ray (center pixel exactly 180deg), so the renderer")
    print("  sees behind-camera points -> blurry/ghosted supervision, no error raised.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

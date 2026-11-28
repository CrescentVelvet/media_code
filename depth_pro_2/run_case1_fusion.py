#!/usr/bin/env python3
"""DP2 multi-view fusion on a nopose_recentered sample: does pose fix ghosting?

Arms (all outputs metric, world = prior recentered frame):
  A baseline_concat  raw DP2 depth + prior poses, direct concat (legacy fusion)
  B scaled_concat    per-frame global scale from SIFT triangulation vs prior poses
  C tsdf             scaled depth fused via TSDF along rays with prior poses

Diagnostics:
  - per-frame scale spread (is there metric scale drift to correct?)
  - pairwise relative-Z consistency for {raw, scaled} x {prior, sfm_aligned}
  - SfM vs prior pose-set difference after similarity alignment

The network itself never sees poses (audited 2026-11-25); poses act only on the
fusion stage. No ICP, no per-frame 6-DoF pose adjustment.

Env vars: OUT_DIR (<CASE_DIR>/depth_pro_2), CASE_DIR, PLY_DIR, SFM_NPZ (optional),
VOXEL_MM (default 6), MID_VOXEL_MM, FAR_VOXEL_MM, NEAR_MAX_M, MID_MAX_M, FAR_MAX_M,
W_MIN, GPU.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_geometry import render_splat  # noqa: E402


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def depth_to_world(depth, K, c2w):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xyz = np.stack(((u - K[0, 2]) / K[0, 0] * depth,
                    (v - K[1, 2]) / K[1, 1] * depth, depth), axis=-1)
    return xyz.reshape(-1, 3) @ c2w[:3, :3].T + c2w[:3, 3]


def write_ply(path, xyz, rgb, extra_fields=None):
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.uint8)
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4"),
              ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if extra_fields:
        fields += extra_fields
    vertex = np.empty(len(xyz), dtype=fields)
    vertex["x"], vertex["y"], vertex["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(path))


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0}
    return {"n": int(len(values)), "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.9))}


def smooth_mask(depth):
    med = cv2.medianBlur(np.nan_to_num(depth, nan=0).astype(np.float32), 3)
    return np.abs(depth - med) / np.maximum(med, 1e-8) < 0.02


def ncc5(gray0, gray1, y0, x0, y1, x1):
    a = gray0[y0[:, None, None] + np.arange(-2, 3)[None, :, None],
              x0[:, None, None] + np.arange(-2, 3)[None, None, :]].astype(np.float32)
    b = gray1[y1[:, None, None] + np.arange(-2, 3)[None, :, None],
              x1[:, None, None] + np.arange(-2, 3)[None, None, :]].astype(np.float32)
    a -= a.mean(axis=(1, 2), keepdims=True)
    b -= b.mean(axis=(1, 2), keepdims=True)
    denom = np.sqrt((a * a).sum(axis=(1, 2)) * (b * b).sum(axis=(1, 2)))
    return (a * b).sum(axis=(1, 2)) / np.maximum(denom, 1e-8), denom > 30


# ---------------------------------------------------------------- SIFT scales
def sift_scales(rgbs, frames, depths):
    sift = cv2.SIFT_create(6000)
    kps, des = [], []
    for rgb in rgbs:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k, d = sift.detectAndCompute(gray, None)
        kps.append(k)
        des.append(d)
    ratios = {i: [] for i in range(len(frames))}
    pair_rows = []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            if des[i] is None or des[j] is None or len(des[i]) < 2 or len(des[j]) < 2:
                continue
            knn = bf.knnMatch(des[i], des[j], k=2)
            good = [m for m, n in knn if m.distance < 0.75 * n.distance]
            if len(good) < 8:
                pair_rows.append({"pair": [i, j], "raw_matches": len(good), "anchors": 0})
                continue
            qi = np.float32([kps[i][m.queryIdx].pt for m in good]).T  # (2, N) x, y
            qj = np.float32([kps[j][m.trainIdx].pt for m in good]).T
            Pi = np.asarray(frames[i]["K"]) @ np.asarray(frames[i]["w2c"])[:3]
            Pj = np.asarray(frames[j]["K"]) @ np.asarray(frames[j]["w2c"])[:3]
            X4 = cv2.triangulatePoints(Pi, Pj, qi, qj)
            X = X4[:3] / X4[3]
            Xi = (np.asarray(frames[i]["w2c"])[:3, :3] @ X
                  + np.asarray(frames[i]["w2c"])[:3, 3][:, None])
            Xj = (np.asarray(frames[j]["w2c"])[:3, :3] @ X
                  + np.asarray(frames[j]["w2c"])[:3, 3][:, None])
            ok = (Xi[2] > 0.05) & (Xj[2] > 0.05)
            for k, (proj, K, q) in enumerate(((Xi, frames[i]["K"], qi), (Xj, frames[j]["K"], qj))):
                K = np.asarray(K)
                uv = K[:2, :2] @ (proj[:2] / proj[2]) + K[:2, 2:]
                err = np.linalg.norm(uv - q, axis=0)
                ok &= err <= 1.5
            n_anchor = int(ok.sum())
            pair_rows.append({"pair": [i, j], "raw_matches": len(good), "anchors": n_anchor})
            if n_anchor < 8:
                continue
            for k, (cam, fr, dep) in enumerate(((Xi, frames[i], depths[i]),
                                                (Xj, frames[j], depths[j]))):
                K = np.asarray(fr["K"])
                w2c = np.asarray(fr["w2c"])
                # anchor pixel in this frame = reprojection of the triangulated point
                uv = K[:2, :2] @ (cam[:2] / cam[2]) + K[:2, 2:]
                u = np.clip(np.round(uv[0]).astype(int), 0, dep.shape[1] - 1)
                v = np.clip(np.round(uv[1]).astype(int), 0, dep.shape[0] - 1)
                z_dp = dep[v, u]
                valid = ok & np.isfinite(z_dp) & (z_dp > 0.02)
                if valid.sum() >= 8:
                    ratios[fr["index"]].append((cam[2][valid] / z_dp[valid]).tolist())
    scales = {}
    for i, vals in ratios.items():
        vals = [x for lst in vals for x in lst]
        if len(vals) >= 8:
            scales[i] = {"scale": float(np.median(vals)), "n_anchors": len(vals),
                         "p16": float(np.quantile(vals, 0.16)), "p84": float(np.quantile(vals, 0.84))}
        else:
            scales[i] = {"scale": 1.0, "n_anchors": len(vals), "warning": "few anchors, scale=1"}
    return scales, pair_rows


# ------------------------------------------------------------ consistency eval
def evaluate_pairs(world, depths, grays, frames, tag):
    n = len(frames)
    rows = []
    meds_all, meds_app = [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dep_i, dep_j = depths[i], depths[j]
            h, w = dep_i.shape
            y, x = np.mgrid[2:h - 2:4, 2:w - 2:4].astype(np.int32)
            y, x = y.ravel(), x.ravel()
            pts = world[i][y * w + x]
            w2c = np.asarray(frames[j]["w2c"])
            K = np.asarray(frames[j]["K"])
            cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
            z = cam[:, 2]
            u = np.round(K[0, 0] * cam[:, 0] / z + K[0, 2]).astype(int)
            v = np.round(K[1, 1] * cam[:, 1] / z + K[1, 2]).astype(int)
            valid = (z > 0.02) & (u >= 2) & (u < w - 2) & (v >= 2) & (v < h - 2)
            ids = np.flatnonzero(valid)
            u, v, z = u[valid], v[valid], z[valid]
            y, x = y[ids], x[ids]
            tz = dep_j[v, u]
            finite = np.isfinite(tz) & (tz > 0)
            rel = np.abs(z - tz) / np.maximum(tz, 1e-8)
            sm = smooth_mask(dep_i)[y, x] & smooth_mask(dep_j)[v, u]
            ncc, textured = ncc5(grays[i], grays[j], y, x, v, u)
            app = finite & sm & textured & (ncc > 0.8)
            rows.append({"source": i, "target": j,
                         "projected_n": int(len(z)), "finite_n": int(finite.sum()),
                         "appearance_stable_n": int(app.sum()),
                         "all_finite": stats(rel[finite]),
                         "appearance_stable": stats(rel[app])})
            if len(rel[finite]):
                meds_all.append(np.median(rel[finite]))
            if len(rel[app]):
                meds_app.append(np.median(rel[app]))
    return {"tag": tag,
            "definition": "abs(source_z-target_z)/target_z, stride 4, untruncated; "
                          "appearance_stable = smooth + textured + NCC>0.8 (not rigidity proof)",
            "pair_count": len(rows),
            "median_of_pair_medians_all": float(np.median(meds_all)) if meds_all else None,
            "median_of_pair_medians_appearance": float(np.median(meds_app)) if meds_app else None,
            "pairs": rows}


# ------------------------------------------------------------------ TSDF fusion
def tsdf_fuse(frames, depths, rgbs, voxel_min, scales, device,
              d_min=None, max_depth_m=None, w_min=1):
    n = len(frames)
    pts = []
    for i in range(n):
        d = depths[i] * scales[i]
        valid = np.isfinite(d) & (d > 0.02)
        if d_min is not None:
            valid &= d >= d_min
        if max_depth_m is not None:
            valid &= d < max_depth_m
        dd = d[::2, ::2]
        vv = valid[::2, ::2]
        pts.append(depth_to_world(np.where(vv, dd, np.nan),
                                  np.asarray(frames[i]["K"]), np.asarray(frames[i]["c2w"])))
    pts = np.concatenate(pts)
    pts = pts[np.isfinite(pts[:, 0])]
    band_label = (f"[{(d_min if d_min is not None else 0.02):.2f}m, "
                  f"{f'{max_depth_m:.2f}m' if max_depth_m is not None else 'inf'})")
    if len(pts) == 0:
        # a band can be empty when the per-frame scale pushes every depth out of
        # range (e.g. a sample whose lambda is far from 1); report, don't crash.
        print(f"  ⚠️ band {band_label}: no valid depth, skipped")
        return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8),
                {"dims": [0, 0, 0], "voxel_m": voxel_min, "trunc_m": 0.0,
                 "depth_band": band_label, "w_min": w_min, "empty": True,
                 "point_fraction_by_support": {}, "surface_points": 0})
    lo = np.quantile(pts, 0.001, axis=0) - 0.15
    hi = np.quantile(pts, 0.999, axis=0) + 0.15
    extent = hi - lo
    # adaptive voxel: uniform grid must fit the GPU memory budget (~20 B/voxel),
    # so the full room coarsens to whatever resolution the budget allows.
    budget = float(os.environ.get("TSDF_MAX_VOXELS", "100000000"))
    voxel = max(voxel_min, float(np.prod(extent) / budget) ** (1.0 / 3.0))
    dims = np.ceil(extent / voxel).astype(int) + 1
    origin = lo
    size = int(dims.prod())
    print(f"🧊 TSDF grid dims={dims.tolist()} voxels={size / 1e6:.1f}M "
          f"voxel={voxel * 1000:.1f}mm extent_m={np.round(extent, 2).tolist()}")
    tsdf_sum = torch.zeros(size, dtype=torch.float32, device=device)
    w_sum = torch.zeros(size, dtype=torch.float32, device=device)
    col_sum = torch.zeros((size, 3), dtype=torch.float32, device=device)
    col_w = torch.zeros(size, dtype=torch.float32, device=device)
    # trunc default 5*voxel assumes KinectFusion-grade depth agreement; here the
    # inter-frame mismatch is ~9cm at 2m, so a fixed larger trunc is needed to keep
    # the sign field from flipping near the surface (TRUNC_MM overrides).
    trunc = float(os.environ.get("TRUNC_MM", "0")) / 1000.0 or 5.0 * voxel
    step = 0.5 * voxel
    dims_t = torch.tensor(dims, dtype=torch.int64, device=device)
    origin_t = torch.tensor(origin, dtype=torch.float32, device=device)
    for i in range(n):
        dep = torch.tensor(depths[i] * scales[i], dtype=torch.float32, device=device)
        valid = torch.isfinite(dep) & (dep > 0.02)
        if d_min is not None:
            valid &= dep >= d_min
        if max_depth_m is not None:
            valid &= dep < max_depth_m
        rgb = torch.tensor(rgbs[i], dtype=torch.float32, device=device) / 255.0
        K = np.asarray(frames[i]["K"])
        c2w = np.asarray(frames[i]["c2w"])
        o = torch.tensor(c2w[:3, 3], dtype=torch.float32, device=device)
        R = torch.tensor(c2w[:3, :3], dtype=torch.float32, device=device)
        h, w = depths[i].shape
        t0 = time.time()
        for r0 in range(0, h, 64):
            r1 = min(r0 + 64, h)
            hh = r1 - r0
            u, v = torch.meshgrid(torch.arange(int(w), device=device),
                                  torch.arange(int(r0), int(r1), device=device), indexing="xy")
            d = dep[r0:r1, :].reshape(-1)
            ok = valid[r0:r1, :].reshape(-1)
            u, v, d = u.reshape(-1), v.reshape(-1), d
            xn = (u - K[0, 2]) / K[0, 0]
            yn = (v - K[1, 2]) / K[1, 1]
            dirs = torch.stack([xn, yn, torch.ones_like(xn)], dim=1)
            dirs = dirs / dirs.norm(dim=1, keepdim=True)
            dirs = dirs @ R.T
            ns = int(np.ceil(2 * trunc / step)) + 1
            s = (d[:, None] - trunc) + torch.arange(ns, device=device)[None, :] * step
            s = s.clamp(min=0.01)
            s = torch.minimum(s, (d[:, None] + trunc))
            P = o[None, None, :] + s[:, :, None] * dirs[:, None, :]  # (P, ns, 3)
            val = ((s - d[:, None]) / trunc).clamp(-1, 1)
            g = ((P - origin_t[None, None, :]) / voxel).long()
            inb = (ok[:, None] & (g >= 0).all(-1) & (g < dims_t[None, None, :]).all(-1))
            idx = ((g[..., 0] * dims_t[1] + g[..., 1]) * dims_t[2] + g[..., 2])
            idx, val = idx[inb], val[inb]
            # color per sample: pixel color of its ray, weighted by surface proximity
            # so far-off samples along the ray (and frames with different exposure)
            # don't muddy the voxel colour.
            pi = torch.nonzero(inb)  # (M, 2): pixel_lin_idx, sample_idx
            cols = rgb[r0:r1, :].reshape(-1, 3)[pi[:, 0]]
            wcol = (1.0 - val.abs()).clamp(min=0) ** 2
            tsdf_sum.index_add_(0, idx, val)
            w_sum.index_add_(0, idx, torch.ones_like(val))
            col_sum.index_add_(0, idx, cols * wcol[:, None])
            col_w.index_add_(0, idx, wcol)
        torch.cuda.synchronize() if device == "cuda" else None
        print(f"  ⏱️ frame {i} integrated in {time.time() - t0:.1f}s")
    tsdf = tsdf_sum / w_sum.clamp(min=1e-6)
    col = col_sum / col_w.clamp(min=1e-6)[:, None]
    T = tsdf.reshape(*dims)
    Wm = (w_sum > 0).reshape(*dims)
    Wn = w_sum.reshape(*dims)
    C = col.reshape(*dims, 3)
    # zero crossings along each axis between neighbor voxels
    cross_p, cross_c, cross_w = [], [], []
    for ax in range(3):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_b[ax] = slice(1, None)
        sl_a[ax] = slice(None, -1)
        ta, tb = T[tuple(sl_a)], T[tuple(sl_b)]
        wa, wb = Wm[tuple(sl_a)], Wm[tuple(sl_b)]
        m = wa & wb & (ta * tb < 0)
        if not m.any():
            continue
        # multi-view support = min #rays that touched the two voxels; single-view
        # crossings are the salt-and-pepper speckle seen in CloudCompare.
        wc = torch.minimum(Wn[tuple(sl_a)][m], Wn[tuple(sl_b)][m])
        keep = wc >= w_min
        if not keep.any():
            continue
        ia = torch.nonzero(m)[keep]
        w_a = ta[m][keep].abs()
        w_b = tb[m][keep].abs()
        wsum = w_a + w_b
        pa = (ia.float() * voxel) + origin_t
        pb = ((ia.float() + torch.eye(3, device=device)[ax]) * voxel) + origin_t
        p = (pa * w_b[:, None] + pb * w_a[:, None]) / wsum[:, None]
        ca = C[tuple(sl_a)][m][keep]
        cb = C[tuple(sl_b)][m][keep]
        c = (ca * w_b[:, None] + cb * w_a[:, None]) / wsum[:, None]
        cross_p.append(p)
        cross_c.append(c)
        cross_w.append(wc[keep])
    if not cross_p:
        print(f"  ⚠️ band {band_label}: no zero crossing survived, skipped")
        return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8),
                {"dims": dims.tolist(), "voxel_m": voxel, "trunc_m": trunc,
                 "depth_band": band_label, "w_min": w_min, "empty": True,
                 "point_fraction_by_support": {}, "surface_points": 0})
    P = torch.cat(cross_p).cpu().numpy()
    Ccl = (torch.cat(cross_c).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    W = torch.cat(cross_w).cpu().numpy()
    band = (f"[{(d_min if d_min is not None else 0.02):.2f}m, "
            f"{f'{max_depth_m:.2f}m' if max_depth_m is not None else 'inf'})")
    return P, Ccl, {"dims": dims.tolist(), "voxel_m": voxel, "trunc_m": trunc,
                    "depth_band": band, "w_min": w_min,
                    "point_fraction_by_support": {
                        f">={k}": float((W >= k).mean()) for k in (1, 2, 3, 5)},
                    "surface_points": int(len(P))}


def recolor_from_views(P, frames, depths, rgbs, scales, fallback,
                       tol_abs=0.01, tol_rel=0.02):
    """Median colour over the frames whose own depth agrees with the fused point.

    TSDF voxel colour is a mean over rays/frames (incl. samples at the truncation
    edge), and a single "best frame" pick still lands on neighbouring objects at
    depth discontinuities. Requiring |z - depth| below tolerance (an implicit
    visibility test) and taking the per-channel median over all such frames votes
    out the wrong-object samples.
    """
    n = len(P)
    if n == 0:
        return fallback
    cols = np.full((len(frames), n, 3), np.nan, dtype=np.float32)
    for i, fr in enumerate(frames):
        K = np.asarray(fr["K"])
        w2c = np.asarray(fr["w2c"])
        cam = P @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        ok = z > 0.01
        u = K[0, 0] * cam[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * cam[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        h, w = depths[i].shape
        ui = np.round(u).astype(np.int64)
        vi = np.round(v).astype(np.int64)
        ok &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        idx = np.flatnonzero(ok)
        d_obs = depths[i][vi[idx], ui[idx]] * scales[i]
        good = np.isfinite(d_obs) & (np.abs(z[idx] - d_obs) < tol_abs + tol_rel * z[idx])
        idx = idx[good]
        cols[i, idx] = rgbs[i][vi[idx], ui[idx]]
    with np.errstate(all="ignore"):
        med = np.nanmedian(cols, axis=0)
    got = np.isfinite(med[:, 0])
    col = fallback.copy()
    col[got] = np.clip(med[got], 0, 255).astype(np.uint8)
    print(f"🎨 recolour: {got.mean():.3f} of points matched >=1 frame, "
          f"median matched frames={np.median(np.isfinite(cols[:, :, 0]).sum(0)):.0f}")
    return col


def support_filter(P, frames, depths, scales, owner, tol_abs=0.01, tol_rel=0.02, chunk=400_000):
    """Keep only points whose depth another view confirms (dense alternative to TSDF).

    TSDF needs frame depths to agree to well below its truncation; here they differ
    by ~5-10cm, so a 6mm/30mm TSDF turns that disagreement into speckle. Instead we
    keep the per-pixel dense cloud untouched and drop points that no other frame
    re-observes at the same 3D location. Colour stays per-pixel (no averaging).
    """
    keep = np.zeros(len(P), dtype=bool)
    best = 0
    for j, fr in enumerate(frames):
        K = np.asarray(fr["K"])
        w2c = np.asarray(fr["w2c"])
        h, w = depths[j].shape
        d_j = depths[j] * scales[j]
        for s in range(0, len(P), chunk):
            Q = P[s:s + chunk]
            cam = Q @ w2c[:3, :3].T + w2c[:3, 3]
            z = cam[:, 2]
            ok = z > 0.02
            u = np.round(K[0, 0] * cam[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(np.int64)
            v = np.round(K[1, 1] * cam[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(np.int64)
            ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
            idx = np.flatnonzero(ok)
            idx = idx[owner[s:s + chunk][idx] != j]  # another view must confirm it
            zz = z[idx]
            d_obs = d_j[v[idx], u[idx]]
            keep[s + idx[np.abs(zz - d_obs) < tol_abs + tol_rel * zz]] = True
        best = max(best, int(keep.sum()))
    return keep


def umeyama(src, dst):
    """dst ~= s * R @ src + t (row vectors: apply as src @ R.T * s + t)."""
    cs, cd = src.mean(0), dst.mean(0)
    X, Y = src - cs, dst - cd
    H = X.T @ Y
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    R = U @ D @ Vt
    s = S.sum() / (X ** 2).sum()
    t = cd - s * (R.T @ cs)
    return s, R.T, t  # dst = s * src @ R.T + t


def main():
    out = Path(os.environ["OUT_DIR"])
    case_dir = Path(os.environ["CASE_DIR"])
    # all point clouds live in one subfolder so the sample root stays readable
    ply_dir = Path(os.environ.get("PLY_DIR", str(case_dir / "depth_pro_2_pointcloud")))
    ply_dir.mkdir(parents=True, exist_ok=True)
    voxel = float(os.environ.get("VOXEL_MM", "6")) / 1000.0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    n = len(frames)
    rgbs = [np.asarray(Image.open(out / "rgb" / f"{i:02d}.png").convert("RGB")) for i in range(n)]
    grays = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in rgbs]
    depths = [np.load(out / "depth" / f"{i:02d}.npz")["depth"].astype(np.float64) for i in range(n)]
    Ks = [np.asarray(fr["K"]) for fr in frames]
    c2ws = [np.asarray(fr["c2w"]) for fr in frames]
    print(f"🚀 [DP2 fusion] {manifest.get('scene', case_dir.name)}: {n} frames, "
          f"{frames[0]['width']}x{frames[0]['height']}, device={device}")

    # ---- Arm A: baseline concat
    world_raw = [depth_to_world(d, Ks[i], c2ws[i]) for i, d in enumerate(depths)]
    colors = [rgb.reshape(-1, 3) for rgb in rgbs]
    valid = [np.isfinite(d).ravel() & (d.ravel() > 0.02) for d in depths]
    xyz_a = np.concatenate([w[v] for w, v in zip(world_raw, valid)])
    col_a = np.concatenate([c[v] for c, v in zip(colors, valid)])
    ply_a = ply_dir / "depth_pro_2_baseline_concat.ply"
    write_ply(ply_a, xyz_a, col_a)
    print(f"✅ Arm A baseline concat: {len(xyz_a)} pts -> {ply_a}")

    # ---- SIFT per-frame scales
    t0 = time.time()
    scales, pair_rows = sift_scales(rgbs, frames, depths)
    scale_vec = np.array([scales[i]["scale"] for i in range(n)])
    spread = float(scale_vec.max() / scale_vec.min() - 1.0)
    write_json(out / "scales.json", {
        "method": "SIFT ratio<0.75 + triangulation with prior metric poses; "
                  "per-frame median(z_tri/z_dp2), reproj<=1.5px, z>0.05m",
        "elapsed_seconds": time.time() - t0,
        "per_frame": {str(i): scales[i] for i in range(n)},
        "scale_spread_max_over_min_minus_1": spread,
        "pairs": pair_rows})
    print(f"✅ per-frame scales: {[round(float(s), 5) for s in scale_vec]} "
          f"spread={spread * 100:.2f}% ({time.time() - t0:.1f}s)")

    # ---- Arm B: scaled concat
    world_scaled = [depth_to_world(d * scale_vec[i], Ks[i], c2ws[i]) for i, d in enumerate(depths)]
    xyz_b = np.concatenate([w[v] for w, v in zip(world_scaled, valid)])
    owner = np.concatenate([np.full(int(v.sum()), i, np.uint8) for i, v in enumerate(valid)])
    ply_b = ply_dir / "depth_pro_2_scaled_concat.ply"
    write_ply(ply_b, xyz_b, col_a)
    print(f"✅ Arm B scaled concat: {len(xyz_b)} pts -> {ply_b}")

    # ---- Arm B2: support-filtered dense cloud (keeps pixel colours, drops floaters)
    t0 = time.time()
    keep = support_filter(xyz_b, frames, depths, scale_vec, owner)
    xyz_b2, col_b2 = xyz_b[keep], col_a[keep]
    ply_b2 = ply_dir / "depth_pro_2.ply"
    write_ply(ply_b2, xyz_b2, col_b2)
    print(f"✅ Arm B2 filtered: {len(xyz_b2)}/{len(xyz_b)} pts kept "
          f"({keep.mean() * 100:.1f}%) -> {ply_b2} ({time.time() - t0:.1f}s)")

    # ---- Arm C: two-band TSDF with prior poses.
    # DP2 far-field hallucinates metric depth (this indoor capture: p99 anchor 3.4m,
    # yet 15-45% of pixels read 12-90m), so "no truncation at all" yields an 83mm
    # voxel that ruins near-field quality. Near band keeps the proven 6mm voxel;
    # far band covers the room at a coarser voxel with a generous 12m bound.
    t0 = time.time()
    # SKIP_TSDF=1: batch runs drop this arm. It is a known non-fit (30mm truncation
    # vs 5-10cm inter-frame disagreement), and on samples whose per-frame lambda is
    # far from 1 the fixed 3.5m/12m band split can leave a band with zero points.
    skip_tsdf = os.environ.get("SKIP_TSDF", "0") == "1"
    w_min = int(os.environ.get("W_MIN", "1"))
    if skip_tsdf:
        xyz_c = np.zeros((0, 3), np.float32)
        col_c = np.zeros((0, 3), np.uint8)
        ply_c = None
        tsdf_meta = {"skipped": True, "reason": "SKIP_TSDF=1"}
        print("⏭️ Arm C skipped (SKIP_TSDF=1)")
    else:
        # Three bands: the subject keeps 6mm; the real room (3.5-12m, where the
        # cardboard/floor actually sits) gets 24mm; beyond 12m DP2 metric depth is
        # hallucinated, so it is only a coarse backdrop for coverage, never a measured
        # surface. Uniform full-range fusion would need an 85mm voxel everywhere.
        near_max = float(os.environ.get("NEAR_MAX_M", "3.5"))
        mid_max = float(os.environ.get("MID_MAX_M", "12"))
        far_max = float(os.environ["FAR_MAX_M"]) if "FAR_MAX_M" in os.environ else None
        mid_voxel = float(os.environ.get("MID_VOXEL_MM", "24")) / 1000.0
        far_voxel = float(os.environ.get("FAR_VOXEL_MM", str(int(voxel * 1000)))) / 1000.0
        bands = [("near", None, near_max, voxel),
                 ("mid", near_max, mid_max, mid_voxel),
                 ("backdrop", mid_max, far_max, far_voxel)]
        xyz_parts, col_parts, band_meta = [], [], []
        for name, lo, hi, v in bands:
            xyz_band, col_band, meta_b = tsdf_fuse(frames, depths, rgbs, v, scale_vec.tolist(),
                                                   device, d_min=lo, max_depth_m=hi, w_min=w_min)
            meta_b["name"] = name
            xyz_parts.append(xyz_band)
            col_parts.append(col_band)
            band_meta.append(meta_b)
            print(f"  🧱 band {name}: {len(xyz_band)} pts (voxel {meta_b['voxel_m'] * 1000:.1f}mm)")
        xyz_c = np.concatenate(xyz_parts)
        col_c = recolor_from_views(xyz_c, frames, depths, rgbs, scale_vec,
                                   fallback=np.concatenate(col_parts))
        tsdf_meta = {"bands": band_meta,
                     "surface_points": int(len(xyz_c)),
                     "near_max_m": near_max, "mid_max_m": mid_max, "far_max_m": far_max,
                     "w_min": w_min,
                     "note": "three-band: near 6mm / mid 24mm / backdrop adaptive voxel; "
                             "backdrop integrates the full DP2 range (far-field "
                             "hallucinations) for coverage only, nothing is cropped"}
        ply_c = ply_dir / "depth_pro_2_tsdf.ply"
        write_ply(ply_c, xyz_c, col_c)
        per_band = ", ".join(
            "{}={}".format(m["name"], m["surface_points"]) for m in band_meta)
        print(f"✅ Arm C TSDF: {len(xyz_c)} pts total ({per_band}) "
              f"-> {ply_c} ({time.time() - t0:.1f}s)")

    # ---- diagnostics: consistency for depth x pose-set
    sfm_npz = Path(os.environ.get("SFM_NPZ", str(case_dir / "colmap_sfm_results" / "cameras.npz")))
    diag = {"sift_scale_spread": spread, "consistency": []}
    diag["consistency"].append(evaluate_pairs(world_raw, depths, grays, frames, "raw_depth+prior_pose"))
    diag["consistency"].append(evaluate_pairs(world_scaled,
                                              [d * scale_vec[i] for i, d in enumerate(depths)],
                                              grays, frames, "scaled_depth+prior_pose"))
    if sfm_npz.is_file():
        d = np.load(sfm_npz)
        names = [fr["name"] for fr in frames]
        sfm_names = [str(x) for x in d["names"]]
        missing = [nm for nm in names if nm not in sfm_names]
        if missing:
            # the pose-set comparison aligns whole camera sets, so a partial SfM
            # registration cannot be scored without dropping frames (which would
            # change the pair set); skip and record it instead.
            diag["pose_set_comparison"] = {
                "skipped": True,
                "reason": f"SfM registered {len(sfm_names)}/{n} frames; missing {missing}",
                "note": "pose-set comparison needs every frame; skipped rather than dropping frames"}
            print(f"⚠️ SfM incomplete ({len(sfm_names)}/{n} frames), "
                  f"pose-set comparison skipped: {missing}")
        else:
            order = [sfm_names.index(nm) for nm in names]
            sfm_c2w = d["c2w"][order].astype(np.float64)
            sfm_K = d["intrinsics"][order].astype(np.float64)
            prior_C = np.array([c[:3, 3] for c in c2ws])
            sfm_C = sfm_c2w[:, :3, 3]
            s, R, t = umeyama(sfm_C, prior_C)
            aligned_C = s * (sfm_C @ R.T) + t
            center_resid = np.linalg.norm(aligned_C - prior_C, axis=1)
            # aligned c2w in metric frame
            M = np.eye(4)
            M[:3, :3] = s * R.T
            M[:3, 3] = t
            c2w_al = M @ sfm_c2w
            fr_sfm = []
            for i, fr in enumerate(frames):
                f = dict(fr)
                f["K"] = sfm_K[i].tolist()
                f["c2w"] = c2w_al[i].tolist()
                f["w2c"] = np.linalg.inv(c2w_al[i]).tolist()
                fr_sfm.append(f)
            # relative pose discrepancy prior vs aligned-sfm
            pair_diff = []
            for i in range(n):
                for j in range(i + 1, n):
                    Rp = c2ws[i][:3, :3].T @ c2ws[j][:3, :3]
                    Rs = c2w_al[i][:3, :3].T @ c2w_al[j][:3, :3]
                    ang = np.degrees(np.arccos(np.clip((np.trace(Rp.T @ Rs) - 1) / 2, -1, 1)))
                    bp = np.linalg.norm(c2ws[j][:3, 3] - c2ws[i][:3, 3])
                    bs = np.linalg.norm(c2w_al[j][:3, 3] - c2w_al[i][:3, 3])
                    pair_diff.append({"pair": [i, j], "rel_rot_diff_deg": float(ang),
                                      "baseline_prior_m": float(bp), "baseline_sfm_m": float(bs)})
            diag["pose_set_comparison"] = {
                "umeyama_scale": float(s),
                "center_residual_after_align_m": {str(i): float(center_resid[i]) for i in range(n)},
                "median_center_residual_m": float(np.median(center_resid)),
                "relative_pose_diff": pair_diff,
                "note": "SfM scale arbitrary; aligned to prior centers by similarity. "
                        "Reprojection error 0.52px does not equal absolute pose accuracy."}
            world_sfm = [depth_to_world(d, sfm_K[i], c2w_al[i]) for i, d in enumerate(depths)]
            diag["consistency"].append(evaluate_pairs(world_sfm, depths, grays, fr_sfm,
                                                      "raw_depth+sfm_aligned_pose"))
            world_sfm_s = [depth_to_world(d * scale_vec[i], sfm_K[i], c2w_al[i])
                           for i, d in enumerate(depths)]
            diag["consistency"].append(evaluate_pairs(world_sfm_s,
                                                      [d * scale_vec[i] for i, d in enumerate(depths)],
                                                      grays, fr_sfm, "scaled_depth+sfm_aligned_pose"))
            print(f"🔍 SfM aligned: scale={s:.4f} "
                  f"median center residual={np.median(center_resid):.4f}m")
    write_json(out / "consistency.json", diag)
    for c in diag["consistency"]:
        all_med = c["median_of_pair_medians_all"]
        app_med = c["median_of_pair_medians_appearance"]
        fmt = lambda v: "n/a" if v is None else f"{v:.4f}"  # noqa: E731
        print(f"🔍 {c['tag']}: pair-median(all)={fmt(all_med)} "
              f"pair-median(appearance)={fmt(app_med)}")

    # ---- previews into frame-0 camera
    prev_dir = out / "fused_preview"
    prev_dir.mkdir(exist_ok=True)
    fr0 = frames[0]
    previews = [("A_baseline", xyz_a, col_a), ("B_scaled", xyz_b, col_a),
                ("B2_filtered", xyz_b2, col_b2)]
    if not skip_tsdf:
        previews.append(("C_tsdf", xyz_c, col_c))
    for tag, xyz, col in previews:
        img, _, cov = render_splat(xyz, col, fr0, (frames[0]["height"], frames[0]["width"]))
        Image.fromarray(img).save(prev_dir / f"{tag}_in_frame00.png")
        print(f"🖼️ preview {tag}: coverage={cov:.3f}")

    # ---- summary (mirrors depthanything3 sample-package style)
    def ply_info(p):
        return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}

    arms_summary = {
        "deliverable_filtered": {**ply_info(ply_b2),
                                 "note": "RECOMMENDED. scaled concat kept only where another "
                                         "view re-observes the same 3D point (tol 1cm+2%); "
                                         "pixel colours untouched, no voxel quantisation",
                                 "kept_fraction": float(keep.mean())},
        "A_baseline_concat": {**ply_info(ply_a),
                              "note": "CONTROL. raw DP2 depth + prior pose, direct concat"},
        "B_scaled_concat": {**ply_info(ply_b), "note": "per-frame SIFT-triangulation scale, concat"},
    }
    if not skip_tsdf:
        arms_summary["C_tsdf"] = {**ply_info(ply_c),
                                  "note": "scaled depth TSDF, prior poses; single-layer "
                                          "geometry but 6mm grid + voxel colour averaging",
                                  **tsdf_meta}
    write_json(out / "summary.json", {
        "case": manifest.get("scene", case_dir.name), "status": "completed",
        "algorithm": "depth_pro_2 (ml-depth-pro-2 H+, joint T=10)",
        "branch": "pose_conditioned_fusion",
        "n_views": n,
        "process_res": frames[0]["width"],
        "image_names": [fr["name"] for fr in frames],
        "input_sha256": [fr["source_sha256"] for fr in frames],
        "poses": "prior_camera.json recentered metric (PINHOLE K)",
        "deliverable": "depth_pro_2_pointcloud/depth_pro_2.ply (support-filtered dense cloud)",
        "arms": arms_summary,
        "key_findings": {
            "sift_scale_spread": spread,
            "consistency_median_of_pair_medians": {
                c["tag"]: c["median_of_pair_medians_all"] for c in diag["consistency"]},
        },
    })
    print("🎉 Done.")


if __name__ == "__main__":
    main()

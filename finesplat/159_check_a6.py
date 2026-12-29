#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 self checks: local regression suite + GPU preflight entry.

Local suite (CPU, no GPU required):
  * seven-source contract, 20-step exact recipe, DDP sharding, resume, wild rotation;
  * GT visibility geometry (plane / occlusion / out-of-frame / invalid / boundary),
    ray distance vs camera z, FP32 vs BF16 autocast, chunking;
  * coverage 0.98 / 0.90, DL3DV stop-gradient soft weight, random background;
  * mask lookup contract (explicit / fallback / shuffled / sparse / conflict / empty);
  * real sampler -> patched DynamicInputDataset -> DataLoader -> input/target dicts,
    multi-worker, 8-rank sharding and resume;
  * isolated repo patch (idempotent, non-isolated rejected, unknown layout rejected);
  * snapshot imports / --help of every entry from an isolated directory;
  * 157 seven-source manifest on a small synthetic fixture (and its negative cases);
  * a6_runtime stamp / should_save / validate_restart (warm start + resume);
  * 160 evaluation helpers (case id, direction, bootstrap, common coverage, accounting).

GPU preflight (--suite gpu-preflight): 0-step A5/A6 parity using the real
training entry, 3K Chamfer bidirectional gradients for all six depth sources,
DL3DV RGB/soft-weight checks, memory / timing.  Without CUDA the result is
explicitly status=skipped_no_cuda and the exit code is non-zero.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SAMPLER = _load("_a6_sampler_check", HERE / "a6_step_sampler.py")
A6 = _load("_a6_model_check", HERE / "156_register_a6_model.py")
RUNTIME = _load("_a6_runtime_check", HERE / "a6_runtime.py")
A6_DATA = None


def _a6_data():
    global A6_DATA
    if A6_DATA is None:
        A6_DATA = _load("_a6_data_check", HERE / "a6_data.py")
    return A6_DATA


def _eval_mod():
    return _load("_a6_eval_check", HERE / "160_eval_a6.py")


def _eye_cams(B: int, V: int, tx: float = 0.0) -> torch.Tensor:
    m = torch.eye(4).repeat(B, V, 1, 1)
    if tx:
        m[..., 0, 3] = tx
    return m


def _intr(B: int, V: int, fx: float = 24.0, fy: float = 24.0, cx: float = 16.0,
          cy: float = 16.0) -> torch.Tensor:
    return torch.tensor([fx, fy, cx, cy]).reshape(1, 1, 4).expand(B, V, 4).clone()


# ---------------------------------------------------------------------------
# 1. Seven-source contract
# ---------------------------------------------------------------------------

def test_source_contract() -> dict[str, Any]:
    names = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv")
    assert tuple(SAMPLER.SOURCE_NAMES) == names
    assert tuple(A6.SOURCE_NAMES) == names
    assert tuple(RUNTIME.SOURCE_NAMES) == names
    weights = {"hypersim": 0.15, "ue": 0.20, "gobjaverse": 0.10, "blendedmvs": 0.05,
               "wildrgbd": 0.05, "scannetpp": 0.10, "dl3dv": 0.35}
    assert SAMPLER.DEFAULT_WEIGHTS == weights
    assert abs(sum(weights.values()) - 1.0) < 1e-12
    counts = SAMPLER._apportion_cycle_counts(SAMPLER.DEFAULT_WEIGHTS, 160)
    want = {"hypersim": 24, "ue": 32, "gobjaverse": 16, "blendedmvs": 8,
            "wildrgbd": 8, "scannetpp": 16, "dl3dv": 56}
    assert counts == want, counts
    assert A6.DL3DV_ID == 6
    assert tuple(A6.DEPTH_SOURCE_IDS) == (0, 1, 2, 3, 4, 5)
    # 156 must reject an out-of-range source id rather than map it to DL3DV.
    assert "source_id 越界" in Path(A6.__file__).read_text(encoding="utf-8")
    assert "min(sid" not in Path(A6.__file__).read_text(encoding="utf-8")
    return {"source_order": list(names), "cycle_160": counts}


# ---------------------------------------------------------------------------
# 2. 10 + 5 selection
# ---------------------------------------------------------------------------

def test_context_novel_selection() -> dict[str, Any]:
    rng = np.random.default_rng(777)
    c, n = SAMPLER.choose_context_novel_indices(range(60), 10, 5, "uniform", rng)
    assert len(c) == 10 and len(n) == 5
    assert len(set(c)) == 10 and len(set(n)) == 5 and not (set(c) & set(n))
    assert c == sorted(c)
    assert all(c[0] < x < c[-1] for x in n), (c, n)
    # No duplicate padding: 14 candidates cannot fill 10+5.
    try:
        SAMPLER.choose_context_novel_indices(range(14), 10, 5, "uniform", rng)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    # random mode differs from uniform but stays unique
    c2, n2 = SAMPLER.choose_context_novel_indices(range(60), 10, 5, "random",
                                                   np.random.default_rng(777))
    assert len(set(c2)) == 10 and len(set(n2)) == 5 and not (set(c2) & set(n2))
    return {"context": c, "novel": n, "insufficient_raises": True}


# ---------------------------------------------------------------------------
# 3. GT visibility geometry
# ---------------------------------------------------------------------------

def _ray_plane_depth(h: int, w: int, fx: float, fy: float, cx: float, cy: float, z0: float) -> torch.Tensor:
    ys = torch.arange(h, dtype=torch.float32) + 0.5 - cy
    xs = torch.arange(w, dtype=torch.float32) + 0.5 - cx
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    c = torch.sqrt(1.0 + (xx / fx) ** 2 + (yy / fy) ** 2)
    return z0 * c


def test_visibility_geometry() -> dict[str, Any]:
    H = W = 32
    fx = fy = 24.0
    cx = cy = 16.0
    C = 10
    c2w = torch.eye(4).repeat(1, C, 1, 1)
    c2w[0, :, 0, 3] = torch.linspace(-0.45, 0.45, C)
    intr = _intr(1, C, fx, fy, cx, cy)
    z0 = 2.0
    plane = _ray_plane_depth(H, W, fx, fy, cx, cy, z0)
    # Target camera at x=0.05 (not a context camera).
    tc = torch.eye(4).reshape(1, 1, 4, 4)
    tc[0, 0, 0, 3] = 0.05
    ti = _intr(1, 1, fx, fy, cx, cy)
    tgt = plane.reshape(1, 1, H, W).expand(1, 2, H, W).clone()   # 2 novel views
    tv = torch.ones(1, 2, H, W, dtype=torch.bool)
    tc2 = tc.repeat(1, 2, 1, 1)
    ti2 = _intr(1, 2, fx, fy, cx, cy)
    ctx_d = plane.reshape(1, 1, H, W).expand(1, C, H, W).clone()
    ctx_v = torch.ones(1, C, H, W, dtype=torch.bool)
    res = A6.compute_gt_visibility(tgt, tv, ctx_d, ctx_v, tc2, ti2, c2w, intr, 1.0, 100.0)
    w = res["weight"]
    code = res["code"]
    # Interior pixels must be multi-visible with weight 1.0.
    inner = code[:, :, 8:24, 8:24]
    assert float((inner == 0).float().mean()) > 0.99, int((inner == 0).sum())
    assert torch.allclose(w[:, :, 8:24, 8:24], torch.ones_like(w[:, :, 8:24, 8:24]))
    # Ray-distance vs z: feeding constant-z (not ray-distance) depth must break visibility.
    zplane = torch.full((1, C, H, W), z0).expand(1, C, H, W).clone()
    res_z = A6.compute_gt_visibility(tgt, tv, zplane, ctx_v, tc2, ti2, c2w, intr, 1.0, 100.0)
    z_multi = float((res_z["code"][:, :, 8:24, 8:24] == 0).float().mean())
    assert z_multi < float((inner == 0).float().mean()), z_multi
    # Occlusion: every context sees a near wall at z=1.0 while target is at z=2.0.
    ctx_occ = torch.full((1, C, H, W), 1.0)
    res_occ = A6.compute_gt_visibility(tgt, tv, ctx_occ, ctx_v, tc2, ti2, c2w, intr, 1.0, 100.0)
    inner_code = res_occ["code"][:, :, 8:24, 8:24]
    assert float((inner_code == 2).float().mean()) > 0.95, inner_code.unique(return_counts=True)
    assert torch.allclose(res_occ["weight"][:, :, 8:24, 8:24], torch.full((1, 2, 16, 16), 0.2), atol=1e-6)
    # Single visible: first context sees the point (plane), other 9 see a near wall.
    ctx_mix_d = plane.reshape(1, 1, H, W).repeat(1, C, 1, 1)
    ctx_mix_d[:, 1:] = 1.0
    res_mix = A6.compute_gt_visibility(tgt, tv, ctx_mix_d, ctx_v, tc2, ti2, c2w, intr, 1.0, 100.0)
    mix_code = res_mix["code"][:, :, 8:24, 8:24]
    assert float((mix_code == 1).float().mean()) > 0.9, mix_code.unique(return_counts=True)
    assert torch.allclose(res_mix["weight"][:, :, 8:24, 8:24], torch.full((1, 2, 16, 16), 0.7), atol=1e-6)
    # Out of frame: target camera far away -> all_outside unknown weight 1.0 (code 4).
    tc_far = torch.eye(4).reshape(1, 1, 4, 4)
    tc_far[0, 0, 0, 3] = 200.0
    res_far = A6.compute_gt_visibility(tgt, tv, ctx_d, ctx_v, tc_far.repeat(1, 2, 1, 1), ti2, c2w, intr, 1.0, 100000.0)
    assert torch.allclose(res_far["weight"], torch.ones_like(res_far["weight"]))
    assert float((res_far["code"] >= 3).float().mean()) == 1.0
    # Invalid target depth -> unknown weight 1.0, code 3, no NaN.
    tv0 = torch.zeros(1, 2, H, W, dtype=torch.bool)
    res_inv = A6.compute_gt_visibility(tgt, tv0, ctx_d, ctx_v, tc2, ti2, c2w, intr, 1.0, 100.0)
    assert torch.allclose(res_inv["weight"], torch.ones_like(res_inv["weight"]))
    assert int((res_inv["code"] == 3).all())
    # Boundary: a depth step in context leaves a band unknown (no crash, weights valid).
    ctx_step = plane.reshape(1, 1, H, W).repeat(1, C, 1, 1)
    ctx_step[..., 16:] = 4.0
    ctx_step_v = ctx_v.clone()
    ctx_step_v[..., 15:18] = False     # unreliable edge band
    res_step = A6.compute_gt_visibility(tgt, tv, ctx_step, ctx_step_v, tc2, ti2, c2w, intr, 1.0, 100.0)
    assert torch.isfinite(res_step["weight"]).all()
    assert all(any(abs(x - v) < 1e-5 for v in (0.2, 0.7, 1.0))
               for x in res_step["weight"].unique().tolist())
    # Chunking equivalence.
    res_c1 = A6.compute_gt_visibility(tgt, tv, ctx_d, ctx_v, tc2, ti2, c2w, intr, 1.0, 100.0, chunk=7)
    res_c2 = A6.compute_gt_visibility(tgt, tv, ctx_d, ctx_v, tc2, ti2, c2w, intr, 1.0, 100.0, chunk=1 << 20)
    assert torch.equal(res_c1["weight"], res_c2["weight"]) and torch.equal(res_c1["code"], res_c2["code"])
    # FP32 vs BF16 autocast: wrapper disables autocast -> identical output.
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        res_amp = A6.compute_gt_visibility(tgt, tv, ctx_d, ctx_v, tc2, ti2, c2w, intr, 1.0, 100.0)
    assert torch.equal(res_amp["weight"], res["weight"]) and torch.equal(res_amp["code"], res["code"])
    assert not res["weight"].requires_grad
    # 768x768 same-camera plane: all 589,824 pixels are multi-visible (FP32 + BF16 autocast).
    H2 = W2 = 768
    f2 = 576.0
    c2 = 384.0
    plane768 = _ray_plane_depth(H2, W2, f2, f2, c2, c2, 2.0).reshape(1, 1, H2, W2)
    cam768 = torch.eye(4).repeat(1, 10, 1, 1)
    intr768 = _intr(1, 10, f2, f2, c2, c2)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        r768 = A6.compute_gt_visibility(
            plane768, torch.ones_like(plane768, dtype=torch.bool),
            plane768.expand(1, 10, H2, W2), torch.ones(1, 10, H2, W2, dtype=torch.bool),
            cam768[:, :1], intr768[:, :1], cam768, intr768, 1.0, 100.0)
    multi = int((r768["code"][0, 0] == 0).sum().item())
    assert multi == H2 * W2, multi
    return {"plane_multi_frac": float((inner == 0).float().mean()),
            "plane_z_multi_frac": z_multi,
            "occluded_code2_frac": float((inner_code == 2).float().mean()),
            "single_code1_frac": float((mix_code == 1).float().mean()),
            "interior": "8:24", "amp_equal_fp32": True, "same_camera_768_multi": multi}
# ---------------------------------------------------------------------------
# 4. Coverage / DL soft weight / random background
# ---------------------------------------------------------------------------

def test_coverage_dl_bg() -> dict[str, Any]:
    B, C, N, H, W = 1, 10, 5, 4, 4
    alpha_c = torch.full((B, C, H, W), 0.5, requires_grad=True)
    alpha_n = torch.full((B, N, H, W), 0.5, requires_grad=True)
    c_op = torch.ones(B, C, H, W, dtype=torch.bool)
    n_op = torch.ones(B, N, H, W, dtype=torch.bool)
    c_v = torch.ones(B, C, H, W, dtype=torch.bool)
    n_v = torch.ones(B, N, H, W, dtype=torch.bool)
    vis = torch.zeros(B, N, H, W, dtype=torch.uint8)    # all confirmed visible (code 0)
    cov = A6.coverage_loss(alpha_c, alpha_n, c_op, n_op, c_v, n_v, vis)
    assert abs(cov["c"].item() - 0.48) < 1e-6, cov["c"]
    assert abs(cov["n"].item() - 0.48) < 1e-6, cov["n"]
    assert abs(cov["total"].item() - 0.48) < 1e-6
    assert cov["c_pixels"] == C * H * W and cov["n_pixels"] == N * H * W
    assert cov["n_enhanced_pixels"] == N * H * W
    # Occluded / non-opaque N pixels keep 0.90.
    vis2 = torch.full((B, N, H, W), 2, dtype=torch.uint8)
    cov2 = A6.coverage_loss(alpha_c, alpha_n, c_op, n_op, c_v, n_v, vis2)
    assert abs(cov2["n"].item() - 0.40) < 1e-6, cov2["n"]
    assert cov2["n_enhanced_pixels"] == 0 and cov2["n_standard_pixels"] == N * H * W
    cov3 = A6.coverage_loss(alpha_c, alpha_n, c_op, torch.zeros_like(n_op), c_v, n_v, vis)
    assert abs(cov3["n"].item() - 0.40) < 1e-6
    # DL3DV: no valid depth -> both groups invalid, zero loss.
    dl = A6.coverage_loss(alpha_c, alpha_n, c_op, n_op,
                          torch.zeros_like(c_v), torch.zeros_like(n_v), vis)
    assert (not dl["c_valid"]) and (not dl["n_valid"]) and float(dl["total"].detach()) == 0.0
    # Single valid group uses that group directly.
    only_c = A6.coverage_loss(alpha_c, alpha_n, c_op, n_op, c_v, torch.zeros_like(n_v), vis)
    assert abs(float(only_c["total"].detach()) - 0.48) < 1e-6 and only_c["c_valid"] and not only_c["n_valid"]
    only_n = A6.coverage_loss(alpha_c, alpha_n, c_op, n_op, torch.zeros_like(c_v), n_v, vis)
    assert abs(float(only_n["total"].detach()) - 0.48) < 1e-6 and only_n["n_valid"] and not only_n["c_valid"]
    # Coverage gradient reaches alpha (0.5 -> 0.98).
    cov["total"].backward()
    assert alpha_c.grad is not None and float(alpha_c.grad.abs().sum()) > 0
    assert alpha_n.grad is not None and float(alpha_n.grad.abs().sum()) > 0
    assert torch.allclose(alpha_c.grad, torch.full_like(alpha_c, -0.5 / (C * H * W)))
    # Above goal -> zero loss and zero needed pixels.
    hi = torch.full((B, C, H, W), 0.99)
    hi_n = torch.full((B, N, H, W), 0.99)
    cov_hi = A6.coverage_loss(hi, hi_n, c_op, n_op, c_v, n_v, vis)
    assert float(cov_hi["total"].detach()) == 0.0 and cov_hi["c_needed_pixels"] == 0 and cov_hi["n_needed_pixels"] == 0
    # Covered/valid exclusion: half the C valid mask -> denominator halves.
    c_half = c_v.clone(); c_half[..., :2, :] = False
    cov_half = A6.coverage_loss(alpha_c, alpha_n, c_op, n_op, c_half, n_v, vis)
    assert cov_half["c_pixels"] == (C * H * W) // 2, cov_half["c_pixels"]
    # RGB grouping: L_C = MSE_C + 0.2 Perceptual_C; L_RGB = 0.6 L_C + 0.4 L_N.
    g = A6.grouped_rgb_loss(torch.tensor(1.0), torch.tensor(2.0), torch.tensor(0.5),
                            torch.tensor(0.25), 0.6, 0.4, 0.2)
    lc = 1.0 + 0.2 * 0.5
    ln = 2.0 + 0.2 * 0.25
    assert abs(g["c"].item() - lc) < 1e-6 and abs(g["n"].item() - ln) < 1e-6
    assert abs(g["total"].item() - (0.6 * lc + 0.4 * ln)) < 1e-6
    # weighted_mse normalises per image then averages over non-empty images.
    err = torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[2.0, 2.0], [2.0, 2.0]]]).reshape(1, 2, 2, 2)
    wt = torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]]).reshape(1, 2, 2, 2)
    wm = A6.weighted_mse(err, wt)
    assert abs(wm.item() - 1.0) < 1e-6, wm
    wt2 = torch.tensor([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]]).reshape(1, 2, 2, 2)
    assert abs(A6.weighted_mse(err, wt2).item() - 1.5) < 1e-6

    # DL3DV soft weight stops gradient through the weight branch only.
    al = torch.rand(2, 5, 4, 4, requires_grad=True)
    w = A6.dl3dv_soft_weight(al, 0.2, 0.8)
    assert not w.requires_grad
    assert torch.allclose(w, 0.2 + 0.8 * al.detach())
    grad = torch.autograd.grad((w * al).sum(), al)[0]
    assert torch.allclose(grad, w)                  # only the alpha path contributes
    w_wrong = 0.2 + 0.8 * al
    grad_wrong = torch.autograd.grad((w_wrong * al).sum(), al)[0]
    assert not torch.allclose(grad, grad_wrong)

    # Random background recomposition: exact formula + gradient.
    rw = torch.rand(1, 2, 3, 4, 4, requires_grad=True)
    a = torch.rand(1, 2, 4, 4, requires_grad=True)
    mask = torch.zeros(1, 2, 4, 4, dtype=torch.bool)
    mask[:, :, :2, :] = True
    bg = torch.tensor([[[0.2, 0.4, 0.6], [0.9, 0.1, 0.5]]])
    out = A6.recompose_with_background(rw, a, mask, bg)
    exp = torch.where(mask[:, :, None, :, :], rw + (1.0 - a[:, :, None]) * (bg[:, :, :, None, None] - 1.0), rw)
    assert torch.allclose(out, exp, atol=1e-6)
    gsum = out.sum()
    ga, grw = torch.autograd.grad(gsum, [a, rw])
    want_a = torch.where(mask[:, :, None, :, :],
                         -(bg[:, :, :, None, None] - 1.0).expand_as(out),
                         torch.zeros_like(out)).sum(dim=2)
    assert torch.allclose(ga, want_a, atol=1e-5), (ga - want_a).abs().max()
    assert torch.allclose(grw, torch.ones_like(rw))
    # Recomposition leaves unmasked pixels at white-background render.
    assert torch.allclose(out[~mask[:, :, None, :, :].expand_as(out)], rw[~mask[:, :, None, :, :].expand_as(out)])

    # Eligible-view denominator: only eligible views count (2 of 10).
    rw10 = torch.rand(1, 10, 3, 4, 4)
    a10 = torch.rand(1, 10, 4, 4)
    gt10 = torch.rand(1, 10, 3, 4, 4)
    m10 = torch.zeros(1, 10, 4, 4, dtype=torch.bool)
    m10[:, :2] = True
    e1, i1 = A6.apply_random_background_mse(rw10, a10, m10, gt10, 1.0, 777, 3000, 0, window_seed=11)
    assert i1["eligible_views"] == 2 and i1["enabled_views"] == 2
    assert abs(i1["background_frac"] - 1.0) < 1e-9, i1["background_frac"]
    e0, i0 = A6.apply_random_background_mse(rw10, a10, m10, gt10, 0.0, 777, 3000, 0, window_seed=11)
    assert i0["enabled_views"] == 0 and i0["background_frac"] == 0.0
    assert torch.allclose(e0, (rw10 - gt10).square().mean(dim=2))
    _, pa = A6.apply_random_background_mse(rw10, a10, m10, gt10, 1.0, 777, 3000, 0, window_seed=11)
    _, pb = A6.apply_random_background_mse(rw10, a10, m10, gt10, 1.0, 777, 3000, 0, window_seed=11)
    _, pc = A6.apply_random_background_mse(rw10, a10, m10, gt10, 1.0, 777, 3000, 0, window_seed=12)
    assert torch.equal(pa["background"], pb["background"]), "same window must be deterministic"
    assert not torch.equal(pa["background"], pc["background"]), "window seed must change background"
    # Gradient through the enabled masked alpha path is finite and non-zero.
    a10g = a10.clone().requires_grad_(True)
    eg, ig = A6.apply_random_background_mse(rw10, a10g, m10, gt10, 1.0, 777, 3000, 0, window_seed=11)
    eg.sum().backward()
    assert a10g.grad is not None and torch.isfinite(a10g.grad).all()
    assert float(a10g.grad.abs().sum()) > 0
    # Probability 0.25 on many eligible views gives a reasonable hit rate.
    m_all = torch.ones(1, 10, 4, 4, dtype=torch.bool)
    hits = 0
    for ws in range(200):
        _, ii = A6.apply_random_background_mse(rw10, a10, m_all, gt10, 0.25, 777, 3000, 0, window_seed=ws)
        hits += ii["enabled_views"]
    rate = hits / (200.0 * 10.0)
    assert 0.15 < rate < 0.35, rate
    return {"coverage_098": 0.48, "occluded_goal_090": 0.40, "bg_hit_rate": rate,
            "bg_deterministic": True, "dl_stop_grad": True}


# ---------------------------------------------------------------------------
# 5. Mask and target loader contract
# ---------------------------------------------------------------------------

def _png(path: Path, arr: np.ndarray) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        Image.fromarray((arr.astype(np.uint8) * 255 if arr.dtype == bool else arr.astype(np.uint8))).save(path)
    else:
        Image.fromarray(arr.astype(np.uint8)).save(path)


def test_mask_contract() -> dict[str, Any]:
    M = _a6_data()
    root = Path(tempfile.mkdtemp(prefix="a6_mask_"))
    try:
        scene = root / "scene_0"
        scene.mkdir()
        # Shuffled frame list with sparse original ids 42, 7, ...
        names = ["frame.00042.png", "frame.00007.png", "frame.00099.png", "frame.00003.png"]
        frames = []
        for k, nm in enumerate(names):
            _png(scene / nm, np.full((32, 32, 3), 100 + k, dtype=np.uint8))
            frames.append({"file_path": nm, "frame_id": [42, 7, 99, 3][k],
                           "fx": 30.0, "fy": 30.0, "cx": 16.0, "cy": 16.0,
                           "w2c": np.eye(4).tolist()})
        # explicit per-frame mask (screen-order: 99 is explicit; 42 is fallback; 07 conflicts; 03 empty)
        frames[2]["opaque_regions"] = {"opaque": "opaque_masks/explicit_99.png"}
        _png(scene / "opaque_masks/explicit_99.png", np.ones((32, 32), dtype=np.uint8))
        _png(scene / "opaque_masks/frame.00042.png", np.ones((32, 32), dtype=np.uint8))
        _png(scene / "opaque_masks/frame.00007.png", np.ones((32, 32), dtype=np.uint8))
        np.save(scene / "opaque_masks/frame.00007.npy", np.ones((32, 32), np.uint8))
        _png(scene / "opaque_masks/frame.00003.png", np.zeros((32, 32), dtype=np.uint8))
        obj = {"scene_name": "s", "frames": frames}
        # explicit priority + fallback by real frame name (not local slice order 0!)
        b2, p2 = M.masks(str(scene / "scene.json"), obj, "hypersim", 2, (64, 64), erode=0)
        assert int(p2) == (1 << M.REGIONS.index("opaque")) and int((b2 > 0).sum()) == 64 * 64
        b0, p0 = M.masks(str(scene / "scene.json"), obj, "hypersim", 0, (64, 64), erode=0)
        assert int((b0 > 0).sum()) == 64 * 64, "frame idx 0 must read the mask for frame.00042, not frame.00000"
        # Empty mask -> present bit but zero pixels.
        b3, p3 = M.masks(str(scene / "scene.json"), obj, "hypersim", 3, (64, 64), erode=0)
        assert int(b3.sum()) == 0 and int(p3) == (1 << M.REGIONS.index("opaque"))
        # Same-stem conflict -> MaskError.
        try:
            M.masks(str(scene / "scene.json"), obj, "hypersim", 1, (64, 64), erode=0)
            raise AssertionError("expected MaskError for ambiguous mask")
        except M.MaskError:
            pass
        # Explicit missing path -> MaskError (no fallback to other files).
        bad = {"scene_name": "s", "frames": [dict(frames[0], opaque_regions={"opaque": "opaque_masks/nope.png"})]}
        try:
            M.masks(str(scene / "scene.json"), bad, "hypersim", 0, (64, 64), erode=0)
            raise AssertionError("expected MaskError for missing explicit mask")
        except M.MaskError:
            pass
        # Corrupted mask file -> MaskError.
        (scene / "opaque_masks/corrupt.png").write_text("not a png")
        bad2 = {"scene_name": "s", "frames": [dict(frames[0], opaque_regions={"opaque": "opaque_masks/corrupt.png"})]}
        try:
            M.masks(str(scene / "scene.json"), bad2, "hypersim", 0, (64, 64), erode=0)
            raise AssertionError("expected MaskError for corrupt mask")
        except M.MaskError:
            pass
        # Unknown region key -> MaskError.
        bad3 = {"scene_name": "s", "frames": [dict(frames[0], opaque_regions={"hair": "opaque_masks/frame.00042.png"})]}
        try:
            M.masks(str(scene / "scene.json"), bad3, "hypersim", 0, (64, 64), erode=0)
            raise AssertionError("expected MaskError for unknown region")
        except M.MaskError:
            pass
        # DL3DV has no mask files -> legal default (zeros, present=0, no error).
        bd, pd = M.masks(str(scene / "scene.json"), obj, "dl3dv", 0, (64, 64), erode=0)
        assert int(bd.sum()) == 0 and int(pd) == 0
        # align: already 768x768 must not be re-cropped; 32x32 covers + centre-crops.
        full = np.zeros((768, 768), dtype=np.uint8)
        full[10:20, 30:40] = 1
        assert np.array_equal(M.align(full, (768, 768)), full)
        small = np.zeros((32, 32), dtype=np.uint8); small[0, 0] = 1
        al = M.align(small, (64, 64))
        assert al.shape == (64, 64) and int(al.sum()) == 4
        # Erosion removes thin regions (2 px).
        thin = np.zeros((64, 64), dtype=np.uint8); thin[10:12, 10:30] = 1
        _png(scene / "opaque_masks/thin.png", thin)
        bn, pn = M.masks(str(scene / "scene.json"),
                         {"scene_name": "s", "frames": [dict(frames[0], opaque_regions={"opaque": "opaque_masks/thin.png"})]},
                         "hypersim", 0, (64, 64), erode=2)
        assert int(bn.sum()) == 0 and int(pn) != 0
        # Coverage exclude bit 128 clears region bits and marks exclusion.
        ex = np.zeros((32, 32), dtype=bool); ex[0:8, 0:8] = True
        _png(scene / "opaque_masks/exclude.png", ex)
        ex_obj = {"scene_name": "s", "frames": [dict(frames[0],
                  opaque_regions={"opaque": "opaque_masks/frame.00042.png"},
                  coverage_exclude_path="opaque_masks/exclude.png")]}
        be, pe = M.masks(str(scene / "scene.json"), ex_obj, "hypersim", 0, (64, 64), erode=0)
        assert int(((be & 128) > 0).sum()) == 256
        assert int(((be & 63) > 0).sum()) == 64 * 64 - 256
        assert int((((be & 128) > 0) & ((be & 63) > 0)).sum()) == 0
        # UE face_masks fallback (146b layout): <scene>/face_masks/<stem>.png
        ue_dir = root / "ue_scene"; ue_dir.mkdir()
        _png(ue_dir / "rgb_000.png", np.full((32, 32, 3), 80, dtype=np.uint8))
        _png(ue_dir / "face_masks/rgb_000.png", np.ones((32, 32), dtype=np.uint8))
        ue_obj = {"scene_name": "u", "frames": [{"file_path": "rgb_000.png", "frame_id": 0}]}
        bu, pu = M.masks(str(ue_dir / "scene.json"), ue_obj, "ue", 0, (64, 64), erode=0)
        assert pu == (1 << M.REGIONS.index("face")) and int((bu > 0).sum()) == 64 * 64
        # fetch: MaskError must not trigger a retry.
        calls = {"n": 0}
        class DummyDS:
            data_path = [str(scene / "scene.json")]
            a6_scene_meta = {os.path.abspath(data_path[0]): {"source": "hypersim"}}
            a6_retry = {}
            def _getitem_fn(self, item):
                calls["n"] += 1
                raise M.MaskError("explicit mask corrupted")
        try:
            M.fetch(DummyDS(), (0, 0, 12345))
            raise AssertionError("expected MaskError")
        except M.MaskError:
            pass
        assert calls["n"] == 1, calls
        return {"explicit_priority": True, "shuffled_sparse": True, "conflict_raises": True,
                "empty_present_flag": True, "align_768_no_recrop": True, "ue_face_masks": True,
                "mask_error_no_retry": True, "exclude_bit": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. Sampler: 8-rank sharding, wild rotation, resume
# ---------------------------------------------------------------------------

def _fake_manifest(root: Path, n_scene: int = 24) -> tuple[Path, list[str], dict[str, list[str]]]:
    srcs = list(SAMPLER.SOURCE_NAMES)
    pools: dict[str, list[str]] = {}
    rows: list[str] = []
    for si, src in enumerate(srcs):
        pools[src] = []
        k = 6 if src == "wildrgbd" else n_scene
        for j in range(k):
            p = root / "scenes" / src / f"scene_{j}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}")
            pools[src].append(str(p))
            rows.append(str(p))
    cats = {}
    for ci, cat in enumerate(("cake", "cellphone", "razor")):
        cats[cat] = pools["wildrgbd"][ci::3]
    man = {"format": "E6-2-A6-manifest-v2", "status": "ok",
           "target_weights": SAMPLER.DEFAULT_WEIGHTS, "source_scene_lists": pools,
           "wildrgbd_categories": cats}
    mp = root / "manifest.json"
    mp.write_text(json.dumps(man))
    return mp, rows, cats


class _DS:
    def __init__(self, rows: list[str]):
        self.data_path = rows
        self.config = None


def _cfg_obj(manifest: Path, stop: int = 20, bs: int = 1, seed: int = 777):
    from omegaconf import OmegaConf
    return OmegaConf.create({
        "data": {"seed": seed, "a6_manifest": str(manifest)},
        "training": {"batch_size_per_gpu": [bs], "train_steps": 20000, "stop_steps": stop},
    })


def test_sampler_ddp_resume() -> dict[str, Any]:
    root = Path(tempfile.mkdtemp(prefix="a6_sampler_"))
    try:
        mp, rows, cats = _fake_manifest(root)
        ds = _DS(rows)
        cfg = _cfg_obj(mp)
        # 8-rank sharding of 20 steps -> 160 slots, exact recipe counts.
        slots = {}
        for rank in range(8):
            s = SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=rank)
            got = [r for r in s.iter_records() if r["rank"] == rank]
            assert len(got) == 20, len(got)
            assert all(r["rank"] == rank for r in got)
            slots[rank] = got
        all_rec = [r for rank in range(8) for r in slots[rank]]
        assert len(all_rec) == 160
        counts = {}
        for r in all_rec:
            counts[r["source"]] = counts.get(r["source"], 0) + 1
        assert counts == {"hypersim": 24, "ue": 32, "gobjaverse": 16, "blendedmvs": 8,
                          "wildrgbd": 8, "scannetpp": 16, "dl3dv": 56}, counts
        # unique (step, slot) and seeds all fit 32-bit
        keys = {(r["global_step"], r["slot"]) for r in all_rec}
        assert len(keys) == 160
        assert all(0 <= r["sample_seed"] < 2 ** 32 for r in all_rec)
        assert all(isinstance(r["sample_seed"], int) for r in all_rec)
        # wild: 8 slots -> 3 classes balanced (3/3/2) and within-class no-repeat until exhausted
        wild = [r for r in all_rec if r["source"] == "wildrgbd"]
        cat_of = {i: c for c, ps in cats.items() for i, p in enumerate(rows) if p in ps}
        wcats = {}
        for r in wild:
            c = cat_of[r["scene_idx"]]
            wcats[c] = wcats.get(c, 0) + 1
        assert sorted(wcats.values()) == [2, 3, 3], wcats
        # in-category without replacement in the first round: distinct scenes per class
        first = {}
        for r in wild:
            c = cat_of[r["scene_idx"]]
            first.setdefault(c, []).append(r["scene_idx"])
        for c, idxs in first.items():
            assert len(idxs) == len(set(idxs)) or len(idxs) > len(cats[c]), (c, idxs)
        # 8-rank __iter__ yields exactly batch_size_per_gpu=1 tuple per step and 20 total
        s0 = SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=0)
        batches = list(s0)
        assert len(batches) == 20 and all(len(b) == 1 and len(b[0]) == 3 for b in batches)
        # resume: start_step=7 gives the tail of the full iteration, same seeds and scenes.
        full = [r for r in SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=3).iter_records()
                if r["rank"] == 3]
        resumed = [r for r in SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=3,
                                                    start_step=7).iter_records()
                   if r["rank"] == 3]
        assert len(resumed) == 20 - 7
        assert [(r["scene_idx"], r["sample_seed"]) for r in resumed] == \
               [(r["scene_idx"], r["sample_seed"]) for r in full[7:]]
        sr = SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=3)
        sr.set_start_step(7)
        assert len(sr) == 13
        # resume via state_dict
        a = SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=3, start_step=5)
        b = SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=3)
        b.load_state_dict(a.state_dict())
        assert b.start_step == 5
        # incompatible resume state must raise
        bad = SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=4)
        try:
            bad.load_state_dict(a.state_dict())
            raise AssertionError("expected incompatible state error")
        except ValueError:
            pass
        # manifest contract failures
        badman = json.loads(mp.read_text()); badman["target_weights"] = {**SAMPLER.DEFAULT_WEIGHTS, "dl3dv": 0.30}
        mp2 = root / "bad_w.json"; mp2.write_text(json.dumps(badman))
        try:
            SAMPLER.A6StepSampler(ds, _cfg_obj(mp2)); raise AssertionError("wrong weights accepted")
        except ValueError:
            pass
        badman = json.loads(mp.read_text()); badman["source_scene_lists"].pop("scannetpp")
        mp3 = root / "bad_missing.json"; mp3.write_text(json.dumps(badman))
        try:
            SAMPLER.A6StepSampler(ds, _cfg_obj(mp3)); raise AssertionError("missing source accepted")
        except ValueError:
            pass
        badman = json.loads(mp.read_text()); badman["format"] = "E6-2-A6-manifest-v1"
        mp4 = root / "bad_fmt.json"; mp4.write_text(json.dumps(badman))
        try:
            SAMPLER.A6StepSampler(ds, _cfg_obj(mp4)); raise AssertionError("old manifest accepted")
        except ValueError:
            pass
        # fixed_windows: 32 in recipe order (4/6/4/4/3/6/5), wild one per class
        s = SAMPLER.A6StepSampler(ds, cfg, world_size=1, rank=0)
        fw = SAMPLER.fixed_windows(s)
        assert len(fw) == 32
        seq = [x[0] for x in fw]
        assert seq == (["hypersim"] * 4 + ["ue"] * 6 + ["gobjaverse"] * 4 + ["blendedmvs"] * 4
                       + ["wildrgbd"] * 3 + ["scannetpp"] * 6 + ["dl3dv"] * 5), seq
        wc = {cat_of[item[1][0]] for item in fw if item[0] == "wildrgbd"}
        assert wc == {"cake", "cellphone", "razor"}, wc
        assert len({item[1][2] for item in fw}) == 32
        return {"slots": len(all_rec), "counts": counts, "wild_counts": wcats,
                "resume_tail_equal": True, "fixed_windows": 32}
    finally:
        shutil.rmtree(root, ignore_errors=True)
# ---------------------------------------------------------------------------
# 7. a6_runtime stamp / save gating / restart validation
# ---------------------------------------------------------------------------

def test_runtime_helpers() -> dict[str, Any]:
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_rt_"))
    try:
        man = root / "manifest.json"; man.write_text("{}")
        init = root / "init.pt"; torch.save({"ema": {}}, init)
        cfg = OmegaConf.create({
            "data": {"seed": 777, "a6_manifest": str(man), "a6_mode": "on",
                     "a6_context_views": 10, "a6_novel_views": 5, "a6_scannetpp_span": [20, 40]},
            "training": {"train_steps": 20000, "stop_steps": 5000, "lr": 1.5e-6, "warmup": 500,
                         "batch_size_per_gpu": [1], "grad_accum_steps": 1, "grad_clip_norm": 1.0,
                         "reset_training_state": True, "resume_ckpt": "",
                         "a6_init_ckpt": str(init), "a6_calibration_file": "",
                         "a6_input_distance_weight": 1000.0, "a6_target_depth_weight": 358.85989,
                         "a6_coverage_weight": 0.83713135, "a6_chamfer_weight": 177.83908},
            "model": {"mvp_weights_path": str(init)},
        })
        fp = RUNTIME.configure(cfg, world_size=8, rank=0)
        assert fp["manifest_sha256"] == hashlib.sha256(man.read_bytes()).hexdigest()
        assert fp["init_ckpt_sha256"] == hashlib.sha256(init.read_bytes()).hexdigest()
        st = RUNTIME.stamp(5)
        assert st["format"] == RUNTIME.FORMAT and st["step"] == 5 and st["world_size"] == 8
        # fingerprint changes when a numeric recipe field changes
        cfg2 = OmegaConf.merge(cfg, {"training": {"lr": 2.0e-6}})
        assert RUNTIME.fingerprint(cfg2)["config_sha256"] != fp["config_sha256"]
        # stop_steps / resume_ckpt / reset_training_state do NOT change the fingerprint
        cfg3 = OmegaConf.merge(cfg, {"training": {"stop_steps": 20000, "resume_ckpt": "/tmp/x",
                                                  "reset_training_state": False}})
        assert RUNTIME.fingerprint(cfg3)["config_sha256"] == fp["config_sha256"]
        # calibration file hash is bound
        cal = root / "cal.json"; cal.write_text("{}")
        cfg4 = OmegaConf.merge(cfg, {"training": {"a6_calibration_file": str(cal)}})
        assert RUNTIME.fingerprint(cfg4)["calibration_sha256"] == hashlib.sha256(cal.read_bytes()).hexdigest()
        # should_save: every N + explicit 5K/15K + total
        for s in (2000, 4000, 5000, 15000, 20000):
            assert RUNTIME.should_save(s, 2000, 20000), s
        assert not RUNTIME.should_save(2001, 2000, 20000)
        assert not RUNTIME.should_save(5001, 2000, 20000)
        assert RUNTIME.should_save(5, 2000, 5) and RUNTIME.should_save(5, 5, 10)

        # validate_restart: clean 0-step warm start passes.
        RUNTIME.configure(cfg, world_size=8, rank=0)
        m = torch.nn.Linear(3, 3)
        ema = torch.nn.Linear(3, 3)
        ema.load_state_dict(m.state_dict())
        opt = torch.optim.AdamW(m.parameters(), lr=1e-6)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        m._a6_resume = {"meta": None, "path": None, "ema_restored": False}
        rep = RUNTIME.validate_restart(cfg, m, ema, opt, sch, 0, 0)
        assert rep["reset_training_state"] is True
        # dirty optimizer state must fail
        opt.state[m.weight] = {"step": torch.tensor(1.0)}
        try:
            RUNTIME.validate_restart(cfg, m, ema, opt, sch, 0, 0)
            raise AssertionError("dirty optimizer accepted")
        except RuntimeError:
            pass
        opt.state.clear()
        # EMA != model must fail
        with torch.no_grad():
            ema.weight.add_(1.0)
        try:
            RUNTIME.validate_restart(cfg, m, ema, opt, sch, 0, 0)
            raise AssertionError("ema!=model accepted")
        except RuntimeError:
            pass
        ema.load_state_dict(m.state_dict())
        # non-zero step in reset mode must fail
        try:
            RUNTIME.validate_restart(cfg, m, ema, opt, sch, 1, 1)
            raise AssertionError("reset with step>0 accepted")
        except RuntimeError:
            pass

        # resume: checkpoint fingerprint must match exactly.
        cfg_r = OmegaConf.merge(cfg, {"training": {"reset_training_state": False}})
        RUNTIME.configure(cfg_r, world_size=8, rank=0)
        saved_fp = RUNTIME.fingerprint(cfg_r)
        meta = {"format": RUNTIME.FORMAT, "step": 5000, "world_size": 8, "fingerprint": saved_fp}
        m2 = torch.nn.Linear(3, 3); ema2 = torch.nn.Linear(3, 3)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-6)
        m2(torch.ones(1, 3)).sum().backward(); opt2.step(); opt2.zero_grad(set_to_none=True)
        sch2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 1.0)
        m2._a6_resume = {"meta": meta, "path": "ckpt_000000000005000.pt", "ema_restored": True}
        rep2 = RUNTIME.validate_restart(cfg_r, m2, ema2, opt2, sch2, 5000, 5000)
        assert rep2["reset_training_state"] is False and rep2["step"] == 5000
        # tampered config (lr) must fail with a fingerprint diff
        cfg_bad = OmegaConf.merge(cfg_r, {"training": {"lr": 9.0e-6}})
        try:
            RUNTIME.validate_restart(cfg_bad, m2, ema2, opt2, sch2, 5000, 5000)
            raise AssertionError("tampered config accepted")
        except RuntimeError as exc:
            assert "指纹" in str(exc), str(exc)
        # wrong step must fail
        try:
            RUNTIME.validate_restart(cfg_r, m2, ema2, opt2, sch2, 5001, 5001)
            raise AssertionError("wrong step accepted")
        except RuntimeError:
            pass
        # missing EMA restore must fail
        m2._a6_resume["ema_restored"] = False
        try:
            RUNTIME.validate_restart(cfg_r, m2, ema2, opt2, sch2, 5000, 5000)
            raise AssertionError("missing EMA restore accepted")
        except RuntimeError:
            pass
        # missing a6 metadata must fail
        m2._a6_resume = {"meta": None, "path": None, "ema_restored": True}
        try:
            RUNTIME.validate_restart(cfg_r, m2, ema2, opt2, sch2, 5000, 5000)
            raise AssertionError("missing a6 metadata accepted")
        except RuntimeError:
            pass
        return {"stamp": st["format"], "should_save": [2000, 5000, 15000, 20000],
                "reset_ok": True, "resume_ok": True, "tamper_blocked": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. Evaluation helpers
# ---------------------------------------------------------------------------

def test_eval_helpers() -> dict[str, Any]:
    E = _eval_mod()
    assert E.parse_case_id("case25_nopose_recentered") == 25
    assert E.parse_case_id("/x/case_11_nopose_recentered") == 11
    assert E.parse_case_id("case16") == 16
    assert E.parse_case_id("no_digits_here") is None
    assert E.metric_direction("self_psnr") == 1
    assert E.metric_direction("tgt_mae_m") == -1
    assert E.metric_direction("heldout_lpips") == -1
    assert E.metric_direction("tgt_floater") == -1
    assert E.metric_direction("n_target_valid") is None
    assert E.metric_direction("tgt_cov") is None
    # MAE 0.2 -> 0.3 is a loss (lower is better)
    st = E.paired_stats([0.1, 0.1, 0.1], E.metric_direction("tgt_mae_m"))
    assert st["wins"] == 0 and st["losses"] == 3 and st["ties"] == 0
    # PSNR 20 -> 20.5 is a win (higher is better)
    st2 = E.paired_stats([0.5, 0.5], E.metric_direction("self_psnr"))
    assert st2["wins"] == 2 and st2["losses"] == 0
    # counts / coverage never produce wins
    st3 = E.paired_stats([1.0, 2.0], None)
    assert st3["wins"] is None and st3["losses"] is None
    # bootstrap: deterministic seed 777, 2000 draws, CI brackets mean
    b1 = E.bootstrap_paired([0.1, 0.2, 0.3, -0.05], n_boot=2000, seed=777)
    b2 = E.bootstrap_paired([0.1, 0.2, 0.3, -0.05], n_boot=2000, seed=777)
    assert b1 == b2 and b1["n"] == 4
    assert b1["ci95"][0] <= b1["mean"] <= b1["ci95"][1]
    assert E.bootstrap_paired([]) == {"n": 0, "mean": None, "ci95": [None, None]}
    # paired_domain pairs on common keys only
    by = {"a5": [{"scene": "s1", "psnr": 20.0}, {"scene": "s2", "psnr": 21.0}],
          "a6": [{"scene": "s1", "psnr": 20.5}, {"scene": "s3", "psnr": 22.0}]}
    pd = E.paired_domain(by, ["psnr"], "a5")
    assert pd["a6-a5"]["n_common"] == 1 and pd["a6-a5"]["psnr"]["wins"] == 1
    # common coverage: disjoint masks -> 0 common pixels, common metrics None
    H = W = 10
    reliable = torch.ones(H, W, dtype=torch.bool)
    a_ref = torch.zeros(H, W); a_ref[:, :5] = 1.0
    a_cur = torch.zeros(H, W); a_cur[:, 5:] = 1.0
    err_ref = torch.full((H, W), 2.0); err_cur = torch.full((H, W), 3.0)
    mm = E.common_coverage_metrics(err_ref, err_cur, reliable, a_ref, a_cur, 1.0)
    assert mm["common_pixels"] == 0 and mm["ref"]["common_mae"] is None
    assert abs(mm["ref"]["coverage"] - 0.5) < 1e-6 and abs(mm["cur"]["coverage"] - 0.5) < 1e-6
    assert abs(mm["ref"]["mae"] - 2.0) < 1e-6 and abs(mm["cur"]["mae"] - 3.0) < 1e-6
    # overlapping masks: both models scored on the same 30-pixel common mask
    a_cur2 = torch.zeros(H, W); a_cur2[:, 2:] = 1.0
    mm2 = E.common_coverage_metrics(err_ref, err_cur, reliable, a_ref, a_cur2, 1.0)
    assert mm2["common_pixels"] == 30 and mm2["ref"]["common_n"] == 30 and mm2["cur"]["common_n"] == 30
    assert abs(mm2["ref"]["common_mae"] - 2.0) < 1e-6 and abs(mm2["cur"]["common_mae"] - 3.0) < 1e-6
    # accounting
    acc = E._accounting(2, {"a5": {"s1", "s2"}, "a6": {"s1"}},
                        [{"label": "a6", "scene": "s2", "error": "ValueError: boom"}], "a5", ["a5", "a6"])
    assert acc["status"] == "partial" and acc["n_common_paired"] == 1
    assert acc["labels"]["a6"]["failed"] == 1 and acc["failure_reasons"].get("ValueError") == 1
    acc_f = E._accounting(2, {"a5": set(), "a6": set()},
                          [{"label": "a5", "scene": "s1", "error": "E: x"},
                           {"label": "a6", "scene": "s2", "error": "E: y"}], "a5", ["a5", "a6"])
    assert acc_f["status"] == "failed" and len(acc_f["worst3"]) == 2
    # dimension unwrap: (1,V,4,4) and (V,4,4) produce identical outputs
    class G:
        pass
    g = G()
    g.xyz = torch.randn(1, 20, 3); g.scale = torch.randn(1, 20, 3) - 1.0
    g.opacity = torch.randn(1, 20, 1, 1)
    c2w_v = torch.eye(4).repeat(10, 1, 1); c2w_v[:, 0, 3] = torch.linspace(-0.4, 0.4, 10)
    intr_v = torch.tensor([100.0, 100.0, 64.0, 64.0]).repeat(10, 1)
    e1 = E._gaussian_expansion(g, c2w_v[None], intr_v[None], 128, 128)
    e2 = E._gaussian_expansion(g, c2w_v, intr_v, 128, 128)
    assert e1 == e2 and e1["gaussian_scale_mean"] is not None, (e1, e2)
    orig = E.A4.visible_front_from_meta
    def fake(meta, N, gd, Dmask, taumask, hw, **kw):
        return torch.zeros(hw), torch.ones(hw), torch.ones(N)
    E.A4.visible_front_from_meta = fake
    try:
        d_gt = torch.full((10, 64, 64), 1.0)
        v = torch.ones(10, 64, 64, dtype=torch.bool)
        metas = [None] * 10
        s1 = E._visible_contribution_stats(g, None, None, c2w_v[None], intr_v[None],
                                           d_gt[None], v[None], 1.0, 64, 64, metas)
        s2 = E._visible_contribution_stats(g, None, None, c2w_v, intr_v,
                                           d_gt, v, 1.0, 64, 64, metas)
        assert s1["visible_contrib_frac"] == s2["visible_contrib_frac"] == 1.0
        for k in ("visible_contrib_scale_mean", "large_radius_contrib_frac",
                  "off_plane_contrib_frac", "wall_contrib_frac", "floor_contrib_frac"):
            assert k in s1, k
        # wall/floor masks are independent inputs
        wall = torch.zeros(10, 64, 64, dtype=torch.bool); wall[:, :, :32] = True
        floor = torch.zeros(10, 64, 64, dtype=torch.bool); floor[:, :, 32:] = True
        s3 = E._visible_contribution_stats(g, None, None, c2w_v, intr_v, d_gt, v, 1.0, 64, 64,
                                           metas, region_masks={"wall": wall, "floor": floor})
        assert s3["wall_contrib_frac"] + s3["floor_contrib_frac"] <= 1.0 + 1e-6
    finally:
        E.A4.visible_front_from_meta = orig
    # midpoint 704 intrinsics scaling (768 input K -> 704 render K)
    k768 = torch.tensor([[600.0, 600.0, 384.0, 384.0]])
    k704 = E.midpoint_intrinsics_704(k768)
    assert torch.allclose(k704, k768 * (704.0 / 768.0))
    # crop metrics + missing ROI handling
    img = torch.rand(3, 64, 64)
    cm = E._crop_metrics(img, img, (0, 0, 32, 32), torch.ones(64, 64))
    assert cm["status"] == "ok" and cm["psnr"] > 60 and cm["pixels"] == 1024
    assert E._crop_metrics(img, img, (70, 70, 80, 80))["status"] == "empty_crop"
    # wildrgbd_expanded must not silently alias the original val list
    assert E._manifest_val_paths({"validations": {"wildrgbd_original": ["/x.json"]}},
                                 "wildrgbd_expanded") == []
    return {"case_id_parse": True, "direction": True, "bootstrap_seed": 777,
            "common_mask": True, "accounting": True, "dim_unwrap": True,
            "midpoint_k_704": True}


# ---------------------------------------------------------------------------
# 9. Repository patch contract
# ---------------------------------------------------------------------------

def _src_repo() -> Path:
    env = os.environ.get("A6_SRC_REPO") or os.environ.get("E6_2_REPO_2X")
    if env and Path(env).is_dir():
        return Path(env)
    cand = HERE.parent.parent / "2Xplat"
    if (cand / "src" / "model" / "model.py").is_file():
        return cand
    raise RuntimeError("找不到 2Xplat 源仓（设 A6_SRC_REPO）")


def _fresh_repo(root: Path, name: str = "repo") -> Path:
    repo = root / name
    shutil.copytree(_src_repo() / "src", repo / "src")
    (repo / ".a6-isolated").write_text("ok", encoding="utf-8")
    return repo


def _run_patch(repo: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "158_patch_a6_repo.py"), "--repo", str(repo)],
                          capture_output=True, text=True)


def test_repo_patch() -> dict[str, Any]:
    root = Path(tempfile.mkdtemp(prefix="a6_patch_"))
    try:
        repo = _fresh_repo(root)
        r1 = _run_patch(repo); assert r1.returncode == 0, r1.stderr
        h1 = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (repo / "src").rglob("*.py")}
        r2 = _run_patch(repo); assert r2.returncode == 0, r2.stderr
        h2 = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (repo / "src").rglob("*.py")}
        assert h1 == h2, "second patch must be a no-op"
        for f in ("a6_data.py", "a6_step_sampler.py", "a6_runtime.py"):
            assert (repo / f).is_file(), f
        # non-isolated repo must be rejected
        repo2 = root / "no_marker"
        shutil.copytree(_src_repo() / "src", repo2 / "src")
        r = _run_patch(repo2)
        assert r.returncode != 0 and ("a6-isolated" in (r.stderr + r.stdout))
        # unknown upstream window layout must fail loudly
        repo3 = _fresh_repo(root, "unknown")
        dd = repo3 / "src/datasets/dynamic_dataset.py"
        s = dd.read_text(encoding="utf-8")
        s2 = s.replace("candidate_indices = _pick_frame_window(len(frames), min_dist, max_dist)",
                       "candidate_indices = _something_else(len(frames))")
        assert s2 != s
        dd.write_text(s2, encoding="utf-8")
        r = _run_patch(repo3)
        assert r.returncode != 0 and "unknown upstream window" in (r.stderr + r.stdout), r.stderr[-400:]
        # server-style frame_window_mode=random branch after pick must patch cleanly
        repo4 = _fresh_repo(root, "server_random")
        dd4 = repo4 / "src/datasets/dynamic_dataset.py"
        s = dd4.read_text(encoding="utf-8")
        old = "        candidate_indices = _pick_frame_window(len(frames), min_dist, max_dist)\n"
        add = old + ("        _window_mode = self.config.data.get(\"frame_window_mode\", \"video\")\n"
                     "        if _window_mode == \"random\":\n"
                     "            candidate_indices = list(range(len(frames)))\n")
        assert s.count(old) == 1
        dd4.write_text(s.replace(old, add), encoding="utf-8")
        r = _run_patch(repo4)
        assert r.returncode == 0, r.stderr
        r = _run_patch(repo4)
        assert r.returncode == 0, r.stderr
        # symlink inside src must be rejected
        repo5 = _fresh_repo(root, "symlink")
        (repo5 / "src" / "linked.py").symlink_to(repo5 / "src" / "model" / "model.py")
        r = _run_patch(repo5)
        assert r.returncode != 0
        return {"idempotent": True, "non_isolated_rejected": True,
                "unknown_layout_rejected": True, "server_random_branch_ok": True,
                "symlink_rejected": True, "patched_files": sorted(h1)}
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 10. Isolated snapshot entry points
# ---------------------------------------------------------------------------

SNAPSHOT_FILES = [
    "156_register_a6_model", "157_prepare_a6_data", "158_patch_a6_repo", "159_check_a6",
    "160_eval_a6", "161_calibrate_a6", "a6_data", "a6_step_sampler", "a6_runtime",
    "13_exp448_train", "13b_build_run_yaml", "11_known_camera_two_expert",
    "12_register_known_camera_model", "12b_register_cascade_model", "12c_register_alpha_bg_model",
    "12d_register_depth_supervision_model", "143_a4_geometry_core", "144_train_a4",
    "145_eval_a4", "146_prepare_a4_data", "23j_prepare_wildrgbd", "23g_prepare_blendedmvs",
    "147_register_a5_model",
    "140_eval_dual_forward", "70_eval_abc_dl3dv", "71_export_abc_ply", "90_eval_depth_geometry",
    "91_eval_depth_consistency", "01g_check_exp448_2xplat_config",
]


def test_snapshot_imports() -> dict[str, Any]:
    root = Path(tempfile.mkdtemp(prefix="a6_snap_"))
    try:
        snap = root / "snapshot"
        snap.mkdir()
        for f in SNAPSHOT_FILES:
            src = HERE / f"{f}.py"
            assert src.is_file(), f"缺快照文件 {src}"
            shutil.copyfile(src, snap / f"{f}.py")
        shutil.copyfile(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml", snap / "a6_base.yaml")
        env = dict(os.environ, PYTHONPATH=str(snap), PYTHONDONTWRITEBYTECODE="1")
        entries = ["156_register_a6_model.py", "157_prepare_a6_data.py", "158_patch_a6_repo.py",
                   "159_check_a6.py", "160_eval_a6.py", "161_calibrate_a6.py"]
        ok = {}
        for e in entries:
            r = subprocess.run([sys.executable, str(snap / e), "--help"], cwd=snap, env=env,
                               capture_output=True, text=True, timeout=180)
            assert r.returncode == 0, f"{e} --help failed: {r.stderr[-800:]}"
            ok[e] = True
        return {"snapshot_files": len(SNAPSHOT_FILES), "help_ok": ok}
    finally:
        shutil.rmtree(root, ignore_errors=True)
# ---------------------------------------------------------------------------
# 10b. Patched training_utils checkpoint round-trip + a6_runtime validation
# ---------------------------------------------------------------------------

def test_checkpoint_roundtrip() -> dict[str, Any]:
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_ckpt_"))
    try:
        repo = _fresh_repo(root)
        r = _run_patch(repo); assert r.returncode == 0, r.stderr
        for m in list(sys.modules):
            if m == "src" or m.startswith("src."):
                del sys.modules[m]
        if str(repo) in sys.path:
            sys.path.remove(str(repo))
        sys.path.insert(0, str(repo))
        for mname in ("a6_runtime", "a6_data", "a6_step_sampler"):
            sys.modules.pop(mname, None)
        import a6_runtime as RT_REPO
        import src.utils.training_utils as tu
        man = root / "m.json"; man.write_text("{}")
        init = root / "init.pt"; torch.save({"ema": {}}, init)
        cfg = OmegaConf.create({
            "data": {"seed": 777, "a6_manifest": str(man), "a6_mode": "on"},
            "training": {"train_steps": 20000, "stop_steps": 5000, "lr": 1.5e-6, "warmup": 500,
                         "batch_size_per_gpu": [1], "grad_accum_steps": 1, "grad_clip_norm": 1.0,
                         "reset_training_state": False, "resume_ckpt": "",
                         "a6_init_ckpt": str(init), "a6_calibration_file": ""},
            "model": {"mvp_weights_path": str(init)},
        })
        RT_REPO.configure(cfg, world_size=1, rank=0)
        m = torch.nn.Linear(4, 4); ema = copy_module(m)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-6)
        m(torch.ones(1, 4)).sum().backward(); opt.step(); opt.zero_grad(set_to_none=True)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0); sch.step()
        ck_dir = root / "ckpt"
        tu.save_checkpoint(m, ema, opt, sch, 5, 5, str(ck_dir))
        ck_path = ck_dir / "ckpt_0000000000000005.pt"
        assert ck_path.is_file()
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        assert isinstance(ck.get("a6"), dict) and ck["a6"]["format"] == RT_REPO.FORMAT
        assert ck["a6"]["step"] == 5 and "fingerprint" in ck["a6"]
        for k in ("model", "ema", "optimizer", "lr_scheduler", "fwdbwd_pass_step", "param_update_step"):
            assert k in ck, k
        # auto_resume_job restores model/EMA/optimizer/scheduler + metadata (strict=True)
        m2 = torch.nn.Linear(4, 4); ema2 = copy_module(m2)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-6)
        sch2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 1.0)
        opt2, sch2, step, pstep, restored = tu.auto_resume_job(
            str(ck_dir), m2, opt2, sch2, False, ema=ema2)
        assert step == 5 and pstep == 5 and restored is True
        assert m2._a6_resume["ema_restored"] is True and m2._a6_resume["meta"]["step"] == 5
        rep = RT_REPO.validate_restart(cfg, m2, ema2, opt2, sch2, step, pstep)
        assert rep["step"] == 5
        # reset mode: model weights loaded, EMA not restored, steps reset to 0
        m3 = torch.nn.Linear(4, 4); ema3 = copy_module(m3)
        opt3 = torch.optim.AdamW(m3.parameters(), lr=1e-6)
        sch3 = torch.optim.lr_scheduler.LambdaLR(opt3, lambda s: 1.0)
        opt3, sch3, step3, pstep3, restored3 = tu.auto_resume_job(
            str(ck_dir), m3, opt3, sch3, True, ema=ema3)
        assert step3 == 0 and pstep3 == 0 and restored3 is False
        assert torch.equal(m3.weight, m2.weight)
        ema3.load_state_dict(m3.state_dict())
        cfg_reset = OmegaConf.merge(cfg, {"training": {"reset_training_state": True}})
        RT_REPO.configure(cfg_reset, world_size=1, rank=0)
        RT_REPO.validate_restart(cfg_reset, m3, ema3, opt3, sch3, 0, 0)
        # wrong reset config (fingerprint would differ) is only checked on resume; tamper test:
        cfg_bad = OmegaConf.merge(cfg, {"training": {"lr": 2e-6}})
        RT_REPO.configure(cfg_bad, world_size=1, rank=0)
        try:
            RT_REPO.validate_restart(cfg_bad, m2, ema2, opt2, sch2, 5, 5)
            raise AssertionError("tampered resume accepted")
        except RuntimeError:
            pass
        return {"checkpoint": ck_path.name, "a6_fingerprint": True, "resume_steps": [step, pstep],
                "ema_restored": True, "reset_steps": [step3, pstep3], "strict_state_dict": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def copy_module(m: torch.nn.Module):
    import copy
    return copy.deepcopy(m)


# ---------------------------------------------------------------------------
# 11. Real sampler -> patched dataset -> DataLoader -> input/target dicts
# ---------------------------------------------------------------------------

def _make_loader_fixture(root: Path) -> dict[str, Any]:
    from PIL import Image
    data = root / "data"
    counts = {"hypersim": 2, "ue": 2, "gobjaverse": 2, "blendedmvs": 2,
              "wildrgbd": 3, "scannetpp": 2, "dl3dv": 2}
    paths: dict[str, list[str]] = {}
    for src, k in counts.items():
        paths[src] = []
        for j in range(k):
            if src == "wildrgbd":
                cat = ("cake", "cellphone", "razor")[j]
                p = data / "wildrgbd" / cat / f"scene_{j}"
            else:
                p = data / src / f"scene_{j}"
            p.mkdir(parents=True, exist_ok=True)
            n = 45 if src == "scannetpp" else 25
            wh = (1024, 768) if src == "scannetpp" else (64, 64)
            sz = (32, 32) if src == "scannetpp" else (64, 64)
            frames = []
            for i in range(n):
                if src == "scannetpp":
                    img = np.full((wh[1], wh[0], 3), 100 + i, dtype=np.uint8)
                else:
                    img = np.full((sz[1], sz[0], 3), (40 + i * 5) % 256, dtype=np.uint8)
                Image.fromarray(img).save(p / f"rgb_{i:03d}.png")
                st = np.eye(4, dtype=np.float32); st[0, 3] = 0.02 * i
                fr = {"file_path": f"rgb_{i:03d}.png", "fx": 56.0, "fy": 56.0, "cx": 32.0, "cy": 32.0,
                      "w": wh[0], "h": wh[1], "w2c": st.tolist()}
                if src != "dl3dv":
                    d = np.full(sz, 2.0 + 0.05 * i, dtype=np.float32)
                    np.save(p / f"depth_{i:03d}.npy", d)
                    fr["depth_path"] = f"depth_{i:03d}.npy"
                frames.append(fr)
            obj = {"scene_name": p.name, "frames": frames}
            if src == "blendedmvs":
                obj["frame_window_mode"] = "random"
            (p / "scene.json").write_text(json.dumps(obj))
            paths[src].append(str(p / "scene.json"))
    manifest = {"format": "E6-2-A6-manifest-v2", "status": "ok",
                "target_weights": SAMPLER.DEFAULT_WEIGHTS, "source_scene_lists": paths,
                "wildrgbd_categories": {c: [paths["wildrgbd"][i]]
                                        for i, c in enumerate(("cake", "cellphone", "razor"))}}
    mp = root / "manifest.json"; mp.write_text(json.dumps(manifest))
    tl = root / "train.txt"; tl.write_text("\n".join(sum(paths.values(), [])) + "\n")
    return {"manifest": str(mp), "train_list": str(tl), "paths": paths}


def test_real_dataloader() -> dict[str, Any]:
    root = Path(tempfile.mkdtemp(prefix="a6_dl_"))
    try:
        repo = _fresh_repo(root)
        r = _run_patch(repo); assert r.returncode == 0, r.stderr
        fx = _make_loader_fixture(root)
        for m in list(sys.modules):
            if m == "src" or m.startswith("src."):
                del sys.modules[m]
        if str(repo) in sys.path:
            sys.path.remove(str(repo))
        sys.path.insert(0, str(repo))
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"))
        cfg.data.data_path = fx["train_list"]
        cfg.data.a6_manifest = fx["manifest"]
        cfg.training.stop_steps = 20
        cfg.training.train_steps = 20
        cfg.training.num_workers = 0
        cfg.training.batch_size_per_gpu = [1]
        cfg.model.mvp_weights_path = ""
        from src.datasets import get_train_data_loader
        from src.datasets.dynamic_dataset import DynamicInputDataset
        from src.commands.train import build_input_target_dicts
        loader = get_train_data_loader(cfg, num_workers=0, shuffle=True, drop_last=False, pin_mem=False)
        assert len(loader) == 20, len(loader)
        seen: dict[str, int] = {}
        n = 0
        saved_batch = None
        for batch in loader:
            if saved_batch is None:
                saved_batch = batch
            inp, tgt = build_input_target_dicts(batch, torch.device("cpu"))
            assert inp["image"].shape == (1, 10, 3, 768, 768), inp["image"].shape
            assert tgt["image"].shape == (1, 15, 3, 768, 768), tgt["image"].shape
            assert inp["depth"].shape == (1, 10, 1, 768, 768)
            assert tgt["depth"].shape == (1, 15, 1, 768, 768)
            assert inp["region_bits"].shape == (1, 15, 768, 768)
            assert inp["region_bits"].dtype == torch.uint8
            ci = inp["image_indices"].reshape(-1).tolist()
            ti = tgt["image_indices"].reshape(-1).tolist()
            assert ti[:10] == ci and len(set(ti)) == 15, (ci, ti)
            assert len(set(ti[:10])) == 10 and len(set(ti[10:])) == 5
            sid = int(tgt["source_id"].item())
            name = SAMPLER.SOURCE_NAMES[sid]
            seen[name] = seen.get(name, 0) + 1
            # DL3DV has no depth and no masks; the six depth sources have valid depth.
            if name == "dl3dv":
                assert float(tgt["depth_valid"].float().sum()) == 0.0
                assert int(inp["opaque_mask"].sum()) == 0
            else:
                assert float(tgt["depth_valid"].float().mean()) > 0.0
                assert float(inp["depth_valid"].float().mean()) > 0.0
            n += 1
        assert n == 20
        assert seen == {"hypersim": 3, "ue": 4, "gobjaverse": 2, "blendedmvs": 1,
                        "wildrgbd": 1, "scannetpp": 2, "dl3dv": 7}, seen
        # log_batch: one JSONL row from the real collated batch (strings arrive as lists)
        from types import SimpleNamespace
        cfg.training.a6_log_dir = str(root / "logs")
        RUNTIME.configure(cfg, world_size=1, rank=0)
        fake_model = SimpleNamespace(_a6_last_stats={"step": 1, "source": "hypersim",
                                                     "bg": {"eligible_views": 1, "enabled_views": 1, "frac": 1.0}})
        RUNTIME.log_batch(cfg.training, saved_batch, fake_model, 1, time.time())
        log_lines = (root / "logs" / "a6_samples_rank0.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(log_lines) == 1, log_lines
        rec = json.loads(log_lines[0])
        assert rec["step"] == 1 and rec["source"] in SAMPLER.SOURCE_NAMES
        assert rec["scene"] and rec["sample_seed"] is not None
        assert len(rec["input_indices"]) == 10 and len(rec["target_indices"]) == 15
        assert "regions" in rec and rec["stats"]["source"] == "hypersim"
        # Multi-worker DataLoader path (2 workers) must work too.
        loader2 = get_train_data_loader(cfg, num_workers=2, shuffle=True, drop_last=False, pin_mem=False)
        got = 0
        for batch in loader2:
            inp, tgt = build_input_target_dicts(batch, torch.device("cpu"))
            assert inp["image"].shape == (1, 10, 3, 768, 768)
            assert tgt["image"].shape == (1, 15, 3, 768, 768)
            got += 1
            if got == 3:
                break
        assert got == 3
        # 8-rank shard simulation over the same dataset object.
        ds = DynamicInputDataset(cfg)
        all_rec = []
        for rank in range(8):
            s = SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=rank)
            recs = [x for x in s.iter_records() if x["rank"] == rank]
            assert len(recs) == 20 and all(x["rank"] == rank for x in recs)
            all_rec.extend(recs)
        cnt = {}
        for x in all_rec:
            cnt[x["source"]] = cnt.get(x["source"], 0) + 1
        assert cnt == {"hypersim": 24, "ue": 32, "gobjaverse": 16, "blendedmvs": 8,
                       "wildrgbd": 8, "scannetpp": 16, "dl3dv": 56}, cnt
        assert len({(x["global_step"], x["slot"]) for x in all_rec}) == 160
        # Resume: start_step tail equals the full-run tail for one rank.
        s_full = SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=5)
        full = [r for r in s_full.iter_records() if r["rank"] == 5]
        resumed = [r for r in SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=5,
                                                    start_step=7).iter_records() if r["rank"] == 5]
        assert [(r["scene_idx"], r["sample_seed"]) for r in resumed] == \
               [(r["scene_idx"], r["sample_seed"]) for r in full[7:]]
        return {"loader_batches": 20, "per_source": seen, "workers_2": True,
                "ddp8_slots": 160, "ddp8_counts": cnt, "resume_tail_equal": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 12. 157 seven-source manifest on a small synthetic fixture (+ negatives)
# ---------------------------------------------------------------------------

def _write_scene(path: Path, name: str, n: int, with_depth: bool, *,
                 rgb_wh: tuple[int, int] = (32, 32), cam_wh: tuple[int, int] | None = None,
                 depth_shape: tuple[int, int] | None = None, identity: str | None = None) -> Path:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    wh = cam_wh or rgb_wh
    frames = []
    for i in range(n):
        img = np.full((rgb_wh[1], rgb_wh[0], 3), (50 + i * 3) % 256, dtype=np.uint8)
        Image.fromarray(img).save(path.parent / f"frame.{i:05d}.png")
        fr = {"file_path": f"frame.{i:05d}.png", "fx": 30.0, "fy": 30.0, "cx": 16.0, "cy": 16.0,
              "w": wh[0], "h": wh[1], "w2c": np.eye(4).tolist()}
        if with_depth:
            d = np.full(depth_shape or rgb_wh, 2.0, dtype=np.float32)
            np.save(path.parent / f"frame.{i:05d}.npy", d)
            fr["depth_path"] = f"frame.{i:05d}.npy"
        frames.append(fr)
    obj = {"scene_name": name, "frames": frames}
    if identity:
        obj["identity"] = identity
    path.write_text(json.dumps(obj))
    return path


def _write_list(path: Path, rows: list[Path]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(x) for x in rows) + "\n")
    return path


def _make_157_fixture(root: Path) -> dict[str, Any]:
    from types import SimpleNamespace
    data = root / "scenes"
    lists = root / "lists"

    def scene(src: str, name: str, **kw) -> Path:
        return _write_scene(data / src / name / "scene.json", name, **kw)

    hs_train = scene("hypersim", "hs_t", n=16, with_depth=True)
    hs_val = scene("hypersim", "hs_v", n=16, with_depth=True)
    ue_train = scene("ue", "ue_t", n=16, with_depth=True, identity="trainee")
    ue_dev = [scene("ue", f"ue_dev_{i}", n=16, with_depth=True, identity=nm)
              for i, nm in enumerate(("emory", "natalia", "tori"))]
    ue_test = [scene("ue", f"ue_test_{i}", n=16, with_depth=True, identity=nm)
               for i, nm in enumerate(("wallace", "fei", "zhen", "maria", "rowan"))]
    gobj = scene("gobjaverse", "go_0", n=16, with_depth=True)
    bmvs = scene("blendedmvs", "bm_0", n=16, with_depth=True)
    wild_train, wild_val = [], []
    for cat in ("cake", "cellphone", "razor"):
        wild_train.append(_write_scene(data / "wildrgbd" / cat / "scene_000" / "opencv_cameras.json",
                                       f"wildrgbd__{cat}__scene_000", n=16, with_depth=True))
        wild_val.append(_write_scene(data / "wildrgbd" / cat / "scene_001" / "opencv_cameras.json",
                                     f"wildrgbd__{cat}__scene_001", n=16, with_depth=True))
    # ScanNet++: RGB 1024x768, depth 192x256, 30 frames (>= 21 for a 20-40 window).
    scan_train = _write_scene(data / "scannetpp" / "sc_train" / "opencv_cameras.json",
                              "scannetpp__sc_train", n=30, with_depth=True,
                              rgb_wh=(1024, 768), depth_shape=(192, 256))
    scan_val = _write_scene(data / "scannetpp" / "sc_val" / "opencv_cameras.json",
                            "scannetpp__sc_val", n=30, with_depth=True,
                            rgb_wh=(1024, 768), depth_shape=(192, 256))
    scan_test = _write_scene(data / "scannetpp" / "sc_test" / "opencv_cameras.json",
                             "scannetpp__sc_test", n=4, with_depth=False, rgb_wh=(1024, 768))
    dl_train = [_write_scene(data / "dl3dv" / f"dl_train_{i}" / "scene.json",
                             f"dl_train_{i}", n=16, with_depth=False) for i in range(2)]
    dl_dev = _write_scene(data / "dl3dv" / "dl_dev_0" / "scene.json", "dl_dev_0", n=16, with_depth=False)
    dl_test = _write_scene(data / "dl3dv" / "dl_test_0" / "scene.json", "dl_test_0", n=16, with_depth=False)

    scan_root = root / "scannetpp_fs"
    (scan_root / "lists").mkdir(parents=True, exist_ok=True)
    (scan_root / "_PREP_DONE").write_text("ok")
    _write_list(scan_root / "lists" / "train.txt", [scan_train])
    _write_list(scan_root / "lists" / "val.txt", [scan_val])
    _write_list(scan_root / "lists" / "test.txt", [scan_test])

    wild_raw = root / "wildrgbd_raw"
    for cat in ("cake", "cellphone", "razor"):
        d = wild_raw / cat; d.mkdir(parents=True, exist_ok=True)
        (d / "nvs_list.json").write_text(json.dumps({"train": ["scene_000"], "val": ["scene_001"]}))

    a2 = _write_list(root / "a2_list.txt", dl_train + [dl_dev, dl_test])

    sources = {
        "hypersim": {"train_list": str(_write_list(lists / "hs_train.txt", [hs_train])),
                     "val_list": str(_write_list(lists / "hs_val.txt", [hs_val]))},
        "ue": {"train_list": str(_write_list(lists / "ue_train.txt", [ue_train])),
               "dev_list": str(_write_list(lists / "ue_dev.txt", ue_dev)),
               "test_list": str(_write_list(lists / "ue_test.txt", ue_test))},
        "gobjaverse": {"train_list": str(_write_list(lists / "go.txt", [gobj]))},
        "blendedmvs": {"train_list": str(_write_list(lists / "bm.txt", [bmvs]))},
        "wildrgbd": {"train_list": str(_write_list(lists / "w_train.txt", wild_train)),
                     "val_list": str(_write_list(lists / "w_val.txt", wild_val))},
        "dl3dv": {"dev_list": str(_write_list(lists / "dl_dev.txt", [dl_dev])),
                  "test_list": str(_write_list(lists / "dl_test.txt", [dl_test]))},
    }
    scene_meta = {}
    for p in [ue_train] + ue_dev + ue_test:
        obj = json.loads(p.read_text())
        scene_meta[str(p)] = {"source": "ue", "identity": obj["identity"],
                              "identity_source": "json.identity"}
    a4m = root / "a4_manifest.json"
    a4m.write_text(json.dumps({"status": "ok", "sources": sources, "scene_meta": scene_meta,
                               "dropped_failed_scenes": {}}))
    counts = {"hypersim": (1, 1), "ue": (1, 3, 5), "gobjaverse": (1,), "blendedmvs": (1,),
              "wildrgbd": (3, 3), "scannetpp": (1, 1, 1), "dl3dv": (None, 1, 1)}
    return {"a4_manifest": a4m, "a2_list": a2, "wild_raw_root": wild_raw, "scan_root": scan_root,
            "counts": counts, "wild_counts": {"cake": 1, "cellphone": 1, "razor": 1},
            "paths": {"hs_train": hs_train, "ue_train": ue_train, "ue_dev": ue_dev[0],
                      "wild_train": wild_train, "scan_train": scan_train},
            "lists": {"ue_train": Path(sources["ue"]["train_list"]), "ue_dev": Path(sources["ue"]["dev_list"])}}


def test_prepare_157() -> dict[str, Any]:
    PREP = _load("_a6_prep_check", HERE / "157_prepare_a6_data.py")
    root = Path(tempfile.mkdtemp(prefix="a6_157_"))
    try:
        fx = _make_157_fixture(root)
        from types import SimpleNamespace
        def run(out_name: str, **over):
            args = SimpleNamespace(a4_manifest=fx["a4_manifest"], a2_list=fx["a2_list"],
                                   wild_raw_root=fx["wild_raw_root"], scan_root=fx["scan_root"],
                                   out_dir=root / out_name, audit_frames=1)
            return PREP.prepare(args, counts=over.get("counts", fx["counts"]),
                                wild_counts=over.get("wild_counts", fx["wild_counts"]),
                                wild_val_per_cat=1)
        run("out_ok")
        man = json.loads((root / "out_ok" / "a6_manifest.json").read_text())
        assert man["format"] == "E6-2-A6-manifest-v2" and man["status"] == "ok"
        assert man["target_weights"] == SAMPLER.DEFAULT_WEIGHTS
        pools = man["source_scene_lists"]
        assert {k: len(v) for k, v in pools.items()} == {
            "hypersim": 1, "ue": 1, "gobjaverse": 1, "blendedmvs": 1,
            "wildrgbd": 3, "scannetpp": 1, "dl3dv": 2}, {k: len(v) for k, v in pools.items()}
        # DL dev/test excluded from train pool (a2 list included them)
        assert all("dl_dev" not in p and "dl_test" not in p for p in pools["dl3dv"])
        assert len(man["validations"]["scannetpp_val"]) == 1
        assert len(man["validations"]["ue_test"]) == 5
        assert len(man["validations"]["dl3dv_dev"]) == 1
        assert man["wildrgbd_expanded"] == "not_enabled"
        assert set(man["wildrgbd_categories"]) == {"cake", "cellphone", "razor"}
        assert (root / "out_ok" / "lists" / "train_a6.txt").read_text().count("\n") == 10
        assert man["ue_identity"] and all(v is not None for v in man["ue_identity"].values())
        assert "audit" in man
        # negative: wrong expected count
        try:
            c2 = dict(fx["counts"]); c2["hypersim"] = (2, 1)
            run("out_bad_count", counts=c2)
            raise AssertionError("wrong count accepted")
        except ValueError:
            pass
        # negative: UE dev identity leaked into train list
        backup = fx["lists"]["ue_train"].read_text()
        fx["lists"]["ue_train"].write_text(str(fx["paths"]["ue_dev"]) + "\n")   # same count, dev identity
        try:
            run("out_ue_leak")
            raise AssertionError("UE dev leak accepted")
        except ValueError as exc:
            assert "UE" in str(exc), str(exc)
        finally:
            fx["lists"]["ue_train"].write_text(backup)
        # negative: missing depth file
        depth = fx["paths"]["hs_train"].parent / "frame.00000.npy"
        dbackup = depth.read_bytes(); depth.unlink()
        try:
            run("out_missing_depth")
            raise AssertionError("missing depth accepted")
        except Exception:
            pass
        finally:
            depth.write_bytes(dbackup)
        return {"manifest_ok": True, "source_counts": {k: len(v) for k, v in pools.items()},
                "wild_cats": sorted(man["wildrgbd_categories"]), "negatives_blocked": 3}
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 13. GPU preflight (parity + 3K Chamfer + DL soft weight + memory)
# ---------------------------------------------------------------------------

def _gpu_load(args):
    from omegaconf import OmegaConf
    repo = Path(args.repo).resolve()
    os.chdir(repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    cfg = OmegaConf.load(str(Path(args.cfg).resolve()))
    cfg.data.a6_manifest = str(Path(args.manifest).resolve())
    cfg.data.a6_mode = "on"
    cfg.training.num_workers = 0
    cfg.training.batch_size_per_gpu = [1]
    cfg.training.stop_steps = 1
    cfg.training.train_steps = 20000
    cfg.training.lpips_loss_weight = 0.0
    cfg.training.perceptual_loss_weight = 0.0
    cfg.training.a6_perceptual_weight = 0.0
    cfg.model.mvp_weights_path = str(Path(args.init).resolve())
    os.environ["HISI_B200_A6_CALIBRATE"] = "1"
    os.environ["HISI_B200_A6_PARITY"] = "0"
    reg = _load("_a6_gpu_reg", HERE / "156_register_a6_model.py")
    reg.register(str(repo), verbose=False)
    from src.commands.exp448_entry import A5TwoExpert, A6TwoExpert
    from src.datasets.dynamic_dataset import DynamicInputDataset
    from src.commands.train import build_input_target_dicts
    from a6_step_sampler import A6StepSampler, fixed_windows
    from torch.utils.data._utils.collate import default_collate
    return {"cfg": cfg, "A5": A5TwoExpert, "A6": A6TwoExpert, "DS": DynamicInputDataset,
            "build": build_input_target_dicts, "Sampler": A6StepSampler,
            "fixed": fixed_windows, "collate": default_collate}


def _grad_norm(loss: torch.Tensor, params: list[torch.nn.Parameter]) -> float:
    if not torch.is_tensor(loss) or not loss.requires_grad:
        return 0.0
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    tot = 0.0
    for g in gs:
        if g is not None:
            if not torch.isfinite(g).all():
                return float("nan")
            tot += float(g.detach().float().pow(2).sum().item())
    return math.sqrt(tot)


def gpu_preflight(a) -> tuple[dict[str, Any], int]:
    if not torch.cuda.is_available():
        return {"status": "skipped_no_cuda",
                "reason": "torch.cuda.is_available()=False：GPU 对拍/3K Chamfer 未验证，不得写成功标记"}, 3
    try:
        from gsplat.cuda import _wrapper as _gsplat_wrapper
        if getattr(_gsplat_wrapper, "_C", None) is None:
            return {"status": "skipped_no_gsplat_cuda",
                    "reason": "gsplat CUDA 扩展不可用（_C is None，缺 CUDA toolkit）："
                              "RGB/alpha/Chamfer 光栅化未验证，不得写成功标记"}, 3
    except Exception as exc:
        return {"status": "skipped_no_gsplat",
                "reason": f"gsplat 不可用: {type(exc).__name__}: {exc}"}, 3
    try:
        m = _gpu_load(a)
    except Exception as exc:
        return {"status": "failed", "stage": "load", "error": f"{type(exc).__name__}: {exc}"}, 1
    cfg, A5C, A6C, DS, build, Sampler, fixed, collate = (
        m["cfg"], m["A5"], m["A6"], m["DS"], m["build"], m["Sampler"], m["fixed"], m["collate"])
    device = torch.device("cuda")
    ds = DS(cfg)
    sampler = Sampler(ds, cfg, world_size=1, rank=0)
    wins = fixed(sampler)
    by_src: dict[str, Any] = {}
    for src, item in wins:
        by_src.setdefault(src, item)
    report: dict[str, Any] = {"status": "ok", "device": torch.cuda.get_device_name(0),
                              "mode": a.mode, "checks": {}}
    try:
        if a.mode in ("parity", "all"):
            src, (idx, bucket, seed) = wins[0]
            sample = ds[(idx, bucket, seed)]
            batch = collate([sample])
            inp, tgt = build(batch, device)
            a5 = A5C(cfg).to(device); a6 = A6C(cfg).to(device)
            if a5.load_ckpt(str(Path(a.init).resolve())) != 0:
                raise RuntimeError("A5 init load failed")
            if a6.load_ckpt(str(Path(a.init).resolve())) != 0:
                raise RuntimeError("A6 init load failed")
            import copy
            ema5 = copy.deepcopy(a5); ema6 = copy.deepcopy(a6)
            sd_a5 = {k: v.detach().clone() for k, v in a5.state_dict().items()}
            sd_a6 = {k: v.detach().clone() for k, v in a6.state_dict().items()}
            assert set(sd_a5) == set(sd_a6), "A5/A6 state_dict key mismatch"
            max_w = max(float((sd_a5[k].float() - sd_a6[k].float()).abs().max()) for k in sd_a5)
            max_e = max(float((ema5.state_dict()[k].float() - ema6.state_dict()[k].float()).abs().max())
                        for k in sd_a5)
            assert max_w == 0.0 and max_e == 0.0, (max_w, max_e)
            # optimizer / scheduler reset state
            opt = torch.optim.AdamW(a6.parameters(), lr=cfg.training.lr, betas=(cfg.training.beta1, cfg.training.beta2))
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
            assert len(opt.state) == 0 and int(sch.last_epoch) in (0, -1)
            a5.train(); a6.train()
            with torch.no_grad():
                out5 = a5(inp, tgt)
                out6 = a6(inp, tgt)
            r5, r6 = out5.render, out6.render
            assert r5.shape == r6.shape, (r5.shape, r6.shape)
            rgb_diff = float((r5 - r6).abs().max().item())
            # gaussians / alpha / expected depth via the real appearance expert
            g5, c5, _ = A6.A4.a4_forward(a5, inp, tgt, amp=False, return_features=False, train_modes=False)
            g6, c6, _ = A6.A4.a4_forward(a6, inp, tgt, amp=False, return_features=False, train_modes=False)
            field_diff = {}
            for k in ("xyz", "feature", "scale", "rotation", "opacity"):
                field_diff[k] = float((getattr(g5, k).float() - getattr(g6, k).float()).abs().max().item())
            h, w = int(a6.height), int(a6.width)
            ed5, al5, _ = A6.A4.rasterize_depth_or_z(g5, c5.pred_t_c2w, c5.pred_t_fxfycxcy, h, w,
                                                     float(a6.near_plane), float(a6.far_plane),
                                                     int(a6.opacity_degree), mode="ray", return_meta=False)
            ed6, al6, _ = A6.A4.rasterize_depth_or_z(g6, c6.pred_t_c2w, c6.pred_t_fxfycxcy, h, w,
                                                     float(a6.near_plane), float(a6.far_plane),
                                                     int(a6.opacity_degree), mode="ray", return_meta=False)
            alpha_diff = float((al5 - al6).abs().max().item())
            depth_diff = float(((ed5 - ed6).abs() * (al5 > 1e-4)).max().item()) if bool((al5 > 1e-4).any()) else 0.0
            if max(rgb_diff, alpha_diff, depth_diff, max(field_diff.values())) > 1e-5:
                raise AssertionError(f"A5/A6 parity exceeded: rgb={rgb_diff} alpha={alpha_diff} "
                                     f"depth={depth_diff} fields={field_diff}")
            report["checks"]["parity"] = {
                "source": src, "rgb_max_abs": rgb_diff, "alpha_max_abs": alpha_diff,
                "expected_depth_max_abs": depth_diff, "field_max_abs": field_diff,
                "weight_max_abs": max_w, "ema_max_abs": max_e, "optimizer_reset": True}
            del a5, a6, ema5, ema6, out5, out6, g5, g6
            torch.cuda.empty_cache()

        if a.mode in ("chamfer", "all"):
            a6 = A6C(cfg).to(device)
            if a6.load_ckpt(str(Path(a.init).resolve())) != 0:
                raise RuntimeError("A6 init load failed")
            a6.train()
            gauss_params = [p for n, p in a6.named_parameters() if "gaussian_decoder." in n and p.requires_grad]
            dpt_params = [p for n, p in a6.named_parameters() if "dpt_head." in n and p.requires_grad]
            if not gauss_params or not dpt_params:
                raise AssertionError("missing gaussian_decoder./dpt_head. params")
            per_src = {}
            for src in ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv"):
                idx, bucket, seed = by_src[src]
                sample = ds[(idx, bucket, seed)]
                batch = collate([sample])
                inp, tgt = build(batch, device)
                a6.zero_grad(set_to_none=True)
                a6.set_training_step(3000)
                t0 = time.time()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=bool(cfg.training.get("use_amp", True))):
                    _ = a6(inp, tgt)
                dt = time.time() - t0
                raw = dict(a6._a6_last_raw)
                stats = dict(a6._a6_last_stats)
                rec = {"seconds": dt, "stats": {k: stats.get(k) for k in (
                    "source", "chamfer_ramp", "chamfer_views", "chamfer_gt_points",
                    "chamfer_pred_points", "n_input_valid", "n_target_valid",
                    "vis_multi_frac", "vis_single_frac", "vis_occluded_frac",
                    "vis_unknown_frac", "bg_frac", "coverage", "dl_soft_mean")}}
                if src != "dl3dv":
                    g_pg = _grad_norm(raw.get("chamfer_p_to_gt"), gauss_params)
                    g_gp = _grad_norm(raw.get("chamfer_gt_to_p"), gauss_params)
                    g_in = _grad_norm(raw.get("input_distance"), gauss_params)
                    g_dp = _grad_norm(raw.get("target_depth"), gauss_params)
                    d_pg = _grad_norm(raw.get("chamfer_p_to_gt"), dpt_params)
                    d_gp = _grad_norm(raw.get("chamfer_gt_to_p"), dpt_params)
                    rec.update({"grad_gauss": {"chamfer_p_to_gt": g_pg, "chamfer_gt_to_p": g_gp,
                                               "input_distance": g_in, "target_depth": g_dp},
                                "grad_dpt": {"chamfer_p_to_gt": d_pg, "chamfer_gt_to_p": d_gp}})
                    if not (all(math.isfinite(v) for v in (g_pg, g_gp, g_in, g_dp, d_pg, d_gp))):
                        raise AssertionError(f"{src}: non-finite gradient {rec}")
                    if not (g_pg > 0 or g_gp > 0):
                        raise AssertionError(f"{src}: 3K Chamfer gradient is zero: {rec}")
                else:
                    g_rgb = _grad_norm(raw.get("rgb"), gauss_params)
                    soft = stats.get("dl_soft_mean")
                    rec["grad_gauss_rgb"] = g_rgb
                    rec["dl_soft_mean"] = soft
                    if not (math.isfinite(g_rgb) and g_rgb > 0):
                        raise AssertionError(f"dl3dv RGB gradient zero: {rec}")
                    if soft is None or not (0.2 - 1e-4 <= float(soft) <= 1.0 + 1e-4):
                        raise AssertionError(f"dl3dv soft weight out of range: {soft}")
                    if float((raw.get("chamfer_p_to_gt") or torch.zeros(())).detach().abs().item()) > 0:
                        raise AssertionError("dl3dv must not have Chamfer loss")
                per_src[src] = rec
                del raw, stats, inp, tgt, batch, sample
                a6.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            report["checks"]["chamfer_3k"] = per_src
            report["checks"]["peak_memory_gib"] = torch.cuda.max_memory_allocated() / float(2 ** 30)
            del a6
            torch.cuda.empty_cache()
        return report, 0
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report, 1


# ---------------------------------------------------------------------------
# 14. Runner
# ---------------------------------------------------------------------------

def run_local_tests() -> tuple[dict[str, Any], list[str]]:
    tests = [
        ("source_contract", test_source_contract),
        ("context_novel_selection", test_context_novel_selection),
        ("visibility_geometry", test_visibility_geometry),
        ("coverage_dl_bg", test_coverage_dl_bg),
        ("mask_contract", test_mask_contract),
        ("sampler_ddp_resume", test_sampler_ddp_resume),
        ("runtime_helpers", test_runtime_helpers),
        ("eval_helpers", test_eval_helpers),
        ("repo_patch", test_repo_patch),
        ("checkpoint_roundtrip", test_checkpoint_roundtrip),
        ("snapshot_imports", test_snapshot_imports),
        ("real_dataloader", test_real_dataloader),
        ("prepare_157", test_prepare_157),
    ]
    report: dict[str, Any] = {}
    failed: list[str] = []
    for name, fn in tests:
        t0 = time.time()
        try:
            res = fn()
            report[name] = {"status": "ok", "seconds": round(time.time() - t0, 2), "detail": res}
            print(f"  ✅ {name} ({report[name]['seconds']}s)", flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            report[name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            failed.append(name)
            print(f"  ❌ {name}: {type(exc).__name__}: {exc}", flush=True)
    # compile + shell syntax
    compiled = []
    compile_list = [HERE / f"{f}.py" for f in SNAPSHOT_FILES]
    for fn in compile_list:
        if not fn.is_file():
            continue
        r = subprocess.run([sys.executable, "-m", "py_compile", str(fn)], capture_output=True, text=True)
        if r.returncode != 0:
            failed.append(f"py_compile:{fn.name}")
            report.setdefault("py_compile", {})[fn.name] = r.stderr[-400:]
        else:
            compiled.append(fn.name)
    report["py_compile"] = {"status": "ok" if not any(f.startswith("py_compile:") for f in failed) else "failed",
                            "files": len(compiled)}
    sh = HERE.parent / "dubai_h100" / "30_e6_2_a6.sh"
    if sh.is_file():
        r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        report["bash_n"] = {"status": "ok" if r.returncode == 0 else "failed", "stderr": r.stderr[-400:]}
        if r.returncode != 0:
            failed.append("bash_n:30_e6_2_a6.sh")
    return report, failed


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A6 本地自测 / GPU 预检")
    ap.add_argument("--suite", choices=("local", "gpu-preflight"), default="local")
    ap.add_argument("--out", default="")
    ap.add_argument("--repo", default="")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--init", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--mode", choices=("parity", "chamfer", "all"), default="all")
    ap.add_argument("--cuda-gsplat", action="store_true")
    a = ap.parse_args()
    if a.suite == "gpu-preflight":
        for k in ("repo", "cfg", "init", "manifest"):
            if not getattr(a, k):
                raise SystemExit(f"❌ gpu-preflight 缺 --{k}")
        report, rc = gpu_preflight(a)
        if a.out:
            p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"format": "E6-2-A6-gpu-preflight-v2", "status": report.get("status"),
                                     "tests": report}, ensure_ascii=False, indent=2, default=str) + "\n",
                         encoding="utf-8", newline="\n")
        if rc == 0:
            print(f"🎉 159 A6 GPU 预检通过: status={report.get('status')}")
        elif report.get("status") == "skipped_no_cuda":
            print("⚠️ 159 A6 GPU 预检未验证：无 CUDA（status=skipped_no_cuda）")
        else:
            print(f"❌ 159 A6 GPU 预检失败: {report.get('error')}")
        return rc
    report, failed = run_local_tests()
    if a.out:
        p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"format": "E6-2-A6-local-check-v2",
                                 "status": "ok" if not failed else "failed",
                                 "failed": failed, "tests": report},
                                ensure_ascii=False, indent=2, default=str) + "\n",
                     encoding="utf-8", newline="\n")
    if failed:
        print(f"❌ 159 A6 本地自测失败: {failed}")
        return 1
    print("🎉 159 A6 本地自测全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

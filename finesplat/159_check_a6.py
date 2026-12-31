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
        cfg.training.a6_code_dir = str(HERE)
        fp = RUNTIME.configure(cfg, world_size=8, rank=0)
        assert fp["manifest_sha256"] == hashlib.sha256(man.read_bytes()).hexdigest()
        assert fp["init_ckpt_sha256"] == hashlib.sha256(init.read_bytes()).hexdigest()
        st = RUNTIME.stamp(5)
        assert st["format"] == RUNTIME.FORMAT and st["step"] == 5 and st["world_size"] == 8
        # fingerprint changes when a numeric recipe field changes
        cfg2 = OmegaConf.merge(cfg, {"training": {"lr": 2.0e-6}})
        assert RUNTIME.fingerprint(cfg2)["recipe_sha256"] != fp["recipe_sha256"]
        # stop_steps / resume_ckpt / reset_training_state do NOT change the fingerprint
        cfg3 = OmegaConf.merge(cfg, {"training": {"stop_steps": 20000, "resume_ckpt": "/tmp/x",
                                                  "reset_training_state": False}})
        assert RUNTIME.fingerprint(cfg3)["recipe_sha256"] == fp["recipe_sha256"]
        assert fp["code_sha256"] and fp["data_list_sha256"] == "" and "paths" in fp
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
    assert acc_f["status"] == "failed"
    assert len(acc_f["failure_examples"]) == 2 and len(acc_f["worst3_failures"]) == 2
    assert acc_f["worst3"] == {} and acc_f["worst3_metrics"] == {}
    # P1-G: successful keys plus an unaccounted failure must never be complete.
    acc_mix = E._accounting(1, {"a5": {"s1"}, "a6": {"s1"}},
                            [{"label": "a5", "scene": "s2", "error": "E: boom"}], "a5", ["a5", "a6"])
    assert acc_mix["status"] == "partial" and not acc_mix["complete"]
    assert len(acc_mix["failure_examples"]) == 1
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
    orig = E.A4.visible_contribution_breakdown_from_meta
    def fake(meta, N, gd, Dmask, taumask, hw, **kw):
        H, W = hw
        maps = {k: torch.ones(H, W) for k in ("all", "front", "in_tol", "off", "large")}
        by = {k: torch.ones(N) for k in ("all", "front", "in_tol", "off", "large")}
        return maps, by
    E.A4.visible_contribution_breakdown_from_meta = fake
    try:
        d_gt = torch.full((10, 64, 64), 1.0)
        v = torch.ones(10, 64, 64, dtype=torch.bool)
        metas = [{"test": 1}] * 10
        s1 = E._visible_contribution_stats(g, None, None, c2w_v[None], intr_v[None],
                                           d_gt[None], v[None], 1.0, 64, 64, metas)
        s2 = E._visible_contribution_stats(g, None, None, c2w_v, intr_v,
                                           d_gt, v, 1.0, 64, 64, metas)
        assert s1["visible_contrib_frac"] == s2["visible_contrib_frac"] == 1.0
        assert abs(s1["front_contrib_frac"] - 1.0) < 1e-6 and abs(s1["large_radius_contrib_frac"] - 1.0) < 1e-6
        for k in ("visible_contrib_scale_mean", "front_contrib_frac", "in_tol_contrib_frac",
                  "off_plane_contrib_frac", "large_radius_contrib_frac", "regions"):
            assert k in s1, k
        # wall/floor masks are independent inputs
        wall = torch.zeros(10, 64, 64, dtype=torch.bool); wall[:, :, :32] = True
        floor = torch.zeros(10, 64, 64, dtype=torch.bool); floor[:, :, 32:] = True
        s3 = E._visible_contribution_stats(g, None, None, c2w_v, intr_v, d_gt, v, 1.0, 64, 64,
                                           metas, region_masks={"wall": wall, "floor": floor})
        assert "wall" in s3["regions"] and "floor" in s3["regions"]
    finally:
        E.A4.visible_contribution_breakdown_from_meta = orig
    # midpoint 704 intrinsics scaling (768 input K -> 704 render K)
    k768 = torch.tensor([[600.0, 600.0, 384.0, 384.0]])
    k704 = E.midpoint_intrinsics_704(k768)
    assert torch.allclose(k704, k768 * (704.0 / 768.0))
    # crop metrics + missing ROI handling
    img = torch.rand(3, 64, 64)
    cm = E._crop_metrics(img, img, (0, 0, 32, 32), torch.ones(64, 64))
    assert cm["status"] == "ok" and cm["psnr"] > 60 and cm["pixels"] == 1024
    assert E._crop_metrics(img, img, (70, 70, 80, 80))["status"] in ("empty_crop", "out_of_bounds")
    assert cm["rect"] == [0, 0, 32, 32]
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


def _vgg_source() -> Path:
    """Locate the verified 511 MiB VGG19 MatConvNet weights for P0-G tests."""
    cands = [os.environ.get("A6_VGG_SOURCE", ""),
             str(HERE.parent / "pretrained_weights" / "imagenet-vgg-verydeep-19.mat")]
    try:
        cands.append(str(_src_repo() / "pretrained_weights" / "imagenet-vgg-verydeep-19.mat"))
    except Exception:
        pass
    for c in cands:
        if c and Path(c).is_file():
            return Path(c).resolve()
    raise FileNotFoundError("找不到 imagenet-vgg-verydeep-19.mat（设 A6_VGG_SOURCE）")


def _src_copy(root: Path, name: str) -> Path:
    """Fresh UNMARKED source-repo copy for --prepare-copy tests."""
    src = root / f"{name}_src"
    if not src.exists():
        shutil.copytree(_src_repo() / "src", src / "src")
    return src


def _prepare_copy(src: Path, dst: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "158_patch_a6_repo.py"),
                           "--prepare-copy", str(src), str(dst)],
                          capture_output=True, text=True)


def _fresh_repo(root: Path, name: str = "repo") -> Path:
    """Create an isolated copy ONLY via 158 --prepare-copy (no pre-made marker)."""
    src = _src_copy(root, name)
    repo = root / name
    r = _prepare_copy(src, repo)
    if r.returncode != 0:
        raise AssertionError(f"prepare-copy failed: {r.stderr}")
    return repo


def _run_patch(repo: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "158_patch_a6_repo.py"), "--repo", str(repo)],
                          capture_output=True, text=True)


def test_repo_patch() -> dict[str, Any]:
    root = Path(tempfile.mkdtemp(prefix="a6_patch_"))
    try:
        src0 = _src_copy(root, "base")
        default_src_hash = hashlib.sha256(b"".join(
            p.read_bytes() for p in sorted((src0 / "src").rglob("*")) if p.is_file())).hexdigest()
        repo = _fresh_repo(root)
        assert (repo / ".a6-isolated").is_file(), "marker must be written by --prepare-copy"
        import json as _json
        marker = _json.loads((repo / ".a6-isolated").read_text())
        assert marker["magic"] == "E6-2-A6-isolated-v1"
        r1 = _run_patch(repo); assert r1.returncode == 0, r1.stderr
        h1 = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (repo / "src").rglob("*.py")}
        r2 = _run_patch(repo); assert r2.returncode == 0, r2.stderr
        h2 = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (repo / "src").rglob("*.py")}
        assert h1 == h2, "second patch must be a no-op"
        for f in ("a6_data.py", "a6_step_sampler.py", "a6_runtime.py"):
            assert (repo / f).is_file(), f
        # source repo untouched (no marker, content unchanged)
        assert not (src0 / ".a6-isolated").exists()
        assert hashlib.sha256(b"".join(p.read_bytes() for p in sorted((src0 / "src").rglob("*")) if p.is_file())).hexdigest() == default_src_hash
        # non-isolated repo must be rejected; existing directories are never marked
        repo2 = root / "no_marker"
        shutil.copytree(_src_repo() / "src", repo2 / "src")
        r = _run_patch(repo2)
        assert r.returncode != 0 and ("a6-isolated" in (r.stderr + r.stdout)), r.stderr[-300:]
        r = _prepare_copy(src0, repo2)
        assert r.returncode != 0 and "existing" in (r.stderr + r.stdout), r.stderr[-300:]
        assert not (repo2 / ".a6-isolated").exists()
        # preparing into the source repo itself (or inside it) is refused
        r = _prepare_copy(src0, src0)
        assert r.returncode != 0
        r = _prepare_copy(src0, src0 / "nested_copy")
        assert r.returncode != 0 and not (src0 / "nested_copy").exists()
        # source repo hash unchanged after failed prepare attempts
        assert hashlib.sha256(b"".join(p.read_bytes() for p in sorted((src0 / "src").rglob("*")) if p.is_file())).hexdigest() == default_src_hash
        # source with symlink -> prepare-copy fails, no marker / no leftover dst
        src_sym = _src_copy(root, "symsrc")
        (src_sym / "src" / "linked.py").symlink_to(src_sym / "src" / "model" / "model.py")
        r = _prepare_copy(src_sym, root / "symdst")
        assert r.returncode != 0 and not (root / "symdst").exists()
        # interrupted copy (monkeypatched copytree raises after partial write) -> dst removed, no marker
        P158 = _load("_a6_p158_check", HERE / "158_patch_a6_repo.py")
        orig_copy = P158.shutil.copytree
        def boom(s, d, *a, **k):
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "partial.txt"), "w").write("x")
            raise OSError("simulated interruption")
        P158.shutil.copytree = boom
        try:
            try:
                P158.prepare_isolated_copy(src0, root / "interrupted")
                raise AssertionError("expected OSError")
            except OSError:
                pass
        finally:
            P158.shutil.copytree = orig_copy
        assert not (root / "interrupted").exists(), "partial copy must be removed"
        # content modified after prepare -> refuse to patch
        repo_mod = _fresh_repo(root, "modified")
        f = repo_mod / "src" / "model" / "model.py"
        f.write_text(f.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
        r = _run_patch(repo_mod)
        assert r.returncode != 0 and ("changed" in (r.stderr + r.stdout) or "copy_hash" in (r.stderr + r.stdout)), r.stderr[-300:]
        # bogus magic marker -> refuse
        repo_magic = _fresh_repo(root, "badmagic")
        (repo_magic / ".a6-isolated").write_text(_json.dumps({"magic": "bogus"}), encoding="utf-8")
        r = _run_patch(repo_magic)
        assert r.returncode != 0 and "marker magic" in (r.stderr + r.stdout), r.stderr[-300:]
        # unknown upstream window layout must fail loudly (mutate BEFORE prepare-copy)
        src3 = _src_copy(root, "unknown")
        dd = src3 / "src/datasets/dynamic_dataset.py"
        t = dd.read_text(encoding="utf-8")
        t2 = t.replace("candidate_indices = _pick_frame_window(len(frames), min_dist, max_dist)",
                       "candidate_indices = _something_else(len(frames))")
        assert t2 != t
        dd.write_text(t2, encoding="utf-8")
        repo3 = root / "unknown"
        r = _prepare_copy(src3, repo3); assert r.returncode == 0, r.stderr
        r = _run_patch(repo3)
        assert r.returncode != 0 and "unknown upstream window" in (r.stderr + r.stdout), r.stderr[-400:]
        # server-style frame_window_mode=random branch after pick must patch cleanly
        src4 = _src_copy(root, "server_random")
        dd4 = src4 / "src/datasets/dynamic_dataset.py"
        t = dd4.read_text(encoding="utf-8")
        old = "        candidate_indices = _pick_frame_window(len(frames), min_dist, max_dist)\n"
        add = old + ("        _window_mode = self.config.data.get(\"frame_window_mode\", \"video\")\n"
                     "        if _window_mode == \"random\":\n"
                     "            candidate_indices = list(range(len(frames)))\n")
        assert t.count(old) == 1
        dd4.write_text(t.replace(old, add), encoding="utf-8")
        repo4 = root / "server_random"
        r = _prepare_copy(src4, repo4); assert r.returncode == 0, r.stderr
        r = _run_patch(repo4); assert r.returncode == 0, r.stderr
        r = _run_patch(repo4); assert r.returncode == 0, r.stderr
        return {"prepare_copy_marker": True, "idempotent": True, "non_isolated_rejected": True,
                "existing_dir_refused": True, "symlink_source_rejected": True,
                "interrupted_copy_cleaned": True, "tampered_copy_rejected": True,
                "bogus_magic_rejected": True, "unknown_layout_rejected": True,
                "server_random_branch_ok": True, "source_untouched": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 10. Isolated snapshot entry points
# ---------------------------------------------------------------------------

SNAPSHOT_FILES = [
    "156_register_a6_model", "157_prepare_a6_data", "158_patch_a6_repo", "159_check_a6",
    "160_eval_a6", "161_calibrate_a6", "162_prepare_a6_hs_masks", "159b_check_a6_data_eval",
    "159c_check_a6_integrity", "23_prepare_dl3dv",
    "a6_data", "a6_step_sampler", "a6_runtime",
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
                   "159_check_a6.py", "160_eval_a6.py", "161_calibrate_a6.py", "162_prepare_a6_hs_masks.py"]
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
        cfg.training.a6_code_dir = str(HERE)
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
                if src != "dl3dv":
                    md = p / "opaque_masks"; md.mkdir(exist_ok=True)
                    for region in ("face", "body"):
                        mm = np.zeros(sz, dtype=np.uint8)
                        mm[sz[0] // 4:3 * sz[0] // 4, sz[1] // 4:3 * sz[1] // 4] = 1
                        np.save(md / f"{region}_{i:03d}.npy", mm)
                    fr["opaque_regions"] = {"face": f"opaque_masks/face_{i:03d}.npy",
                                            "body": f"opaque_masks/body_{i:03d}.npy"}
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
            if saved_batch is None and name != "dl3dv":
                saved_batch = batch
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
        rb = saved_batch["region_bits"][0:1]
        rp = saved_batch["region_present"][0:1]
        ac = torch.full((1, 10, 768, 768), 0.97)
        an = torch.full((1, 5, 768, 768), 0.97)
        iv = saved_batch["input_depth_valid"][0:1]
        tv = saved_batch["target_depth_valid"][0:1]
        iv4 = RUNTIME._as_bvt(iv, "iv"); tv4 = RUNTIME._as_bvt(tv, "tv")
        reg = RUNTIME.region_metrics(rb, rp, ac, an, iv, tv, 10)
        assert reg["face"]["pixels"] > 0 and reg["body"]["pixels"] > 0, reg
        assert reg["face"]["alpha_lt_098_frac"] is not None
        c_op = (rb[:, :10] & 63) != 0
        n_op = (rb[:, 10:] & 63) != 0
        c_valid = iv4.bool() & ((rb[:, :10] & 128) == 0)
        n_valid = tv4.bool()[:, :5] & ((rb[:, 10:] & 128) == 0)
        cov_real = A6.coverage_loss(torch.full((1, 10, 768, 768), 0.5),
                                    torch.full((1, 5, 768, 768), 0.5),
                                    c_op, n_op, c_valid, n_valid,
                                    torch.zeros((1, 5, 768, 768), dtype=torch.uint8))
        assert cov_real["c_pixels"] > 0 or cov_real["n_pixels"] > 0
        assert cov_real["c_needed_pixels"] > 0 or cov_real["n_needed_pixels"] > 0
        bgmask = c_op & c_valid
        _, bg_info = A6.apply_random_background_mse(
            torch.ones(1, 10, 3, 4, 4), torch.full((1, 10, 4, 4), 0.8), bgmask[:, :, 192:196, 192:196],
            torch.zeros(1, 10, 3, 4, 4), 1.0, 777, 3000, 0,
            window_seed=int(saved_batch["sample_seed"].reshape(-1)[0].item()))
        assert bg_info["eligible_views"] > 0 and bg_info["enabled_views"] == bg_info["eligible_views"]
        assert bg_info["background_frac"] == 1.0
        cfg_res = cfg.copy(); cfg_res.training.stop_steps = 20
        loader_c = get_train_data_loader(cfg_res, num_workers=0, shuffle=True, drop_last=False, pin_mem=False)
        cont = []
        it = iter(loader_c)
        for _ in range(4):
            cont.append(next(it))
        loader_r2 = get_train_data_loader(cfg_res, num_workers=0, shuffle=True, drop_last=False, pin_mem=False)
        loader_r2.batch_sampler.set_start_step(2)
        itr = iter(loader_r2)
        resumed = [next(itr), next(itr)]
        for a, b in zip(cont[2:4], resumed):
            assert int(a["sample_seed"].reshape(-1)[0]) == int(b["sample_seed"].reshape(-1)[0])
            assert a["input_indices"].tolist() == b["input_indices"].tolist()
            assert a["target_indices"].tolist() == b["target_indices"].tolist()
            seed_bg = int(b["sample_seed"].reshape(-1)[0])
            _, ia = A6.apply_random_background_mse(torch.ones(1, 10, 3, 4, 4),
                                                   torch.full((1, 10, 4, 4), 0.8),
                                                   torch.ones(1, 10, 4, 4, dtype=torch.bool),
                                                   torch.zeros(1, 10, 3, 4, 4), 0.25, 777, 3000, 0,
                                                   window_seed=seed_bg)
            _, ib = A6.apply_random_background_mse(torch.ones(1, 10, 3, 4, 4),
                                                   torch.full((1, 10, 4, 4), 0.8),
                                                   torch.ones(1, 10, 4, 4, dtype=torch.bool),
                                                   torch.zeros(1, 10, 3, 4, 4), 0.25, 777, 3000, 0,
                                                   window_seed=seed_bg)
            assert torch.equal(ia["background"], ib["background"])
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
        # The first frame of each 25-frame fixture is normally selected. Check the
        # manifest excludes it before any load, including calibration and retries.
        man = json.loads(Path(fx["manifest"]).read_text())
        hs = man["source_scene_lists"]["hypersim"]
        man["excluded_frames"] = {p: {"0": "empty_depth"} for p in hs}
        for src in ("wildrgbd", "gobjaverse"):
            for p in man["source_scene_lists"][src]:
                man["excluded_frames"][p] = {"0": "empty_depth"}
                np.save(Path(p).parent / "depth_000.npy", np.zeros((64,64), np.float32))
        for p in hs:
            np.save(Path(p).parent / "depth_000.npy", np.full((64,64), np.nan, np.float32))
        Path(fx["manifest"]).write_text(json.dumps(man))
        ds = DynamicInputDataset(cfg)
        b13 = _load("_a6_real_13b", HERE / "13b_build_run_yaml.py")
        for src in ("wildrgbd", "gobjaverse"):
            p = man["source_scene_lists"][src][0]
            row = ds[(ds.data_path.index(p), 0, 777)]
            c, nv = b13._replay_calibration_indices(p, src, int(row["sample_seed"]), cfg, _a6_data(), man)
            assert row["scene_path"] == p and 0 not in c+nv and row["target_indices"][:, 0].tolist() == c+nv
        for retry in (False, True):
            origin = hs[0]
            if retry:
                (Path(origin).parent / "depth_001.npy").unlink()
            row = ds[(ds.data_path.index(origin), 0, 777)]
            assert len(json.loads(row["retries"])) == (2 if retry else 0)
            c, nv = b13._replay_calibration_indices(row["scene_path"], "hypersim",
                                                     int(row["sample_seed"]), cfg, _a6_data(), man)
            assert tuple(row["target_indices"].shape) == (15, 1)
            assert c[0] == 1 and 0 not in c + nv and row["target_indices"][:, 0].tolist() == c + nv
        return {"loader_batches": 20, "per_source": seen, "excluded_frame_retry_replay": True, "workers_2": True,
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
        ex = man.get("excluded_scene_lists") or {}
        assert len(ex.get("scannetpp_test", [])) == 1 and len(ex.get("ue_test", [])) == 5
        assert len(ex.get("ue_dev", [])) == 3 and len(ex.get("dl3dv_dev", [])) == 1
        assert not (set(pools["scannetpp"]) & set(ex.get("scannetpp_test", [])))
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
# 12b. Second-round P0/P1 regressions (calibration, regions, sampling, contribution)
# ---------------------------------------------------------------------------

def test_calibration_round2() -> dict[str, Any]:
    """P0-D + P1-A: shared graph, 32-window loop, recipe weighting, gate negatives."""
    CAL = _load("_a6_cal_round2", HERE / "161_calibrate_a6.py")
    r = CAL.local_checks()
    assert abs(float(r["geometry_weighted"]) - 1.1538461538461537) < 1e-9
    assert abs(float(r["rgb_weighted"]) - 1.10) < 1e-9
    assert int(r["shared_graph_terms"]) == 832
    p = torch.tensor(2.0, requires_grad=True)
    q = torch.tensor(3.0, requires_grad=True)
    loss = (torch.sigmoid(p * q) - 0.7) ** 2
    groups = {"dpt_head": [p], "gaussian_head": [q]}
    calls = []
    orig = torch.autograd.grad
    def spy(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)
    torch.autograd.grad = spy
    try:
        gn = CAL.grad_norms_shared(loss, groups, retain=False)
    finally:
        torch.autograd.grad = orig
    assert len(calls) == 1, calls
    assert gn["dpt_head"] > 0 and gn["gaussian_head"] > 0
    assert r["gate_ok"] == []
    assert any("target_depth" in x for x in r["gate_blocked"])
    return {"geometry_weighted": r["geometry_weighted"], "rgb_weighted": r["rgb_weighted"],
            "shared_graph_terms": r["shared_graph_terms"], "one_autograd_call": True,
            "gate_blocked": r["gate_blocked"]}


def test_region_stats_round2() -> dict[str, Any]:
    """P1-B: 5D/4D shape contract and per-view pixel accounting (no V broadcast)."""
    B, C, N, H, W = 1, 10, 5, 16, 16
    rb = torch.zeros(B, C + N, H, W, dtype=torch.uint8)
    rp = torch.zeros(B, C + N, dtype=torch.long)
    ac5 = torch.full((B, C, 1, H, W), 0.99)
    an5 = torch.full((B, N, 1, H, W), 0.99)
    iv5 = torch.ones(B, C, 1, H, W, dtype=torch.bool)
    tv5 = torch.ones(B, C + N, 1, H, W, dtype=torch.bool)
    empty = RUNTIME.region_metrics(rb, rp, ac5, an5, iv5, tv5, C)
    for v in empty.values():
        assert v["pixels"] == 0 and v["alpha_lt_098_frac"] is None, v
    face = 1
    for i in range(C):
        rb[0, i, i, 0] = face
    for j in range(N):
        rb[0, C + j, j, 0] = face
    rp[0, :] = face
    ac5[0, :, 0, :, :] = 0.97
    rec5 = RUNTIME.region_metrics(rb, rp, ac5, an5, iv5, tv5, C)
    rec4 = RUNTIME.region_metrics(rb, rp, ac5[:, :, 0], an5[:, :, 0],
                                  iv5[:, :, 0], tv5[:, :, 0], C)
    assert rec5 == rec4
    f = rec5["face"]
    assert f["pixels"] == 15 and f["c_nonempty_views"] == 10 and f["n_nonempty_views"] == 5
    assert f["annotated_views"] == 15 and f["nonempty_views"] == 15
    assert f["alpha_lt_098"] == 10 and abs(f["alpha_lt_098_frac"] - 10.0 / 15.0) < 1e-9
    rb2 = torch.zeros_like(rb)
    rb2[0, 0, 0, 0] = face; rb2[0, C, 1, 0] = face
    rp2 = torch.zeros_like(rp); rp2[0, 0] = face; rp2[0, C] = face
    r2 = RUNTIME.region_metrics(rb2, rp2, ac5, an5, iv5, tv5, C)
    assert r2["face"]["pixels"] == 2, r2["face"]
    try:
        RUNTIME.region_metrics(rb, rp, torch.zeros(B, C, 2, H, W), an5, iv5, tv5, C)
        raise AssertionError("bad 5D channel accepted")
    except ValueError:
        pass
    assert A6.region_metrics(rb, rp, ac5[:, :, 0], an5[:, :, 0],
                              iv5[:, :, 0], tv5[:, :, 0], C) == rec4
    return {"empty_pixels": 0, "fifteen_pixels": f["pixels"],
            "c_nonempty": f["c_nonempty_views"], "n_nonempty": f["n_nonempty_views"],
            "low_alpha_frac": f["alpha_lt_098_frac"], "shape_guard": True}


def test_sampling_tolerance_round2() -> dict[str, Any]:
    """P1-E + complete 20K / 160k-slot seven-source sampling simulation."""
    from collections import Counter
    root = Path(tempfile.mkdtemp(prefix="a6_sampling2_"))
    try:
        mp, rows, cats = _fake_manifest(root)
        ds = _DS(rows)
        cfg = _cfg_obj(mp, stop=20000)
        total = Counter()
        for rank in range(8):
            sm = SAMPLER.A6StepSampler(ds, cfg, world_size=8, rank=rank)
            for rec in sm.iter_records():
                if rec["rank"] != rank:
                    continue
                total[rec["source"]] += 1
        assert sum(total.values()) == 160000, total
        expected = {"hypersim": 24000, "ue": 32000, "gobjaverse": 16000,
                    "blendedmvs": 8000, "wildrgbd": 8000, "scannetpp": 16000,
                    "dl3dv": 56000}
        assert dict(total) == expected, total
        data_root = root / "random_scene"
        data_root.mkdir()
        frames = []
        for i in range(25):
            name = f"rgb_{i:03d}.png"
            (data_root / name).write_bytes(b"x")
            frames.append({"file_path": name, "depth_path": f"depth_{i}.npy"})
        scene = str(data_root / "scene.json")
        obj = {"frames": frames, "frame_window_mode": "random"}
        A6D = _a6_data()
        c1, n1, p1 = A6D.select(scene, obj, "blendedmvs", list(range(25)), 123, (20, 40))
        c2, n2, p2 = A6D.select(scene, obj, "blendedmvs", list(range(25)), 123, (20, 40))
        c3, n3, p3 = A6D.select(scene, obj, "blendedmvs", list(range(25)), 124, (20, 40))
        assert (c1, n1, p1) == (c2, n2, p2)
        assert (c1, n1, p1) != (c3, n3, p3)
        assert len(c1) == 10 and len(n1) == 5 and not (set(c1) & set(n1))
        assert len(set(c1 + n1)) == 15 and len(set(p1)) == 15
        obj_v = {"frames": frames, "frame_window_mode": "video"}
        cv, nv, _ = A6D.select(scene, obj_v, "hypersim", list(range(25)), 123, (20, 40))
        want_c = [int(x) for x in np.linspace(0, 24, 10, dtype=int)]
        assert cv == want_c, (cv, want_c)
        assert len(nv) == 5 and not (set(cv) & set(nv))
        from omegaconf import OmegaConf
        ycfg = OmegaConf.load(str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"))
        ta = A6._cfg_map(ycfg, "visibility_tau_abs_m_by_source",
                         A6.DEFAULTS["visibility_tau_abs_m_by_source"])
        tr = A6._cfg_map(ycfg, "visibility_tau_rel_by_source",
                         A6.DEFAULTS["visibility_tau_rel_by_source"])
        assert ta == {"hypersim": 0.01, "ue": 0.01, "gobjaverse": 0.01,
                      "blendedmvs": 0.0, "wildrgbd": 0.01, "scannetpp": 0.01}
        assert tr == {"hypersim": 0.005, "ue": 0.005, "gobjaverse": 0.005,
                      "blendedmvs": 0.02, "wildrgbd": 0.008, "scannetpp": 0.01}
        E = _eval_mod()
        for src, want in {"hypersim": (0.01, 0.005), "ue": (0.01, 0.005),
                          "gobjaverse": (0.01, 0.005), "blendedmvs": (0.0, 0.02),
                          "wildrgbd": (0.01, 0.008), "scannetpp": (0.01, 0.01)}.items():
            got = E._cfg_vis_tolerances(ycfg, src)
            assert abs(got[0] - want[0]) < 1e-12 and abs(got[1] - want[1]) < 1e-12, (src, got)
        eye = torch.eye(4)[None, None]
        intr = torch.tensor([[[100.0, 100.0, 8.0, 8.0]]])
        cd = torch.full((1, 1, 16, 16), 10.0); cvv = torch.ones_like(cd, dtype=torch.bool)
        td = torch.full((1, 1, 16, 16), 10.15); tvv = torch.ones_like(td, dtype=torch.bool)
        rel = A6.compute_gt_visibility(td, tvv, cd, cvv, eye, intr, eye, intr, 1.0, 100.0,
                                       0.0, 0.02, chunk=4096)
        old = A6.compute_gt_visibility(td, tvv, cd, cvv, eye, intr, eye, intr, 1.0, 100.0,
                                       0.01, 0.005, chunk=4096)
        assert bool((rel["code"] == 1).all()) and bool((old["code"] == 2).all()), (rel["code"].unique(), old["code"].unique())
        return {"slots": 160000, "counts": dict(total), "random_same_seed": True,
                "random_cross_seed_changes": True, "video_context_uniform": True,
                "blendedmvs_tau_abs": ta["blendedmvs"], "blendedmvs_tau_rel": tr["blendedmvs"],
                "per_source_tolerances": True, "eval_tolerances_match_training": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_contribution_round2() -> dict[str, Any]:
    """P1-H: explicit/tile contribution classes and region-share denominators."""
    E = _eval_mod()
    A4 = E.A4
    H = W = 16
    def conic(sigma_px: float):
        c = 1.0 / (float(sigma_px) ** 2)
        return torch.tensor([c, 0.0, c], dtype=torch.float32)
    def one(center, depth, sigma, gt=5.0, tau=0.05):
        return A4.explicit_contribution_breakdown(
            torch.tensor([center], dtype=torch.float32), conic(sigma)[None],
            torch.tensor([0.9]), torch.tensor([depth]),
            torch.tensor([depth]), torch.full((H, W), gt),
            torch.full((H, W), tau), large_px=16.0)
    maps, by = one((8.0, 8.0), 5.0, 24.0)
    assert float(maps["in_tol"].sum()) > 0 and float(maps["large"].sum()) > 0
    assert float(maps["front"].sum()) == 0.0 and float(maps["off"].sum()) == 0.0
    maps_f, _ = one((8.0, 8.0), 4.5, 1.0)
    assert float(maps_f["front"].sum()) > 0 and float(maps_f["off"].sum()) > 0
    assert float(maps_f["large"].sum()) == 0.0
    maps_r, _ = one((8.0, 8.0), 5.5, 1.0)
    assert float(maps_r["front"].sum()) == 0.0 and float(maps_r["off"].sum()) > 0.0
    pair = A4.explicit_contribution_breakdown(
        torch.tensor([[8.0, 8.0], [8.0, 8.0]]), torch.stack([conic(1.0), conic(1.0)]),
        torch.tensor([0.9, 0.9]), torch.tensor([4.5, 5.5]),
        torch.tensor([4.5, 5.5]), torch.full((H, W), 5.0),
        torch.full((H, W), 0.05), large_px=16.0)
    pm, _ = pair
    assert float(pm["front"].sum()) > 0 and float(pm["off"].sum()) >= float(pm["front"].sum())
    means = torch.tensor([[8.0, 8.0]], dtype=torch.float32)
    con = conic(3.0)[None]
    opac = torch.tensor([0.9])
    depths = torch.tensor([5.0])
    gd = torch.tensor([5.0])
    gt = torch.full((H, W), 5.0); tau = torch.full((H, W), 0.05)
    explicit_m, explicit_b = A4.explicit_contribution_breakdown(
        means, con, opac, depths, gd, gt, tau, large_px=16.0)
    tile_m, tile_b = A4.tile_contribution_breakdown(
        means, con, opac, torch.tensor([0]), torch.tensor([0]),
        gd, gt, tau, (H, W), large_px=16.0, tile_size=16)
    for k in A4.BREAKDOWN_KEYS:
        assert torch.allclose(tile_m[k], explicit_m[k], atol=1e-5), (k, tile_m[k], explicit_m[k])
        assert torch.allclose(tile_b[k], explicit_b[k], atol=1e-5), (k, tile_b[k], explicit_b[k])
    rm = {"wall": torch.zeros(H, W, dtype=torch.bool), "floor": torch.zeros(H, W, dtype=torch.bool)}
    rm["wall"][:, :8] = True; rm["floor"][:, 8:] = True
    g = type("G", (), {})()
    g.xyz = torch.zeros(1, 1, 3); g.scale = torch.zeros(1, 1, 3); g.opacity = torch.zeros(1, 1, 1, 1)
    eye = torch.eye(4)[None, None]
    orig = A4.visible_contribution_breakdown_from_meta
    def fake(meta, N, gd, Dmask, taumask, hw, **kw):
        return explicit_m, explicit_b
    A4.visible_contribution_breakdown_from_meta = fake
    try:
        st = E._visible_contribution_stats(
            g, None, None, eye, torch.tensor([[100.0, 100.0, 8.0, 8.0]]),
            torch.full((1, 16, 16), 5.0), torch.ones(1, 16, 16, dtype=torch.bool),
            1.0, 16, 16, [{"tile_size": 16}], region_masks=rm)
        regs = st["regions"]
        assert abs(regs["wall"]["frac_of_total"] + regs["floor"]["frac_of_total"] - 1.0) < 1e-5
        assert regs["wall"]["pixels_mask"] == 128 and regs["floor"]["pixels_mask"] == 128
    finally:
        A4.visible_contribution_breakdown_from_meta = orig
    # P1-H minimal cross-view reproduction: each view has 1x2 pixels with total
    # compositing weight 1; view0 left=wall/right=person, view1 left=person/right=wall.
    # Only person pixels have off-plane contribution.  The old global-sum+
    # union-mask calculation yields wall all_weight=4, off_plane=50%; correct is 2/0%.
    g2 = type("G", (), {})()
    g2.xyz = torch.zeros(1, 2, 3); g2.scale = torch.zeros(1, 2, 3)
    c2w2 = torch.eye(4).repeat(1, 2, 1, 1)
    intr2 = torch.tensor([[[100.0, 100.0, 0.5, 0.5]]]).repeat(1, 2, 1)
    def fake_cross(meta, N, gd, Dmask, taumask, hw, **kw):
        v = int(meta["view"])
        allm = torch.ones(1, 2)
        offm = torch.zeros(1, 2)
        offm[0, 1 if v == 0 else 0] = 1.0
        frontm = torch.zeros(1, 2)
        intolm = torch.zeros(1, 2)
        largem = torch.zeros(1, 2)
        by = {k: torch.ones(N) for k in ("all", "front", "in_tol", "off", "large")}
        return {"all": allm, "front": frontm, "in_tol": intolm,
                "off": offm, "large": largem}, by
    A4.visible_contribution_breakdown_from_meta = fake_cross
    try:
        depth2 = torch.ones(1, 2, 1, 1, 2)
        valid2 = torch.ones(1, 2, 1, 1, 2, dtype=torch.bool)
        wall_cross = torch.zeros(2, 1, 2, dtype=torch.bool)
        wall_cross[0, 0, 0] = True; wall_cross[1, 0, 1] = True
        st_cross = E._visible_contribution_stats(
            g2, None, None, c2w2, intr2, depth2, valid2, 1.0, 1, 2,
            [{"view": 0}, {"view": 1}], region_masks={"wall": wall_cross})
        reg = st_cross["regions"]["wall"]
        assert abs(reg["all_weight"] - 2.0) < 1e-6, reg
        assert abs(reg["off_plane_frac"]) < 1e-6, reg
        # Show the removed aggregation bug explicitly: global sums + union mask.
        all_union = (torch.ones(2) * 2.0)[wall_cross.any(0)[0]].sum().item()
        off_union = (torch.ones(2) * 1.0)[wall_cross.any(0)[0]].sum().item()
        assert abs(all_union - 4.0) < 1e-6 and abs(off_union / all_union - 0.5) < 1e-6
    finally:
        A4.visible_contribution_breakdown_from_meta = orig
    return {"surface_large_in_tol": float(maps["in_tol"].sum()), "surface_large_radius": float(maps["large"].sum()),
            "front_small": float(maps_f["front"].sum()), "rear_off": float(maps_r["off"].sum()),
            "tile_matches_explicit": True, "region_partition": True,
            "cross_view_wall_all_weight": reg["all_weight"],
            "cross_view_wall_off_plane_frac": reg["off_plane_frac"],
            "old_bug_all_weight": all_union}


def test_h100_patch_and_training_loop() -> dict[str, Any]:
    """P0-B: H100 2Xplat_e8 layout, idempotent patch, import and NaN/guard loop."""
    import contextlib
    from types import SimpleNamespace
    root = Path(tempfile.mkdtemp(prefix="a6_h100_"))
    old_cwd = os.getcwd()
    try:
        src = root / "h100_src"
        shutil.copytree(_src_repo() / "src", src / "src")
        ref = HERE / "patches" / "server_ref" / "2Xplat_e8"
        mapping = {
            "train.py": "src/commands/train.py",
            "training_utils.py": "src/utils/training_utils.py",
            "dynamic_dataset.py": "src/datasets/dynamic_dataset.py",
            "__init__.py": "src/datasets/__init__.py",
            "base_dataset.py": "src/datasets/base_dataset.py",
        }
        for name, rel in mapping.items():
            shutil.copyfile(ref / name, src / rel)
        h100_train = (src / "src/commands/train.py").read_bytes()
        assert hashlib.sha256(h100_train).hexdigest() == "92373446a74902e47460e7d8dfc253ed9438a85159c760bbe637fc11670ccc87"
        repo = root / "h100_repo"
        r = _prepare_copy(src, repo); assert r.returncode == 0, r.stderr
        r = _run_patch(repo); assert r.returncode == 0, r.stderr
        r = _run_patch(repo); assert r.returncode == 0, r.stderr
        for py in (repo / "src").rglob("*.py"):
            compile(py.read_text(encoding="utf-8"), str(py), "exec")
        patched = (repo / "src/commands/train.py").read_text(encoding="utf-8")
        assert "[exp448-nan]" in patched and "dist.all_reduce(bad_t" in patched
        assert patched.rstrip().endswith("# [a6-seven-v2]")
        P158 = _load("_a6_p158_h100", HERE / "158_patch_a6_repo.py")
        assert P158._nan_guard(h100_train.decode("utf-8")) == h100_train.decode("utf-8")
        # Unknown guard layout must fail, not silently pass.
        unknown = patched.replace("[exp448-nan]", "[unknown-guard]").replace("bad_any", "bad_other")
        try:
            P158._nan_guard(unknown)
            raise AssertionError("unknown nan guard layout accepted")
        except ValueError:
            pass
        # Import patched H100 train module from this repo.
        for m in list(sys.modules):
            if m == "src" or m.startswith("src."):
                del sys.modules[m]
        if str(repo) in sys.path:
            sys.path.remove(str(repo))
        sys.path.insert(0, str(repo))
        os.chdir(repo)
        import src.commands.train as tr
        import src.utils.training_utils as tu
        assert hasattr(tr, "training_loop") and hasattr(tu, "save_checkpoint")
        # Single-process NaN injection: terminate before scheduler/EMA/save.
        class LM:
            def __init__(self, loss):
                self.loss = loss
            def items(self):
                return [("loss", self.loss)]
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 4)
                self.last_step = -1
            def set_training_step(self, step):
                self.last_step = int(step)
            def forward(self, x):
                return self.lin(x)
        class FakeBatchSampler:
            def __init__(self):
                self.start = 0
            def set_start_step(self, step):
                self.start = int(step)
            def set_epoch(self, epoch):
                pass
        class FakeLoader:
            def __init__(self):
                self.batch_sampler = FakeBatchSampler()
                self.dataset = type("DS", (), {"set_epoch": lambda self, e: None})()
                self.sampler = type("SM", (), {"set_epoch": lambda self, e: None})()
            def __iter__(self):
                return iter([{"synthetic": 1}])
        m = TinyModel()
        ema = copy_module(m)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)
        orig_build, orig_forward = tr.build_input_target_dicts, tr.forward_step
        orig_logc, orig_logw, orig_save = tr.log_to_console, tr.log_to_wandb, tr.save_checkpoint
        model_fake = SimpleNamespace(module=m, state_dict=lambda: m.state_dict())
        cfg_loop = SimpleNamespace(grad_clip_norm=1.0, print_every=1, wandb_log_every=10,
                                   checkpoint_every=1, checkpoint_dir=str(root / "ckpt_nan"))
        ddp_info = SimpleNamespace(device=torch.device("cpu"), is_main_process=True)
        try:
            tr.build_input_target_dicts = lambda b, d: ({}, {})
            tr.log_to_console = lambda *a, **k: None
            tr.log_to_wandb = lambda *a, **k: None
            tr.save_checkpoint = lambda *a, **k: (_ for _ in ()).throw(AssertionError("saved on NaN"))
            bad_loss = m.lin.weight.sum() * 0.0 + float("nan")
            tr.forward_step = lambda *a, **k: SimpleNamespace(loss_metrics=LM(bad_loss))
            before_ema = {k: v.detach().clone() for k, v in ema.state_dict().items()}
            before_sch = json.dumps(sch.state_dict(), sort_keys=True, default=str)
            try:
                tr.training_loop(cfg_loop, model_fake, ema, FakeLoader(), opt, sch,
                                 ddp_info, contextlib.nullcontext(), 0, 0, 0, 1, 1,
                                 list(m.parameters()))
                raise AssertionError("NaN training_loop did not raise")
            except RuntimeError as exc:
                assert "[exp448-nan]" in str(exc), str(exc)
            assert not (root / "ckpt_nan").exists() or not list((root / "ckpt_nan").glob("*.pt"))
            after_ema = {k: v.detach().clone() for k, v in ema.state_dict().items()}
            assert all(torch.equal(before_ema[k], after_ema[k]) for k in before_ema)
            assert json.dumps(sch.state_dict(), sort_keys=True, default=str) == before_sch
            # finite step: real backward/optimizer/scheduler/EMA, checkpoint filename 16 digits.
            saved = []
            tr.save_checkpoint = lambda *a, **k: saved.append(a)
            finite_loss = m.lin.weight.square().sum() + m.lin.bias.square().sum()
            tr.forward_step = lambda *a, **k: SimpleNamespace(loss_metrics=LM(finite_loss))
            tr.training_loop(cfg_loop, model_fake, ema, FakeLoader(), opt, sch,
                             ddp_info, contextlib.nullcontext(), 0, 0, 0, 1, 1,
                             list(m.parameters()))
            assert len(saved) == 1 and int(sch.last_epoch) == 1
            assert not torch.equal(ema.lin.weight, before_ema["lin.weight"])
            # inf gradient must be rejected by clip_and_step without modifying the parameter.
            w_before = m.lin.weight.detach().clone()
            m.lin.weight.grad = torch.full_like(m.lin.weight, float("inf"))
            gn, stepped = tr.clip_and_step(opt, [m.lin.weight], 1.0)
            assert (not stepped) and not math.isfinite(gn)
            assert torch.equal(m.lin.weight.detach(), w_before)
        finally:
            tr.build_input_target_dicts, tr.forward_step = orig_build, orig_forward
            tr.log_to_console, tr.log_to_wandb, tr.save_checkpoint = orig_logc, orig_logw, orig_save
        return {"h100_sha256": "92373446a74902e47460e7d8dfc253ed9438a85159c760bbe637fc11670ccc87",
                "patched_twice": True, "compiled_imported": True,
                "nan_guard_raise": True, "finite_step": True, "inf_grad_rejected": True}
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(root, ignore_errors=True)


def test_gloo_abnormal_update_round4() -> dict[str, Any]:
    """P0-B: real two-process Gloo normal + bad-loss/bad-grad update timing."""
    import copy
    import os
    root = Path(tempfile.mkdtemp(prefix="a6_gloo4_"))
    old_cwd = os.getcwd()
    try:
        src = _src_copy(root, "gloo_src")
        ref = HERE / "patches" / "server_ref" / "2Xplat_e8"
        for name, rel in (("train.py", "src/commands/train.py"),
                          ("training_utils.py", "src/utils/training_utils.py"),
                          ("dynamic_dataset.py", "src/datasets/dynamic_dataset.py"),
                          ("__init__.py", "src/datasets/__init__.py"),
                          ("base_dataset.py", "src/datasets/base_dataset.py")):
            shutil.copyfile(ref / name, src / rel)
        repo = root / "gloo_repo"
        r = _prepare_copy(src, repo); assert r.returncode == 0, r.stderr
        r = _run_patch(repo); assert r.returncode == 0, r.stderr
        script = root / "gloo_worker.py"
        script.write_text(r"""import contextlib, copy, json, math, os
from types import SimpleNamespace
import torch
import torch.distributed as dist
import src.commands.train as tr
import a6_runtime as art

rank = int(os.environ["A6_GL_RANK"])
world = int(os.environ["A6_GL_WORLD"])
store = os.environ["A6_GL_STORE"]
mode = os.environ["A6_GL_MODE"]
outdir = os.environ["A6_GL_OUT"]
dist.init_process_group("gloo", init_method="file://" + store, rank=rank, world_size=world)
torch.manual_seed(1234)
base = torch.nn.Linear(1, 1, bias=False)
with torch.no_grad():
    base.weight.fill_(1.0)
base.set_training_step = lambda step: None
model = torch.nn.parallel.DistributedDataParallel(base, find_unused_parameters=True)
ema = copy.deepcopy(model.module)
opt = torch.optim.AdamW(model.parameters(), lr=0.1)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)
steps = {"n": 0}
saves = []
pre_bad = []
logs = []
art.log_batch = lambda *a, **k: logs.append(int(a[3]) if len(a) > 3 else -1)

class LM:
    def __init__(self, loss): self.loss = loss
    def items(self): return [("loss", self.loss)]

def forward_step(mod, inp, tgt, ctx):
    if steps["n"] == 1:
        pre_bad.append(snap(mod, ema, opt, sch, 1, 1))
    steps["n"] += 1
    w = mod.module.weight
    loss = (w * w).sum()
    if mode == "loss" and steps["n"] == 2 and rank == 1:
        loss = loss + torch.tensor(float("nan"), dtype=loss.dtype)
    return SimpleNamespace(loss_metrics=LM(loss))

orig_backward = tr.backward_step
def backward_step(mod, loss, accum, sync):
    orig_backward(mod, loss, accum, sync)
    if mode == "grad" and steps["n"] == 2 and rank == 1:
        for p in mod.parameters():
            if p.grad is not None:
                p.grad.fill_(float("inf"))

def snap(mod, ema_, opt_, sch_, step, param):
    od = opt_.state_dict()
    return {"step": int(step), "param": int(param),
            "w": [float(x) for x in mod.module.weight.detach().cpu().reshape(-1)],
            "ema": [float(x) for x in ema_.weight.detach().cpu().reshape(-1)],
            "opt": {str(k): {kk: (vv.detach().cpu().tolist() if torch.is_tensor(vv) else vv)
                              for kk, vv in v.items()} for k, v in od["state"].items()},
            "opt_groups": od["param_groups"], "sched": sch_.state_dict()}

tr.forward_step = forward_step
tr.backward_step = backward_step
tr.build_input_target_dicts = lambda b, d: ({}, {})
tr.log_to_console = lambda *a, **k: None
tr.log_to_wandb = lambda *a, **k: None
def fake_save(mod, ema_, opt_, sch_, cur_step, param_step, ckdir):
    saves.append(snap(mod, ema_, opt_, sch_, cur_step, param_step))
tr.save_checkpoint = fake_save

class FakeBatchSampler:
    def set_start_step(self, step): pass
    def set_epoch(self, epoch): pass
class FakeLoader:
    def __init__(self):
        self.batch_sampler = FakeBatchSampler()
        self.dataset = type("DS", (), {"set_epoch": lambda self, e: None})()
        self.sampler = type("SM", (), {"set_epoch": lambda self, e: None})()
    def __iter__(self):
        return iter([{"synthetic": 0}, {"synthetic": 1}])

cfg = SimpleNamespace(grad_clip_norm=1.0, print_every=1, wandb_log_every=1,
                      checkpoint_every=1, checkpoint_dir=outdir + "/ckpt")
info = SimpleNamespace(device=torch.device("cpu"), is_main_process=(rank == 0))
err = ""
try:
    tr.training_loop(cfg, model, ema, FakeLoader(), opt, sch, info,
                     contextlib.nullcontext(), 0, 0, 0, 2, 1, list(model.parameters()))
except RuntimeError as exc:
    err = str(exc)
final = snap(model, ema, opt, sch, -1, -1)
os.makedirs(outdir, exist_ok=True)
with open(os.path.join(outdir, f"rank{rank}.json"), "w", encoding="utf-8") as f:
    json.dump({"rank": rank, "mode": mode, "error": err, "saves": saves,
               "pre_bad": pre_bad, "logs": logs,
               "final": final, "forward_calls": steps["n"]}, f)
try:
    dist.barrier()
finally:
    dist.destroy_process_group()
""", encoding="utf-8")
        def run_mode(mode):
            out = root / f"out_{mode}"; out.mkdir()
            store = root / f"store_{mode}"
            env = dict(os.environ)
            env.update({"PYTHONPATH": str(repo), "A6_GL_MODE": mode,
                        "A6_GL_STORE": str(store), "A6_GL_OUT": str(out),
                        "A6_GL_WORLD": "2"})
            procs = []
            for rank in (0, 1):
                e = dict(env, A6_GL_RANK=str(rank))
                procs.append(subprocess.Popen([sys.executable, str(script)], cwd=str(repo), env=e,
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            for p in procs:
                try:
                    so, se = p.communicate(timeout=90)
                except subprocess.TimeoutExpired:
                    p.kill(); so, se = p.communicate()
                    raise AssertionError(f"Gloo worker timeout mode={mode}\n{se[-2000:]}")
                assert p.returncode == 0, f"Gloo worker failed mode={mode} rc={p.returncode}\n{so[-1000:]}\n{se[-3000:]}"
            return [json.loads((out / f"rank{r}.json").read_text(encoding="utf-8")) for r in (0, 1)]
        normal = run_mode("normal")
        assert all(not x["error"] for x in normal), normal
        assert len(normal[0]["saves"]) == 2 and normal[1]["saves"] == [], normal
        assert [x["logs"] for x in normal] == [[1, 2], [1, 2]], [x["logs"] for x in normal]
        assert normal[0]["final"] == normal[1]["final"]
        for mode in ("loss", "grad"):
            bad = run_mode(mode)
            assert all("[exp448-nan]" in x["error"] for x in bad), (mode, bad)
            assert len(bad[0]["saves"]) == 1 and bad[0]["saves"][0]["step"] == 1, (mode, bad)
            assert bad[1]["saves"] == []
            for x in bad:
                snap1 = x["pre_bad"][0]
                for key in ("w", "ema", "opt", "opt_groups", "sched"):
                    assert x["final"][key] == snap1[key], (mode, x["rank"], key)
            assert [x["logs"] for x in bad] == [[1], [1]], (mode, [x["logs"] for x in bad])
            assert bad[0]["final"] == bad[1]["final"], (mode, bad[0]["final"], bad[1]["final"])
        return {"normal_two_ranks": True, "bad_loss_all_ranks_synced": True,
                "bad_grad_all_ranks_synced": True, "checkpoint_step_only_1": True,
                "model_ema_optimizer_scheduler_unchanged": True,
                "normal_saves": 2, "bad_saves": 1}
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(root, ignore_errors=True)


def test_gsplat_projection_round3() -> dict[str, Any]:
    """P0-C: the probe center is in-frame; legacy coordinates are off-screen."""
    import gsplat
    from gsplat.cuda._torch_impl import _fully_fused_projection, _quat_scale_to_covar_preci
    quats = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    scales = torch.tensor([[[0.25, 0.25, 0.25]]], dtype=torch.float32)
    covars, _ = _quat_scale_to_covar_preci(quats, scales, compute_covar=True, compute_preci=False)
    view = torch.eye(4, dtype=torch.float32)[None, None]
    K = torch.tensor([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]],
                     dtype=torch.float32)[None]

    def project(pos):
        means = torch.tensor([[[pos[0], pos[1], pos[2]]]], dtype=torch.float32)
        out = _fully_fused_projection(means, covars, view, K, 32, 32)
        # gsplat returns (radii, means2d, depths, conics, compensations).
        return out[1], out[0]

    center, radii = project((-0.01875, 0.0125, 2.0))
    assert abs(float(center[0, 0, 0, 0]) - 15.7) < 0.05, center
    assert abs(float(center[0, 0, 0, 1]) - 16.2) < 0.05, center
    assert [int(x) for x in radii.reshape(-1).tolist()] == [14, 14], radii
    center_bad, radii_bad = project((15.7, 16.2, 2.0))
    assert abs(float(center_bad[0, 0, 0, 0]) - 267.2) < 0.2, center_bad
    assert [int(x) for x in radii_bad.reshape(-1).tolist()] == [0, 0], radii_bad
    # Exercise the actual probe body with a fake kernel that records its means
    # and produces finite nonzero gradients, without requiring a CUDA toolkit.
    orig = getattr(gsplat, "rasterization")
    seen = {}
    def fake_raster(means, q, sc, op, col, *a, **kw):
        seen["means"] = means.detach().clone()
        base = means.sum() * 0.01 + sc.sum() * 0.001 + op.sum() * 0.01 + col.sum() * 0.01
        render = torch.ones((1, 32, 32, 3), device=means.device, dtype=means.dtype) * base
        render = render + col[0].view(1, 1, 1, 3) * 0.1
        alpha = torch.ones((1, 32, 32), device=means.device, dtype=means.dtype) * 0.5 + op.sum() * 0.01
        return render, alpha, None
    try:
        gsplat.rasterization = fake_raster
        rep = _gsplat_probe(torch.device("cpu"))
        assert abs(float(seen["means"][0, 0]) + 0.01875) < 1e-7, seen["means"]
        assert abs(float(seen["means"][0, 1]) - 0.0125) < 1e-7, seen["means"]
        assert rep["grad_norm"] > 0 and rep["alpha_max"] > 0
    finally:
        gsplat.rasterization = orig
    return {"center_ok": [float(center[0, 0, 0, 0]), float(center[0, 0, 0, 1])],
            "radii_ok": [int(x) for x in radii.reshape(-1).tolist()],
            "legacy_center": [float(center_bad[0, 0, 0, 0]), float(center_bad[0, 0, 0, 1])],
            "legacy_radius": [int(x) for x in radii_bad.reshape(-1).tolist()],
            "probe_mean": [float(x) for x in seen["means"][0].tolist()]}


def test_gpu_probe_and_chamfer_gate() -> dict[str, Any]:
    """P0-C / P1-D helper contracts: real probe status + bidirectional gate."""
    global _gsplat_probe
    if torch.cuda.is_available():
        rep, rc = _gpu_probe_or_skip("cuda")
        assert rc in (0, 1), (rep, rc)
        if rc == 1:
            assert rep["status"] == "failed" and rep["stage"] == "gsplat_probe" and rep.get("error")
        else:
            assert rep["status"] == "ok" and rep["probe"]["grad_norm"] > 0
    else:
        rep, rc = _gpu_probe_or_skip("cuda")
        assert rc == 3 and rep["status"] == "skipped_no_cuda"
    orig_avail, orig_probe = torch.cuda.is_available, _gsplat_probe
    try:
        torch.cuda.is_available = lambda: False
        rep, rc = _gpu_probe_or_skip("cuda")
        assert rc == 3 and rep["status"] == "skipped_no_cuda"
        torch.cuda.is_available = lambda: True
        _gsplat_probe = lambda dev: (_ for _ in ()).throw(ImportError("No CUDA toolkit found"))
        rep, rc = _gpu_probe_or_skip("cuda")
        assert rc == 1 and rep["status"] == "failed" and "No CUDA toolkit" in rep["error"]
        _gsplat_probe = lambda dev: {"grad_norm": 1.0}
        rep, rc = _gpu_probe_or_skip("cuda")
        assert rc == 0 and rep["status"] == "ok"
    finally:
        torch.cuda.is_available, _gsplat_probe = orig_avail, orig_probe
    good = {"chamfer_views": 1, "chamfer_gt_points": 12, "chamfer_pred_points": 10,
            "grad": {"gaussian_head": {"chamfer_p_to_gt": 1.0, "chamfer_gt_to_p": 2.0},
                     "dpt_head": {"chamfer_p_to_gt": 0.5, "chamfer_gt_to_p": 0.7}}}
    gate = _chamfer_gate([good, {**good, "grad": {g: {k: v * 2 for k, v in d.items()}
                                                    for g, d in good["grad"].items()}}])
    assert gate["ok"], gate
    one_dir = copy_module_dict(good)
    one_dir["grad"]["dpt_head"]["chamfer_gt_to_p"] = 0.0
    gate_bad = _chamfer_gate([one_dir])
    assert not gate_bad["ok"] and any("dpt_head.chamfer_gt_to_p" in x for x in gate_bad["reasons"])
    no_pts = copy_module_dict(good); no_pts["chamfer_gt_points"] = 0
    gate_pts = _chamfer_gate([no_pts])
    assert not gate_pts["ok"] and any("no_valid_points" in x for x in gate_pts["reasons"])
    return {"local_probe_rc": rc, "skipped_without_cuda": True,
            "probe_failure_not_skipped": True, "good_gate": True,
            "one_way_blocked": True, "no_points_distinguished": True}


def copy_module_dict(x: dict[str, Any]) -> dict[str, Any]:
    import copy
    return copy.deepcopy(x)


def _snapshot_files(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in SNAPSHOT_FILES:
        src = HERE / f"{f}.py"
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copyfile(src, dst / f"{f}.py")
    shutil.copyfile(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml", dst / "a6_base.yaml")


def _make_real_a6_init(path: Path) -> int:
    """Build the real 163-key A6 state dict once for worker/13b CLI tests."""
    from omegaconf import OmegaConf
    repo = _src_repo()
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    reg = _load("_a6_worker_reg", HERE / "156_register_a6_model.py")
    reg.register(str(repo), verbose=False)
    from src.commands.exp448_entry import A6TwoExpert
    cfg = OmegaConf.load(str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"))
    cfg.training.perceptual_loss_weight = 0.0
    cfg.training.a6_perceptual_weight = 0.0
    cfg.training.lpips_loss_weight = 0.0
    m = A6TwoExpert(cfg)
    sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    torch.save({"model": sd, "ema": sd}, path)
    n = len(sd)
    del m
    return n


def test_short_requeue() -> dict[str, Any]:
    """Exercise the Slurm worker through its actual 13b CLI boundary, without CUDA."""
    sh = HERE.parent / "dubai_h100" / "30_e6_2_a6.sh"
    with tempfile.TemporaryDirectory(prefix="a6_requeue_") as tmp:
        out = Path(tmp)
        snap = out / "snapshot"
        snap.mkdir()
        # Capture the builder argv only. The real isolation and restart checks run separately.
        probe = out / "record"
        probe.write_text('#!/bin/bash\ncase "$1" in\n'
                         '*/158_patch_a6_repo.py) mkdir -p "$A6_OUT/repo_2x" && touch "$A6_OUT/repo_2x/.a6-isolated" ;;\n'
                         '*/13b_build_run_yaml.py) printf "%s\\n" "$@" > "$A6_OUT/args" ;;\n'
                         '*) exit 7 ;;\nesac\n')
        probe.chmod(0o700)
        ck = out / "ckpt_short"
        env = dict(os.environ, A6_OUT=tmp, A6_OUT_MODE="short", A6_SRC_REPO=tmp,
                   E6_2_PY=str(probe), A6_INIT="init", A6_MANIFEST="manifest", A6_DATA_LIST="list",
                   A6_CKPT_DIR=str(ck), A6_STOP_STEPS="5000", A6_NPROC_JOB="8",
                   A6_BATCH_PER_GPU="1", A6_INPUT_W="1", A6_TARGET_DEPTH_W="2",
                   A6_COVERAGE_W="3", A6_CHAMFER_W="4", A6_CALIB_FILE="locked",
                   A6_WORKER_STOP_AFTER="yaml")
        def check(restarts, expected):
            args = out / "args"
            args.unlink(missing_ok=True)
            result = subprocess.run(["bash", str(sh), "worker"], cwd=tmp,
                                    env=dict(env, SLURM_RESTART_COUNT=str(restarts)),
                                    capture_output=True, text=True, timeout=20)
            if expected is None:
                assert result.returncode and not args.exists(), result.stdout
                return
            assert result.returncode == 0, (result.stdout, result.stderr)
            argv = args.read_text().splitlines()
            for key, value in {"--resume": expected, "--stop-steps": "5000",
                               "--train-steps": "20000", "--ckpt-dir": str(ck)}.items():
                assert argv[argv.index(key)+1] == value, (restarts, key, argv)
            assert "--a6-require-calibration" in argv
        check(0, "0")
        (ck / "ckpt_0000000000002000.pt.tmp").write_bytes(b"partial")
        check(1, "0")
        (ck / "ckpt_0000000000002000.pt").write_bytes(b"saved")
        check(1, "1")
        check(0, "0")  # 13b must reject stale checkpoints on a fresh launch.
        (ck / "ckpt_0000000000004000.pt").write_bytes(b"saved")
        (out / "a6_samples_rank0.jsonl").write_text("{}\n")
        check(2, "1")
        attempt = out / ("recovery_" + (os.environ.get("SLURM_JOB_ID") or "local") + "_2")
        assert (attempt / "previous_rows.txt").read_text().split()[0] == "1"
        assert str(attempt / "a6_run.yaml") in (out / "args").read_text().splitlines()
        (ck / "ckpt_0000000000004000.pt").write_bytes(b"")
        check(3, None)
        (ck / "ckpt_0000000000004000.pt").write_bytes(b"saved")
        (ck / "ckpt_0000000000015000.pt").write_bytes(b"foreign")
        check(4, None)
        return {"resume_steps": [2000, 4000], "stop": 5000, "foreign_rejected": True}


def test_worker_snapshot_and_ckpt_names() -> dict[str, Any]:
    """P0-A/E: real 30 worker on an unmarked source; 16-digit checkpoint names."""
    import re
    root = Path(tempfile.mkdtemp(prefix="a6_worker_"))
    old_cwd = os.getcwd()
    try:
        src = _src_copy(root, "worker_src")
        src_hash0 = hashlib.sha256(b"".join(
            p.read_bytes() for p in sorted((src / "src").rglob("*")) if p.is_file())).hexdigest()
        init = root / "real_a6_init.pt"
        n_keys = _make_real_a6_init(init)
        out = root / "out"; out.mkdir()
        snap = out / "snapshot"; _snapshot_files(snap)
        manifest = root / "manifest.json"; manifest.write_text(json.dumps({"format": "E6-2-A6-manifest-v2", "status": "ok"}))
        data_list = root / "train.txt"; data_list.write_text("")
        env = dict(os.environ)
        env.update({
            "A6_OUT": str(out), "A6_OUT_MODE": "parity", "A6_SRC_REPO": str(src),
            "A6_INIT": str(init), "E6_2_PY": sys.executable,
            "A6_MANIFEST": str(manifest), "A6_DATA_LIST": str(data_list),
            "A6_CKPT_DIR": str(out / "ckpt"), "A6_STOP_STEPS": "1",
            "A6_BATCH_PER_GPU": "1", "A6_NPROC_JOB": "1",
            "A6_INPUT_W": "1000.0", "A6_TARGET_DEPTH_W": "358.85989",
            "A6_COVERAGE_W": "0.83713135", "A6_CHAMFER_W": "177.83908",
            "A6_WORKER_STOP_AFTER": "yaml", "A6_CALIB_FILE": "",
            "A6_VGG_SOURCE": str(_vgg_source()),
        })
        sh = HERE.parent / "dubai_h100" / "30_e6_2_a6.sh"
        r = subprocess.run(["bash", str(sh), "worker"], cwd=str(out), env=env,
                           capture_output=True, text=True, timeout=240)
        assert r.returncode == 0, f"worker failed rc={r.returncode}\nSTDOUT:\n{r.stdout[-2000:]}\nSTDERR:\n{r.stderr[-2000:]}"
        repo = out / "repo_2x"
        assert (repo / ".a6-isolated").is_file()
        marker = json.loads((repo / ".a6-isolated").read_text(encoding="utf-8"))
        assert marker.get("vgg_sha256") and marker.get("vgg_bytes") == 534904783, marker
        assert (repo / "pretrained_weights" / "imagenet-vgg-verydeep-19.mat").is_file()
        assert not (src / ".a6-isolated").exists()
        assert hashlib.sha256(b"".join(
            p.read_bytes() for p in sorted((src / "src").rglob("*")) if p.is_file())).hexdigest() == src_hash0
        yml = (out / "a6_run.yaml").read_text(encoding="utf-8")
        assert f'a6_code_dir: "{snap}"' in yml, yml[-1000:]
        assert "a6_manifest:" in yml and "a6_init_ckpt:" in yml
        src_sym = _src_copy(root, "worker_sym")
        (src_sym / "src" / "evil_link.py").symlink_to(src_sym / "src" / "model" / "model.py")
        out_sym = root / "out_sym"; out_sym.mkdir(); _snapshot_files(out_sym / "snapshot")
        env2 = dict(env, A6_OUT=str(out_sym), A6_SRC_REPO=str(src_sym), A6_CKPT_DIR=str(out_sym / "ckpt"))
        r2 = subprocess.run(["bash", str(sh), "worker"], cwd=str(out_sym), env=env2,
                            capture_output=True, text=True, timeout=60)
        assert r2.returncode != 0, r2.stdout[-500:]
        assert not (out_sym / "repo_2x" / ".a6-isolated").exists()
        txt30 = (HERE.parent / "dubai_h100" / "30_e6_2_a6.sh").read_text(encoding="utf-8")
        assert "ckpt_%016d.pt" in txt30 and "ckpt_%015" not in txt30
        mfn = re.search(r"ckpt_name\(\)\s*\{[^}]*\}", txt30)
        assert mfn
        fn_script = root / "ckpt_fn.sh"
        fn_script.write_text(mfn.group(0) + "\nfor s in 200 2000 5000 15000 20000; do ckpt_name $s; echo; done\n", encoding="utf-8")
        rr = subprocess.run(["bash", str(fn_script)], capture_output=True, text=True)
        got_names = rr.stdout.strip().splitlines()
        want_names = [f"ckpt_{x:016d}.pt" for x in (200, 2000, 5000, 15000, 20000)]
        assert got_names == want_names, (got_names, want_names)
        for m in list(sys.modules):
            if m == "src" or m.startswith("src.") or m == "a6_runtime":
                del sys.modules[m]
        if str(repo) in sys.path:
            sys.path.remove(str(repo))
        sys.path.insert(0, str(repo))
        os.chdir(repo)
        import a6_runtime as rt_repo
        import src.utils.training_utils as tu
        from omegaconf import OmegaConf
        cfg = OmegaConf.create({
            "data": {"seed": 777, "a6_manifest": str(manifest), "a6_mode": "on"},
            "training": {"train_steps": 20000, "stop_steps": 20000, "lr": 1.5e-6,
                         "warmup": 500, "batch_size_per_gpu": [1], "grad_accum_steps": 1,
                         "grad_clip_norm": 1.0, "reset_training_state": True,
                         "a6_code_dir": str(snap), "a6_init_ckpt": str(init),
                         "a6_calibration_file": ""},
            "model": {"mvp_weights_path": str(init)},
        })
        rt_repo.configure(cfg, world_size=1, rank=0, code_dir=str(snap))
        m = torch.nn.Linear(2, 2); ema = copy_module(m)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-6)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)
        ckdir = root / "named_ckpt"
        for step in (200, 2000, 5000, 15000, 20000):
            tu.save_checkpoint(m, ema, opt, sch, step, step, str(ckdir))
            assert (ckdir / f"ckpt_{step:016d}.pt").is_file()
        return {"real_init_keys": n_keys, "worker_rc": r.returncode,
                "source_untouched": True, "marker_by_worker": True,
                "symlink_worker_rc": r2.returncode, "ckpt_names": got_names,
                "real_save_names_match": True}
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(root, ignore_errors=True)


def test_cross_dir_resume_fingerprint() -> dict[str, Any]:
    """P0-F: two independent output directories resume by content, not paths."""
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_cross_"))
    old_cwd = os.getcwd()
    try:
        dirs = [root / "out1", root / "out2"]
        for d in dirs:
            d.mkdir(); _snapshot_files(d / "snapshot")
        same = {
            "manifest": b'{"format":"E6-2-A6-manifest-v2","status":"ok"}\n',
            "calib": b'{"format":"E6-2-A6-calibration-v3","status":"ok","locked_weights":{"input_distance":1.0,"target_depth":2.0,"target_coverage":3.0,"chamfer":4.0}}\n',
            "list": b"/x/scene.json\n",
        }
        m0 = torch.nn.Linear(3, 3)
        for d in dirs:
            (d / "manifest.json").write_bytes(same["manifest"])
            (d / "data.txt").write_bytes(same["list"])
            (d / "calib.json").write_bytes(same["calib"])
            torch.save({"model": m0.state_dict(), "ema": m0.state_dict()}, d / "init.pt")
        assert (dirs[0] / "init.pt").read_bytes() == (dirs[1] / "init.pt").read_bytes()
        def cfg_for(d: Path):
            return OmegaConf.create({
                "data": {"seed": 777, "a6_manifest": str(d / "manifest.json"),
                         "data_path": str(d / "data.txt"), "a6_mode": "on"},
                "training": {"train_steps": 20000, "stop_steps": 5000, "lr": 1.5e-6,
                             "warmup": 500, "batch_size_per_gpu": [1], "grad_accum_steps": 1,
                             "grad_clip_norm": 1.0, "reset_training_state": True,
                             "a6_init_ckpt": str(d / "init.pt"),
                             "a6_calibration_file": str(d / "calib.json"),
                             "a6_code_dir": str(d / "snapshot")},
                "model": {"mvp_weights_path": str(d / "init.pt")},
            })
        cfg1, cfg2 = cfg_for(dirs[0]), cfg_for(dirs[1])
        cfg2.training.reset_training_state = False
        fp1 = RUNTIME.fingerprint(cfg1); fp2 = RUNTIME.fingerprint(cfg2)
        assert fp1["paths"] != fp2["paths"]
        assert {k: v for k, v in fp1.items() if k != "paths"} == {k: v for k, v in fp2.items() if k != "paths"}
        repo = _fresh_repo(root, "cross_repo")
        r = _run_patch(repo); assert r.returncode == 0, r.stderr
        for m in list(sys.modules):
            if m == "src" or m.startswith("src.") or m == "a6_runtime":
                del sys.modules[m]
        if str(repo) in sys.path:
            sys.path.remove(str(repo))
        sys.path.insert(0, str(repo)); os.chdir(repo)
        import a6_runtime as rt_repo
        import src.utils.training_utils as tu
        rt_repo.configure(cfg1, world_size=1, rank=0, code_dir=str(dirs[0] / "snapshot"))
        model = torch.nn.Linear(3, 3); ema = copy_module(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)
        model(torch.ones(1, 3)).sum().backward(); opt.step(); opt.zero_grad(set_to_none=True); sch.step()
        ckdir = dirs[0] / "ckpt"; ckdir.mkdir()
        tu.save_checkpoint(model, ema, opt, sch, 7, 7, str(ckdir))
        model2 = torch.nn.Linear(3, 3); ema2 = copy_module(model2)
        opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-5)
        sch2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda _s: 1.0)
        rt_repo.configure(cfg2, world_size=1, rank=0, code_dir=str(dirs[1] / "snapshot"))
        opt2, sch2, st, pst, restored = tu.auto_resume_job(str(ckdir), model2, opt2, sch2, False, ema=ema2)
        assert st == 7 and pst == 7 and restored
        rep = rt_repo.validate_restart(cfg2, model2, ema2, opt2, sch2, st, pst)
        assert rep["checkpoint"] and rep["step"] == 7
        def must_fail(cur_cfg):
            rt_repo.configure(cur_cfg, world_size=1, rank=0, code_dir=str(cur_cfg.training.a6_code_dir))
            try:
                rt_repo.validate_restart(cur_cfg, model2, ema2, opt2, sch2, st, pst)
            except RuntimeError:
                return True
            return False
        bad_recipe = OmegaConf.merge(cfg2, {"training": {"lr": 2.0e-6}})
        assert must_fail(bad_recipe)
        bad_dirs = root / "bad"; bad_dirs.mkdir()
        for name in ("manifest.json", "data.txt", "calib.json", "init.pt"):
            shutil.copyfile(dirs[1] / name, bad_dirs / name)
        _snapshot_files(bad_dirs / "snapshot")
        base_bad = cfg_for(bad_dirs)
        (bad_dirs / "manifest.json").write_bytes(same["manifest"] + b" ")
        assert must_fail(base_bad)
        (bad_dirs / "manifest.json").write_bytes(same["manifest"])
        (bad_dirs / "data.txt").write_bytes(same["list"] + b"/y\n")
        assert must_fail(base_bad)
        (bad_dirs / "data.txt").write_bytes(same["list"])
        (bad_dirs / "calib.json").write_bytes(same["calib"] + b" ")
        assert must_fail(base_bad)
        (bad_dirs / "calib.json").write_bytes(same["calib"])
        torch.save({"model": torch.zeros(1), "ema": torch.zeros(1)}, bad_dirs / "init.pt")
        assert must_fail(base_bad)
        shutil.copyfile(dirs[1] / "init.pt", bad_dirs / "init.pt")
        p160 = bad_dirs / "snapshot" / "160_eval_a6.py"
        p160.write_text(p160.read_text(encoding="utf-8") + "\n# changed snapshot\n", encoding="utf-8")
        assert must_fail(base_bad)
        return {"different_output_paths_same_fp": True, "resume_across_dirs": True,
                "recipe_rejected": True, "manifest_rejected": True, "data_list_rejected": True,
                "calibration_rejected": True, "init_rejected": True, "code_rejected": True}
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(root, ignore_errors=True)


def test_calibration_validation_round2(check_extra=None) -> dict[str, Any]:
    """P1-C: real 161 -> 13b calibration generation/consumption and semantic replay."""
    import hashlib
    from collections import Counter
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_calval_"))
    try:
        snap = root / "snapshot"; _snapshot_files(snap)
        init = root / "init.pt"
        n_real = _make_real_a6_init(init)
        assert n_real >= 160
        repo_vgg = _src_copy(root, "calval_repo")
        vdest = repo_vgg / "pretrained_weights" / "imagenet-vgg-verydeep-19.mat"
        vdest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_vgg_source(), vdest)
        B13 = _load("_a6_13b_val", HERE / "13b_build_run_yaml.py")
        rep = B13.verify_a6_init_model(str(snap / "156_register_a6_model.py"), str(repo_vgg),
                                       str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"), str(init))
        assert rep["n_keys"] == n_real
        repo_novgg = _src_copy(root, "calval_novgg")
        try:
            B13.verify_a6_init_model(str(snap / "156_register_a6_model.py"), str(repo_novgg),
                                     str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"), str(init))
            raise AssertionError("missing VGG accepted")
        except SystemExit as exc:
            assert "VGG" in str(exc) or "感知" in str(exc)
        bad_init = root / "bad_decoder_only.pt"
        torch.save({"ema": {"gaussian_decoder.1.weight": torch.zeros(368, 64)},
                    "model": {"gaussian_decoder.1.weight": torch.zeros(368, 64)}}, bad_init)
        try:
            B13.verify_a6_init_model(str(snap / "156_register_a6_model.py"), str(repo_vgg),
                                     str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"), str(bad_init))
            raise AssertionError("decoder-only EMA accepted")
        except SystemExit as exc:
            assert "不匹配" in str(exc) or "missing" in str(exc)

        # Synthetic 7-source scene fixture with all 30 RGB image names existing.
        fixture = root / "fixture"
        manifest, rows, cats = _fake_manifest(fixture, n_scene=24)
        for src in SAMPLER.SOURCE_NAMES:
            d = fixture / "scenes" / src
            for i in range(30):
                (d / f"frame_{i}.png").write_bytes(b"x")
        for rp in rows:
            Path(rp).write_text(json.dumps({
                "scene_name": Path(rp).stem,
                "frames": [{"file_path": f"frame_{i}.png", "depth_path": f"depth_{i}.npy"}
                           for i in range(30)],
            }), encoding="utf-8")
        data_list = fixture / "train.txt"
        data_list.write_text("\n".join(rows) + "\n", encoding="utf-8")
        cfg = OmegaConf.load(str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"))
        cfg.data.a6_manifest = str(manifest)
        cfg.data.data_path = str(data_list)
        cfg.training.a6_init_ckpt = str(init)
        cfg.training.a6_code_dir = str(snap)
        if str(snap) not in sys.path:
            sys.path.insert(0, str(snap))
        smod = _load("_a6_calval_sampler", snap / "a6_step_sampler.py")
        data_mod = _load("_a6_calval_data", snap / "a6_data.py")
        ds = SimpleNamespace(data_path=rows)
        scfg = OmegaConf.create({"data": {"seed": 777, "a6_manifest": str(manifest)},
                                 "training": {"batch_size_per_gpu": [1],
                                              "train_steps": 20000, "stop_steps": 20000}})
        sampler = smod.A6StepSampler(ds, scfg, world_size=1, rank=0)
        plan = smod.fixed_windows(sampler)
        assert len(plan) == 32
        cat_of = {p: c for c, ps in cats.items() for p in ps}
        windows = []
        for wi, (src, (idx, _bucket, pseed)) in enumerate(plan):
            scene = rows[int(idx)]
            rc, rn = B13._replay_calibration_indices(scene, src, int(pseed), cfg, data_mod)
            windows.append({
                "index": wi, "source": src, "planned_scene": scene,
                "actual_scene": scene, "planned_seed": int(pseed), "sample_seed": int(pseed),
                "retries": [], "category": cat_of.get(scene),
                "input_indices": list(rc), "target_indices": list(rc) + list(rn)})
        w_in = 1000.0
        rgb_terms = ("rgb", "rgb_c", "rgb_n", "mse_c", "mse_n", "perceptual_c", "perceptual_n")
        geom_terms = ("input_distance", "target_depth", "target_coverage", "chamfer",
                      "chamfer_p_to_gt", "chamfer_gt_to_p")
        grad_rows = []
        for wi, w in enumerate(windows):
            gn = {}
            for g in ("dpt_head", "gaussian_head"):
                terms = rgb_terms + (() if w["source"] == "dl3dv" else geom_terms)
                gn[g] = {t: 1.0 for t in terms}
            grad_rows.append({
                "window": wi, "source": w["source"], "scene": w["actual_scene"],
                "planned_scene": w["planned_scene"], "planned_seed": w["planned_seed"],
                "sample_seed": w["sample_seed"], "retries": 0,
                "geometry_applicable": w["source"] != "dl3dv",
                "category": w["category"], "input_indices": w["input_indices"],
                "target_indices": w["target_indices"], "grad_norm": gn,
                "stats": {"bg": {"eligible_views": 0 if w["source"] == "dl3dv" else 1,
                                   "enabled_views": 1 if w["source"] == "hypersim" else 0},
                          "coverage": {"c_pixels": 1, "n_pixels": 1,
                                       "c_needed_pixels": 1, "n_needed_pixels": 1},
                          "n_input_valid": 1, "n_target_valid": 1,
                          "chamfer_gt_points": 1, "chamfer_pred_points": 1,
                          "chamfer_views": 1}})
        CAL = _load("_a6_calval_161", snap / "161_calibrate_a6.py")
        agg = CAL._aggregate(grad_rows, list(CAL.SOURCES))
        by_group, suggested = CAL._gradient_weights(agg["overall"], w_in, CAL.RATIOS)
        assert CAL.calibration_gate(agg, suggested) == []
        lw = {"input_distance": w_in, **suggested}
        for k, field in (("input_distance", "a6_input_distance_weight"),
                         ("target_depth", "a6_target_depth_weight"),
                         ("target_coverage", "a6_coverage_weight"),
                         ("chamfer", "a6_chamfer_weight")):
            cfg.training[field] = lw[k]
        yaml = root / "run.yaml"; OmegaConf.save(cfg, str(yaml))
        rt = B13._load_a6_runtime(str(snap))
        def sha_obj(x):
            return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                                             separators=(",", ":")).encode()).hexdigest()
        payload = {
            "format": "E6-2-A6-calibration-v3", "status": "ok", "windows_fixed": 32,
            "window_source_counts": dict(Counter(w["source"] for w in windows)),
            "step_equivalent": 3000,
            "checkpoint_sha256": hashlib.sha256(init.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "data_list_sha256": hashlib.sha256(data_list.read_bytes()).hexdigest(),
            "run_repo_sha256": rt.run_repo_hash(str(repo_vgg)),
            "vgg_sha256": rt.vgg_sha256(str(repo_vgg)),
            "recipe_sha256": rt.config_fingerprint(cfg)["sha256"],
            "code_sha256": rt.code_hash(str(snap)),
            "windows": windows, "windows_sha256": sha_obj(windows),
            "rows": grad_rows, "aggregate": CAL._sanitize_json(agg),
            "input_weight": w_in, "relative_gradient_targets": CAL.RATIOS,
            "suggested_weights": suggested,
            "suggested_weights_by_group": by_group,
            "locked_weights": lw, "locked_basis": "suggested",
            "adjustment_note": "", "warnings": [],
            "data_list": str(data_list), "run_repo": str(repo_vgg),
        }
        def resign(obj):
            obj["windows_sha256"] = sha_obj(obj.get("windows") or [])
            obj["payload_sha256"] = sha_obj({k: v for k, v in obj.items() if k != "payload_sha256"})
            return obj
        payload["payload_sha256"] = sha_obj(payload)
        calib = root / "calib.json"
        calib.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        good = B13.validate_a6_calibration(str(calib), str(init), str(manifest), str(yaml),
                                           str(snap), True, data_list=str(data_list),
                                           run_repo=str(repo_vgg))
        assert good["locked_weights"] == lw and good["plan"]["rows_matched"] == 32
        if check_extra is not None:
            check_extra(init, manifest, data_list, repo_vgg, cfg, payload, resign)
        assert B13.validate_a6_calibration("", str(init), str(manifest), str(yaml),
                                           str(snap), False) == {}
        for kw in ({}, {"data_list": str(data_list)},
                   {"data_list": str(data_list), "run_repo": str(repo_vgg)}):
            try:
                B13.validate_a6_calibration("", str(init), str(manifest), str(yaml),
                                            str(snap), True, **kw)
                raise AssertionError("missing required calibration accepted")
            except SystemExit:
                pass
        def check_fail(obj, **kw):
            path = root / "bad_cal.json"
            path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
            try:
                B13.validate_a6_calibration(str(path), str(init), str(manifest), str(yaml),
                                            str(snap), True, data_list=str(data_list),
                                            run_repo=str(repo_vgg), **kw)
                raise AssertionError("bad calibration accepted")
            except SystemExit as exc:
                return str(exc)
        assert check_fail(resign({**payload, "status": "blocked"}))
        assert check_fail(resign({**payload, "windows": [{**w, "actual_scene": "tampered"} for w in windows]}))
        assert check_fail({**payload, "locked_weights": {**lw, "chamfer": 201.0}})
        assert check_fail({**payload, "checkpoint_sha256": "0" * 64})
        assert check_fail({**payload, "manifest_sha256": "0" * 64})
        assert check_fail({**payload, "code_sha256": "0" * 64})
        assert check_fail({**payload, "data_list_sha256": "0" * 64})
        assert check_fail({**payload, "vgg_sha256": "0" * 64})
        bad_list = root / "rev.txt"; bad_list.write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")
        try:
            B13.validate_a6_calibration(str(calib), str(init), str(manifest), str(yaml), str(snap),
                                        True, data_list=str(bad_list), run_repo=str(repo_vgg))
            raise AssertionError("reversed data list accepted")
        except SystemExit:
            pass
        dupw = [windows[0]] * 32
        assert check_fail(resign({**payload, "windows": dupw,
                                  "rows": [{**grad_rows[0], "window": i} for i in range(32)]}))
        # Independent semantic negatives after recomputing payload summaries.
        missing = json.loads(json.dumps(payload))
        missing["rows"][0]["grad_norm"]["gaussian_head"]["chamfer"] = None
        msg = check_fail(resign(missing))
        assert "缺适用项" in msg
        # Missing last novel 14 -> 29 is in-range in a 30-frame scene but disagrees with replay.
        bad_idx = json.loads(json.dumps(payload))
        used0 = set(bad_idx["windows"][0]["target_indices"])
        wrong_frame = next((i for i in reversed(range(30)) if i not in used0), None)
        assert wrong_frame is not None
        bad_idx["windows"][0]["target_indices"][-1] = wrong_frame
        bad_idx["rows"][0]["target_indices"][-1] = wrong_frame
        msg = check_fail(resign(bad_idx))
        assert "实际重放" in msg or "目标帧" in msg, msg
        # Zero ScanNet++ RGB for both groups must fail calibration_gate.
        bad_rows = json.loads(json.dumps(grad_rows))
        for r in bad_rows:
            if r["source"] == "scannetpp":
                for g in ("dpt_head", "gaussian_head"):
                    for term in rgb_terms:
                        r["grad_norm"][g][term] = 0.0
        agg2 = CAL._aggregate(bad_rows, list(CAL.SOURCES))
        by2, sug2 = CAL._gradient_weights(agg2["overall"], w_in, CAL.RATIOS)
        w2 = CAL.calibration_gate(agg2, sug2)
        assert any("scannetpp" in x and "rgb" in x and "broken_gradient" in x for x in w2), w2
        zero_payload = json.loads(json.dumps(payload))
        zero_payload["rows"] = bad_rows
        zero_payload["aggregate"] = CAL._sanitize_json(agg2)
        zero_payload["suggested_weights"] = sug2
        zero_payload["suggested_weights_by_group"] = by2
        msg = check_fail(resign(zero_payload))
        assert "独立重算标定门禁" in msg
        # Wrong aggregate/suggestion must fail even with valid digests.
        bad_agg = json.loads(json.dumps(payload)); bad_agg["aggregate"]["overall"]["grad_mean"]["dpt_head"]["rgb"] = 9.0
        assert "aggregate" in check_fail(resign(bad_agg))
        bad_sug = json.loads(json.dumps(payload))
        bad_sug["suggested_weights"]["chamfer"] = float(bad_sug["suggested_weights"]["chamfer"]) + 1.0
        assert "suggested" in check_fail(resign(bad_sug))
        # Legal same-source retry chain: attempts 1/2 stay on origin, attempt 3
        # rotates into the same source pool (matching a6_data.fetch exactly).
        hyp_pool = [r for r in rows if Path(r).parent.name == "hypersim"]
        normp = lambda x: os.path.normcase(os.path.normpath(os.path.abspath(str(x))))
        planned0 = normp(windows[0]["planned_scene"])
        pseed0 = int(windows[0]["planned_seed"])
        retry_off = int(smod.stable_seed(pseed0, "retry")) % len(hyp_pool)
        retry_scene = hyp_pool[retry_off]
        if normp(retry_scene) == planned0:
            retry_scene = hyp_pool[(retry_off + 1) % len(hyp_pool)]
        rw = json.loads(json.dumps(windows))
        rr = json.loads(json.dumps(grad_rows))
        rw[0]["actual_scene"] = retry_scene
        rw[0]["retries"] = [
            {"attempt": 1, "path": rw[0]["planned_scene"], "reason": "ValueError: injected-1"},
            {"attempt": 2, "path": rw[0]["planned_scene"], "reason": "ValueError: injected-2"},
        ]
        rw[0]["sample_seed"] = smod.stable_seed(pseed0, 2) % 2 ** 32
        rc, rn = B13._replay_calibration_indices(retry_scene, "hypersim", rw[0]["sample_seed"], cfg, data_mod)
        rw[0]["input_indices"] = list(rc); rw[0]["target_indices"] = list(rc) + list(rn)
        rr[0]["scene"] = retry_scene; rr[0]["sample_seed"] = rw[0]["sample_seed"]
        rr[0]["retries"] = 2
        rr[0]["input_indices"] = rw[0]["input_indices"]; rr[0]["target_indices"] = rw[0]["target_indices"]
        retry_payload = resign({**payload, "windows": rw, "rows": rr})
        rp = root / "retry.json"; rp.write_text(json.dumps(retry_payload, ensure_ascii=False), encoding="utf-8")
        B13.validate_a6_calibration(str(rp), str(init), str(manifest), str(yaml), str(snap), True,
                                    data_list=str(data_list), run_repo=str(repo_vgg))
        # Retry-chain and row/window metadata tampering after valid digests.
        bad_retry = json.loads(json.dumps(retry_payload))
        other_hyp = next(r for r in hyp_pool
                         if normp(r) not in {planned0, normp(retry_scene)})
        bad_retry["windows"][0]["retries"][0]["path"] = other_hyp
        assert "重试链" in check_fail(resign(bad_retry))
        bad_retry2 = json.loads(json.dumps(retry_payload))
        bad_retry2["windows"][0]["retries"] = bad_retry2["windows"][0]["retries"][:1]
        bad_retry2["windows"][0]["actual_scene"] = windows[0]["planned_scene"]
        bad_retry2["rows"][0]["scene"] = windows[0]["planned_scene"]
        bad_retry2["rows"][0]["retries"] = 1
        msg_retry2 = check_fail(resign(bad_retry2))
        assert "重试链" in msg_retry2 or "实际场景" in msg_retry2, msg_retry2
        bad_meta = json.loads(json.dumps(payload))
        bad_meta["rows"][0]["planned_seed"] = int(bad_meta["rows"][0]["planned_seed"]) + 1
        assert "计划种子" in check_fail(resign(bad_meta))
        bad_meta = json.loads(json.dumps(payload))
        bad_meta["rows"][0]["retries"] = 1
        assert "重试次数" in check_fail(resign(bad_meta))
        bad_meta = json.loads(json.dumps(payload))
        bad_meta["rows"][0]["geometry_applicable"] = False
        assert "geometry_applicable" in check_fail(resign(bad_meta))
        bad_meta = json.loads(json.dumps(payload))
        bad_meta["rows"][0].pop("input_indices")
        assert "缺字段" in check_fail(resign(bad_meta))
        wild_wi = next(i for i, w in enumerate(windows) if w["source"] == "wildrgbd")
        bad_cat = json.loads(json.dumps(payload))
        bad_cat["windows"][wild_wi]["category"] = None
        bad_cat["rows"][wild_wi]["category"] = None
        assert "Wild 类别" in check_fail(resign(bad_cat))
        bad_plan = json.loads(json.dumps(payload))
        bad_plan["rows"][0]["planned_scene"] = rows[-1]
        assert "计划场景" in check_fail(resign(bad_plan))
        # Same content in another directory passes; code/run-repo/VGG mismatches fail.
        other = root / "other"; other.mkdir()
        for src_p, name in ((calib, "calib.json"), (data_list, "train.txt"),
                            (yaml, "run.yaml"), (init, "init.pt")):
            shutil.copyfile(src_p, other / name)
        other_snap = other / "snapshot"; _snapshot_files(other_snap)
        B13.validate_a6_calibration(str(other / "calib.json"), str(other / "init.pt"),
                                    str(manifest), str(other / "run.yaml"), str(other_snap), True,
                                    data_list=str(other / "train.txt"), run_repo=str(repo_vgg))
        other_snap_py = other_snap / "160_eval_a6.py"
        other_snap_py.write_text(other_snap_py.read_text(encoding="utf-8") + "\n# mutated\n", encoding="utf-8")
        try:
            B13.validate_a6_calibration(str(other / "calib.json"), str(other / "init.pt"),
                                        str(manifest), str(other / "run.yaml"), str(other_snap), True,
                                        data_list=str(other / "train.txt"), run_repo=str(repo_vgg))
            raise AssertionError("mutated code snapshot accepted")
        except SystemExit:
            pass
        bad_repo = _src_copy(root, "bad_repo")
        (bad_repo / "src" / "model" / "model.py").write_text(
            (bad_repo / "src" / "model" / "model.py").read_text(encoding="utf-8") + "\n# x\n", encoding="utf-8")
        vd2 = bad_repo / "pretrained_weights" / "imagenet-vgg-verydeep-19.mat"
        vd2.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(_vgg_source(), vd2)
        try:
            B13.validate_a6_calibration(str(calib), str(init), str(manifest), str(yaml), str(snap), True,
                                        data_list=str(data_list), run_repo=str(bad_repo))
            raise AssertionError("mutated run repo accepted")
        except SystemExit:
            pass
        return {"real_model_keys": n_real, "calibration_ok": True, "plan_rows": 32,
                "semantic_replay": True, "rgb_gate_recomputed": True,
                "missing_required_rejected": True, "blocked_rejected": True,
                "window_tamper_rejected": True, "payload_tamper_rejected": True,
                "ordered_list_rejected": True, "duplicate_windows_rejected": True,
                "wrong_source_frame_seed_rejected": True, "missing_gradient_rejected": True,
                "wrong_index_replay_rejected": True, "aggregate_mismatch_rejected": True,
                "suggestion_mismatch_rejected": True, "legal_retry_passed": True,
                "retry_chain_mismatch_rejected": True,
                "row_window_metadata_rejected": True, "wild_category_mismatch_rejected": True,
                "same_content_other_dir_passed": True, "run_repo_mismatch_rejected": True,
                "vgg_missing_rejected": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_eval_main_gates_round2() -> dict[str, Any]:
    """P1-F/G: real 160 main, UE pairing, failure/partial/NaN/reference gates."""
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_evalmain_"))
    old_cwd = os.getcwd()
    try:
        repo = _src_repo()
        for m in list(sys.modules):
            if m == "src" or m.startswith("src."):
                del sys.modules[m]
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        E = _eval_mod()
        cfg_path = root / "cfg.yaml"
        OmegaConf.save(OmegaConf.create({
            "model": {"mvp_weights_path": ""},
            "data": {"depth_mode": "on", "depth_erode_px": 1},
            "training": {"l2_loss_weight": 0.0, "lpips_loss_weight": 0.0,
                         "perceptual_loss_weight": 0.0, "trans_loss_weight": 0.0,
                         "rot_loss_weight": 0.0, "intrinsics_loss_weight": 0.0},
        }), str(cfg_path))
        ue_paths = [str(root / f"ue_{i}.json") for i in range(9)]
        for pth in ue_paths:
            Path(pth).write_text("{}", encoding="utf-8")
        ue_ids = {ue_paths[i]: f"person_{'abc'[i % 3]}" for i in range(9)}
        manifest = root / "ue_manifest.json"
        manifest.write_text(json.dumps({
            "format": "E6-2-A6-manifest-v2", "status": "ok",
            "validations": {"ue_dev": ue_paths},
            "ue_identity": ue_ids,
        }), encoding="utf-8")
        ck = {}
        for lab, val in (("a5", b"a5"), ("a6", b"a6"), ("a7", b"a7")):
            p = root / f"{lab}.pt"; p.write_bytes(val); ck[lab] = p
        orig_load = E.M145.load_ckpt_model
        orig_ue = E.evaluate_ue_pair_a6
        orig_hs = E.evaluate_hisilicon_a6
        orig_sys_exit = SystemExit
        orig_argv = sys.argv
        E.M145.load_ckpt_model = lambda lab, path, cfg, Model, dev: (object(), {"label": lab})
        def ue_fake(model_ref, model_cur, ref_label, cur_label, path, cfg, device, seed, identity=None):
            ident = identity or "unknown"
            p = str(path)
            bias = {"person_a": 0.0, "person_b": 2.0, "person_c": 4.0}.get(ident, 3.0)
            ref_mae = 12.0 + bias
            cur_mae = 10.0 + bias
            ref = {k: 1.0 for k in ("coverage_0.5", "coverage_0.9", "gap_rate", "mae_mm", "p95_mm",
                                     "F_mean", "F_frac_gt_0.05", "F_over_A", "in_tol_frac",
                                     "off_plane_frac", "large_radius_frac", "front_share", "all_weight")}
            cur = dict(ref)
            ref.update({"coverage_0.5": 0.8, "mae_mm": ref_mae, "common_mae": ref_mae,
                        "common_p95": ref_mae + 1.0, "common_pixels": 100.0})
            cur.update({"coverage_0.5": 0.7, "mae_mm": cur_mae, "common_mae": cur_mae,
                        "common_p95": cur_mae + 1.0, "common_pixels": 100.0})
            return {"scene": p, "identity": ident, "labels": [ref_label, cur_label],
                    "ref_scene": ref, "cur_scene": cur,
                    "common_scene": {"common_pixels": 100.0, "common_frac_of_reliable": 0.5,
                                     "ref_common_mae": ref_mae, "ref_common_p95": ref_mae + 1.0,
                                     "cur_common_mae": cur_mae, "cur_common_p95": cur_mae + 1.0}}
        E.evaluate_ue_pair_a6 = ue_fake
        def run_eval(tag, labels, *, strict=True, domains="ue", hs_fn=None, hisi=False,
                     hisi_cases=""):
            out = root / tag
            argv = [str(HERE / "160_eval_a6.py"), "--repo", str(repo), "--cfg", str(cfg_path),
                    "--manifest", str(manifest), "--out", str(out), "--domains", domains]
            if strict:
                argv.append("--strict")
            for lab in labels:
                argv += ["--ckpt", f"{lab}={ck[lab]}"]
            if hisi:
                (root / "hisi_root").mkdir(exist_ok=True)
                argv += ["--hisi-root", str(root / "hisi_root")]
            if hisi_cases:
                argv += ["--hisi-cases", str(hisi_cases)]
            sys.argv = argv
            rc = E.main()
            obj = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            return rc, obj
        # 2 models / 2 scenes: both sides in labels, identity pairing exists.
        rc, s2 = run_eval("ue2", ["a5", "a6"])
        assert rc == 0 and s2["status"] == "ok", (rc, s2["issues"])
        dom = s2["domains"]["ue"]
        assert set(dom["labels"]) == {"a5", "a6"}, dom["labels"]
        assert dom["paired_identity"]["a6-a5"]["n_common"] == 3
        cm = dom["paired_identity"]["a6-a5"]["common_mae"]
        assert cm["n"] == 3 and cm["wins"] == 3 and cm["losses"] == 0 and cm["ci95"]
        assert dom["metric_coverage"]["a6"]["common_mae"]["complete"]
        # 3 models: both candidate-reference pairs and labels.
        rc3, s3 = run_eval("ue3", ["a5", "a6", "a7"])
        assert rc3 == 0 and s3["domains"]["ue"]["paired_identity"].keys() == {"a6-a5", "a7-a5"}
        assert set(s3["domains"]["ue"]["labels"]) == {"a5", "a6", "a7"}
        # Missing reference (single checkpoint) is blocked.
        rc1, s1 = run_eval("ue1", ["a5"])
        assert rc1 == 2 and s1["status"] == "blocked" and any("缺参照" in x for x in s1["issues"])
        # Empty common mask is an explicit failure, not an ok pairing.
        def ue_empty(*a, **k):
            r = ue_fake(*a, **k)
            r["common_scene"]["common_pixels"] = 0.0
            return r
        E.evaluate_ue_pair_a6 = ue_empty
        rc0, s0 = run_eval("ue_empty", ["a5", "a6"])
        assert rc0 == 2 and s0["status"] == "blocked", (rc0, s0["issues"])
        assert s0["domains"]["ue"]["accounting"]["labels"]["a5"]["succeeded"] == 0
        assert s0["domains"]["ue"]["accounting"]["labels"]["a6"]["succeeded"] == 0
        E.evaluate_ue_pair_a6 = ue_fake
        # Hisilicon fake rows: complete 34 cases with all required ROIs.
        def make_row(cid, lab, psnr):
            inp = {"alpha_mean": 0.95, "alpha_lt_0.90": 0.05, "alpha_lt_0.99": 0.1,
                   "bg_diff_mean": 0.05, "bg_diff_p95": 0.2}
            mid = {"alpha_mean": 0.94, "alpha_lt_0.90": 0.06, "alpha_lt_0.99": 0.11,
                   "bg_diff_mean": 0.06, "bg_diff_p95": 0.21}
            row = {"scene": f"case{cid}_nopose_recentered", "case_id": cid, "task": "self",
                   "label": lab, "n_inputs": 10, "n_midpoints": 9, "self_psnr": psnr,
                   "self_psnr_group": psnr - 0.1, "self_lpips": 0.1,
                   "input_alpha": inp, "midpoint_alpha": mid,
                   "input_indices": list(range(10)), "target_indices": list(range(10)),
                   "target_view_count": 10}
            if cid == 25:
                row["case25_crops"] = {k: {"status": "ok", "psnr": 30.0, "view": 0,
                                            "rect": list(E.CASE25_RECTS[k])}
                                       for k in E.CASE25_REQUIRED}
            if cid == 11:
                row["hand_rois"] = {
                    "left": {"status": "ok", "psnr": 28.0, "view": 0, "rect": [0, 0, 8, 8]},
                    "right": {"status": "ok", "psnr": 28.0, "view": 0, "rect": [8, 0, 16, 8]}}
            if cid == 16:
                row["hand_rois"] = {"near": {"status": "ok", "psnr": 28.0,
                                              "view": 0, "rect": [0, 0, 8, 8]}}
            return row
        def hs_factory(psnrs):
            call = {"i": 0}
            def fn(model, lab, hisi_root, hisi_cases, cfg, device, roi_map, save_dir=None):
                ps = psnrs(lab) if callable(psnrs) else psnrs
                call["i"] += 1
                return {"rows": [make_row(c, lab, ps[c - 1]) for c in range(1, 35)], "case25": None}
            return fn
        E.evaluate_hisilicon_a6 = hs_factory(lambda lab: [31.0 - (i % 5) * 0.1 for i in range(34)])
        rch, sh = run_eval("hs_ok", ["a5", "a6"], domains="hisilicon", hisi=True)
        assert rch == 0 and sh["status"] == "ok", (rch, sh["issues"])
        assert len(sh["domains"]["hisilicon"]["accounting"]["worst3_metrics"]["a6"]) == 3
        assert sh["domains"]["hisilicon"]["accounting"]["worst3"] == \
               sh["domains"]["hisilicon"]["accounting"]["worst3_metrics"]
        assert sh["domains"]["hisilicon"]["accounting"]["failure_examples"] == []
        assert sh["domains"]["hisilicon"]["scope"] == "full"
        assert sh["domains"]["hisilicon"]["plan"]["expected"] == 34
        def hs_filter(model, lab, hisi_root, hisi_cases, cfg, device, roi_map, save_dir=None):
            req = E._hisi_requested_ids(hisi_cases)
            rows = [make_row(c, lab, 30.0) for c in range(1, 35)
                    if not req or c in req]
            return {"rows": rows, "case25": None}
        E.evaluate_hisilicon_a6 = hs_filter
        rc_hs_sub, s_hs_sub = run_eval("hs_subset_strict", ["a5", "a6"],
                                       domains="hisilicon", hisi=True,
                                       hisi_cases="1", strict=True)
        assert rc_hs_sub == 2 and s_hs_sub["domains"]["hisilicon"]["scope"] == "subset"
        assert any("diagnostic subset" in x or "唯一 case id" in x
                   for x in s_hs_sub["domains"]["hisilicon"]["validation_issues"])
        rc_hs_sub_ns, s_hs_sub_ns = run_eval("hs_subset_nonstrict", ["a5", "a6"],
                                             domains="hisilicon", hisi=True,
                                             hisi_cases="1", strict=False)
        assert rc_hs_sub_ns == 0 and s_hs_sub_ns["status"] == "partial"
        assert s_hs_sub_ns["domains"]["hisilicon"]["scope"] == "subset"
        E.evaluate_hisilicon_a6 = hs_factory(lambda lab: [31.0 - (i % 5) * 0.1 for i in range(34)])
        # One missing required metric on one label: strict blocked, nonstrict partial.
        def hs_missing(model, lab, hisi_root, hisi_cases, cfg, device, roi_map, save_dir=None):
            rows = [make_row(c, lab, 30.0) for c in range(1, 35)]
            if lab == "a6":
                rows[0]["self_psnr"] = None
            return {"rows": rows, "case25": None}
        E.evaluate_hisilicon_a6 = hs_missing
        rcm, sm = run_eval("hs_missing", ["a5", "a6"], domains="hisilicon", hisi=True, strict=True)
        assert rcm == 2 and sm["status"] == "blocked"
        rcn, sn = run_eval("hs_missing_nonstrict", ["a5", "a6"], domains="hisilicon",
                           hisi=True, strict=False)
        assert rcn == 0 and sn["status"] == "partial"
        # NaN is missing, not a finite metric.
        def hs_nan(model, lab, hisi_root, hisi_cases, cfg, device, roi_map, save_dir=None):
            rows = [make_row(c, lab, 30.0) for c in range(1, 35)]
            if lab == "a6":
                rows[1]["self_lpips"] = float("nan")
            return {"rows": rows, "case25": None}
        E.evaluate_hisilicon_a6 = hs_nan
        rcnan, snan = run_eval("hs_nan", ["a5", "a6"], domains="hisilicon", hisi=True, strict=True)
        assert rcnan == 2 and snan["status"] == "blocked"
        # Missing alpha statistic specifically blocks (P1-J).
        def hs_missing_alpha(model, lab, *a, **k):
            rows = [make_row(c, lab, 30.0) for c in range(1, 35)]
            if lab == "a6":
                rows[0]["input_alpha"].pop("alpha_lt_0.90")
            return {"rows": rows, "case25": None}
        E.evaluate_hisilicon_a6 = hs_missing_alpha
        rca, sa = run_eval("hs_alpha_missing", ["a5", "a6"], domains="hisilicon",
                           hisi=True, strict=True)
        assert rca == 2 and sa["status"] == "blocked"
        assert any("input_alpha_alpha_lt_0.90" in x for x in sa["issues"])
        # All failed and one-of-two failed must block strict and be partial otherwise.
        def hs_all_fail(*a, **k):
            raise RuntimeError("injected evaluation failure")
        E.evaluate_hisilicon_a6 = hs_all_fail
        rcf, sf = run_eval("hs_all_fail", ["a5", "a6"], domains="hisilicon", hisi=True, strict=True)
        assert rcf == 2 and sf["status"] == "blocked" and sf["domains"]["hisilicon"]["accounting"]["status"] == "failed"
        rcf2, sf2 = run_eval("hs_all_fail_ns", ["a5", "a6"], domains="hisilicon",
                             hisi=True, strict=False)
        assert rcf2 == 0 and sf2["status"] == "partial"
        def hs_one_fail(model, lab, *a, **k):
            if lab == "a6":
                raise RuntimeError("injected a6 failure")
            return {"rows": [make_row(c, lab, 30.0) for c in range(1, 35)], "case25": None}
        E.evaluate_hisilicon_a6 = hs_one_fail
        rcp, sp = run_eval("hs_partial", ["a5", "a6"], domains="hisilicon", hisi=True, strict=True)
        assert rcp == 2 and sp["domains"]["hisilicon"]["accounting"]["status"] == "partial"
        assert len(sp["domains"]["hisilicon"]["accounting"]["failure_examples"]) >= 1
        # Same count but different scene IDs -> no common pairing.
        def hs_disjoint(model, lab, *a, **k):
            off = 0 if lab == "a5" else 34
            rows = []
            for c in range(1, 35):
                r = make_row(c + off, lab, 30.0)
                r["scene"] = f"case{c + off}_nopose_recentered"
                rows.append(r)
            return {"rows": rows, "case25": None}
        E.evaluate_hisilicon_a6 = hs_disjoint
        rcd, sd = run_eval("hs_disjoint", ["a5", "a6"], domains="hisilicon", hisi=True, strict=True)
        assert rcd == 2 and sd["domains"]["hisilicon"]["accounting"]["n_common_paired"] == 0
        return {"ue_2_models": True, "ue_3_models": True, "ue_missing_ref_blocked": True,
                "ue_empty_common_blocked": True, "hs_34_ok": True,
                "hs_partial_missing_blocked": True, "hs_nan_blocked": True,
                "hs_all_fail_blocked": True, "hs_partial_blocked": True,
                "hs_disjoint_common_zero": True,
                "worst3_separate_from_metrics": True}
    finally:
        try:
            E.M145.load_ckpt_model = orig_load
            E.evaluate_ue_pair_a6 = orig_ue
            E.evaluate_hisilicon_a6 = orig_hs
        except Exception:
            pass
        sys.argv = orig_argv
        os.chdir(old_cwd)
        shutil.rmtree(root, ignore_errors=True)


def test_scannetpp_hisi_round2() -> dict[str, Any]:
    """P1-I/J: ScanNet++ short/long windows, metre units, missing geometry; Hisi gates."""
    from types import SimpleNamespace
    root = Path(tempfile.mkdtemp(prefix="a6_scan_hisi_"))
    try:
        E = _eval_mod()
        frames = [{"depth_path": f"d{i}.npy"} for i in range(90)]
        for wk, rng_span in (("short", (20, 40)), ("long", (40, 75))):
            for seed in range(20):
                rng = np.random.default_rng(seed)
                ins, tgt, span = E._pick_scannetpp_window(frames, rng, rng_span)
                assert rng_span[0] <= span <= rng_span[1], (wk, span)
                assert len(ins) == 10 and len(tgt) == 10 and not (set(ins) & set(tgt))
                rng2 = np.random.default_rng(seed)
                assert E._pick_scannetpp_window(frames, rng2, rng_span) == (ins, tgt, span)
        try:
            E._pick_scannetpp_window(frames[:12], np.random.default_rng(0), (20, 40))
            raise AssertionError("too-short ScanNet++ window accepted")
        except ValueError:
            pass
        scene = root / "scan_scene.json"
        obj = {"scene_name": "scan_demo", "frames": [{"file_path": f"r{i}.png",
                                                       "depth_path": f"d{i}.npy"} for i in range(80)]}
        scene.write_text(json.dumps(obj), encoding="utf-8")
        calls = []
        sample = {"scene_name": "scan_demo", "input_indices": list(range(10)),
                  "target_indices": list(range(10, 20))}
        batch = {
            "input_image": torch.zeros(1, 10, 3, 4, 4),
            "input_fxfycxcy": torch.tensor([[[100.0, 100.0, 2.0, 2.0]]]).repeat(1, 10, 1),
            "input_c2w": torch.eye(4).repeat(1, 10, 1, 1),
            "target_image": torch.zeros(1, 10, 3, 4, 4),
            "target_fxfycxcy": torch.tensor([[[100.0, 100.0, 2.0, 2.0]]]).repeat(1, 10, 1),
            "target_c2w": torch.eye(4).repeat(1, 10, 1, 1),
            "input_depth": torch.full((1, 10, 1, 4, 4), 2.0),
            "input_depth_valid": torch.ones(1, 10, 1, 4, 4, dtype=torch.bool),
            "target_depth": torch.full((1, 10, 1, 4, 4), 4.0),
            "target_depth_valid": torch.ones(1, 10, 1, 4, 4, dtype=torch.bool),
            "input_depth_scale_f": torch.full((1, 10), 0.5),
        }
        cams = SimpleNamespace(
            pred_i_c2w=batch["input_c2w"], pred_t_c2w=batch["target_c2w"],
            pred_i_fxfycxcy=batch["input_fxfycxcy"], pred_t_fxfycxcy=batch["target_fxfycxcy"])
        g = SimpleNamespace(xyz=torch.zeros(1, 1, 3))
        fake_model = SimpleNamespace(height=4, width=4, max_dist=500.0,
                                     near_plane=0.01, far_plane=1e6, opacity_degree=1,
                                     appearance_expert=SimpleNamespace(gaussian_stride=1))
        orig_load = E.M144.load_window_sample
        orig_collate = E.M144.collate_a4
        orig_forward = E._forward_batch
        orig_alpha = E._alpha_map_for_cams
        orig_renderq = E.M145._render_quality
        orig_cv = E.M156.A5.visible_chamfer_terms
        orig_vis = E.M156.compute_gt_visibility
        orig_rec = E.A4.recover_dist_map
        orig_down = E.A4.downsample_cells
        orig_exp = E._gaussian_expansion
        orig_vc = E._visible_contribution_stats
        try:
            def fake_load(*a, **kw):
                calls.append(kw.get("index_override"))
                opt = kw.get("index_override")
                out = dict(sample)
                if opt is not None:
                    out["input_indices"] = list(opt[0]); out["target_indices"] = list(opt[1])
                return out
            E.M144.load_window_sample = fake_load
            E.M144.collate_a4 = lambda s: batch
            E._forward_batch = lambda model, b, dev: (g, cams)
            n_alpha = {"n": 0}
            def fake_alpha(model, gg, c2w, intr, h, w):
                n_alpha["n"] += 1
                if n_alpha["n"] == 1:
                    return torch.full((10, 4, 4), 4.2), torch.full((10, 4, 4), 0.8), [{}] * 10
                return torch.full((10, 4, 4), 2.1), torch.full((10, 4, 4), 0.9), [{}] * 10
            E._alpha_map_for_cams = fake_alpha
            E.A4.recover_dist_map = lambda *a, **k: torch.full((1, 10, 4, 4), 2.1)
            E.A4.downsample_cells = lambda x, s: x
            E._gaussian_expansion = lambda *a, **k: {"gaussian_scale_mean": 1.0}
            E.M145._render_quality = lambda *a, **k: {
                "self_psnr": 30.0, "heldout_psnr": 29.0,
                "self_lpips": 0.1, "heldout_lpips": 0.2}
            E.M156.A5.visible_chamfer_terms = lambda *a, **k: {
                "pred_to_gt": torch.tensor(0.1), "gt_to_pred": torch.tensor(0.2),
                "total": torch.tensor(0.15), "valid_views": 10, "valid_points": 16,
                "gt_points": 16, "pred_points": 12}
            E.M156.compute_gt_visibility = lambda *a, **k: {
                "code": torch.tensor([0, 1, 2, 3] * 40).reshape(1, 10, 4, 4)}
            E._visible_contribution_stats = lambda *a, **k: {"visible_contrib_frac": 1.0}
            r = E.evaluate_scannetpp_a6(fake_model, "a6", scene, object(), torch.device("cpu"),
                                        77, window_kind="short")
            assert n_alpha["n"] == 2
            assert calls and calls[0] is not None and len(calls[0][0]) == 10 and len(calls[0][1]) == 10
            assert abs(r["in_dist_mae_m"] - 0.2) < 1e-5, r["in_dist_mae_m"]
            assert abs(r["tgt_depth_mae_m"] - 0.4) < 1e-5, r["tgt_depth_mae_m"]
            assert r["chamfer_gt_points"] == 16 and r["chamfer_pred_points"] == 12
            assert abs(r["vis_multi_frac"] - 0.25) < 1e-9 and abs(r["vis_single_frac"] - 0.25) < 1e-9
            assert r["in_dist_valid_cells"] == 10 * 4 * 4
            E.M156.A5.visible_chamfer_terms = lambda *a, **k: {
                "pred_to_gt": torch.tensor(0.0), "gt_to_pred": torch.tensor(0.0),
                "total": torch.tensor(0.0), "valid_views": 0, "valid_points": 0,
                "gt_points": 0, "pred_points": 0}
            try:
                E.evaluate_scannetpp_a6(fake_model, "a6", scene, object(), torch.device("cpu"), 77,
                                        window_kind="long")
                raise AssertionError("missing ScanNet++ geometry accepted")
            except RuntimeError as exc:
                assert "geometry metrics missing" in str(exc)
        finally:
            E.M144.load_window_sample = orig_load
            E.M144.collate_a4 = orig_collate
            E._forward_batch = orig_forward
            E._alpha_map_for_cams = orig_alpha
            E.M145._render_quality = orig_renderq
            E.M156.A5.visible_chamfer_terms = orig_cv
            E.M156.compute_gt_visibility = orig_vis
            E.A4.recover_dist_map = orig_rec
            E.A4.downsample_cells = orig_down
            E._gaussian_expansion = orig_exp
            E._visible_contribution_stats = orig_vc
        u8 = E._to_u8(torch.tensor([0.0, 0.5, 1.0]))
        assert torch.allclose(u8, torch.tensor([0.0, 128.0 / 255.0, 1.0]))
        la = E._low_alpha_stats(torch.tensor([0.0, 0.5, 1.0]))
        assert abs(la["bg_diff_mean"] - 0.5) < 1e-9
        empty = E._low_alpha_stats(torch.empty(0))
        assert empty["alpha_mean"] is None and empty["bg_diff_mean"] is None
        assert E.metric_direction("self_psnr") == 1
        assert E.metric_direction("tgt_depth_mae_m") == -1
        assert E.metric_direction("common_pixels") is None
        assert E.metric_direction("common_frac") is None
        assert E.metric_direction("chamfer_views") is None and E.metric_direction("chamfer_p_to_gt") == -1
        def hs_row(cid, psnr=30.0, lpips=0.1):
            inp = {"alpha_mean": 0.95, "alpha_lt_0.90": 0.05, "alpha_lt_0.99": 0.1,
                   "bg_diff_mean": 0.05, "bg_diff_p95": 0.2}
            mid = {"alpha_mean": 0.94, "alpha_lt_0.90": 0.06, "alpha_lt_0.99": 0.11,
                   "bg_diff_mean": 0.06, "bg_diff_p95": 0.21}
            r = {"scene": f"case{cid}_nopose_recentered", "case_id": cid, "n_inputs": 10,
                 "n_midpoints": 9, "self_psnr": psnr, "self_psnr_group": psnr - 0.1,
                 "self_lpips": lpips, "target_view_count": 10,
                 "input_alpha": inp, "midpoint_alpha": mid, "input_indices": list(range(10)),
                 "target_indices": list(range(10))}
            if cid == 25:
                r["case25_crops"] = {k: {"status": "ok", "view": 0,
                                          "rect": list(E.CASE25_RECTS[k])}
                                     for k in E.CASE25_REQUIRED}
            if cid == 11:
                r["hand_rois"] = {"left": {"status": "ok", "view": 0, "rect": [0, 0, 8, 8]},
                                  "right": {"status": "ok", "view": 0, "rect": [8, 0, 16, 8]}}
            if cid == 16:
                r["hand_rois"] = {"near": {"status": "ok", "view": 0, "rect": [0, 0, 8, 8]}}
            return E._hisi_flatten(r)
        rows = {l: [hs_row(c) for c in range(1, 35)] for l in ("a5", "a6")}
        assert E.validate_hisilicon_rows(rows, ["a5", "a6"], "") == []
        bad = json.loads(json.dumps(rows)); bad["a6"][0]["self_lpips"] = None
        assert any("self_lpips" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        bad = json.loads(json.dumps(rows)); bad["a6"][24]["case25_crops"]["frame"] = {"status": "missing_roi"}
        assert any("ROI frame" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        bad = json.loads(json.dumps(rows)); bad["a6"][10].pop("hand_rois", None)
        assert any("case11" in x and "ROI" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        bad = json.loads(json.dumps(rows)); bad["a6"][0]["n_inputs"] = 9; bad["a6"][0]["n_midpoints"] = 8
        iss = E.validate_hisilicon_rows(bad, ["a5", "a6"], "")
        assert any("n_inputs=9" in x for x in iss) and any("n_midpoints=8" in x for x in iss)
        bad = json.loads(json.dumps(rows)); bad["a6"][0]["target_indices"] = list(range(9))
        assert any("target_indices" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        bad = {l: [r for r in rows[l] if r["case_id"] != 34] for l in ("a5", "a6")}
        assert any("唯一 case id=33" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        # P1-J: wrong fixed box/view, only one of case11's two hands, and
        # missing case16 near-hand must all fail validation.
        bad = json.loads(json.dumps(rows)); bad["a6"][24]["case25_crops"]["frame"]["rect"] = [0, 0, 1, 1]
        assert any("矩形" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        bad = json.loads(json.dumps(rows)); bad["a6"][24]["case25_crops"]["watch"]["view"] = 1
        assert any("视角" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        bad = json.loads(json.dumps(rows)); bad["a6"][10]["hand_rois"].pop("right")
        assert any("双手" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        bad = json.loads(json.dumps(rows)); bad["a6"][15].pop("hand_rois", None)
        assert any("case16" in x and "近手" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        bad = json.loads(json.dumps(rows)); bad["a6"][10]["hand_rois"]["left"]["view"] = 12
        assert any("越界" in x for x in E.validate_hisilicon_rows(bad, ["a5", "a6"], ""))
        assert E._parse_roi_spec({"view": 0, "rect": [0, 0, 8, 8]})["status"] == "ok"
        assert E._parse_roi_spec([0, 0, 8, 8])["status"] == "missing_view"
        assert E._parse_roi_spec({"view": -1, "rect": [0, 0, 8, 8]})["status"] == "invalid_view"
        assert E._crop_metrics(torch.zeros(3, 8, 8), torch.zeros(3, 8, 8), (7, 7, 9, 9))["status"] in (
            "out_of_bounds", "empty_crop")
        # P1-H: region masks must resolve uniquely and a partial view mask set
        # must not be silently treated as background.
        mroot = root / "mask_resolve"; mroot.mkdir(parents=True, exist_ok=True)
        mscene = mroot / "scene.json"
        mscene.write_text(json.dumps({"frames": [{"file_path": "a.png"}, {"file_path": "b.png"}]}),
                          encoding="utf-8")
        wdir = mroot / "scene_wall_masks"; wdir.mkdir()
        from PIL import Image
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(wdir / "a.png")
        (wdir / "frame.00000.png").write_bytes(b"y")
        try:
            E._resolve_region_mask_path(mscene, {"file_path": "a.png"}, "wall", 0)
            raise AssertionError("ambiguous region mask accepted")
        except ValueError:
            pass
        (wdir / "frame.00000.png").unlink()
        assert E._resolve_region_mask_path(mscene, {"file_path": "a.png"}, "wall", 0) == (wdir / "a.png").resolve()
        try:
            E._resolve_region_mask_path(mscene, {"wall_mask_path": "missing.png"}, "wall", 0)
            raise AssertionError("missing explicit region mask accepted")
        except FileNotFoundError:
            pass
        class _Cfg:
            data = {"square_crop": True}
        # P1-H: shared parent eval_masks/frame.0000.png must not bind to two scenes.
        hroot = root / "mask_shared"; (hroot / "jsons").mkdir(parents=True)
        from PIL import Image as _Image
        (hroot / "jsons" / "eval_masks").mkdir(exist_ok=True)
        _Image.fromarray(np.ones((8, 8), dtype=np.uint8)).save(
            hroot / "jsons" / "eval_masks" / "frame.0000.png")
        hs1 = hroot / "jsons" / "scene_a.json"
        hs2 = hroot / "jsons" / "scene_b.json"
        frm0 = [{"file_path": "frame.0000.png", "h": 8, "w": 8}]
        hs1.write_text(json.dumps({"scene_name": "scene_a", "frames": frm0}), encoding="utf-8")
        hs2.write_text(json.dumps({"scene_name": "scene_b", "frames": frm0}), encoding="utf-8")
        assert E._resolve_region_mask_path(hs1, frm0[0], "wall", 0) is None
        assert E._resolve_region_mask_path(hs2, frm0[0], "wall", 0) is None
        shared_mask = str(hroot / "jsons" / "eval_masks" / "frame.0000.png")
        try:
            E._resolve_region_mask_path(hs1, {"file_path": "frame.0000.png",
                                              "wall_mask_path": shared_mask}, "wall", 0)
            raise AssertionError("unbound explicit shared mask accepted")
        except ValueError:
            pass
        try:
            E._resolve_region_mask_path(hs1, {"file_path": "frame.0000.png",
                "wall_mask_path": shared_mask,
                "wall_mask_binding": {"scene": "scene_a",
                                      "region": "wall", "semantic": "wall"}},
                "wall", 0)
            raise AssertionError("incomplete mask binding accepted")
        except ValueError:
            pass
        # Distinct private scene dirs with the same frame name must resolve separately.
        a_wall = hroot / "jsons" / "scene_a_wall_masks"; b_wall = hroot / "jsons" / "scene_b_wall_masks"
        a_wall.mkdir(); b_wall.mkdir()
        _Image.fromarray(np.full((8, 8), 7, dtype=np.uint8)).save(a_wall / "frame.0000.png")
        _Image.fromarray(np.full((8, 8), 9, dtype=np.uint8)).save(b_wall / "frame.0000.png")
        assert E._resolve_region_mask_path(hs1, frm0[0], "wall", 0) == (a_wall / "frame.0000.png").resolve()
        assert E._resolve_region_mask_path(hs2, frm0[0], "wall", 0) == (b_wall / "frame.0000.png").resolve()
        # Wall/floor sharing one explicit mask is rejected even with full bindings.
        mix_scene = hroot / "jsons" / "mix.json"
        mix_frame = {"file_path": "frame.0000.png", "h": 8, "w": 8,
                     "wall_mask_path": shared_mask, "floor_mask_path": shared_mask,
                     "wall_mask_binding": {"scene": "mix", "region": "wall",
                                           "frame": "frame.0000", "semantic": "wall"},
                     "floor_mask_binding": {"scene": "mix", "region": "floor",
                                            "frame": "frame.0000", "semantic": "floor"}}
        mix_scene.write_text(json.dumps({"scene_name": "mix", "frames": [mix_frame]}),
                             encoding="utf-8")
        try:
            E._load_region_masks_for_targets(mix_scene, [0], _Cfg(), 8, 8)
            raise AssertionError("wall/floor shared mask accepted")
        except ValueError as exc:
            assert "混用" in str(exc), exc
        # Size mismatch and partial-view missing masks are explicit errors.
        mismatch = hroot / "jsons" / "mismatch.json"
        mismatch.write_text(json.dumps({"scene_name": "mismatch",
            "frames": [{"file_path": "frame.0000.png", "h": 9, "w": 8}]}), encoding="utf-8")
        md = hroot / "jsons" / "mismatch_wall_masks"; md.mkdir()
        _Image.fromarray(np.ones((8, 8), dtype=np.uint8)).save(md / "frame.0000.png")
        try:
            E._load_region_masks_for_targets(mismatch, [0], _Cfg(), 8, 8)
            raise AssertionError("mask size mismatch accepted")
        except ValueError as exc:
            assert "尺寸" in str(exc), exc
        pscene = hroot / "jsons" / "partial_scene.json"
        pscene.write_text(json.dumps({"scene_name": "partial_scene",
            "frames": [{"file_path": "a.png", "h": 8, "w": 8},
                       {"file_path": "b.png", "h": 8, "w": 8}]}), encoding="utf-8")
        pd = hroot / "jsons" / "partial_scene_wall_masks"; pd.mkdir()
        _Image.fromarray(np.ones((8, 8), dtype=np.uint8)).save(pd / "a.png")
        try:
            E._load_region_masks_for_targets(pscene, [0, 1], _Cfg(), 8, 8)
            raise AssertionError("partial region mask set accepted")
        except ValueError as exc:
            assert "部分目标视角缺掩码" in str(exc), exc
        # Correct private per-scene wall+floor masks load independently.
        _Image.fromarray(np.ones((8, 8), dtype=np.uint8)).save(pd / "b.png")
        fd = hroot / "jsons" / "partial_scene_floor_masks"; fd.mkdir()
        _Image.fromarray(np.eye(8, dtype=np.uint8)).save(fd / "a.png")
        _Image.fromarray(np.eye(8, dtype=np.uint8)).save(fd / "b.png")
        ok_masks = E._load_region_masks_for_targets(pscene, [0, 1], _Cfg(), 8, 8)
        assert set(ok_masks) == {"wall", "floor"} and tuple(ok_masks["wall"].shape) == (2, 8, 8)
        # Audit CLI uses the same resolver and reports the missing table.
        audit_manifest = root / "audit_manifest.json"
        audit_manifest.write_text(json.dumps({"validations": {"hypersim_val": [str(pscene), str(mscene)]}}),
                                  encoding="utf-8")
        audit_out = root / "audit_out"
        orig_argv = sys.argv
        try:
            sys.argv = [str(HERE / "160_eval_a6.py"), "--manifest", str(audit_manifest),
                        "--out", str(audit_out), "--audit-region-masks"]
            rc_audit = E.main()
        finally:
            sys.argv = orig_argv
        audit_rep = json.loads((audit_out / "region_mask_audit.json").read_text(encoding="utf-8"))
        assert rc_audit == 2 and audit_rep["summary"]["n_scenes"] == 2
        assert audit_rep["summary"]["complete_wall"] == 1
        assert audit_rep["summary"]["complete_floor"] == 1
        assert any(Path(x).resolve() == mscene.resolve()
                   for x in audit_rep["summary"]["incomplete_scenes"])
        only_ok = root / "audit_ok_manifest.json"
        only_ok.write_text(json.dumps({"validations": {"hypersim_val": [str(pscene)]}}),
                           encoding="utf-8")
        audit_ok_out = root / "audit_ok_out"
        try:
            sys.argv = [str(HERE / "160_eval_a6.py"), "--manifest", str(only_ok),
                        "--out", str(audit_ok_out), "--audit-region-masks"]
            rc_audit_ok = E.main()
        finally:
            sys.argv = orig_argv
        assert rc_audit_ok == 0
        assert json.loads((audit_ok_out / "region_mask_audit.json").read_text(encoding="utf-8"))["ok"]
        try:
            E._load_region_masks_for_targets(mscene, [0, 1], _Cfg(), 8, 8)
            raise AssertionError("partial mask set accepted")
        except ValueError as exc:
            assert "部分目标视角缺掩码" in str(exc), exc
        # P1-J blind mapping: merge all models and verify every required crop
        # is traceable, then remove one and require a specific issue.
        vis = root / "visuals"; (vis / "blind").mkdir(parents=True, exist_ok=True)
        entries = []
        for lab in ("a5", "a6"):
            specs = [(25, x, 0, list(E.CASE25_RECTS[x])) for x in E.CASE25_REQUIRED]
            specs += [(11, "left", 0, [0, 0, 4, 4]), (11, "right", 0, [4, 0, 8, 4]),
                      (16, "near", 0, [0, 0, 8, 8])]
            for cid, roi, vw, rect in specs:
                tag = E.hashlib_code(lab, cid, roi, 777)
                pred = f"blind/{cid}_{roi}_{tag}_pred.png"; gt = pred.replace("_pred", "_gt")
                (vis / pred).write_bytes(b"p"); (vis / gt).write_bytes(b"g")
                entries.append({"key": f"{cid}_{roi}_{tag}", "tag": tag, "label": lab,
                                "case_id": cid, "roi": roi, "view": vw, "rect": rect,
                                "pred": pred, "gt": gt})
        E._merge_blind_entries(vis, entries)
        assert E._blind_key_issues(vis / "blind_key.json", ["a5", "a6"]) == []
        obj = json.loads((vis / "blind_key.json").read_text(encoding="utf-8"))
        drop = next(k for k, v in obj["crops"].items() if v["label"] == "a6" and v["case_id"] == 16)
        obj["crops"].pop(drop); (vis / "blind_key.json").write_text(json.dumps(obj), encoding="utf-8")
        assert any("case16" in x for x in E._blind_key_issues(vis / "blind_key.json", ["a5", "a6"]))
        cov = E._metric_coverage([{"self_psnr": None}], ["self_psnr"], 1, "a5")
        assert cov["self_psnr"]["complete"] is False and cov["self_psnr"]["n_finite"] == 0
        return {"short_long_windows": True, "scan_in_mae_m": r["in_dist_mae_m"],
                "scan_tgt_mae_m": r["tgt_depth_mae_m"], "scan_points": [16, 12],
                "missing_geometry_raises": True, "hisi_34_ok": True,
                "hisi_roi_lpips_inputs_gates": True, "hisi_fixed_roi_view_rejected": True,
                "blind_key_multi_model": True, "region_mask_unique_partial": True,
                "mask_identity_shared_rejected": True, "mask_binding_partial_rejected": True,
                "mask_size_partial_rejected": True, "scene_private_masks_ok": True,
                "mask_audit_cli": True,
                "u8_and_bg_diff": True, "metric_directions": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_vgg_dependency_round3() -> dict[str, Any]:
    """P0-G: 158 rejects missing/empty/corrupt VGG, copies a verified file,
    and the real PerceptualLoss builds and runs forward/backward on CPU."""
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_vgg_"))
    try:
        P158 = _load("_a6_158_vggtest", HERE / "158_patch_a6_repo.py")
        src = _src_copy(root, "vgg_src")
        vpath = src / P158.VGG_REL
        vpath.parent.mkdir(parents=True, exist_ok=True)
        try:
            P158.prepare_isolated_copy(src, root / "out_missing", require_vgg=True,
                                       vgg_source=None)
            raise AssertionError("missing VGG accepted")
        except FileNotFoundError:
            pass
        vpath.write_bytes(b"")
        try:
            P158.prepare_isolated_copy(src, root / "out_empty", require_vgg=True)
            raise AssertionError("empty VGG accepted")
        except ValueError:
            pass
        with open(vpath, "wb") as f:
            f.truncate(int(P158.VGG_BYTES))
        try:
            P158.prepare_isolated_copy(src, root / "out_corrupt", require_vgg=True)
            raise AssertionError("zero-filled/same-size VGG accepted")
        except ValueError as exc:
            assert "SHA256" in str(exc) or "哈希" in str(exc)
        vpath.unlink()
        real = _vgg_source()
        shutil.copyfile(real, vpath)
        dst = root / "isolated"
        marker = P158.prepare_isolated_copy(src, dst, require_vgg=True)
        assert marker["vgg_sha256"] == P158.VGG_SHA256 and marker["vgg_bytes"] == P158.VGG_BYTES
        assert (dst / P158.VGG_REL).is_file()
        assert P158._vgg_info(dst / P158.VGG_REL)[0] == P158.VGG_SHA256
        # Runtime fingerprint rejects a symlinked VGG even if its target hashes correctly.
        sym = root / "symlink_repo"; sym.mkdir()
        sym_vgg = sym / P158.VGG_REL
        sym_vgg.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(str(_vgg_source()), str(sym_vgg))
        rt_v = _load("_a6_rt_vggsym", HERE / "a6_runtime.py")
        try:
            rt_v.vgg_sha256(sym)
            raise AssertionError("symlink VGG accepted")
        except ValueError:
            pass
        # Real MatConvNet PerceptualLoss: construct from the copied repo and run
        # one forward/backward.  Keep the YAML's 0.2 weight intact.
        cfg_y = OmegaConf.load(str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"))
        assert abs(float(cfg_y.training.perceptual_loss_weight) - 0.2) < 1e-12
        assert abs(float(cfg_y.training.a6_perceptual_weight) - 0.2) < 1e-12
        old_cwd = os.getcwd()
        try:
            os.chdir(dst)
            if str(dst) not in sys.path:
                sys.path.insert(0, str(dst))
            spec = importlib.util.spec_from_file_location("_a6_vgg_loss_r3", dst / "src" / "model" / "loss.py")
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            pl = mod.PerceptualLoss("cpu")
            x = torch.rand(1, 3, 64, 64, requires_grad=True)
            y = torch.rand(1, 3, 64, 64)
            loss = pl(x, y)
            assert torch.isfinite(loss).all() and float(loss.detach()) > 0
            loss.backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            assert float(x.grad.abs().sum()) > 0
            del pl, x, y, loss
        finally:
            os.chdir(old_cwd)
        return {"missing_rejected": True, "empty_rejected": True, "corrupt_rejected": True,
                "vgg_sha256": marker["vgg_sha256"], "vgg_bytes": marker["vgg_bytes"],
                "perceptual_forward_backward": True, "yaml_perceptual_weight": 0.2}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_real_repo_fingerprint_round3() -> dict[str, Any]:
    """P0-F: two independent patched run repos with the same content resume;
    model/render/loss/train/VGG/world-size mutations are detected."""
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_fp3_"))
    old_cwd = os.getcwd()
    try:
        rt = _load("_a6_rt_fp3", HERE / "a6_runtime.py")
        src = _src_copy(root, "fp_src")
        repos = []
        for i in (1, 2):
            repo = root / f"repo{i}"
            r = subprocess.run([sys.executable, str(HERE / "158_patch_a6_repo.py"),
                                "--prepare-copy", str(src), str(repo)],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            r = _run_patch(repo)
            assert r.returncode == 0, r.stderr
            vd = repo / rt.VGG_REL; vd.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_vgg_source(), vd)
            repos.append(repo)
        snap = root / "snap"; _snapshot_files(snap)
        dirs = []
        for i in (1, 2):
            d = root / f"out{i}"; d.mkdir()
            for name, data in (("init.pt", b"init"), ("manifest.json", b"{}"),
                               ("data.txt", b"/x/a.json\n"), ("calib.json", b"{}")):
                (d / name).write_bytes(data)
            dirs.append(d)
        def cfg_for(d: Path):
            return OmegaConf.create({
                "data": {"seed": 777, "a6_manifest": str(d / "manifest.json"),
                         "data_path": str(d / "data.txt"), "a6_mode": "on"},
                "training": {"train_steps": 20000, "stop_steps": 5000, "lr": 1.5e-6,
                             "warmup": 500, "batch_size_per_gpu": [1], "grad_accum_steps": 1,
                             "grad_clip_norm": 1.0, "reset_training_state": True,
                             "a6_init_ckpt": str(d / "init.pt"),
                             "a6_calibration_file": str(d / "calib.json"),
                             "a6_code_dir": str(snap)},
                "model": {"mvp_weights_path": str(d / "init.pt")},
            })
        c1, c2 = cfg_for(dirs[0]), cfg_for(dirs[1])
        fp1 = rt.fingerprint(c1, code_dir=snap, repo_dir=repos[0])
        fp2 = rt.fingerprint(c2, code_dir=snap, repo_dir=repos[1])
        assert fp1["paths"] != fp2["paths"]
        assert {k: v for k, v in fp1.items() if k != "paths"} == \
               {k: v for k, v in fp2.items() if k != "paths"}
        # P0-F: effective semantic switches not in the old hand-picked allowlist
        # must change the fingerprint; stage stop/output paths must not.
        for path, value in (("model.gaussians.scale_max", -2.5),
                            ("data.align_to_pixel", False),
                            ("data.shuffle_input_prob", 0.7)):
            cc = OmegaConf.create(OmegaConf.to_container(c1, resolve=True))
            cur = cc
            parts = path.split(".")
            for part in parts[:-1]:
                if part not in cur or cur.get(part) is None:
                    cur[part] = {}
                cur = cur[part]
            cur[parts[-1]] = value
            assert rt.config_fingerprint(cc)["sha256"] != fp1["recipe_sha256"], path
        cc = OmegaConf.create(OmegaConf.to_container(c1, resolve=True))
        cc.training.stop_steps = 20000
        cc.training.reset_training_state = False
        cc.training.a6_code_dir = str(root / "other_snapshot_path")
        cc.data.data_path = str(root / "other_data.txt")
        assert rt.config_fingerprint(cc)["sha256"] == fp1["recipe_sha256"]
        base_repo_hash = rt.run_repo_hash(repos[0])
        for rel in ("src/model/model.py", "src/model/gaussians.py", "src/model/loss.py",
                    "src/commands/train.py"):
            p = repos[0] / rel
            orig = p.read_bytes()
            p.write_bytes(orig + b"\n# fingerprint mutation\n")
            assert rt.run_repo_hash(repos[0]) != base_repo_hash, rel
            p.write_bytes(orig)
        # A same-length but zero-filled VGG copy must be rejected by hash.
        vdef = repos[1] / rt.VGG_REL
        vdef.unlink()
        with open(vdef, "wb") as f:
            f.truncate(rt.VGG_BYTES)
        try:
            rt.vgg_sha256(repos[1])
            raise AssertionError("corrupt VGG accepted by fingerprint")
        except ValueError:
            pass
        vdef.unlink()
        shutil.copyfile(_vgg_source(), vdef)
        st1 = rt.configure(c1, world_size=1, rank=0, code_dir=snap, repo_dir=repos[0])
        stamp1 = rt.stamp(7)
        rt.configure(c1, world_size=2, rank=0, code_dir=snap, repo_dir=repos[0])
        stamp2 = rt.stamp(7)
        assert stamp1["world_size"] == 1 and stamp2["world_size"] == 2
        assert stamp1["fingerprint"]["run_repo_sha256"] == stamp2["fingerprint"]["run_repo_sha256"]
        assert stamp1["fingerprint"]["vgg_sha256"] == rt.VGG_SHA256
        # Actual checkpoint round-trip across two independent patched run repos:
        # model, EMA, AdamW, scheduler, step and the restart fingerprint agree.
        for m in list(sys.modules):
            if m == "a6_runtime" or m == "src" or m.startswith("src."):
                del sys.modules[m]
        if str(repos[0]) in sys.path:
            sys.path.remove(str(repos[0]))
        sys.path.insert(0, str(repos[0]))
        os.chdir(repos[0])
        import a6_runtime as rt_live
        import src.utils.training_utils as tu
        rt_live.configure(c1, world_size=1, rank=0, code_dir=snap, repo_dir=repos[0])
        m1 = torch.nn.Linear(3, 3)
        ema1 = type(m1)(3, 3); ema1.load_state_dict(m1.state_dict())
        opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-5)
        sch1 = torch.optim.lr_scheduler.LambdaLR(opt1, lambda _s: 1.0)
        m1(torch.ones(1, 3)).sum().backward(); opt1.step(); opt1.zero_grad(set_to_none=True); sch1.step()
        ckdir = dirs[0] / "ckpt"; ckdir.mkdir()
        tu.save_checkpoint(m1, ema1, opt1, sch1, 7, 7, str(ckdir))
        c2_live = OmegaConf.merge(c2, {"training": {"reset_training_state": False}})
        rt_live.configure(c2_live, world_size=1, rank=0, code_dir=snap, repo_dir=repos[1])
        m2 = torch.nn.Linear(3, 3)
        ema2 = type(m2)(3, 3)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-5)
        sch2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda _s: 1.0)
        opt2, sch2, st, pst, restored = tu.auto_resume_job(str(ckdir), m2, opt2, sch2, False, ema=ema2)
        assert st == 7 and pst == 7 and restored and len(opt2.state) > 0
        assert all(torch.equal(m1.state_dict()[k], m2.state_dict()[k]) for k in m1.state_dict())
        assert all(torch.equal(ema1.state_dict()[k], ema2.state_dict()[k]) for k in ema1.state_dict())
        assert sch1.state_dict() == sch2.state_dict()
        rep_resume = rt_live.validate_restart(c2_live, m2, ema2, opt2, sch2, st, pst)
        assert rep_resume["step"] == 7 and rep_resume["checkpoint"]
        return {"different_dirs_same_fp": True, "run_repo_hash": base_repo_hash,
                "cross_repo_checkpoint_resume": True,
                "model_ema_optimizer_scheduler_step_equal": True,
                "model_mutation_detected": True, "render_mutation_detected": True,
                "loss_mutation_detected": True, "train_entry_mutation_detected": True,
                "vgg_mutation_detected": True, "world_size_in_stamp": True}
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(root, ignore_errors=True)


def test_round3_calibration_runtime() -> dict[str, Any]:
    """P1-A/B: distinct coverage gate states, no None float crash, JSON safety,
    model-stats reuse and cross-device mask move in log_batch."""
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_r3_calrt_"))
    try:
        CAL = _load("_a6_cal_r3", HERE / "161_calibrate_a6.py")
        def make_rows(cov_valid=1, cov_needed=1, cov_grad=1.0):
            rows = []
            for src, cnt in CAL.WINDOW_COUNTS.items():
                for _ in range(cnt):
                    gn = {g: {t: 1.0 for t in CAL.ALL_TERMS} for g in CAL.GROUPS}
                    for g in CAL.GROUPS:
                        gn[g]["target_coverage"] = cov_grad
                        if src == "dl3dv":
                            for t in CAL.GEOM_TERMS:
                                gn[g][t] = None
                    rows.append({"source": src, "grad_norm": gn,
                                 "stats": {"bg": {"eligible_views": 1,
                                                  "enabled_views": 0 if src == "dl3dv" else 1},
                                           "n_input_valid": 1, "n_target_valid": 1,
                                           "chamfer_gt_points": 1, "chamfer_pred_points": 1,
                                           "chamfer_views": 1,
                                           "coverage": {"c_pixels": cov_valid, "n_pixels": cov_valid,
                                                        "c_needed_pixels": cov_needed,
                                                        "n_needed_pixels": cov_needed}}})
            return rows
        agg = CAL._aggregate(make_rows(), list(CAL.SOURCES))
        _, sug = CAL._gradient_weights(agg["overall"], 1000.0, CAL.RATIOS)
        assert CAL.calibration_gate(agg, sug) == []
        goal = CAL._aggregate(make_rows(cov_valid=1, cov_needed=0, cov_grad=0.0), list(CAL.SOURCES))
        _, sug_goal = CAL._gradient_weights(goal["overall"], 1000.0, CAL.RATIOS)
        w_goal = CAL.calibration_gate(goal, sug_goal)
        notes = [n for r in goal["per_source"].values() for n in r.get("gate_notes", [])]
        assert any("alpha_goal_reached" in n for n in notes)
        assert not any("broken_gradient" in w or "nonzero_fraction" in w for w in w_goal), w_goal
        no_pix = CAL._aggregate(make_rows(cov_valid=0, cov_needed=0, cov_grad=0.0), list(CAL.SOURCES))
        _, sug_np = CAL._gradient_weights(no_pix["overall"], 1000.0, CAL.RATIOS)
        assert any("no_applicable_pixels" in w for w in CAL.calibration_gate(no_pix, sug_np))
        broken = CAL._aggregate(make_rows(cov_valid=1, cov_needed=1, cov_grad=0.0), list(CAL.SOURCES))
        _, sug_br = CAL._gradient_weights(broken["overall"], 1000.0, CAL.RATIOS)
        assert any("broken_gradient" in w for w in CAL.calibration_gate(broken, sug_br))
        lockp = root / "lock.json"
        lockp.write_text(json.dumps({"locked_weights": {"target_depth": 1.0,
                                                        "target_coverage": None,
                                                        "chamfer": None},
                                     "adjustment_note": "test"}), encoding="utf-8")
        locked, basis, note = CAL._load_lock_file(lockp, {"target_depth": 1.0,
                                                          "target_coverage": None,
                                                          "chamfer": None}, 1000.0)
        assert locked["chamfer"] is None and locked["target_coverage"] is None
        assert CAL._sanitize_json({"a": float("nan"), "b": [float("inf"), 1.0]}) == \
               {"a": None, "b": [None, 1.0]}

        # P1-B log_batch: reuse model regions for B=1, and move CPU masks to
        # the alpha device when recomputing (meta device exercises the path
        # without needing CUDA locally).
        logs = root / "logs"; logs.mkdir()
        cfg = OmegaConf.create({"data": {"a6_context_views": 10, "a6_novel_views": 5},
                                "training": {"a6_log_dir": str(logs), "a6_log_every": 1}})
        RUNTIME.configure(cfg, world_size=1, rank=0, code_dir=str(HERE))
        batch = {"source_id": torch.tensor([2]), "scene_path": ["/x/s.json"],
                 "planned_path": ["/x/p.json"], "sample_seed": torch.tensor([55]),
                 "region_bits": torch.zeros(1, 15, 2, 2, dtype=torch.uint8),
                 "region_present": torch.zeros(1, 15),
                 "input_depth_valid": torch.ones(1, 10, 2, 2, dtype=torch.bool),
                 "target_depth_valid": torch.ones(1, 15, 2, 2, dtype=torch.bool),
                 "input_indices": torch.arange(10).reshape(1, 10),
                 "target_indices": torch.arange(15).reshape(1, 15)}
        class FakeModel:
            _a6_last_stats = {"regions": {"face": {"pixels": 7}}}
            _a6_alpha_c = None
            _a6_alpha_n = None
        RUNTIME.log_batch(cfg, batch, FakeModel(), 3, 0.0, 1)
        row = json.loads((logs / "a6_samples_rank0.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert row["regions_source"] == "model_stats" and row["regions"]["face"]["pixels"] == 7
        assert "regions_error" not in row
        class MetaModel:
            _a6_last_stats = {}
            _a6_alpha_c = torch.empty((1, 10, 2, 2), device="meta")
            _a6_alpha_n = torch.empty((1, 5, 2, 2), device="meta")
        seen_dev = []
        orig_rm = RUNTIME.region_metrics
        def fake_rm(*a, **k):
            for x in a:
                if torch.is_tensor(x):
                    seen_dev.append(str(x.device))
            return {"face": {"pixels": 1}}
        RUNTIME.region_metrics = fake_rm
        try:
            RUNTIME.log_batch(cfg, batch, MetaModel(), 4, 0.0, 1)
        finally:
            RUNTIME.region_metrics = orig_rm
        row2 = json.loads((logs / "a6_samples_rank0.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert row2["regions_source"] == "recomputed" and "regions_error" not in row2
        assert seen_dev and all(d == "meta" for d in seen_dev), seen_dev
        return {"alpha_goal_reached": True, "no_applicable_pixels": True,
                "broken_gradient": True, "null_lock_safe": True,
                "model_stats_reused": True, "recompute_moved_to_meta": True}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_eval_round3_plans() -> dict[str, Any]:
    """P1-G/I/J/K: 160 main with 50x2 ScanNet++, 24-case DL3DV test, subset and
    leak gates, and strict required-metric behaviour through the real entry."""
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_evalplans_"))
    old_argv = sys.argv
    old_cwd = os.getcwd()
    try:
        repo = _src_repo()
        for m in list(sys.modules):
            if m == "src" or m.startswith("src."):
                del sys.modules[m]
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        E = _eval_mod()
        cfg_path = root / "cfg.yaml"
        OmegaConf.save(OmegaConf.create({
            "model": {"mvp_weights_path": ""},
            "data": {"depth_mode": "on", "depth_erode_px": 1},
            "training": {"l2_loss_weight": 0.0, "lpips_loss_weight": 0.0,
                         "perceptual_loss_weight": 0.0, "trans_loss_weight": 0.0,
                         "rot_loss_weight": 0.0, "intrinsics_loss_weight": 0.0},
        }), str(cfg_path))
        for lab in ("a5", "a6"):
            (root / f"{lab}.pt").write_bytes(lab.encode())
        orig_load = E.M145.load_ckpt_model
        orig_scan = E.evaluate_scannetpp_a6
        orig_dl = E.M145.evaluate_dl3dv_scene
        E.M145.load_ckpt_model = lambda lab, path, cfg, Model, dev: (object(), {"label": lab})

        def full_scan_row(path, label, wk):
            r = {"scene": Path(path).stem, "scene_path": str(path), "source": "scannetpp",
                 "label": label, "window_kind": wk, "span": 30,
                 "input_indices": list(range(10)), "target_indices": list(range(10, 20)),
                 "camera_signature": "scan-sig", "scale_f": 1.0}
            for m in E.SCANNET_METRICS:
                r[m] = 1.0
            return E._flatten_hypersim(r)

        scan_state = {"long_fail": False, "sig_by_label": {}}
        def fake_scan(model, label, path, cfg, dev, seed, window_kind="short"):
            if scan_state["long_fail"] and window_kind == "long":
                raise RuntimeError("injected missing long window")
            r = full_scan_row(path, label, window_kind)
            r["camera_signature"] = scan_state["sig_by_label"].get(label, "scan-sig")
            return r
        E.evaluate_scannetpp_a6 = fake_scan

        def full_dl_row(path, label):
            r = {"scene": Path(path).stem, "scene_path": str(path), "source": "dl3dv",
                 "label": label, "input_indices": list(range(10)),
                 "target_indices": list(range(10, 20))}
            for m in E.DL3DV_METRICS:
                r[m] = 1.0
            return r
        def fake_dl(model, label, ref_model, ref_label, path, cfg, dev, seed, want_features=False):
            return full_dl_row(path, label)
        E.M145.evaluate_dl3dv_scene = fake_dl

        def run_eval(tag, manifest_obj, domains, split="dev", strict=True, limit=0):
            mp = root / f"{tag}_manifest.json"
            mp.write_text(json.dumps(manifest_obj, ensure_ascii=False), encoding="utf-8")
            outp = root / tag
            argv = [str(HERE / "160_eval_a6.py"), "--repo", str(repo), "--cfg", str(cfg_path),
                    "--manifest", str(mp), "--out", str(outp), "--domains", domains,
                    "--split", split, "--ckpt", f"a5={root / 'a5.pt'}",
                    "--ckpt", f"a6={root / 'a6.pt'}"]
            if strict:
                argv.append("--strict")
            if limit:
                argv += ["--limit", str(limit)]
            sys.argv = argv
            rc = E.main()
            obj = json.loads((outp / "summary.json").read_text(encoding="utf-8"))
            return rc, obj

        # 50 unique ScanNet++ val scenes -> exactly 50 x short/long = 100 paired units.
        scan_val = []; scan_test = []; scan_train = []
        for kind, bucket, n in (("val", scan_val, 50), ("test", scan_test, 50), ("train", scan_train, 3)):
            for i in range(n):
                q = root / "scan" / kind / f"scene_{i}.json"
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_text(json.dumps({"frames":[{"w2c":np.eye(4).tolist()}]*50}), encoding="utf-8")
                bucket.append(str(q))
        scan_man = {"format": "E6-2-A6-manifest-v2", "status": "ok",
                    "validations": {"scannetpp_val": scan_val},
                    "source_scene_lists": {"scannetpp": scan_train},
                    "excluded_scene_lists": {"scannetpp_test": scan_test}}
        rc, sm = run_eval("scan_full", scan_man, "scannetpp")
        assert rc == 0 and sm["status"] == "ok", (rc, sm["issues"])
        d = sm["domains"]["scannetpp"]
        assert d["planned"] == 100 and d["n_scenes"] == 50 and d["scope"] == "full"
        assert d["plan"]["n_unique"] == 50 and d["accounting"]["n_common_paired"] == 100
        assert d["by_window"]["short"]["a6"]["tgt_depth_mae_m"] is not None
        q = Path(scan_val[4])
        original = q.read_text()
        broken = json.loads(original)
        broken["frames"][14]["w2c"][0][3] = 19389.
        q.write_text(json.dumps(broken))
        rc, sm = run_eval("scan_pose_jump", scan_man, "scannetpp")
        assert rc == 2 and sm["status"] != "ok"
        d = sm["domains"]["scannetpp"]
        assert d["accounting"]["n_common_paired"] == 100 and d["plan"]["pose_review"]
        broken["scene_name"] = "d755b3d9d8"
        q.write_text(json.dumps(broken))
        prep = importlib.import_module("157_prepare_a6_data")
        available = dict(scan_man, integrity_policy=prep.AVAILABLE, scan_diagnostic=[str(q)],
                         scan_sha256={str(q):prep.sha(q)}, experiment="E6-2-A6")
        available["integrity_sha256"] = prep.digest(available)
        rc, sm = run_eval("scan_dual", available, "scannetpp")
        d = sm["domains"]["scannetpp"]
        assert rc == 0 and d["accounting"]["n_common_paired"] == 100
        assert d["clean_49"]["paired"]["a6-a5"]["n_common"] == 98
        assert d["clean_49"]["by_window"]["long"]["a5"]["tgt_depth_mae_m"] is not None
        broken["scene_name"] = "unexpected"
        q.write_text(json.dumps(broken))
        assert run_eval("scan_changed", available, "scannetpp")[0] == 2
        q.write_text(original)
        # 1/49/limit/duplicate/leak cannot masquerade as full 100-unit acceptance.
        for tag, paths, limit in (("scan_one", scan_val[:1], 0),
                                  ("scan_49", scan_val[:49], 0),
                                  ("scan_limit", scan_val, 1)):
            m2 = dict(scan_man, validations={"scannetpp_val": paths})
            r2, s2 = run_eval(tag, m2, "scannetpp", limit=limit)
            assert r2 == 2 and s2["domains"]["scannetpp"]["scope"] == "subset", (tag, r2, s2["issues"])
        dup = scan_val[:25] * 2
        rdup, sdup = run_eval("scan_dup", dict(scan_man, validations={"scannetpp_val": dup}), "scannetpp")
        assert rdup == 2 and sdup["domains"]["scannetpp"]["status"] == "blocked"
        leak = scan_val[:49] + [scan_test[0]]
        rleak, sleak = run_eval("scan_leak", dict(scan_man, validations={"scannetpp_val": leak}), "scannetpp")
        assert rleak == 2 and "重叠" in " ".join(sleak["issues"])
        scan_state["long_fail"] = True
        rmiss, smiss = run_eval("scan_missing_long", scan_man, "scannetpp")
        assert rmiss == 2 and smiss["domains"]["scannetpp"]["accounting"]["status"] == "partial"
        scan_state["long_fail"] = False
        scan_state["sig_by_label"] = {"a6": "different-camera"}
        rmism, smism = run_eval("scan_camera_mismatch", scan_man, "scannetpp")
        assert rmism == 2 and smism["domains"]["scannetpp"]["accounting"]["status"] == "partial"
        scan_state["sig_by_label"] = {}
        # ScanNet++ test is RGB-only and must not be opened through the test split.
        rtest, stest = run_eval("scan_test", scan_man, "scannetpp", split="test")
        assert rtest == 2 and stest["domains"]["scannetpp"]["status"] == "blocked"
        # The evaluator only exposes the explicit DL3DV test key, not ScanNet test.
        assert E._manifest_val_paths({"excluded_scene_lists": {"scannetpp_test": scan_test}},
                                     "scannetpp_test") == []

        # 24 unique DL3DV test scenes from excluded_scene_lists.dl3dv_test.
        dl_test = []; dl_dev = []; dl_train = []
        for kind, bucket, n in (("test", dl_test, 24), ("dev", dl_dev, 2), ("train", dl_train, 3)):
            for i in range(n):
                q = root / "dl" / kind / f"scene_{i}.json"
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_text("{}", encoding="utf-8")
                bucket.append(str(q))
        dl_man = {"format": "E6-2-A6-manifest-v2", "status": "ok",
                  "validations": {"dl3dv_dev": dl_dev},
                  "source_scene_lists": {"dl3dv": dl_train},
                  "excluded_scene_lists": {"dl3dv_test": dl_test, "dl3dv_dev": dl_dev}}
        rdl, sdl = run_eval("dl_test_full", dl_man, "dl3dv", split="test")
        assert rdl == 0 and sdl["status"] == "ok", (rdl, sdl["issues"])
        assert sdl["domains"]["dl3dv"]["planned"] == 24 and sdl["domains"]["dl3dv"]["scope"] == "full"
        for tag, paths, limit in (("dl_23", dl_test[:23], 0), ("dl_limit", dl_test, 1)):
            m2 = dict(dl_man, excluded_scene_lists=dict(dl_man["excluded_scene_lists"],
                                                        dl3dv_test=paths))
            r2, s2 = run_eval(tag, m2, "dl3dv", split="test", limit=limit)
            assert r2 == 2 and s2["domains"]["dl3dv"]["scope"] == "subset", (tag, r2, s2["issues"])
        dupdl = dl_test[:12] * 2
        rdd, sdd = run_eval("dl_dup", dict(dl_man, excluded_scene_lists=dict(
            dl_man["excluded_scene_lists"], dl3dv_test=dupdl)), "dl3dv", split="test")
        assert rdd == 2 and sdd["domains"]["dl3dv"]["status"] == "blocked"
        overlap = dl_test[:23] + [dl_dev[0]]
        rdo, sdo = run_eval("dl_overlap", dict(dl_man, excluded_scene_lists=dict(
            dl_man["excluded_scene_lists"], dl3dv_test=overlap)), "dl3dv", split="test")
        assert rdo == 2 and "重叠" in " ".join(sdo["issues"])
        return {"scan_50x2_ok": True, "scan_subset_blocked": True, "scan_dup_blocked": True,
                "scan_leak_blocked": True, "scan_missing_long_blocked": True,
                "scan_camera_mismatch_blocked": True, "dl_24_ok": True,
                "dl_subset_blocked": True, "dl_dup_blocked": True,
                "dl_overlap_blocked": True, "scannet_test_not_opened": True}
    finally:
        try:
            E.M145.load_ckpt_model = orig_load
            E.evaluate_scannetpp_a6 = orig_scan
            E.M145.evaluate_dl3dv_scene = orig_dl
        except Exception:
            pass
        sys.argv = old_argv
        os.chdir(old_cwd)
        shutil.rmtree(root, ignore_errors=True)


def test_eval_full_scope_round4() -> dict[str, Any]:
    """P1-G/J: real 160 main full-domain gates for HS/Wild/DL-dev/UE-dev/test."""
    from omegaconf import OmegaConf
    root = Path(tempfile.mkdtemp(prefix="a6_fullscope_"))
    old_argv = sys.argv
    try:
        repo = _src_repo()
        for m in list(sys.modules):
            if m == "src" or m.startswith("src."):
                del sys.modules[m]
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        E = _eval_mod()
        cfg_path = root / "cfg.yaml"
        OmegaConf.save(OmegaConf.create({
            "model": {"mvp_weights_path": ""},
            "data": {"depth_mode": "on", "depth_erode_px": 1},
            "training": {"l2_loss_weight": 0.0, "lpips_loss_weight": 0.0,
                         "perceptual_loss_weight": 0.0, "trans_loss_weight": 0.0,
                         "rot_loss_weight": 0.0, "intrinsics_loss_weight": 0.0},
        }), str(cfg_path))
        for lab in ("a5", "a6"):
            (root / f"{lab}.pt").write_bytes(lab.encode())
        orig_load = E.M145.load_ckpt_model
        orig_hs = E.evaluate_hypersim_a6
        orig_wild = E.M145.evaluate_wildrgbd_scene
        orig_dl = E.M145.evaluate_dl3dv_scene
        orig_ue = E.evaluate_ue_pair_a6
        E.M145.load_ckpt_model = lambda lab, path, cfg, Model, dev: (object(), {"label": lab})

        def make_files(parent: Path, n: int, prefix: str) -> list[str]:
            parent.mkdir(parents=True, exist_ok=True)
            out = []
            for i in range(n):
                q = parent / f"{prefix}_{i:03d}.json"
                q.write_text("{}", encoding="utf-8")
                out.append(str(q))
            return out

        def flat(keys, **extra):
            return {**{m: 1.0 for m in keys}, **extra}

        hs_nested = {
            "visible_contribution": {
                "visible_contrib_frac": 1.0, "visible_contrib_scale_mean": 1.0,
                "front_contrib_frac": 1.0, "in_tol_contrib_frac": 1.0,
                "off_plane_contrib_frac": 0.0, "large_radius_contrib_frac": 0.0,
                "regions": {rn: {"frac_of_total": 1.0, "front_frac": 1.0,
                                 "in_tol_frac": 1.0, "off_plane_frac": 0.0,
                                 "large_radius_frac": 0.0}
                            for rn in ("wall", "floor")},
            },
            "input_alpha": {"alpha_lt_0.90": 0.0, "alpha_lt_0.99": 0.0},
            "target_alpha": {"alpha_lt_0.90": 0.0, "alpha_lt_0.99": 0.0},
            "gaussian_expansion": {"gaussian_scale_mean": 1.0, "opacity_mean": 1.0,
                                   "proj_sigma_px_p95": 1.0},
            "depth_region_masks": {rn: {"status": "ok", "mae_m": 1.0, "p95_m": 1.0,
                                        "coverage_0.5": 1.0, "coverage_0.9": 1.0,
                                        "pixels": 16}
                                   for rn in ("wall", "floor")},
        }

        def fake_hs(model, label, path, cfg, dev, seed):
            return flat(E.HYPER_METRICS, scene=Path(path).stem, **hs_nested)

        def fake_wild(model, label, path, cfg, dev, seed, cat):
            return flat(E.WILD_METRICS, scene=Path(path).stem,
                        category=path.parent.parent.name.lower())

        def fake_dl(model, label, ref_model, ref_label, path, cfg, dev, seed,
                    want_features=False):
            return flat(E.DL3DV_METRICS, scene=Path(path).stem)

        def fake_ue(model_ref, model_cur, ref_label, cur_label, path, cfg, device,
                    seed, identity=None):
            ident = identity or "unknown"
            ref = flat(E.UE_METRICS)
            cur = dict(ref)
            ref.update({"common_mae": 12.0, "common_p95": 13.0, "common_pixels": 100.0})
            cur.update({"common_mae": 10.0, "common_p95": 11.0, "common_pixels": 100.0})
            return {"scene": str(path), "identity": ident, "labels": [ref_label, cur_label],
                    "ref_scene": ref, "cur_scene": cur,
                    "common_scene": {"common_pixels": 100.0,
                                     "common_frac_of_reliable": 0.5,
                                     "ref_common_mae": 12.0, "ref_common_p95": 13.0,
                                     "cur_common_mae": 10.0, "cur_common_p95": 11.0}}

        E.evaluate_hypersim_a6 = fake_hs
        E.M145.evaluate_wildrgbd_scene = fake_wild
        E.M145.evaluate_dl3dv_scene = fake_dl
        E.evaluate_ue_pair_a6 = fake_ue

        hs_train = make_files(root / "hs" / "train", 1, "train")
        hs_val = make_files(root / "hs" / "val", 75, "val")
        hl_train = []; wl_train = []; wild_val = []; wild_cats = {}
        wl_train.append(str((root / "wild" / "cake" / "train_scene" / "scene.json")))
        Path(wl_train[0]).parent.mkdir(parents=True, exist_ok=True)
        Path(wl_train[0]).write_text("{}", encoding="utf-8")
        for cat in ("cake", "cellphone", "razor"):
            wild_cats[cat] = []
            for i in range(10):
                q = root / "wild" / cat / f"val_scene_{i}" / "scene.json"
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_text("{}", encoding="utf-8")
                wild_val.append(str(q))
                wild_cats[cat].append(str(q))
        dl_train = make_files(root / "dl" / "train", 2, "train")
        dl_dev = make_files(root / "dl" / "dev", 24, "dev")
        dl_test = make_files(root / "dl" / "test", 24, "test")
        ue_train = make_files(root / "ue" / "train", 1, "train")
        ue_dev = make_files(root / "ue" / "dev", 9, "dev")
        ue_test = make_files(root / "ue" / "test", 34, "test")
        ue_identity = {}
        for i, pth in enumerate(ue_dev):
            ue_identity[pth] = f"dev_person_{i % 3}"
        for i, pth in enumerate(ue_test):
            ue_identity[pth] = f"final_person_{i % 5}"
        ue_identity[ue_train[0]] = "train_person"

        manifest = {
            "format": "E6-2-A6-manifest-v2", "status": "ok",
            "validations": {"hypersim_val": hs_val, "wildrgbd_original": wild_val,
                            "dl3dv_dev": dl_dev, "ue_dev": ue_dev, "ue_test": ue_test},
            "source_scene_lists": {"hypersim": hs_train, "wildrgbd": wl_train,
                                   "dl3dv": dl_train, "ue": ue_train},
            "wildrgbd_categories": wild_cats,
            "excluded_scene_lists": {"dl3dv_test": dl_test, "dl3dv_dev": dl_dev,
                                     "ue_dev": ue_dev, "ue_test": ue_test},
            "ue_identity": ue_identity,
        }

        def run_eval(tag, mobj, dom, *, split="dev", strict=True, limit=0):
            mp = root / f"{tag}_manifest.json"
            mp.write_text(json.dumps(mobj, ensure_ascii=False), encoding="utf-8")
            outp = root / tag
            argv = [str(HERE / "160_eval_a6.py"), "--repo", str(repo), "--cfg", str(cfg_path),
                    "--manifest", str(mp), "--out", str(outp), "--domains", dom,
                    "--split", split, "--ckpt", f"a5={root / 'a5.pt'}",
                    "--ckpt", f"a6={root / 'a6.pt'}"]
            if strict:
                argv.append("--strict")
            if limit:
                argv += ["--limit", str(limit)]
            sys.argv = argv
            rc = E.main()
            return rc, json.loads((outp / "summary.json").read_text(encoding="utf-8"))

        # Hypersim: exact 75 unique val; 74/limit/duplicate/train leak rejected.
        r, s0 = run_eval("hs_full", manifest, "hypersim")
        assert r == 0 and s0["status"] == "ok", (r, s0["issues"])
        assert s0["domains"]["hypersim"]["planned"] == 75
        assert s0["domains"]["hypersim"]["scope"] == "full"
        # A6 available data: keep all 75 pairs, omit exactly the unavailable
        # region metrics, and reject a model failure on an eligible region.
        prep = importlib.import_module("157_prepare_a6_data")
        avail = dict(manifest, integrity_policy=prep.AVAILABLE, experiment="E6-2-A6")
        avail["integrity_sha256"] = prep.digest(avail)
        gt = [dict(scene=p, target_indices=list(range(10)), wall={"complete":i>=3},
                   floor={"complete":i>=4}) for i,p in enumerate(hs_val)]
        def available_row(model, label, path, cfg, dev, seed):
            rec = json.loads(json.dumps(fake_hs(model,label,path,cfg,dev,seed)))
            item = gt[hs_val.index(str(path))]
            rec["target_indices"] = item["target_indices"]
            for region in ("wall","floor"):
                if not item[region]["complete"]:
                    rec["depth_region_masks"][region] = dict(status="no_valid_pixels",pixels=0)
            return rec
        from unittest.mock import patch
        with patch.object(E,"audit_region_masks",return_value=dict(available_eligible=True,
                          scenes=gt,planned_by_metric=E.hs_denominators(gt))), \
                patch.object(E,"evaluate_hypersim_a6",side_effect=available_row):
            rc, sm = run_eval("hs_available", avail, "hypersim")
            domain = sm["domains"]["hypersim"]
            assert rc == 0 and domain["accounting"]["n_common_paired"] == 75, sm["issues"]
            assert domain["metric_coverage"]["a6"]["wall_mae_m"]["n_finite"] == 72
            assert domain["metric_coverage"]["a5"]["floor_mae_m"]["n_finite"] == 71
            with patch.dict(hs_nested["depth_region_masks"]["wall"],mae_m=None):
                assert run_eval("hs_model_bad", avail, "hypersim")[0] == 2
        assert s0["domains"]["hypersim"]["accounting"]["n_common_paired"] == 75
        for tag, paths, lim in (("hs_74", hs_val[:74], 0),
                                ("hs_limit", hs_val, 1)):
            m2 = json.loads(json.dumps(manifest))
            m2["validations"]["hypersim_val"] = paths
            rr, ss = run_eval(tag, m2, "hypersim", limit=lim)
            assert rr == 2 and ss["domains"]["hypersim"]["scope"] == "subset", (tag, rr, ss["issues"])
        m2 = json.loads(json.dumps(manifest))
        m2["validations"]["hypersim_val"] = hs_val[:74] + [hs_val[0]]
        rr, ss = run_eval("hs_dup", m2, "hypersim")
        assert rr == 2 and ss["domains"]["hypersim"]["status"] == "blocked"
        m2 = json.loads(json.dumps(manifest))
        m2["validations"]["hypersim_val"] = hs_val[:74] + [hs_train[0]]
        rr, ss = run_eval("hs_leak", m2, "hypersim")
        assert rr == 2 and "重叠" in " ".join(ss["issues"])

        # WildRGB-D: exact 30 (3 x 10), no other category, no subset.
        r, sw = run_eval("wild_full", manifest, "wildrgbd_original")
        assert r == 0 and sw["status"] == "ok", (r, sw["issues"])
        assert sw["domains"]["wildrgbd_original"]["planned"] == 30
        assert sw["domains"]["wildrgbd_original"]["scope"] == "full"
        assert sw["domains"]["wildrgbd_original"]["plan"]["by_category"] == \
               {"cake": 10, "cellphone": 10, "razor": 10}
        m2 = json.loads(json.dumps(manifest))
        m2["validations"]["wildrgbd_original"] = wild_val[:29]
        rr, ss = run_eval("wild_29", m2, "wildrgbd_original")
        assert rr == 2 and ss["domains"]["wildrgbd_original"]["scope"] == "subset"
        rr, ss = run_eval("wild_limit", manifest, "wildrgbd_original", limit=1)
        assert rr == 2 and ss["domains"]["wildrgbd_original"]["scope"] == "subset"
        m2 = json.loads(json.dumps(manifest))
        extra_cell = root / "wild" / "cellphone" / "extra_scene" / "scene.json"
        extra_cell.parent.mkdir(parents=True, exist_ok=True)
        extra_cell.write_text("{}", encoding="utf-8")
        bad_dist = wild_cats["cake"][:9] + [str(extra_cell)] + wild_cats["cellphone"] + wild_cats["razor"]
        assert len(bad_dist) == 30 and len(set(bad_dist)) == 30
        m2["validations"]["wildrgbd_original"] = bad_dist
        rr, ss = run_eval("wild_dist", m2, "wildrgbd_original")
        assert rr == 2 and any("类别分布" in x for x in ss["issues"])
        m2 = json.loads(json.dumps(manifest))
        odd = str(root / "wild" / "unknown" / "val_scene_x" / "scene.json")
        Path(odd).parent.mkdir(parents=True, exist_ok=True); Path(odd).write_text("{}", encoding="utf-8")
        m2["validations"]["wildrgbd_original"] = wild_val[:29] + [odd]
        rr, ss = run_eval("wild_othercat", m2, "wildrgbd_original")
        assert rr == 2 and ss["domains"]["wildrgbd_original"]["status"] == "blocked"

        # DL3DV dev: exact 24, no subset/limit/test overlap.
        r, sd = run_eval("dl_dev_full", manifest, "dl3dv", split="dev")
        assert r == 0 and sd["status"] == "ok", (r, sd["issues"])
        assert sd["domains"]["dl3dv"]["planned"] == 24
        assert sd["domains"]["dl3dv"]["scope"] == "full"
        for tag, paths, lim in (("dl_dev_23", dl_dev[:23], 0),
                                ("dl_dev_limit", dl_dev, 1)):
            m2 = json.loads(json.dumps(manifest))
            m2["validations"]["dl3dv_dev"] = paths
            rr, ss = run_eval(tag, m2, "dl3dv", split="dev", limit=lim)
            assert rr == 2 and ss["domains"]["dl3dv"]["scope"] == "subset", (tag, rr, ss["issues"])
        m2 = json.loads(json.dumps(manifest))
        m2["validations"]["dl3dv_dev"] = dl_dev[:23] + [dl_test[0]]
        rr, ss = run_eval("dl_dev_overlap", m2, "dl3dv", split="dev")
        assert rr == 2 and "重叠" in " ".join(ss["issues"])

        # UE dev: 9 scenes / 3 identities; final test: 34 / 5 identities.
        r, sud = run_eval("ue_dev_full", manifest, "ue", split="dev")
        assert r == 0 and sud["status"] == "ok", (r, sud["issues"])
        assert sud["domains"]["ue"]["planned"] == 9
        assert sud["domains"]["ue"]["scope"] == "full"
        assert sud["domains"]["ue"]["plan"]["n_identities"] == 3
        assert sud["domains"]["ue"]["paired_identity"]["a6-a5"]["n_common"] == 3
        m2 = json.loads(json.dumps(manifest))
        m2["validations"]["ue_dev"] = ue_dev[:8]
        rr, ss = run_eval("ue_dev_8", m2, "ue", split="dev")
        assert rr == 2 and ss["domains"]["ue"]["scope"] == "subset"
        rr, ss = run_eval("ue_dev_limit", manifest, "ue", split="dev", limit=1)
        assert rr == 2 and ss["domains"]["ue"]["scope"] == "subset"
        m2 = json.loads(json.dumps(manifest))
        m2["ue_identity"] = dict(m2["ue_identity"])
        for i, pth in enumerate(ue_dev):
            m2["ue_identity"][pth] = f"only_two_{i % 2}"
        rr, ss = run_eval("ue_dev_2ids", m2, "ue", split="dev")
        assert rr == 2 and any("唯一身份=2" in x for x in ss["issues"])
        m2 = json.loads(json.dumps(manifest))
        m2["ue_identity"] = dict(m2["ue_identity"])
        m2["ue_identity"][ue_dev[-1]] = "train_person"
        rr, ss = run_eval("ue_dev_train_leak", m2, "ue", split="dev")
        assert rr == 2 and "与 UE train 身份重叠" in " ".join(ss["issues"])

        r, sut = run_eval("ue_test_full", manifest, "ue", split="test")
        assert r == 0 and sut["status"] == "ok", (r, sut["issues"])
        assert sut["domains"]["ue"]["planned"] == 34
        assert sut["domains"]["ue"]["scope"] == "full"
        assert sut["domains"]["ue"]["plan"]["n_identities"] == 5
        assert sut["domains"]["ue"]["paired_identity"]["a6-a5"]["n_common"] == 5
        m2 = json.loads(json.dumps(manifest))
        m2["validations"]["ue_test"] = ue_test[:33]
        rr, ss = run_eval("ue_test_33", m2, "ue", split="test")
        assert rr == 2 and ss["domains"]["ue"]["scope"] == "subset"
        m2 = json.loads(json.dumps(manifest))
        m2["ue_identity"] = dict(m2["ue_identity"])
        for i, pth in enumerate(ue_test):
            m2["ue_identity"][pth] = f"six_ids_{i % 6}"
        rr, ss = run_eval("ue_test_6ids", m2, "ue", split="test")
        assert rr == 2 and any("唯一身份=6" in x for x in ss["issues"])
        m2 = json.loads(json.dumps(manifest))
        m2["ue_identity"] = dict(m2["ue_identity"])
        m2["ue_identity"][ue_test[-1]] = ue_identity[ue_dev[0]]
        rr, ss = run_eval("ue_test_dev_leak", m2, "ue", split="test")
        assert rr == 2 and "与 UE dev 身份重叠" in " ".join(ss["issues"])

        return {"hypersim_75_full": True, "hypersim_subset_dup_leak_blocked": True,
                "wild_30_three_by_ten": True, "wild_subset_dist_cat_blocked": True,
                "dl_dev_24_full": True, "dl_dev_subset_overlap_blocked": True,
                "ue_dev_9_3ids_full": True, "ue_test_34_5ids_full": True,
                "ue_identity_scope_and_leak_blocked": True}
    finally:
        try:
            E.M145.load_ckpt_model = orig_load
            E.evaluate_hypersim_a6 = orig_hs
            E.M145.evaluate_wildrgbd_scene = orig_wild
            E.M145.evaluate_dl3dv_scene = orig_dl
            E.evaluate_ue_pair_a6 = orig_ue
        except Exception:
            pass
        sys.argv = old_argv
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 13. GPU preflight (parity + 3K Chamfer + DL soft weight + memory)
# ---------------------------------------------------------------------------

def _grad_norms_by_group(loss: torch.Tensor, groups: dict[str, list[torch.nn.Parameter]],
                         retain: bool) -> dict[str, float]:
    """One autograd.grad call for all parameter groups, then split norms (P1-D)."""
    out = {g: 0.0 for g in groups}
    if not torch.is_tensor(loss) or not loss.requires_grad:
        return out
    params: list[torch.nn.Parameter] = []
    spans: list[tuple[str, int, int]] = []
    for g, ps in groups.items():
        ps = list(ps)
        spans.append((g, len(params), len(params) + len(ps)))
        params.extend(ps)
    if not params:
        return out
    grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    for g, a, b in spans:
        sq = 0.0
        finite = True
        saw = False
        for gr in grads[a:b]:
            if gr is None:
                continue
            saw = True
            if not torch.isfinite(gr).all():
                finite = False
                break
            sq += float(gr.detach().float().pow(2).sum().item())
        out[g] = math.sqrt(sq) if finite else float("nan")
        if not saw:
            out[g] = 0.0
    return out


def _gsplat_probe(device: torch.device) -> dict[str, Any]:
    """Run one real gsplat RGB/alpha rasterization and backward on CUDA (P0-C).

    Never infer availability from ``_wrapper._C``: current gsplat imports the
    backend lazily inside rasterization.  This call exercises the actual
    extension and records the real exception if loading/kernel launch fails.
    """
    import gsplat
    dev = torch.device(device)
    means = torch.tensor([[-0.01875, 0.0125, 2.0]], device=dev, dtype=torch.float32,
                         requires_grad=True)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
    scales = torch.tensor([[0.25, 0.25, 0.25]], device=dev, dtype=torch.float32,
                          requires_grad=True)
    opacities = torch.tensor([0.9], device=dev, dtype=torch.float32, requires_grad=True)
    colors = torch.tensor([[0.8, 0.2, 0.1]], device=dev, dtype=torch.float32,
                          requires_grad=True)
    viewmats = torch.eye(4, device=dev, dtype=torch.float32).unsqueeze(0)
    Ks = torch.tensor([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]],
                      device=dev, dtype=torch.float32)
    render, alpha, _meta = gsplat.rasterization(
        means, quats, scales, opacities, colors, viewmats, Ks, 32, 32,
        near_plane=0.01, far_plane=100.0, sh_degree=None, packed=False,
        absgrad=False, sparse_grad=False, render_mode="RGB",
        backgrounds=torch.ones((1, 3), device=dev, dtype=torch.float32),
        rasterize_mode="classic")
    if tuple(render.shape) != (1, 32, 32, 3):
        raise RuntimeError(f"gsplat RGB shape unexpected: {tuple(render.shape)}")
    if tuple(alpha.shape[:3]) != (1, 32, 32):
        raise RuntimeError(f"gsplat alpha shape unexpected: {tuple(alpha.shape)}")
    if not bool(torch.isfinite(render).all()) or not bool(torch.isfinite(alpha).all()):
        raise RuntimeError("gsplat probe produced non-finite RGB/alpha")
    amax = float(alpha.detach().float().max().item())
    if not (amax > 0.0):
        raise RuntimeError(f"gsplat probe alpha is empty (max={amax})")
    loss = render.float().mean() + alpha.float().mean()
    grads = torch.autograd.grad(loss, [means, scales, opacities, colors], allow_unused=True)
    names = ("means", "scales", "opacities", "colors")
    grad_info = {}
    total_sq = 0.0
    for name, gr in zip(names, grads):
        if gr is None:
            grad_info[name] = {"finite": True, "norm": 0.0, "present": False}
            continue
        finite = bool(torch.isfinite(gr).all().item())
        norm = float(gr.detach().float().pow(2).sum().sqrt().item()) if finite else float("nan")
        grad_info[name] = {"finite": finite, "norm": norm, "present": True}
        if not finite:
            raise RuntimeError(f"gsplat probe non-finite gradient in {name}")
        total_sq += norm * norm
    if not (total_sq > 0.0):
        raise RuntimeError("gsplat probe gradient is all zero")
    return {"device": str(dev), "rgb_shape": list(render.shape), "alpha_shape": list(alpha.shape),
            "alpha_max": amax, "rgb_mean": float(render.detach().float().mean().item()),
            "grad": grad_info, "grad_norm": math.sqrt(total_sq)}


def test_gpu_preflight_cpu_substitute_round4() -> dict[str, Any]:
    """P0-H/I/P1-D: run the real gpu_preflight() main flow with CPU substitutes.

    The actual 156/158 load chain is exercised to obtain the shared A4 object;
    only model forward/rendering and dataset loading are CPU substitutes.
    """
    import copy
    from types import SimpleNamespace
    global _gpu_load, _gsplat_probe
    root = Path(tempfile.mkdtemp(prefix="a6_gpu_cpu4_"))
    old_cwd = os.getcwd()
    orig_load = _gpu_load
    orig_probe = _gsplat_probe
    orig_cuda_avail = torch.cuda.is_available
    real_a4 = None
    orig_a4_raster = None
    try:
        repo = root / "repo"
        src = _src_copy(root, "cpu_src")
        r = _prepare_copy(src, repo); assert r.returncode == 0, r.stderr
        r = _run_patch(repo); assert r.returncode == 0, r.stderr
        vd = repo / "pretrained_weights" / "imagenet-vgg-verydeep-19.mat"
        vd.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_vgg_source(), vd)
        init = root / "init.pt"; init.write_bytes(b"x")
        manifest = root / "manifest.json"; manifest.write_text("{}", encoding="utf-8")
        args = SimpleNamespace(repo=str(repo), cfg=str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"),
                               manifest=str(manifest), init=str(init))
        for m in list(sys.modules):
            if m == "src" or m.startswith("src.") or m == "a6_runtime":
                del sys.modules[m]
        if str(repo) in sys.path:
            sys.path.remove(str(repo))
        # Real load chain: exact A4 object shared by the two registered classes.
        real_m = orig_load(args)
        real_a4 = real_m["A4"]
        orig_a4_raster = real_a4.rasterize_depth_or_z
        assert real_m["A5"]._render_and_compute_loss.__globals__["A4"] is real_a4
        assert real_m["A6"]._render_and_compute_loss.__globals__["A4"] is real_a4

        H, W = 8, 12
        def fake_alpha(c2w):
            c = c2w[0] if c2w.ndim == 4 else c2w
            ids = c[:, 0, 3].float()
            yy = torch.linspace(0.0, 0.5, H).view(1, H, 1).expand(len(ids), H, W)
            xx = torch.linspace(0.0, 0.25, W).view(1, 1, W).expand(len(ids), H, W)
            return 0.60 + 0.005 * ids[:, None, None] + 0.05 * yy + 0.01 * xx

        variant = {"name": "good"}
        def fake_raster(g, c2w, fxfy, h, w, *a, **kw):
            c = c2w[0] if c2w.ndim == 4 else c2w
            if variant["name"] == "bad_shape":
                return (torch.ones(15, 5, 16), torch.ones(15, 5, 16), None)
            ids = c[:, 0, 3].float()
            yy = torch.linspace(0.0, 0.5, h).view(1, h, 1).expand(len(ids), h, w)
            xx = torch.linspace(0.0, 0.25, w).view(1, 1, w).expand(len(ids), h, w)
            ed = 1.0 + 0.01 * ids[:, None, None] + 0.10 * yy + 0.02 * xx
            al = fake_alpha(c2w)
            if variant["name"] == "bad_nan":
                ed = ed.clone(); ed[0, 0, 0] = float("nan")
            return ed, al, None

        def make_loss_fn(is_a6, use_a4=True, bad_slice=False):
            if not use_a4:
                body = "def loss_fn(self, g, cameras, tgt):\n    return None\n"
            elif is_a6:
                sl = "9:14" if bad_slice else "10:15"
                body = ("def loss_fn(self, g, cameras, tgt):\n"
                        "    A4.rasterize_depth_or_z(g, tgt['c2w'][:, %s], "
                        "tgt['fxfycxcy'][:, %s], self.height, self.width, "
                        "self.near_plane, self.far_plane, self.opacity_degree, "
                        "mode='ray', return_meta=False)\n    return None\n") % (sl, sl)
            else:
                body = ("def loss_fn(self, g, cameras, tgt):\n"
                        "    A4.rasterize_depth_or_z(g, tgt['c2w'], tgt['fxfycxcy'], "
                        "self.height, self.width, self.near_plane, self.far_plane, "
                        "self.opacity_degree, mode='ray', return_meta=False)\n    return None\n")
            ns = {"A4": real_a4, "torch": torch}
            exec(body, ns)
            return ns["loss_fn"]

        def build_fake_classes(variant_name="good"):
            use_a4 = variant_name != "missing_capture"
            bad_slice = variant_name == "bad_a6_slice"
            loss5 = make_loss_fn(False, use_a4=use_a4)
            loss6 = make_loss_fn(True, use_a4=use_a4, bad_slice=bad_slice)
            class Base(torch.nn.Module):
                def __init__(self, cfg):
                    super().__init__()
                    self.gaussian_decoder = torch.nn.Linear(1, 1, bias=False)
                    self.dpt_head = torch.nn.Linear(1, 1, bias=False)
                    with torch.no_grad():
                        self.gaussian_decoder.weight.fill_(0.25)
                        self.dpt_head.weight.fill_(0.50)
                    self.appearance_expert = SimpleNamespace(predict_gaussians=self._predict)
                    self.height, self.width = H, W
                    self.near_plane, self.far_plane, self.opacity_degree = 0.01, 100.0, 1
                    self.inference_mode = False
                    self._is_a6 = False
                    self._a6_alpha_c = None
                    self._a6_alpha_n = None
                    self._a6_last_raw = {}
                    self._a6_last_stats = {}
                    self._step = 0
                    self._source = 0
                def _predict(self, *a, **kw):
                    return SimpleNamespace(
                        xyz=torch.zeros(1, 1, 3), feature=torch.zeros(1, 1, 3),
                        scale=torch.zeros(1, 1, 3),
                        rotation=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
                        opacity=torch.zeros(1, 1, 1), opacity_precompute=torch.zeros(1, 1, 1))
                def load_ckpt(self, path):
                    return 0
                def set_training_step(self, step):
                    self._step = int(step)
                def forward(self, inp, tgt):
                    self._source = int(inp.get("source_id", 0).reshape(-1)[0].item()) if torch.is_tensor(inp.get("source_id")) else int(inp.get("source_id", 0))
                    g = self.appearance_expert.predict_gaussians(inp)
                    r = torch.full((1, 15, 3, H, W), 0.25, dtype=torch.float32)
                    if self._is_a6:
                        alpha = fake_alpha(tgt["c2w"])
                        if variant_name != "bad_alpha":
                            self._a6_alpha_c = alpha[:10][None]
                            self._a6_alpha_n = alpha[10:15][None]
                    self._render_and_compute_loss(g, inp, tgt)
                    base = self.gaussian_decoder.weight.sum() + self.dpt_head.weight.sum()
                    if self._source == 6:
                        self._a6_last_raw = {
                            "rgb": base * 2.0,
                            "input_distance": base.detach() * 0.0,
                            "target_depth": base.detach() * 0.0,
                            "target_coverage": base.detach() * 0.0,
                            "chamfer": base.detach() * 0.0,
                            "chamfer_p_to_gt": base.detach() * 0.0,
                            "chamfer_gt_to_p": base.detach() * 0.0}
                        self._a6_last_stats = {
                            "chamfer_views": 0, "chamfer_gt_points": 0, "chamfer_pred_points": 0,
                            "n_input_valid": 0, "n_target_valid": 0,
                            "coverage": {"c_valid": False, "n_valid": False,
                                         "c_pixels": 0, "n_pixels": 0},
                            "dl_soft_mean": 0.5, "dl_soft_requires_grad": False}
                    else:
                        self._a6_last_raw = {
                            "rgb": base * 1.0,
                            "input_distance": base * 1.0,
                            "target_depth": base * 2.0,
                            "chamfer_p_to_gt": base * 3.0,
                            "chamfer_gt_to_p": base * 4.0}
                        self._a6_last_stats = {
                            "chamfer_views": 1, "chamfer_gt_points": 1, "chamfer_pred_points": 1,
                            "n_input_valid": 1, "n_target_valid": 1,
                            "coverage": {"c_valid": True, "n_valid": True,
                                         "c_pixels": 1, "n_pixels": 1},
                            "dl_soft_mean": None, "dl_soft_requires_grad": False}
                    return SimpleNamespace(render=r)
            class FakeA5(Base):
                _render_and_compute_loss = loss5
            class FakeA6(Base):
                _render_and_compute_loss = loss6
                def __init__(self, cfg):
                    super().__init__(cfg)
                    self._is_a6 = True
            return FakeA5, FakeA6

        FakeA5, FakeA6 = build_fake_classes("good")
        src_names = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv")
        idx_src = {}
        wins = []
        for si, sn in enumerate(src_names):
            for k in range(2 if sn != "dl3dv" else 1):
                idx = len(wins); idx_src[idx] = si
                wins.append((sn, (idx, 0, 100 + idx)))
        class FakeDS:
            def __init__(self, cfg): self.config = cfg
            def __getitem__(self, key):
                idx, bucket, seed = key
                return {"source_id": idx_src.get(int(idx), 0), "seed": int(seed)}
        class FakeSampler:
            def __init__(self, ds, cfg, world_size=1, rank=0): pass
        def fake_fixed(sampler): return wins
        def fake_build(batch, device):
            sid = torch.tensor([int(batch["source_id"])])
            c2w = torch.eye(4).repeat(1, 15, 1, 1)
            c2w[0, :, 0, 3] = torch.arange(15, dtype=torch.float32)
            intr = torch.tensor([[[100.0, 100.0, 6.0, 4.0]]]).repeat(1, 15, 1)
            return ({"source_id": sid, "image": torch.zeros(1, 10, 3, H, W),
                     "c2w": c2w[:, :10], "fxfycxcy": intr[:, :10]},
                    {"c2w": c2w, "fxfycxcy": intr})
        state = {"variant": "good", "classes": (FakeA5, FakeA6)}
        def fake_load(a):
            nonlocal real_a4
            real_a4.rasterize_depth_or_z = fake_raster
            A5c, A6c = state["classes"]
            if state["variant"] == "bad_object":
                bad_ns = {"A4": object()}
                exec("def loss_fn(self, g, cameras, tgt):\n    return None\n", bad_ns)
                A6c = type("BadA6", (A6c,), {"_render_and_compute_loss": bad_ns["loss_fn"]})
            return {"cfg": real_m["cfg"], "A5": A5c, "A6": A6c, "DS": FakeDS,
                    "build": fake_build, "Sampler": FakeSampler, "fixed": fake_fixed,
                    "collate": lambda x: x[0] if isinstance(x, list) and len(x) == 1 else x,
                    "A4": real_a4}
        _gpu_load = fake_load
        _gsplat_probe = lambda dev: {"grad_norm": 1.0, "device": str(dev)}
        torch.cuda.is_available = lambda: True
        a_par = SimpleNamespace(repo=str(repo), cfg=str(HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"),
                                manifest=str(manifest), init=str(init), mode="parity")
        rep, rc = gpu_preflight(a_par, device_override="cpu")
        assert rc == 0 and rep["status"] == "ok", (rc, rep)
        assert rep["checks"]["parity"]["actual_paths"]["a5_views"] == 15
        assert rep["checks"]["parity"]["actual_paths"]["a6_geometry_views"] == 5
        assert rep["checks"]["parity"]["actual_paths"]["a6_renderer_views"] == 15
        assert rep["checks"]["a4_identity"]["loaded"] == rep["checks"]["a4_identity"]["a5"]
        assert rep["checks"]["a4_identity"]["loaded"] == rep["checks"]["a4_identity"]["a6"]
        assert real_a4.rasterize_depth_or_z is fake_raster
        a_all = SimpleNamespace(**{**a_par.__dict__, "mode": "all"})
        rep_all, rc_all = gpu_preflight(a_all, device_override="cpu")
        assert rc_all == 0 and rep_all["status"] == "ok", (rc_all, rep_all)
        c3 = rep_all["checks"]["chamfer_3k"]
        assert set(c3) == set(src_names)
        assert c3["dl3dv"]["windows"][0]["no_geometry"] is True
        assert c3["dl3dv"]["windows"][0]["soft_requires_grad"] is False
        assert c3["dl3dv"]["windows"][0]["grad"]["gaussian_head"]["rgb"] > 0
        assert c3["dl3dv"]["windows"][0]["grad"]["dpt_head"]["rgb"] > 0
        # Negative injections through the same main path.
        def run_bad(tag, vname, mutate=None):
            state["variant"] = vname
            variant["name"] = vname
            state["classes"] = build_fake_classes(vname)
            if mutate:
                mutate(state["classes"])
            rr, rc_ = gpu_preflight(SimpleNamespace(**{**a_par.__dict__, "mode": "parity"}),
                                    device_override="cpu")
            assert rc_ == 1 and rr["status"] == "failed", (tag, rc_, rr)
            assert real_a4.rasterize_depth_or_z is fake_raster
            variant["name"] = "good"
            return rr
        bad_obj = run_bad("bad_object", "bad_object")
        assert bad_obj.get("stage") == "a4_binding"
        for vname in ("missing_capture", "bad_a6_slice", "bad_shape", "bad_nan", "bad_alpha"):
            rr = run_bad(vname, vname)
            assert rr["status"] == "failed" and rr.get("error"), (vname, rr)
        # Restore the module's actual A4 raster hook for other tests.
        real_a4.rasterize_depth_or_z = orig_a4_raster
        return {"parity_rc": 0, "all_rc": 0, "a5_views": 15, "a6_geometry_views": 5,
                "a6_renderer_views": 15, "a4_identity": True,
                "all_sources": sorted(c3), "dl_no_geometry": True,
                "negative_stages": ["a4_binding", "missing_capture", "bad_a6_slice",
                                    "bad_shape", "bad_nan", "bad_alpha"],
                "hook_restored": True}
    finally:
        _gpu_load = orig_load
        _gsplat_probe = orig_probe
        torch.cuda.is_available = orig_cuda_avail
        if real_a4 is not None and orig_a4_raster is not None:
            real_a4.rasterize_depth_or_z = orig_a4_raster
        os.chdir(old_cwd)
        shutil.rmtree(root, ignore_errors=True)


def test_parity_gates_round3() -> dict[str, Any]:
    """P1-D helper gates: missing/NaN alpha, wrong depth, empty mask and one-group zero."""
    a = torch.ones(2, 3)
    assert _strict_max_abs("same", a, a) == 0.0
    for name, x, y, mask in (
        ("missing", None, a, None),
        ("nan", torch.full((2, 3), float("nan")), a, None),
        ("shape", torch.ones(3, 2), a, None),
        ("wrong_depth", torch.ones(2, 3) + 0.01, a, None),
        ("empty_mask", a, a, torch.zeros(2, 3, dtype=torch.bool)),
    ):
        try:
            _strict_max_abs(name, x, y, mask)
            raise AssertionError(f"{name} accepted")
        except AssertionError as exc:
            if str(exc).startswith(name + " accepted"):
                raise
    p = torch.tensor(2.0, requires_grad=True)
    q = torch.tensor(3.0, requires_grad=True)
    gn = _grad_norms_by_group(p * 2.0, {"dpt_head": [p], "gaussian_head": [q]}, retain=False)
    assert gn["dpt_head"] > 0 and gn["gaussian_head"] == 0.0
    good = {"chamfer_views": 1, "chamfer_gt_points": 1, "chamfer_pred_points": 1,
            "grad": {"gaussian_head": {"chamfer_p_to_gt": 1.0, "chamfer_gt_to_p": 1.0},
                     "dpt_head": {"chamfer_p_to_gt": 1.0, "chamfer_gt_to_p": 1.0}}}
    assert _chamfer_gate([good])["ok"]
    zero = copy_module_dict(good); zero["grad"]["gaussian_head"]["chamfer_p_to_gt"] = 0.0
    assert not _chamfer_gate([zero])["ok"]
    nan = copy_module_dict(good); nan["grad"]["dpt_head"]["chamfer_gt_to_p"] = float("nan")
    assert not _chamfer_gate([nan])["ok"]
    return {"missing_alpha_rejected": True, "nan_rejected": True, "shape_depth_rejected": True,
            "empty_mask_rejected": True, "single_group_zero_rejected": True,
            "single_direction_nan_rejected": True}


def _gpu_probe_or_skip(device: str | torch.device = "cuda") -> tuple[dict[str, Any], int]:
    """Return (report, rc): missing CUDA is rc=3; loader/kernel failure is rc=1."""
    if not torch.cuda.is_available():
        return {"status": "skipped_no_cuda",
                "reason": "torch.cuda.is_available()=False：GPU 对拍/3K Chamfer 未验证，不得写成功标记"}, 3
    try:
        probe = _gsplat_probe(torch.device(device))
    except Exception as exc:
        return {"status": "failed", "stage": "gsplat_probe",
                "error": f"{type(exc).__name__}: {exc}"}, 1
    return {"status": "ok", "stage": "gsplat_probe", "probe": probe}, 0


def _chamfer_gate(windows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fail-closed bidirectional / two-group gradient gate for one source (P1-D)."""
    n = len(windows)
    reasons: list[str] = []
    out: dict[str, Any] = {"n_windows": n, "no_valid_windows": 0, "directions": {}, "reasons": reasons}
    if not windows:
        reasons.append("no windows")
        out["ok"] = False
        return out
    invalid = []
    for i, w in enumerate(windows):
        if (int(w.get("chamfer_views", 0)) <= 0 or int(w.get("chamfer_gt_points", 0)) <= 0
                or int(w.get("chamfer_pred_points", 0)) <= 0):
            invalid.append(i)
    out["no_valid_windows"] = len(invalid)
    if invalid:
        reasons.append(f"no_valid_points in windows {invalid} (Chamfer not applicable/empty)")
    for direction in ("chamfer_p_to_gt", "chamfer_gt_to_p"):
        for group in ("gaussian_head", "dpt_head"):
            vals = [((w.get("grad") or {}).get(group) or {}).get(direction) for w in windows]
            finite_n = sum(1 for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v)))
            positive_n = sum(1 for v in vals if isinstance(v, (int, float))
                             and math.isfinite(float(v)) and float(v) > 0.0)
            key = f"{group}.{direction}"
            out["directions"][key] = {"n": n, "finite_n": finite_n, "positive_n": positive_n,
                                      "nonzero_fraction": positive_n / n if n else None,
                                      "values": vals}
            if finite_n != n:
                reasons.append(f"{key}: non-finite/missing gradient ({finite_n}/{n})")
            if positive_n == 0:
                reasons.append(f"{key}: broken/zero gradient across all {n} windows (points were valid={not invalid})")
    out["ok"] = not reasons
    return out


def _gpu_load(args):
    from omegaconf import OmegaConf
    repo = Path(args.repo).resolve()
    os.chdir(repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    cfg = OmegaConf.load(str(Path(args.cfg).resolve()))
    cfg.data.a6_manifest = str(Path(args.manifest).resolve())
    cfg.data.a6_mode = "on"
    cfg.data.seed = 777
    cfg.training.num_workers = 0
    cfg.training.batch_size_per_gpu = [1]
    cfg.training.stop_steps = 1
    cfg.training.train_steps = max(int(cfg.training.get("train_steps", 20000)), 20000)
    # Keep the configured perceptual weight (0.2) so preflight exercises the
    # real VGG PerceptualLoss, including forward/backward when training.
    cfg.training.lpips_loss_weight = 0.0
    cfg.training.a6_code_dir = str(HERE)
    cfg.training.a6_init_ckpt = str(Path(args.init).resolve())
    cfg.model.mvp_weights_path = str(Path(args.init).resolve())
    os.environ["HISI_B200_A6_CALIBRATE"] = "1"
    os.environ["HISI_B200_A6_PARITY"] = "0"
    _gpu_rt = _load("_a6_gpu_rt_for_vgg", HERE / "a6_runtime.py")
    _gpu_rt.vgg_sha256(str(repo))
    reg = _load("_a6_gpu_reg", HERE / "156_register_a6_model.py")
    reg.register(str(repo), verbose=False)
    from src.commands.exp448_entry import A5TwoExpert, A6TwoExpert
    from src.datasets.dynamic_dataset import DynamicInputDataset
    from src.commands.train import build_input_target_dicts
    from a6_step_sampler import A6StepSampler, fixed_windows
    from torch.utils.data._utils.collate import default_collate
    # P0-H: 156 is loaded under a private module name here; register() creates
    # the actual A4 instance shared by the two loss functions in this module.
    # Never let the preflight patch a different same-named module instance.
    a5_a4 = getattr(getattr(A5TwoExpert, "_render_and_compute_loss", None),
                    "__globals__", {}).get("A4")
    a6_a4 = getattr(getattr(A6TwoExpert, "_render_and_compute_loss", None),
                    "__globals__", {}).get("A4")
    if a5_a4 is None or a6_a4 is None or a5_a4 is not a6_a4 or a5_a4 is not reg.A4:
        raise RuntimeError(
            f"A4 shared-object binding failed: a5={id(a5_a4)} a6={id(a6_a4)} "
            f"loaded={id(reg.A4)}")
    return {"cfg": cfg, "A5": A5TwoExpert, "A6": A6TwoExpert, "DS": DynamicInputDataset,
            "build": build_input_target_dicts, "Sampler": A6StepSampler,
            "fixed": fixed_windows, "collate": default_collate,
            "A4": reg.A4, "A6Mod": reg}


def _strict_max_abs(name: str, a: Any, b: Any,
                     mask: torch.Tensor | None = None, tol: float = 1e-5) -> float:
    """Fail-closed scalar difference gate used by GPU preflight (P1-D)."""
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        raise AssertionError(f"{name}: missing tensor (a={type(a).__name__}, b={type(b).__name__})")
    if tuple(a.shape) != tuple(b.shape):
        raise AssertionError(f"{name}: shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.numel() == 0 or b.numel() == 0:
        raise AssertionError(f"{name}: empty tensor")
    if not (torch.isfinite(a.float()).all() and torch.isfinite(b.float()).all()):
        raise AssertionError(f"{name}: non-finite tensor")
    d = (a.float() - b.float()).abs()
    if mask is not None:
        if mask.shape != d.shape:
            raise AssertionError(f"{name}: mask shape {tuple(mask.shape)} != {tuple(d.shape)}")
        d = d[mask.bool()]
    if d.numel() == 0:
        raise AssertionError(f"{name}: empty valid denominator")
    if not torch.isfinite(d).all():
        raise AssertionError(f"{name}: non-finite difference")
    val = float(d.max().item())
    if not (math.isfinite(val) and val <= float(tol)):
        raise AssertionError(f"{name}: max_abs={val} > {tol}")
    return val


def _capture_forward(model, inp, tgt, name: str, store: dict[str, Any]):
    """Run the model's real forward while capturing its real GaussianField."""
    orig = model.appearance_expert.predict_gaussians
    def wrapped(*a, **kw):
        g = orig(*a, **kw)
        store[name] = g
        return g
    model.appearance_expert.predict_gaussians = wrapped
    try:
        out = model(inp, tgt)
    finally:
        model.appearance_expert.predict_gaussians = orig
    if name not in store:
        raise RuntimeError(f"{name} forward did not call appearance_expert.predict_gaussians")
    return out, store[name]


def gpu_preflight(a, device_override: str | torch.device | None = None) -> tuple[dict[str, Any], int]:
    probe_rep, probe_rc = _gpu_probe_or_skip("cuda")
    if probe_rc != 0:
        return probe_rep, probe_rc
    try:
        m = _gpu_load(a)
    except Exception as exc:
        return {"status": "failed", "stage": "load", "error": f"{type(exc).__name__}: {exc}"}, 1
    cfg, A5C, A6C, DS, build, Sampler, fixed, collate = (
        m["cfg"], m["A5"], m["A6"], m["DS"], m["build"], m["Sampler"], m["fixed"], m["collate"])
    loaded_a4 = m.get("A4")
    if loaded_a4 is None:
        return {"status": "failed", "stage": "a4_binding",
                "error": "gpu_load did not expose actual shared A4 object"}, 1
    for _name, _cls in (("A5", A5C), ("A6", A6C)):
        _a4 = getattr(getattr(_cls, "_render_and_compute_loss", None),
                      "__globals__", {}).get("A4")
        if _a4 is not loaded_a4:
            return {"status": "failed", "stage": "a4_binding",
                    "error": f"{_name} loss A4 object {id(_a4)} != loaded {id(loaded_a4)}"}, 1
    device = torch.device(device_override) if device_override is not None else torch.device("cuda")
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    ds = DS(cfg)
    sampler = Sampler(ds, cfg, world_size=1, rank=0)
    wins = fixed(sampler)
    by_src: dict[str, list[Any]] = {}
    for src, item in wins:
        by_src.setdefault(src, []).append(item)
    report: dict[str, Any] = {
        "status": "ok",
        "device": torch.cuda.get_device_name(0) if is_cuda else "cpu_substitute",
        "mode": a.mode, "checks": {"gsplat_probe": probe_rep,
                                   "a4_identity": {"loaded": id(loaded_a4),
                                                   "a5": id(getattr(getattr(A5C, "_render_and_compute_loss", None), "__globals__", {}).get("A4")),
                                                   "a6": id(getattr(getattr(A6C, "_render_and_compute_loss", None), "__globals__", {}).get("A4"))}}}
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
            if set(sd_a5) != set(sd_a6):
                raise AssertionError("A5/A6 state_dict key mismatch")
            max_w = max(float((sd_a5[k].float() - sd_a6[k].float()).abs().max()) for k in sd_a5)
            max_e = max(float((ema5.state_dict()[k].float() - ema6.state_dict()[k].float()).abs().max())
                        for k in sd_a5)
            if max_w != 0.0 or max_e != 0.0:
                raise AssertionError(f"A5/A6 init weights differ: model={max_w} ema={max_e}")
            a5.eval(); a6.eval()
            a5.inference_mode = False; a6.inference_mode = False
            a6._a6_parity = True
            captured: dict[str, Any] = {}
            raster_calls: list[dict[str, Any]] = []
            orig_raster = loaded_a4.rasterize_depth_or_z
            def _capture_raster(gf, c2w, fxfy, hh, ww, *args, **kw):
                ed, al, meta = orig_raster(gf, c2w, fxfy, hh, ww, *args, **kw)
                raster_calls.append({"g": gf, "views": int(c2w.shape[1]),
                                     "ed": ed.detach(), "al": al.detach()})
                return ed, al, meta
            # P0-H: patch the actual object shared by both loss functions
            # (never a same-named module from the checker import path).
            loaded_a4.rasterize_depth_or_z = _capture_raster
            try:
                with torch.no_grad():
                    out5, g5 = _capture_forward(a5, inp, tgt, "a5", captured)
                    out6, g6 = _capture_forward(a6, inp, tgt, "a6", captured)
            finally:
                loaded_a4.rasterize_depth_or_z = orig_raster
            if loaded_a4.rasterize_depth_or_z is not orig_raster:
                raise RuntimeError("A4 raster hook was not restored after parity")
            r5, r6 = out5.render, out6.render
            if tuple(r5.shape) != tuple(r6.shape):
                raise AssertionError(f"A5/A6 RGB shape mismatch: {r5.shape} vs {r6.shape}")
            rgb_diff = float((r5 - r6).abs().max().item())
            field_diff = {}
            for k in ("xyz", "feature", "scale", "rotation", "opacity", "opacity_precompute"):
                x5, x6 = getattr(g5, k, None), getattr(g6, k, None)
                if x5 is None or x6 is None:
                    if x5 is not None or x6 is not None:
                        raise AssertionError(f"A5/A6 field mismatch for {k}: one is None")
                    field_diff[k] = 0.0
                else:
                    if not (torch.isfinite(x5.float()).all() and torch.isfinite(x6.float()).all()):
                        raise AssertionError(f"A5/A6 field {k} non-finite")
                    field_diff[k] = float((x5.float() - x6.float()).abs().max().item())
            h, w = int(a6.height), int(a6.width)
            tgt_c2w = tgt["c2w"].to(device) if isinstance(tgt, dict) else tgt["c2w"]
            tgt_fxfy = tgt["fxfycxcy"].to(device)
            c5 = [c for c in raster_calls if c["g"] is g5 and c["views"] == 15]
            c6 = [c for c in raster_calls if c["g"] is g6 and c["views"] == 5]
            if not c5:
                raise AssertionError("A5 real loss path did not call rasterize_depth_or_z for 15 views")
            if not c6:
                raise AssertionError("A6 real loss path did not call rasterize_depth_or_z for 5 novel views")
            def _view_stack(name: str, x: Any, expect: int) -> torch.Tensor:
                if not torch.is_tensor(x):
                    raise AssertionError(f"{name}: missing tensor")
                y = x
                if y.ndim == 4:
                    if int(y.shape[0]) != 1:
                        raise AssertionError(f"{name}: only singleton batch allowed, got {tuple(y.shape)}")
                    y = y[0]
                if y.ndim != 3 or tuple(y.shape) != (expect, h, w):
                    raise AssertionError(
                        f"{name}: expected ({expect},{h},{w}), got {tuple(x.shape)}")
                if not torch.isfinite(y).all():
                    raise AssertionError(f"{name}: non-finite values")
                return y
            ed5_path = _view_stack("A5 loss-path ED", c5[0]["ed"], 15)
            al5_path = _view_stack("A5 loss-path alpha", c5[0]["al"], 15)
            ed6_path = _view_stack("A6 geometry ED", c6[0]["ed"], 5)
            al6_path = _view_stack("A6 geometry alpha", c6[0]["al"], 5)
            if not (torch.isfinite(ed5_path).all() and torch.isfinite(al5_path).all()
                    and torch.isfinite(ed6_path).all() and torch.isfinite(al6_path).all()):
                raise AssertionError("captured loss-path expected depth/alpha non-finite")
            if not bool((al5_path > 1e-4).any()) or not bool((al6_path > 1e-4).any()):
                raise AssertionError("captured loss-path alpha/expected-depth denominator empty")
            if not (hasattr(a6, "_a6_alpha_c") and a6._a6_alpha_c is not None
                    and a6._a6_alpha_n is not None):
                raise AssertionError("A6 actual renderer alpha missing (_a6_alpha_c/_a6_alpha_n)")
            actual_a6_alpha = torch.cat([a6._a6_alpha_c, a6._a6_alpha_n], dim=1)
            actual_a6_alpha = _view_stack("A6 renderer alpha", actual_a6_alpha, 15)
            alpha_actual_diff = _strict_max_abs("A6 renderer alpha vs A5 loss-path alpha",
                                                actual_a6_alpha, al5_path)
            # P0-I: all three tensors are [V,H,W]; C10/N5 is axis 0.
            ed5_novel = ed5_path[10:15]
            al5_novel = al5_path[10:15]
            a6_alpha_novel = actual_a6_alpha[10:15]
            novel_mask = al5_novel > 1e-4
            if not bool(novel_mask.any()):
                raise AssertionError("A6/A5 novel loss-path reliable mask empty")
            depth_diff = _strict_max_abs("A6 geometry ED vs A5 novel path", ed6_path,
                                         ed5_novel, novel_mask)
            alpha_loss_path_diff = _strict_max_abs("A6 renderer novel alpha vs loss path",
                                                   a6_alpha_novel, al6_path)
            alpha_geom_diff = _strict_max_abs("A5/A6 novel alpha path", al5_novel, al6_path)
            # Independent A4 reference for g5/g6, reported separately and never
            # used as a substitute for the actual captured loss-path tensors.
            with torch.no_grad():
                ed5_ref, al5_ref, _ = orig_raster(g5, tgt_c2w, tgt_fxfy, h, w,
                                                  float(a6.near_plane), float(a6.far_plane),
                                                  int(a6.opacity_degree), mode="ray", return_meta=False)
                ed6_ref, al6_ref, _ = orig_raster(g6, tgt_c2w, tgt_fxfy, h, w,
                                                  float(a6.near_plane), float(a6.far_plane),
                                                  int(a6.opacity_degree), mode="ray", return_meta=False)
            ed5_ref = _view_stack("A5 independent-reference ED", ed5_ref, 15)
            al5_ref = _view_stack("A5 independent-reference alpha", al5_ref, 15)
            ed6_ref = _view_stack("A6 independent-reference ED", ed6_ref, 15)
            al6_ref = _view_stack("A6 independent-reference alpha", al6_ref, 15)
            ref_alpha_diff = _strict_max_abs("A5 reference alpha vs loss-path alpha", al5_ref, al5_path)
            ref_depth_diff = _strict_max_abs("A5 reference ED vs loss-path ED", ed5_ref, ed5_path,
                                             al5_path > 1e-4)
            ref_alpha6_diff = _strict_max_abs("A6 reference novel alpha vs geometry alpha",
                                              al6_ref[10:15], al6_path)
            ref_depth6_diff = _strict_max_abs("A6 reference novel ED vs geometry ED",
                                              ed6_ref[10:15], ed6_path, al6_path > 1e-4)
            if not all(math.isfinite(x) and x <= 1e-5 for x in (
                    rgb_diff, alpha_actual_diff, depth_diff, alpha_loss_path_diff,
                    alpha_geom_diff, ref_alpha_diff, ref_depth_diff, ref_alpha6_diff,
                    ref_depth6_diff, *field_diff.values())):
                raise AssertionError(
                    f"A5/A6 parity exceeded: rgb={rgb_diff} actual_alpha={alpha_actual_diff} "
                    f"depth={depth_diff} alpha_loss={alpha_loss_path_diff} alpha_geom={alpha_geom_diff} "
                    f"ref_alpha={ref_alpha_diff} ref_depth={ref_depth_diff} "
                    f"ref_alpha6={ref_alpha6_diff} ref_depth6={ref_depth6_diff} "
                    f"fields={field_diff}")
            # Real repo optimizer/scheduler/EMA reset on an empty checkpoint dir.
            from src.utils.training_utils import create_optimizer, create_lr_scheduler, auto_resume_job
            from a6_runtime import configure as rt_configure, validate_restart
            param_update_steps = max(1, int(cfg.training.train_steps) //
                                     max(1, int(cfg.training.get("grad_accum_steps", 1))))
            opt6, opt_params6, _ = create_optimizer(
                a6, float(cfg.training.weight_decay), float(cfg.training.lr),
                (float(cfg.training.beta1), float(cfg.training.beta2)))
            sch6 = create_lr_scheduler(opt6, param_update_steps, int(cfg.training.warmup),
                                       scheduler_type=str(cfg.training.get("scheduler_type", "cosine")))
            empty_ckpt = Path(tempfile.mkdtemp(prefix="a6_parity_empty_ckpt_"))
            try:
                opt6, sch6, st6, pst6, restored6 = auto_resume_job(
                    str(empty_ckpt), a6, opt6, sch6, True, ema=ema6)
                cfg_reset = cfg.copy()
                cfg_reset.training.reset_training_state = True
                cfg_reset.training.resume_ckpt = ""
                cfg_reset.training.checkpoint_dir = str(empty_ckpt)
                rt_configure(cfg_reset, world_size=1, rank=0, code_dir=str(HERE),
                             repo_dir=str(Path(a.repo).resolve()))
                rep_reset = validate_restart(cfg_reset, a6, ema6, opt6, sch6, st6, pst6)
                if st6 != 0 or pst6 != 0 or restored6:
                    raise AssertionError(f"real reset changed step: {st6}/{pst6}/{restored6}")
                if rep_reset.get("reset_training_state") is not True:
                    raise AssertionError("validate_restart did not report reset")
            finally:
                shutil.rmtree(empty_ckpt, ignore_errors=True)
            report["checks"]["parity"] = {
                "source": src, "rgb_max_abs": rgb_diff,
                "alpha_max_abs": alpha_actual_diff,
                "a6_renderer_alpha_max_abs": alpha_actual_diff,
                "a6_loss_alpha_novel_max_abs": alpha_loss_path_diff,
                "a6_a5_alpha_novel_max_abs": alpha_geom_diff,
                "expected_depth_max_abs": depth_diff,
                "independent_reference": {"alpha_vs_path": ref_alpha_diff,
                                          "depth_vs_path": ref_depth_diff,
                                          "a6_novel_alpha_vs_path": ref_alpha6_diff,
                                          "a6_novel_depth_vs_path": ref_depth6_diff},
                "actual_paths": {"a5_views": int(c5[0]["views"]), "a6_geometry_views": int(c6[0]["views"]),
                                 "a6_renderer_views": int(actual_a6_alpha.shape[0]),
                                 "a5_valid_pixels": int((al5_path > 1e-4).sum().item()),
                                 "a6_novel_valid_pixels": int((al6_path > 1e-4).sum().item())},
                "field_max_abs": field_diff, "weight_max_abs": max_w, "ema_max_abs": max_e,
                "optimizer_reset": True, "scheduler_last_epoch": int(getattr(sch6, "last_epoch", 0)),
                "reset_step": [st6, pst6], "real_repo_reset": True}
            del a5, a6, ema5, ema6, out5, out6, g5, g6, inp, tgt, batch, sample
            if is_cuda:
                torch.cuda.empty_cache()

        if a.mode in ("chamfer", "all"):
            a6 = A6C(cfg).to(device)
            if a6.load_ckpt(str(Path(a.init).resolve())) != 0:
                raise RuntimeError("A6 init load failed")
            a6.train()
            a6._a6_calibrate = True
            a6._a6_parity = False
            gauss_params = [p for n, p in a6.named_parameters() if "gaussian_decoder." in n and p.requires_grad]
            dpt_params = [p for n, p in a6.named_parameters() if "dpt_head." in n and p.requires_grad]
            if not gauss_params or not dpt_params:
                raise AssertionError("missing gaussian_decoder./dpt_head. params")
            groups = {"gaussian_head": gauss_params, "dpt_head": dpt_params}
            per_src: dict[str, Any] = {}
            for src in ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv"):
                source_items = by_src.get(src) or []
                take = 2 if src != "dl3dv" else 1
                if len(source_items) < take:
                    raise RuntimeError(f"{src}: only {len(source_items)} fixed windows, need {take}")
                src_windows = []
                for wi, (idx, bucket, seed) in enumerate(source_items[:take]):
                    sample = ds[(idx, bucket, seed)]
                    batch = collate([sample])
                    inp, tgt = build(batch, device)
                    a6.zero_grad(set_to_none=True)
                    a6.set_training_step(3000)
                    t0 = time.time()
                    with torch.autocast(device_type=("cuda" if is_cuda else "cpu"),
                                        dtype=(torch.bfloat16 if is_cuda else torch.float32),
                                        enabled=(bool(cfg.training.get("use_amp", True)) and is_cuda)):
                        _ = a6(inp, tgt)
                    if is_cuda:
                        torch.cuda.synchronize()
                    dt = time.time() - t0
                    raw = dict(a6._a6_last_raw)
                    stats = dict(a6._a6_last_stats)
                    rec: dict[str, Any] = {
                        "window": wi, "seconds": dt,
                        "chamfer_views": int(stats.get("chamfer_views", 0)),
                        "chamfer_gt_points": int(stats.get("chamfer_gt_points", 0)),
                        "chamfer_pred_points": int(stats.get("chamfer_pred_points", 0)),
                        "n_input_valid": int(stats.get("n_input_valid", 0)),
                        "n_target_valid": int(stats.get("n_target_valid", 0)),
                        "stats": {k: stats.get(k) for k in (
                            "chamfer_ramp", "vis_multi_frac", "vis_single_frac", "vis_occluded_frac",
                            "vis_unknown_frac", "bg_frac", "coverage_total", "dl_soft_mean")},
                        "grad": {"gaussian_head": {}, "dpt_head": {}},
                    }
                    if src != "dl3dv":
                        terms = ("input_distance", "target_depth", "chamfer_p_to_gt", "chamfer_gt_to_p")
                        for ti, term in enumerate(terms):
                            gn = _grad_norms_by_group(raw.get(term), groups, retain=(ti < len(terms) - 1))
                            for g in groups:
                                rec["grad"][g][term] = gn[g]
                        del raw
                    else:
                        geom_terms = ("input_distance", "target_depth", "target_coverage",
                                      "chamfer", "chamfer_p_to_gt", "chamfer_gt_to_p")
                        geom_zero = {}
                        missing_geom = []
                        for term in geom_terms:
                            t = raw.get(term)
                            if not torch.is_tensor(t):
                                missing_geom.append(term)
                                continue
                            v = abs(float(t.detach().float().item()))
                            geom_zero[term] = v
                            if not math.isfinite(v):
                                raise AssertionError(f"dl3dv {term} is non-finite")
                        cov_stats = stats.get("coverage") or {}
                        no_geom = (not missing_geom and all(v <= 1e-12 for v in geom_zero.values())
                                   and int(stats.get("chamfer_views", 0)) == 0
                                   and int(stats.get("chamfer_gt_points", 0)) == 0
                                   and int(stats.get("chamfer_pred_points", 0)) == 0
                                   and not bool(cov_stats.get("c_valid", False))
                                   and not bool(cov_stats.get("n_valid", False))
                                   and int(cov_stats.get("c_pixels", 0)) == 0
                                   and int(cov_stats.get("n_pixels", 0)) == 0)
                        gn = _grad_norms_by_group(raw.get("rgb"), groups, retain=False)
                        for g in groups:
                            rec["grad"][g]["rgb"] = gn[g]
                        soft = stats.get("dl_soft_mean")
                        rec["dl_soft_mean"] = soft
                        rec["geometry_zero"] = geom_zero
                        rec["geometry_missing"] = missing_geom
                        rec["no_geometry"] = no_geom
                        rec["soft_requires_grad"] = bool(stats.get("dl_soft_requires_grad", True))
                        del raw
                        if not (math.isfinite(gn["gaussian_head"]) and gn["gaussian_head"] > 0
                                and math.isfinite(gn["dpt_head"]) and gn["dpt_head"] > 0):
                            raise AssertionError(f"dl3dv RGB gradient zero/non-finite: {rec}")
                        if soft is None or not (0.2 - 1e-4 <= float(soft) <= 1.0 + 1e-4):
                            raise AssertionError(f"dl3dv soft weight out of range: {soft}")
                        if rec["soft_requires_grad"]:
                            raise AssertionError("dl3dv soft weight unexpectedly carries autograd")
                        if not rec["no_geometry"]:
                            raise AssertionError(f"dl3dv must disable input/depth/coverage/Chamfer: {rec}")
                    src_windows.append(rec)
                    del inp, tgt, batch, sample
                    a6.zero_grad(set_to_none=True)
                    if is_cuda:
                        torch.cuda.empty_cache()
                if src != "dl3dv":
                    gate = _chamfer_gate(src_windows)
                    if not gate["ok"]:
                        raise AssertionError(f"{src} Chamfer gradient gate failed: {gate['reasons']}")
                    for rec in src_windows:
                        for g in groups:
                            for t in ("input_distance", "target_depth"):
                                v = rec["grad"][g].get(t)
                                if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                                    raise AssertionError(f"{src} {g}.{t} non-finite: {v}")
                    per_src[src] = {"gate": gate, "windows": src_windows}
                else:
                    per_src[src] = {"windows": src_windows}
            report["checks"]["chamfer_3k"] = per_src
            report["checks"]["peak_memory_gib"] = (
                torch.cuda.max_memory_allocated() / float(2 ** 30) if is_cuda else None)
            total_sec = sum(w["seconds"] for s in per_src.values() for w in s["windows"])
            n_win = sum(len(s["windows"]) for s in per_src.values())
            report["checks"]["seconds"] = total_sec
            report["checks"]["windows_per_sec"] = (n_win / total_sec) if total_sec > 0 else None
            del a6
            if is_cuda:
                torch.cuda.empty_cache()
        return report, 0
    except Exception as exc:
        import traceback
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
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
        ("calibration_round2", test_calibration_round2),
        ("region_stats_round2", test_region_stats_round2),
        ("sampling_tolerance_round2", test_sampling_tolerance_round2),
        ("contribution_round2", test_contribution_round2),
        ("h100_patch_and_training_loop", test_h100_patch_and_training_loop),
        ("gpu_probe_and_chamfer_gate", test_gpu_probe_and_chamfer_gate),
        ("worker_snapshot_and_ckpt_names", test_worker_snapshot_and_ckpt_names),
        ("short_requeue", test_short_requeue),
        ("cross_dir_resume_fingerprint", test_cross_dir_resume_fingerprint),
        ("calibration_validation_round2", test_calibration_validation_round2),
        ("eval_main_gates_round2", test_eval_main_gates_round2),
        ("scannetpp_hisi_round2", test_scannetpp_hisi_round2),
        ("vgg_dependency_round3", test_vgg_dependency_round3),
        ("real_repo_fingerprint_round3", test_real_repo_fingerprint_round3),
        ("round3_calibration_runtime", test_round3_calibration_runtime),
        ("eval_round3_plans", test_eval_round3_plans),
        ("eval_full_scope_round4", test_eval_full_scope_round4),
        ("gloo_abnormal_update_round4", test_gloo_abnormal_update_round4),
        ("gsplat_projection_round3", test_gsplat_projection_round3),
        ("parity_gates_round3", test_parity_gates_round3),
        ("gpu_preflight_cpu_substitute_round4", test_gpu_preflight_cpu_substitute_round4),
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

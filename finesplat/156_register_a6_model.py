#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 model wrapper: 10 context + 5 novel views in one prediction pass.

The network structure and inference path are unchanged. During training this
wrapper overrides only ``_render_and_compute_loss`` and adds:

* context / novel RGB grouping (0.6 / 0.4, each group normalized);
* GT cross-view visibility weights for novel views from the five depth sources;
* DL3DV novel-view alpha soft weights with stopped gradient through the weight;
* 0.98 / 0.90 reliable-surface alpha coverage targets;
* 25% random-background recomposition on verified opaque input pixels;
* the A5 geometry terms (input distance, rendered ray depth, bidirectional
  visible-surface Chamfer with 2K->3K ramp).

All RGB metrics are computed with white background for evaluation parity. The
random-background term is a local MSE recomposition only; perceptual terms and
validation/inference remain white-background.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ENTRY_MODULE = "src.commands.exp448_entry"
ENTRY_CLASS = "A6TwoExpert"
SOURCE_NAMES = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv")
DL3DV_ID = SOURCE_NAMES.index("dl3dv")
DEPTH_SOURCE_IDS = tuple(i for i, name in enumerate(SOURCE_NAMES) if name != "dl3dv")
REGION_NAMES = ("face", "body", "hand", "wall", "floor", "opaque")

DEFAULTS = {
    "context_weight": 0.6,
    "novel_weight": 0.4,
    "perceptual_weight": 0.2,
    "input_distance_weight": 1000.0,
    "target_depth_weight": 358.85989,
    "coverage_weight": 0.83713135,
    "chamfer_weight": 177.83908,
    "coverage_goal_opaque": 0.98,
    "coverage_goal_regular": 0.90,
    "depth_alpha_min": 0.05,
    "depth_smooth_beta": 0.001,
    "chamfer_start_step": 2000,
    "chamfer_ramp_end": 3000,
    "chamfer_grid_side": 24,
    "chamfer_max_normalized": 0.20,
    "visibility_tau_abs_m": 0.01,
    "visibility_tau_rel": 0.005,
    "visibility_multi": 1.0,
    "visibility_single": 0.7,
    "visibility_occluded": 0.2,
    "visibility_unknown": 1.0,
    "dl_soft_min": 0.2,
    "dl_soft_scale": 0.8,
    "random_bg_prob": 0.25,
    "random_bg_seed": 777,
}


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A5 = _load_file("_a6_a5_core", HERE / "147_register_a5_model.py")
A4 = A5.A4


def _cfg(config: Any, key: str, default: Any) -> Any:
    for prefix in ("a6_", "a5_"):
        try:
            return float(config.training.get(f"{prefix}{key}", default))
        except Exception:
            pass
    return float(default)


def _as_bvt(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is None:
        return None
    x = t.float() if t.is_floating_point() else t.bool()
    if x.ndim == 5 and x.shape[2] == 1:
        x = x[:, :, 0]
    elif x.ndim == 3 and x.shape[0] == 1:
        x = x[0:1]
    if x.ndim != 4:
        raise ValueError(f"A6 depth/valid 形状不受支持: {tuple(t.shape)}")
    return x


def _equal_view_mean(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values.sum() * 0.0
    return values.reshape(-1, values.shape[-2], values.shape[-1]).mean()


def weighted_mse(error_sq: torch.Tensor, weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-image weighted pixel mean, then equal-weight average over images."""
    if error_sq.shape != weight.shape:
        raise ValueError(f"weighted_mse 形状不一致: {tuple(error_sq.shape)} vs {tuple(weight.shape)}")
    e = error_sq.reshape(-1, error_sq.shape[-2], error_sq.shape[-1])
    w = weight.reshape(-1, weight.shape[-2], weight.shape[-1])
    den = w.sum(dim=(1, 2))
    num = (e * w).sum(dim=(1, 2))
    ok = den > 0
    if not bool(ok.any()):
        return (e.sum() + w.sum() * 0.0) * 0.0
    return (num[ok] / (den[ok] + eps)).mean()


def grouped_rgb_loss(mse_c: torch.Tensor, mse_n: torch.Tensor,
                     perceptual_c: torch.Tensor, perceptual_n: torch.Tensor,
                     context_weight: float = 0.6, novel_weight: float = 0.4,
                     perceptual_weight: float = 0.2) -> dict[str, torch.Tensor]:
    """A6 RGB group definition: each group normalized, then 0.6*C + 0.4*N."""
    l_c = mse_c + float(perceptual_weight) * perceptual_c
    l_n = mse_n + float(perceptual_weight) * perceptual_n
    return {"c": l_c, "n": l_n,
            "total": float(context_weight) * l_c + float(novel_weight) * l_n}

def dl3dv_soft_weight(alpha: torch.Tensor, soft_min: float = 0.2,
                      soft_scale: float = 0.8) -> torch.Tensor:
    return float(soft_min) + float(soft_scale) * alpha.detach()


def recompose_with_background(render_white: torch.Tensor, alpha: torch.Tensor,
                              mask: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """I_b = I_white + (1-A)(b-1) on masked pixels; outside stays white."""
    if render_white.ndim != 5 or render_white.shape[2] != 3:
        raise ValueError(f"render_white 应为 (B,V,3,H,W): {tuple(render_white.shape)}")
    if alpha.shape != mask.shape:
        raise ValueError(f"alpha/mask 形状不一致: {tuple(alpha.shape)} vs {tuple(mask.shape)}")
    bg = background.to(device=render_white.device, dtype=render_white.dtype)[:, :, :, None, None]
    recomposed = render_white + (1.0 - alpha[:, :, None, :, :]) * (bg - 1.0)
    return torch.where(mask[:, :, None, :, :], recomposed, render_white)


def _stable_seed(*parts: Any) -> int:
    h = 1469598103934665603
    mask = (1 << 64) - 1
    for p in parts:
        for b in str(p).encode("utf-8"):
            h ^= b
            h = (h * 1099511628211) & mask
    return int(h)


def sample_random_backgrounds(batch: int, views: int, mask: torch.Tensor, probability: float,
                              seed: int, step: int, rank: int = 0,
                              device: torch.device | str = "cpu",
                              window_seed: Any = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw one uniform RGB background per eligible view.

    The seed key includes the window/sample seed so a fixed calibration window
    gets the same background at step 3000, while distinct windows differ.
    """
    import numpy as np
    bg = torch.zeros((batch, views, 3), device=device, dtype=torch.float32)
    enabled = torch.zeros((batch, views), device=device, dtype=torch.bool)
    if probability <= 0.0:
        return bg, enabled
    eligible = mask.reshape(batch, views, -1).any(dim=-1).detach().cpu().numpy()
    if isinstance(window_seed, torch.Tensor):
        window_seed = window_seed.detach().reshape(-1).cpu().tolist()
    if not isinstance(window_seed, (list, tuple)):
        window_seed = [window_seed] * batch
    for bi in range(batch):
        ws = int(window_seed[bi]) if bi < len(window_seed) else int(window_seed[0])
        for vi in range(views):
            if not eligible[bi, vi]:
                continue
            rng = np.random.default_rng(
                _stable_seed("a6-bg-v1", int(seed), ws, int(step), int(rank), bi, vi))
            u = rng.random(4)
            if float(u[0]) < float(probability):
                enabled[bi, vi] = True
                bg[bi, vi] = torch.as_tensor(u[1:4], device=device, dtype=torch.float32)
    return bg, enabled


def apply_random_background_mse(render_white: torch.Tensor, alpha: torch.Tensor,
                                mask: torch.Tensor, gt: torch.Tensor, probability: float,
                                seed: int, step: int, rank: int = 0,
                                window_seed: Any = 0) -> tuple[torch.Tensor, dict[str, Any]]:
    b, v = render_white.shape[:2]
    mask = mask.to(device=render_white.device).bool()
    eligible = mask.reshape(b, v, -1).any(dim=-1).detach()
    bg, enabled = sample_random_backgrounds(
        b, v, mask, probability, seed, step, rank, render_white.device, window_seed)
    mixed = recompose_with_background(render_white, alpha, mask, bg)
    err2 = (mixed - gt).square().mean(dim=2)
    white_err2 = (render_white - gt).square().mean(dim=2)
    err2 = torch.where(enabled[:, :, None, None], err2, white_err2)
    elig_n = int(eligible.sum().item())
    en_n = int(enabled.sum().item())
    info = {"background": bg.detach(), "enabled": enabled.detach(), "eligible": eligible,
            "eligible_views": elig_n, "enabled_views": en_n,
            "background_frac": (float(en_n) / float(elig_n)) if elig_n else 0.0}
    return err2, info


def compute_gt_visibility(
    target_depth: torch.Tensor,
    target_valid: torch.Tensor,
    context_depth: torch.Tensor,
    context_valid: torch.Tensor,
    target_c2w: torch.Tensor,
    target_fxfycxcy: torch.Tensor,
    context_c2w: torch.Tensor,
    context_fxfycxcy: torch.Tensor,
    scale_f: torch.Tensor | float,
    max_dist: float,
    tau_abs_m: float = 0.01,
    tau_rel: float = 0.005,
    w_multi: float = 1.0,
    w_single: float = 0.7,
    w_occluded: float = 0.2,
    w_unknown: float = 1.0,
    chunk: int = 65536,
) -> dict[str, Any]:
    """Cross-view GT visibility weights for novel views (FP32, no_grad).

    Codes: 0 multi-visible(1.0), 1 single-visible(0.7), 2 confirmed occlusion
    (0.2), 3 unknown target-invalid, 4 unknown all-outside, 5 unknown missing
    context depth, 6 unknown unresolved/contradiction. Camera-to-point distance
    is the Euclidean ray length; camera z is used only for front-of-camera.
    """
    dev = target_depth.device if torch.is_tensor(target_depth) else torch.device("cpu")
    device_type = "cuda" if dev.type == "cuda" else "cpu"
    with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
        return _compute_gt_visibility_fp32(
            target_depth, target_valid, context_depth, context_valid,
            target_c2w, target_fxfycxcy, context_c2w, context_fxfycxcy,
            scale_f, max_dist, tau_abs_m, tau_rel, w_multi, w_single,
            w_occluded, w_unknown, chunk)


@torch.no_grad()
def _compute_gt_visibility_fp32(target_depth, target_valid, context_depth, context_valid,
                                target_c2w, target_fxfycxcy, context_c2w, context_fxfycxcy,
                                scale_f, max_dist, tau_abs_m, tau_rel,
                                w_multi, w_single, w_occluded, w_unknown, chunk):
    td = _as_bvt(target_depth)
    tv = _as_bvt(target_valid)
    cd = _as_bvt(context_depth)
    cv = _as_bvt(context_valid)
    if td is None or tv is None or cd is None or cv is None:
        raise ValueError("GT visibility 缺 depth/valid")
    td = td.float()
    cd = cd.float()
    tv = tv.bool()
    cv = cv.bool()
    B, N, H, W = td.shape
    C = cd.shape[1]
    if int(cd.shape[0]) != B:
        raise ValueError(f"GT visibility batch 不一致: target={B} context={cd.shape[0]}")
    if context_c2w.shape[:2] != (B, C) or target_c2w.shape[:2] != (B, N):
        raise ValueError("GT visibility 相机数量不匹配")
    dev = td.device
    tc2w = target_c2w.to(device=dev, dtype=torch.float32)
    tintr = target_fxfycxcy.to(device=dev, dtype=torch.float32)
    cc2w = context_c2w.to(device=dev, dtype=torch.float32)
    cintr = context_fxfycxcy.to(device=dev, dtype=torch.float32)
    if torch.is_tensor(scale_f):
        sf_t = scale_f.detach().float().reshape(-1).to(dev)
    else:
        sf_t = torch.tensor([float(scale_f)], device=dev)

    def _scale(bi: int) -> float:
        if sf_t.numel() == 1:
            return float(sf_t[0].item())
        if sf_t.numel() >= (bi + 1) * C:
            return float(sf_t[bi * C].item())
        if sf_t.numel() >= B:
            return float(sf_t[bi].item())
        return float(sf_t[0].item())

    weights = torch.full((B, N, H, W), float(w_unknown), device=dev, dtype=torch.float32)
    codes = torch.full((B, N, H, W), 3, device=dev, dtype=torch.uint8)
    reason_counts = {k: 0 for k in ("multi", "single", "occluded", "unknown_invalid",
                                    "unknown_all_outside", "unknown_missing_depth",
                                    "unknown_unresolved")}
    stats_views = []
    maxd = float(max_dist)
    for bi in range(B):
        sf = _scale(bi)
        ctx_centers = cc2w[bi, :, :3, 3]
        ctx_R = cc2w[bi, :, :3, :3]
        for ni in range(N):
            tn = tc2w[bi, ni]
            ti = tintr[bi, ni]
            fx_n, fy_n, cx_n, cy_n = [float(x) for x in ti[:4]]
            o_n, R_n = tn[:3, 3], tn[:3, :3]
            vmask = tv[bi, ni].reshape(-1)
            dtarget = td[bi, ni].reshape(-1)
            valid_target = vmask & torch.isfinite(dtarget) & (dtarget > 0) & (dtarget < 0.95 * maxd)
            valid_idx = torch.nonzero(valid_target, as_tuple=False).reshape(-1)
            if valid_idx.numel() == 0:
                reason_counts["unknown_invalid"] += H * W
                stats_views.append({"view": ni, "valid": 0, "multi": 0, "single": 0, "occluded": 0})
                continue
            vis_count = torch.zeros(H * W, device=dev, dtype=torch.int32)
            cand_count = torch.zeros(H * W, device=dev, dtype=torch.int32)
            inframe_count = torch.zeros(H * W, device=dev, dtype=torch.int32)
            all_occluded = torch.ones(H * W, device=dev, dtype=torch.bool)
            any_missing = torch.zeros(H * W, device=dev, dtype=torch.bool)
            any_contra = torch.zeros(H * W, device=dev, dtype=torch.bool)
            for start in range(0, int(valid_idx.numel()), int(chunk)):
                ids = valid_idx[start:start + int(chunk)]
                ys = torch.div(ids, W, rounding_mode="floor").float()
                xs = torch.remainder(ids, W).float()
                rx = (xs + 0.5 - cx_n) / max(fx_n, 1e-8)
                ry = (ys + 0.5 - cy_n) / max(fy_n, 1e-8)
                rc = F.normalize(torch.stack((rx, ry, torch.ones_like(rx)), dim=-1), dim=-1)
                dirs_w = rc @ R_n.transpose(0, 1)
                points = o_n[None, :] + dtarget[ids, None] * dirs_w
                vc = torch.zeros(ids.numel(), device=dev, dtype=torch.int32)
                cc = torch.zeros(ids.numel(), device=dev, dtype=torch.int32)
                ic = torch.zeros(ids.numel(), device=dev, dtype=torch.int32)
                occl = torch.ones(ids.numel(), device=dev, dtype=torch.bool)
                missing = torch.zeros(ids.numel(), device=dev, dtype=torch.bool)
                contra = torch.zeros(ids.numel(), device=dev, dtype=torch.bool)
                for ci in range(C):
                    rel = points - ctx_centers[ci][None, :]
                    pc = rel @ ctx_R[ci]  # R^T (p - o): camera coordinates
                    z = pc[:, 2]
                    pos = z > 1e-6
                    zs = z.clamp_min(1e-8)
                    fx_c, fy_c, cx_c, cy_c = [float(x) for x in cintr[bi, ci, :4]]
                    u = fx_c * pc[:, 0] / zs + cx_c - 0.5
                    v = fy_c * pc[:, 1] / zs + cy_c - 0.5
                    ui = torch.round(u).long()
                    vi = torch.round(v).long()
                    inside = pos & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
                    idx_c = vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1)
                    Dc = cd[bi, ci].reshape(-1)[idx_c]
                    valid_c_depth = (cv[bi, ci].reshape(-1)[idx_c] & torch.isfinite(Dc)
                                     & (Dc > 0) & (Dc < 0.95 * maxd))
                    cand = inside & valid_c_depth
                    missing_here = inside & ~cand
                    d = rel.norm(dim=-1)
                    tau = torch.maximum(torch.full_like(Dc, float(tau_abs_m) * sf),
                                        float(tau_rel) * Dc.clamp_min(0.0))
                    vis = cand & ((d - Dc).abs() <= tau)
                    occ = cand & (d > Dc + tau)
                    con = cand & (d < Dc - tau)
                    vc += vis.to(torch.int32)
                    cc += cand.to(torch.int32)
                    ic += inside.to(torch.int32)
                    occl &= (~cand) | occ
                    missing |= missing_here
                    contra |= con
                vis_count[ids] = vc
                cand_count[ids] = cc
                inframe_count[ids] = ic
                all_occluded[ids] = occl
                any_missing[ids] = missing
                any_contra[ids] = contra
            v2 = valid_target
            multi = v2 & (vis_count >= 2)
            single = v2 & (vis_count == 1)
            not_seen = v2 & (vis_count == 0)
            occluded = not_seen & (cand_count > 0) & all_occluded & (~any_missing) & (~any_contra)
            all_outside = not_seen & (inframe_count == 0)
            missing_depth = not_seen & (~occluded) & (~all_outside) & (any_missing | (cand_count == 0))
            unresolved = (v2 & (~multi) & (~single) & (~occluded)
                          & (~all_outside) & (~missing_depth))
            w = torch.full_like(dtarget, float(w_unknown))
            w = torch.where(multi, torch.full_like(w, float(w_multi)), w)
            w = torch.where(single, torch.full_like(w, float(w_single)), w)
            w = torch.where(occluded, torch.full_like(w, float(w_occluded)), w)
            code = torch.full_like(dtarget, 3, dtype=torch.uint8)
            code = torch.where(multi, torch.zeros_like(code), code)
            code = torch.where(single, torch.ones_like(code), code)
            code = torch.where(occluded, torch.full_like(code, 2), code)
            code = torch.where(all_outside, torch.full_like(code, 4), code)
            code = torch.where(missing_depth, torch.full_like(code, 5), code)
            code = torch.where(unresolved, torch.full_like(code, 6), code)
            weights[bi, ni] = w.view(H, W)
            codes[bi, ni] = code.view(H, W)
            reason_counts["multi"] += int(multi.sum().item())
            reason_counts["single"] += int(single.sum().item())
            reason_counts["occluded"] += int(occluded.sum().item())
            reason_counts["unknown_invalid"] += int((~v2).sum().item())
            reason_counts["unknown_all_outside"] += int(all_outside.sum().item())
            reason_counts["unknown_missing_depth"] += int(missing_depth.sum().item())
            reason_counts["unknown_unresolved"] += int(unresolved.sum().item())
            stats_views.append({"view": ni, "valid": int(v2.sum().item()),
                                "multi": int(multi.sum().item()), "single": int(single.sum().item()),
                                "occluded": int(occluded.sum().item())})
    return {"weight": weights, "code": codes, "stats": reason_counts, "views": stats_views}


def coverage_loss(alpha_c: torch.Tensor, alpha_n: torch.Tensor,
                  c_opaque: torch.Tensor | None, n_opaque: torch.Tensor | None,
                  c_valid: torch.Tensor | None, n_valid: torch.Tensor | None,
                  n_vis_code: torch.Tensor | None,
                  goal_opaque: float = 0.98, goal_regular: float = 0.90) -> dict[str, Any]:
    """A6 coverage: C reliable opaque -> 0.98; N confirmed-visible opaque -> 0.98,
    other GT-valid -> 0.90; DL3DV (no valid depth) contributes nothing."""
    dev = alpha_c.device
    B, C, H, W = alpha_c.shape
    N = alpha_n.shape[1]
    c_opaque_t = (torch.zeros((B, C, H, W), dtype=torch.bool, device=dev) if c_opaque is None
                  else c_opaque.to(dev).bool())
    n_opaque_t = (torch.zeros((B, N, H, W), dtype=torch.bool, device=dev) if n_opaque is None
                  else n_opaque.to(dev).bool())
    c_valid_t = torch.zeros_like(c_opaque_t) if c_valid is None else c_valid.to(dev).bool()
    n_valid_t = torch.zeros_like(n_opaque_t) if n_valid is None else n_valid.to(dev).bool()
    m_c = c_opaque_t & c_valid_t & torch.isfinite(alpha_c)
    rel_c = F.relu(torch.full_like(alpha_c, float(goal_opaque)) - alpha_c) * m_c.float()
    den_c = m_c.float().sum()
    c_ok = bool((den_c > 0).item())
    loss_c = rel_c.sum() / den_c if c_ok else alpha_c.sum() * 0.0
    confirmed = (n_vis_code.to(dev) <= 1) if n_vis_code is not None else torch.zeros_like(n_valid_t)
    m_n = n_valid_t & torch.isfinite(alpha_n)
    m_enh = m_n & n_opaque_t & confirmed
    goal_n = torch.where(m_enh, torch.full_like(alpha_n, float(goal_opaque)),
                         torch.full_like(alpha_n, float(goal_regular)))
    rel_n = F.relu(goal_n - alpha_n) * m_n.float()
    den_n = m_n.float().sum()
    n_ok = bool((den_n > 0).item())
    loss_n = rel_n.sum() / den_n if n_ok else alpha_n.sum() * 0.0
    if c_ok and n_ok:
        total = 0.5 * loss_c + 0.5 * loss_n
    elif c_ok:
        total = loss_c
    elif n_ok:
        total = loss_n
    else:
        total = (alpha_c.sum() + alpha_n.sum()) * 0.0
    ac, an = alpha_c.detach(), alpha_n.detach()
    c_low = (ac[m_c] < float(goal_opaque)).float()
    n_low = (an[m_n] < goal_n.detach()[m_n]).float()
    n_enh_low = (an[m_enh] < float(goal_opaque)).float()
    return {"total": total, "c": loss_c, "n": loss_n,
            "c_valid": c_ok, "n_valid": n_ok,
            "c_pixels": int(den_c.item()), "n_pixels": int(den_n.item()),
            "n_enhanced_pixels": int(m_enh.sum().item()),
            "n_standard_pixels": int((m_n & ~m_enh).sum().item()),
            "c_needed_pixels": int(c_low.sum().item()),
            "n_needed_pixels": int(n_low.sum().item()),
            "n_enhanced_needed_pixels": int(n_enh_low.sum().item()),
            "c_low_frac": (float(c_low.mean().item()) if c_low.numel() else None),
            "n_low_frac": (float(n_low.mean().item()) if n_low.numel() else None)}


def chamfer_ramp(step: int, start: int = 2000, end: int = 3000) -> float:
    if step < start:
        return 0.0
    if end <= start:
        return 1.0
    return float(min(1.0, max(0.0, (step - start) / float(end - start))))

def _chamfer_grid_counts(ed: torch.Tensor, alpha: torch.Tensor, gt: torch.Tensor,
                         valid: torch.Tensor, alpha_min: float, grid_side: int,
                         max_dist: float) -> tuple[int, int, int]:
    t, h, w = ed.shape
    side = max(4, min(int(grid_side), h, w))
    ys = torch.linspace(0, h - 1, side, device=ed.device).round().long().unique()
    xs = torch.linspace(0, w - 1, side, device=ed.device).round().long().unique()
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yy, xx = yy.reshape(-1), xx.reshape(-1)
    n_gt = n_pred = n_views = 0
    with torch.no_grad():
        for i in range(t):
            dg = gt[i, yy, xx]
            vg = valid[i, yy, xx] & torch.isfinite(dg) & (dg > 0) & (dg < 0.95 * float(max_dist))
            dp = ed[i, yy, xx]
            ap = alpha[i, yy, xx]
            vp = vg & torch.isfinite(dp) & (dp > 0) & (ap > alpha_min)
            if int(vg.sum()) < 8 or int(vp.sum()) < 8:
                continue
            n_gt += int(vg.sum().item())
            n_pred += int(vp.sum().item())
            n_views += 1
    return n_gt, n_pred, n_views


def region_metrics(region_bits: torch.Tensor | None,
                   region_present: torch.Tensor | None,
                   alpha_c: torch.Tensor | None, alpha_n: torch.Tensor | None,
                   input_valid: torch.Tensor | None, target_valid: torch.Tensor | None,
                   context_views: int) -> dict[str, dict[str, Any]]:
    """Per-region trusted-surface statistics (after erosion, valid-depth gated)."""
    out = {name: {"annotated_views": 0, "nonempty_views": 0, "c_nonempty_views": 0,
                  "n_nonempty_views": 0, "pixels": 0, "alpha_lt_098": 0,
                  "alpha_lt_098_frac": None} for name in REGION_NAMES}
    if region_bits is None:
        return out
    rb = region_bits.detach().to(torch.uint8)
    if rb.ndim == 3:
        rb = rb.unsqueeze(0)
    B = int(rb.shape[0])
    rp = region_present.detach() if region_present is not None else None
    if rp is not None and rp.ndim == 1:
        rp = rp.unsqueeze(0)
    ac = alpha_c.detach() if alpha_c is not None else None
    an = alpha_n.detach() if alpha_n is not None else None
    cv = input_valid.detach().bool() if input_valid is not None else None
    nv = target_valid.detach().bool() if target_valid is not None else None
    c = int(context_views)
    for k, name in enumerate(REGION_NAMES):
        bit = 1 << k
        rec = out[name]
        low = total = 0
        for bi in range(B):
            mask = (rb[bi] & bit) != 0
            annot = ((rp[bi] & bit) != 0) if rp is not None else mask.flatten(1).any(1)
            nonempty = mask.flatten(1).any(1)
            rec["annotated_views"] += int(annot.sum().item())
            rec["nonempty_views"] += int((annot & nonempty).sum().item())
            rec["c_nonempty_views"] += int((annot[:c] & nonempty[:c]).sum().item())
            rec["n_nonempty_views"] += int((annot[c:] & nonempty[c:]).sum().item())
            mc = mask[:c] & (cv[bi][:c] if cv is not None else torch.ones_like(mask[:c]))
            mn = mask[c:] & (nv[bi][c:c + mask.shape[0] - c] if nv is not None
                             else torch.ones_like(mask[c:]))
            rec["pixels"] += int(mc.sum().item()) + int(mn.sum().item())
            if ac is not None and an is not None and ac.shape[1] == c and an.shape[1] == mask.shape[0] - c:
                low += int(((ac[bi] < 0.98) & mc).sum().item())
                low += int(((an[bi] < 0.98) & mn).sum().item())
                total += int(mc.sum().item()) + int(mn.sum().item())
        rec["alpha_lt_098"] = low
        rec["alpha_lt_098_frac"] = (float(low) / float(total)) if total else None
    return out


def compute_a6_geometry(model: Any, g: Any, cameras: Any,
                        input_depth: dict[str, torch.Tensor],
                        target_depth: dict[str, torch.Tensor],
                        context_views: int, novel_views: int,
                        step: int, weights: dict[str, float]) -> dict[str, Any]:
    """A5 geometry terms restricted to C input distance and N depth/Chamfer."""
    w = {**DEFAULTS, **dict(weights)}
    if int(g.xyz.shape[0]) != 1:
        raise ValueError("A6 geometry rasterizer 目前要求每卡 batch=1（全局 batch 8 = 8×1）")
    dev = g.xyz.device
    h, w_px = int(model.height), int(model.width)
    stride = int(getattr(model.appearance_expert, "gaussian_stride", 1) or 1)
    gh, gw = h // stride, w_px // stride
    zero = g.xyz.sum() * 0.0
    inp = _as_bvt(input_depth.get("depth"))
    inp_v_raw = _as_bvt(input_depth.get("valid"))
    inp_v = inp_v_raw.bool() if inp_v_raw is not None else None
    loss_in = zero
    n_in = 0
    if inp is not None and inp_v is not None and bool(inp_v.any()):
        dist = A4.recover_dist_map(g.xyz, cameras.pred_i_c2w, gh, gw)
        gt = A4.downsample_cells(inp.to(dev), stride)
        vv = A4.downsample_cells(inp_v.to(dev), stride)
        if tuple(gt.shape) != tuple(dist.shape):
            raise ValueError(f"A6 input depth 形状 {tuple(gt.shape)} != dist {tuple(dist.shape)}")
        ok = vv & torch.isfinite(gt) & (gt > 0) & (gt < 0.95 * float(model.max_dist))
        err = (dist - gt).abs() / float(model.max_dist)
        v = err.shape[0] * err.shape[1]
        loss_in, _, _ = A4._weighted_view_mean(err.reshape(v, gh, gw), ok.float().reshape(v, gh, gw))
        n_in = int(ok.sum().item())

    tgt = _as_bvt(target_depth.get("depth"))
    tgt_v_raw = _as_bvt(target_depth.get("valid"))
    tgt_v = tgt_v_raw.bool() if tgt_v_raw is not None else None
    loss_depth = loss_pg = loss_gp = zero
    n_tgt = 0
    chamfer_views = 0
    chamfer_gt_pts = chamfer_pred_pts = 0
    if tgt is not None and tgt_v is not None and tgt.shape[1] >= context_views + novel_views:
        tgt_n = tgt[:, context_views:context_views + novel_views].to(dev)
        tgt_v_n = tgt_v[:, context_views:context_views + novel_views].to(dev)
        vmask = tgt_v_n & torch.isfinite(tgt_n) & (tgt_n > 0) & (tgt_n < 0.95 * float(model.max_dist))
        ed, al, _ = A4.rasterize_depth_or_z(
            g, cameras.pred_t_c2w[:, context_views:context_views + novel_views],
            cameras.pred_t_fxfycxcy[:, context_views:context_views + novel_views],
            h, w_px, float(model.near_plane), float(model.far_plane),
            int(model.opacity_degree), mode="ray", return_meta=False,
        )
        wd = (vmask[0] & (al > w["depth_alpha_min"])).float()
        sd = F.smooth_l1_loss((ed - tgt_n[0]) / float(model.max_dist), torch.zeros_like(ed),
                              reduction="none", beta=w["depth_smooth_beta"])
        loss_depth, _, _ = A4._weighted_view_mean(sd, wd)
        n_tgt = int(vmask[0].sum().item())
        if step >= w["chamfer_start_step"]:
            ch = A5.visible_chamfer_terms(
                ed, al, tgt_n[0], vmask[0],
                cameras.pred_t_c2w[0, context_views:context_views + novel_views],
                cameras.pred_t_fxfycxcy[0, context_views:context_views + novel_views],
                float(model.max_dist), w["depth_alpha_min"],
                int(w["chamfer_grid_side"]), w["chamfer_max_normalized"],
                w["depth_smooth_beta"])
            loss_pg, loss_gp = ch["pred_to_gt"], ch["gt_to_pred"]
            chamfer_views = int(ch["valid_views"])
            chamfer_gt_pts, chamfer_pred_pts, _ = _chamfer_grid_counts(
                ed, al, tgt_n[0], vmask[0], w["depth_alpha_min"],
                int(w["chamfer_grid_side"]), float(model.max_dist))
    ramp = chamfer_ramp(int(step), int(w["chamfer_start_step"]), int(w["chamfer_ramp_end"]))
    chamfer = 0.5 * (loss_pg + loss_gp)
    return {
        "raw": {"input_distance": loss_in, "target_depth": loss_depth,
                "chamfer_p_to_gt": loss_pg, "chamfer_gt_to_p": loss_gp},
        "weighted": {"input_distance": w["input_distance_weight"] * loss_in,
                     "target_depth": w["target_depth_weight"] * loss_depth,
                     "chamfer": w["chamfer_weight"] * ramp * chamfer},
        "stats": {"step": int(step), "n_input_valid": n_in, "n_target_valid": n_tgt,
                  "chamfer_views": chamfer_views, "chamfer_ramp": float(ramp),
                  "chamfer_gt_points": int(chamfer_gt_pts),
                  "chamfer_pred_points": int(chamfer_pred_pts)},
    }


class GaussianRendererA6(torch.autograd.Function):
    """White-background gsplat renderer returning RGB and alpha in one pass."""

    @staticmethod
    def render(xyz, feature, scale, rotation, opacity, test_c2w, test_intr,
               W, H, sh_degree, near_plane, far_plane):
        from gsplat import rasterization
        from src.utils.camera_utils import fxfycxcy_to_K
        opacity = opacity.sigmoid().squeeze(-1)
        if opacity.dim() == 2 and opacity.shape[-1] == 1:
            opacity = opacity.squeeze(-1)
        scale = scale.exp()
        test_w2c = test_c2w.float().inverse().unsqueeze(0)
        K = fxfycxcy_to_K(test_intr).unsqueeze(0)
        bg = torch.ones(1, 3, device=test_intr.device)
        rendering, alpha, _ = rasterization(
            xyz, rotation, scale, opacity, feature, test_w2c, K, W, H,
            sh_degree=sh_degree, near_plane=near_plane, far_plane=far_plane,
            packed=False, absgrad=False, sparse_grad=False,
            render_mode="RGB", backgrounds=bg, rasterize_mode="classic")
        return rendering, alpha

    @staticmethod
    def forward(ctx, xyz, feature, scale, rotation, opacity, test_c2ws, test_intr,
                W, H, sh_degree, near_plane, far_plane):
        ctx.save_for_backward(xyz, feature, scale, rotation, opacity, test_c2ws, test_intr)
        ctx.W, ctx.H = int(W), int(H)
        ctx.sh_degree, ctx.near_plane, ctx.far_plane = int(sh_degree), float(near_plane), float(far_plane)
        B, V, _ = test_intr.shape
        with torch.no_grad():
            renderings = torch.zeros(B, V, H, W, 3, device=xyz.device)
            alphas = torch.zeros(B, V, H, W, 1, device=xyz.device)
            for ib in range(B):
                for iv in range(V):
                    r, a = GaussianRendererA6.render(
                        xyz[ib], feature[ib], scale[ib], rotation[ib], opacity[ib, iv],
                        test_c2ws[ib, iv], test_intr[ib, iv], W, H, sh_degree, near_plane, far_plane)
                    renderings[ib, iv:iv + 1] = r
                    alphas[ib, iv:iv + 1] = a
        return renderings.requires_grad_(), alphas.requires_grad_()

    @staticmethod
    def backward(ctx, grad_renderings, grad_alphas):
        xyz, feature, scale, rotation, opacity, test_c2ws, test_intr = ctx.saved_tensors
        xyz = xyz.detach().requires_grad_()
        feature = feature.detach().requires_grad_()
        scale = scale.detach().requires_grad_()
        rotation = rotation.detach().requires_grad_()
        opacity = opacity.detach().requires_grad_()
        test_c2ws = test_c2ws.detach().requires_grad_()
        test_intr = test_intr.detach().requires_grad_()
        with torch.enable_grad():
            B, V, _ = test_intr.shape
            for ib in range(B):
                for iv in range(V):
                    r, a = GaussianRendererA6.render(
                        xyz[ib], feature[ib], scale[ib], rotation[ib], opacity[ib, iv],
                        test_c2ws[ib, iv], test_intr[ib, iv],
                        ctx.W, ctx.H, ctx.sh_degree, ctx.near_plane, ctx.far_plane)
                    gr = None if grad_renderings is None else grad_renderings[ib, iv:iv + 1]
                    ga = None if grad_alphas is None else grad_alphas[ib, iv:iv + 1]
                    if gr is None and ga is None:
                        continue
                    if gr is None:
                        gr = torch.zeros_like(r)
                    if ga is None:
                        r.backward(gr)
                    else:
                        torch.autograd.backward([r, a], [gr, ga])
        return (xyz.grad, feature.grad, scale.grad, rotation.grad, opacity.grad,
                test_c2ws.grad, test_intr.grad, None, None, None, None, None)


def render_rgb_alpha(g: Any, c2w: torch.Tensor, fxfycxcy: torch.Tensor,
                     w: int, h: int, model: Any) -> tuple[torch.Tensor, torch.Tensor]:
    r, a = GaussianRendererA6.apply(
        g.xyz, g.feature, g.scale, g.rotation, g.opacity_precompute,
        c2w, fxfycxcy, int(w), int(h), int(model.sh_degree),
        float(model.near_plane), float(model.far_plane))
    return r.permute(0, 1, 4, 2, 3).contiguous(), a.squeeze(-1)

def _make_a6_class(A5Class):
    class A6TwoExpert(A5Class):
        """Known-camera A5 model + A6 context/novel joint refinement loss."""

        def __init__(self, config):
            super().__init__(config)
            self._a6_weights = {k: _cfg(config, k, v) for k, v in DEFAULTS.items()}
            self._a6_context_views = int(config.data.get("a6_context_views", 10))
            self._a6_novel_views = int(config.data.get("a6_novel_views", 5))
            self._a6_calibrate = os.environ.get("HISI_B200_A6_CALIBRATE", "0") == "1"
            self._a6_parity = os.environ.get("HISI_B200_A6_PARITY", "0") == "1"
            self._a6_step = 0
            self._a6_last_raw: dict[str, torch.Tensor] = {}
            self._a6_last_stats: dict[str, Any] = {}
            self._a6_sample_seed = None
            self._a6_alpha_c = None
            self._a6_alpha_n = None
            self._warned_empty_cov = False
            if float(config.training.get("lpips_loss_weight", 0.0)) > 0.0:
                raise ValueError("A6 训练配方按文档仅定义 MSE+perceptual，不启用 lpips_loss_weight")
            for _k in ("trans_loss_weight", "rot_loss_weight", "intrinsics_loss_weight"):
                if float(config.training.get(_k, 0.0)) > 0.0:
                    raise ValueError(f"A6 配方不含 {_k}")
            if abs(float(config.training.get("l2_loss_weight", 1.0)) - 1.0) > 1e-9:
                raise ValueError("A6 自定义分组 MSE 要求 training.l2_loss_weight=1.0")
            if self._a6_context_views + self._a6_novel_views != int(config.training.target_views[0]):
                raise ValueError(
                    f"A6 context+novel={self._a6_context_views}+{self._a6_novel_views} "
                    f"!= target_views[0]={config.training.target_views[0]}")
            if int(config.training.num_views[0]) != self._a6_context_views:
                raise ValueError(
                    f"A6 num_views[0]={config.training.num_views[0]} != {self._a6_context_views}")
            print(f"🧪 [A6] context/novel={self._a6_context_views}/{self._a6_novel_views} loss={self._a6_weights}")

        def set_training_step(self, step: int) -> None:
            self._a5_step = int(step)
            self._a6_step = int(step)

        def forward(self, input_data_dict: dict, target_data_dict: dict):
            self._a6_source_id = input_data_dict.get("source_id", target_data_dict.get("source_id"))
            self._a6_input_opaque = input_data_dict.get("opaque_mask")
            self._a6_novel_opaque = target_data_dict.get("novel_opaque_mask")
            self._a6_region_bits = input_data_dict.get("region_bits")
            self._a6_region_present = input_data_dict.get("region_present")
            self._a6_sample_seed = input_data_dict.get("sample_seed")
            self._a6_scale_f = input_data_dict.get("scale_f", input_data_dict.get("depth_scale_f"))
            self._a6_input_indices = input_data_dict.get("image_indices")
            self._a6_target_indices = target_data_dict.get("image_indices")
            if not getattr(self, "inference_mode", False):
                self._a6_validate_indices()
            return super().forward(input_data_dict, target_data_dict)

        def _a6_validate_indices(self) -> None:
            ci, ti = self._a6_input_indices, self._a6_target_indices
            if ci is None or ti is None:
                return
            c, n = self._a6_context_views, self._a6_novel_views
            ci = ci.reshape(ci.shape[0], -1)
            ti = ti.reshape(ti.shape[0], -1)
            if ci.shape[1] != c or ti.shape[1] != c + n:
                raise ValueError(f"A6 索引形状异常: input={tuple(ci.shape)} target={tuple(ti.shape)}")
            if not bool(torch.equal(ci, ti[:, :c])):
                raise ValueError("A6 前 10 个 target 必须与 context 输入帧号和顺序完全一致")
            for bi in range(ci.shape[0]):
                if len(set(ci[bi].tolist())) != c:
                    raise ValueError(f"A6 context 有重复帧: {ci[bi].tolist()}")
                if len(set(ti[bi, c:].tolist())) != n:
                    raise ValueError(f"A6 novel 有重复帧: {ti[bi, c:].tolist()}")
                if set(ci[bi].tolist()) & set(ti[bi, c:].tolist()):
                    raise ValueError("A6 context/novel 交集非空")

        def _render_and_compute_loss(self, gaussians, cameras, target_images):
            from easydict import EasyDict as edict
            h, w = target_images.shape[-2:]
            c, n = self._a6_context_views, self._a6_novel_views
            if target_images.shape[1] != c + n:
                raise ValueError(f"A6 target view 数 {target_images.shape[1]} != {c}+{n}")
            dtype_ctx = "cuda" if gaussians.xyz.is_cuda else "cpu"
            with torch.autocast(device_type=dtype_ctx, enabled=False):
                renderings_raw, alphas_raw = GaussianRendererA6.apply(
                    gaussians.xyz, gaussians.feature, gaussians.scale,
                    gaussians.rotation, gaussians.opacity_precompute,
                    cameras.pred_t_c2w, cameras.pred_t_fxfycxcy, int(w), int(h),
                    self.sh_degree, self.near_plane, self.far_plane)
            renders = renderings_raw.permute(0, 1, 4, 2, 3).contiguous()
            alphas = alphas_raw.squeeze(-1)
            r_c, r_n = renders[:, :c], renders[:, c:]
            a_c, a_n = alphas[:, :c], alphas[:, c:]
            gt_c, gt_n = target_images[:, :c], target_images[:, c:]
            dev, B = gaussians.xyz.device, renders.shape[0]
            self._a6_alpha_c = a_c.detach()
            self._a6_alpha_n = a_n.detach()
            zero = gaussians.xyz.sum() * 0.0

            src_ids = self._a6_source_id
            if src_ids is None:
                src_ids = torch.zeros((B,), dtype=torch.long, device=dev)
            else:
                src_ids = src_ids.reshape(-1).to(dev).long()
                if src_ids.numel() == 1 and B > 1:
                    src_ids = src_ids.expand(B)
                if int(src_ids.min()) < 0 or int(src_ids.max()) >= len(SOURCE_NAMES):
                    raise ValueError(
                        f"A6 source_id 越界: {src_ids.tolist()} (期望 0..{len(SOURCE_NAMES) - 1})")

            input_depth = _as_bvt(self._a5_input_depth.get("depth")) if self._a5_input_depth else None
            input_valid = _as_bvt(self._a5_input_depth.get("valid")) if self._a5_input_depth else None
            input_valid = input_valid.bool() if input_valid is not None else None
            target_depth = _as_bvt(self._a5_target_depth.get("depth")) if self._a5_target_depth else None
            target_valid_all = _as_bvt(self._a5_target_depth.get("valid")) if self._a5_target_depth else None
            target_valid_all = target_valid_all.bool() if target_valid_all is not None else None
            target_depth_n = (target_depth[:, c:c + n]
                              if target_depth is not None and target_depth.shape[1] >= c + n else None)
            target_valid_n = (target_valid_all[:, c:c + n]
                              if target_valid_all is not None and target_valid_all.shape[1] >= c + n else None)

            rb = self._a6_region_bits
            if rb is not None:
                rb = rb.to(dev)
                if rb.ndim == 3:
                    rb = rb.unsqueeze(0)
                rb = rb.to(torch.uint8)
                c_opaque = (rb[:, :c] & 63) != 0
                n_opaque = (rb[:, c:c + n] & 63) != 0
                excluded_c = (rb[:, :c] & 128) != 0
                excluded_n = (rb[:, c:c + n] & 128) != 0
            else:
                c_opaque = (torch.zeros((B, c, h, w), dtype=torch.bool, device=dev)
                            if self._a6_input_opaque is None else self._a6_input_opaque.to(dev).bool())
                n_opaque = (torch.zeros((B, n, h, w), dtype=torch.bool, device=dev)
                            if self._a6_novel_opaque is None else self._a6_novel_opaque.to(dev).bool())
                excluded_c = torch.zeros_like(c_opaque)
                excluded_n = torch.zeros_like(n_opaque)

            c_valid_cov = ((input_valid if input_valid is not None else torch.zeros_like(c_opaque))
                           & ~excluded_c)
            n_valid_cov = ((target_valid_n if target_valid_n is not None else torch.zeros_like(n_opaque))
                           & ~excluded_n)

            vis_code_all = torch.full((B, n, h, w), 3, dtype=torch.uint8, device=dev)
            vis_weight = torch.ones((B, n, h, w), dtype=torch.float32, device=dev)
            vis_reason = {}
            sf_all = self._a6_scale_f
            if sf_all is None:
                sf_all = torch.ones((B, c), device=dev)
            elif not torch.is_tensor(sf_all):
                sf_all = torch.tensor(sf_all, device=dev)
            sf_all = sf_all.float()
            if sf_all.ndim == 0:
                sf_all = sf_all.reshape(1, 1).expand(B, c)
            elif sf_all.ndim == 1:
                sf_all = sf_all.reshape(1, -1).expand(B, -1)
            for bi in range(B):
                sid = int(src_ids[bi].item())
                sname = SOURCE_NAMES[sid]
                if sid == DL3DV_ID:
                    vis_weight[bi] = dl3dv_soft_weight(
                        a_n[bi], self._a6_weights["dl_soft_min"], self._a6_weights["dl_soft_scale"])
                    vis_reason[bi] = {"source": sname, "mode": "soft_alpha_stopgrad"}
                    continue
                if (target_depth_n is None or target_valid_n is None
                        or input_depth is None or input_valid is None):
                    raise ValueError(f"A6 深度源 {sname} 缺 depth/valid 张量，禁止静默跳过可见性")
                sf = sf_all[bi, 0] if sf_all.numel() else 1.0
                vres = compute_gt_visibility(
                    target_depth_n[bi:bi + 1], target_valid_n[bi:bi + 1],
                    input_depth[bi:bi + 1], input_valid[bi:bi + 1],
                    cameras.pred_t_c2w[bi:bi + 1, c:c + n],
                    cameras.pred_t_fxfycxcy[bi:bi + 1, c:c + n],
                    cameras.pred_i_c2w[bi:bi + 1], cameras.pred_i_fxfycxcy[bi:bi + 1],
                    sf, float(self.max_dist),
                    float(self._a6_weights["visibility_tau_abs_m"]),
                    float(self._a6_weights["visibility_tau_rel"]),
                    float(self._a6_weights["visibility_multi"]),
                    float(self._a6_weights["visibility_single"]),
                    float(self._a6_weights["visibility_occluded"]),
                    float(self._a6_weights["visibility_unknown"]))
                vis_weight[bi:bi + 1] = vres["weight"]
                vis_code_all[bi:bi + 1] = vres["code"]
                vis_reason[bi] = {"source": sname}
                vis_reason[bi].update(vres["stats"])

            c_mask_for_bg = c_opaque & c_valid_cov
            bg_prob = 0.0 if self._a6_parity else float(self._a6_weights["random_bg_prob"])
            window_seed = self._a6_sample_seed
            if window_seed is None:
                window_seed = [0] * B
            elif torch.is_tensor(window_seed):
                window_seed = window_seed.detach().reshape(-1).cpu().tolist()
                if len(window_seed) == 1 and B > 1:
                    window_seed = window_seed * B
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            err2_c, bg_info = apply_random_background_mse(
                r_c, a_c, c_mask_for_bg, gt_c, bg_prob,
                int(self._a6_weights["random_bg_seed"]), self._a6_step,
                rank=rank, window_seed=window_seed)
            mse_c = _equal_view_mean(err2_c)
            err2_n = (r_n - gt_n).square().mean(dim=2)
            mse_n = weighted_mse(err2_n, vis_weight)

            perc_w = float(self._a6_weights["perceptual_weight"])
            perc_mod = getattr(self.loss_computer, "perceptual_loss_module", None)
            if perc_w > 0.0 and perc_mod is not None:
                pc = perc_mod(r_c.reshape(B * c, 3, h, w), gt_c.reshape(B * c, 3, h, w))
                pn = perc_mod(r_n.reshape(B * n, 3, h, w), gt_n.reshape(B * n, 3, h, w))
            else:
                pc = pn = zero
            cw, nw = float(self._a6_weights["context_weight"]), float(self._a6_weights["novel_weight"])
            _g = grouped_rgb_loss(mse_c, mse_n, pc, pn, cw, nw, perc_w)
            l_c, l_n, rgb_total = _g["c"], _g["n"], _g["total"]

            cov = coverage_loss(
                a_c, a_n, c_opaque, n_opaque, c_valid_cov, n_valid_cov, vis_code_all,
                float(self._a6_weights["coverage_goal_opaque"]),
                float(self._a6_weights["coverage_goal_regular"]))
            if not cov["c_valid"] and not cov["n_valid"] and not self._warned_empty_cov:
                print("⚠️ [A6] coverage 两组掩码均为空：损失为 0 且记录 a6_cov_valid=0", flush=True)
                self._warned_empty_cov = True

            geo = compute_a6_geometry(
                self, gaussians, cameras, self._a5_input_depth, self._a5_target_depth,
                c, n, self._a6_step, self._a6_weights)
            weighted_geo = {
                "input_distance": geo["weighted"]["input_distance"],
                "target_depth": geo["weighted"]["target_depth"],
                "target_coverage": float(self._a6_weights["coverage_weight"]) * cov["total"],
                "chamfer": geo["weighted"]["chamfer"]}
            total = rgb_total + sum(weighted_geo.values())
            opacity_mean = gaussians.opacity.sigmoid().mean()
            scale_mean = gaussians.scale.exp().mean()
            alpha_mean = alphas.mean()
            regions = region_metrics(rb, self._a6_region_present, a_c.detach(), a_n.detach(),
                                     input_valid, target_valid_all, c)
            source_name = SOURCE_NAMES[int(src_ids[0].item())] if B else None
            self._a6_last_stats = {
                "step": int(self._a6_step),
                "source": source_name,
                "source_id": int(src_ids[0].item()) if B else None,
                "mse_c": float(mse_c.detach().item()), "mse_n": float(mse_n.detach().item()),
                "perceptual_c": float(pc.detach().item()), "perceptual_n": float(pn.detach().item()),
                "rgb_c": float(l_c.detach().item()), "rgb_n": float(l_n.detach().item()),
                "bg": {"eligible_views": int(bg_info["eligible_views"]),
                       "enabled_views": int(bg_info["enabled_views"]),
                       "frac": float(bg_info["background_frac"])},
                "bg_frac": float(bg_info["background_frac"]),
                "bg_enabled_views": int(bg_info["enabled_views"]),
                "dl_soft_mean": (float(vis_weight[src_ids == DL3DV_ID].mean().item())
                                 if bool((src_ids == DL3DV_ID).any()) else None),
                "vis_weight_mean": float(vis_weight.mean().item()),
                "vis_multi_frac": float((vis_code_all == 0).float().mean().item()),
                "vis_single_frac": float((vis_code_all == 1).float().mean().item()),
                "vis_occluded_frac": float((vis_code_all == 2).float().mean().item()),
                "vis_unknown_frac": float((vis_code_all >= 3).float().mean().item()),
                "vis_reason": vis_reason,
                "coverage": {k: (bool(cov[k]) if k.endswith("_valid") else cov[k])
                             for k in ("c_valid", "n_valid", "c_pixels", "n_pixels",
                                       "n_enhanced_pixels", "n_standard_pixels",
                                       "c_needed_pixels", "n_needed_pixels",
                                       "n_enhanced_needed_pixels", "c_low_frac", "n_low_frac")},
                "coverage_total": float(cov["total"].detach().item()),
                "regions": regions,
                "input_distance_raw": float(geo["raw"]["input_distance"].detach().item()),
                "target_depth_raw": float(geo["raw"]["target_depth"].detach().item()),
                "chamfer_p_to_gt_raw": float(geo["raw"]["chamfer_p_to_gt"].detach().item()),
                "chamfer_gt_to_p_raw": float(geo["raw"]["chamfer_gt_to_p"].detach().item()),
                "chamfer_ramp": float(geo["stats"]["chamfer_ramp"]),
                "chamfer_views": int(geo["stats"]["chamfer_views"]),
                "chamfer_gt_points": int(geo["stats"]["chamfer_gt_points"]),
                "chamfer_pred_points": int(geo["stats"]["chamfer_pred_points"]),
                "n_input_valid": int(geo["stats"]["n_input_valid"]),
                "n_target_valid": int(geo["stats"]["n_target_valid"]),
                "alpha_mean": float(alpha_mean.detach().item()),
                "opacity_mean": float(opacity_mean.detach().item()),
                "scale_mean": float(scale_mean.detach().item())}
            if self._a6_parity or self._a6_calibrate:
                self._a6_last_raw = {
                    "rgb": rgb_total, "rgb_c": l_c, "rgb_n": l_n,
                    "mse_c": mse_c, "mse_n": mse_n,
                    "perceptual_c": pc, "perceptual_n": pn,
                    "input_distance": geo["raw"]["input_distance"],
                    "target_depth": geo["raw"]["target_depth"],
                    "target_coverage": cov["total"],
                    "chamfer_p_to_gt": geo["raw"]["chamfer_p_to_gt"],
                    "chamfer_gt_to_p": geo["raw"]["chamfer_gt_to_p"],
                    "chamfer": 0.5 * (geo["raw"]["chamfer_p_to_gt"] + geo["raw"]["chamfer_gt_to_p"])}

            lm = edict(
                loss=total,
                rgb_loss=rgb_total.detach(),
                a6_rgb_loss=rgb_total.detach(),
                a6_rgb_c_loss=l_c.detach(),
                a6_rgb_n_loss=l_n.detach(),
                a6_mse_c=mse_c.detach(),
                a6_mse_n=mse_n.detach(),
                a6_perceptual_c=pc.detach(),
                a6_perceptual_n=pn.detach(),
                a6_context_weight=torch.tensor(cw, device=dev),
                a6_novel_weight=torch.tensor(nw, device=dev),
                a6_bg_frac=torch.tensor(float(bg_info["background_frac"]), device=dev),
                a6_bg_eligible_views=torch.tensor(float(bg_info["eligible_views"]), device=dev),
                a6_bg_enabled_views=torch.tensor(float(bg_info["enabled_views"]), device=dev),
                a6_vis_weight_mean=torch.tensor(float(vis_weight.mean().detach()), device=dev),
                a6_vis_multi_frac=torch.tensor(float((vis_code_all == 0).float().mean()), device=dev),
                a6_vis_single_frac=torch.tensor(float((vis_code_all == 1).float().mean()), device=dev),
                a6_vis_occluded_frac=torch.tensor(float((vis_code_all == 2).float().mean()), device=dev),
                a6_vis_unknown_frac=torch.tensor(float((vis_code_all >= 3).float().mean()), device=dev),
                a6_alpha_mean=alpha_mean.detach(),
                a6_opacity_mean=opacity_mean.detach(),
                a6_scale_mean=scale_mean.detach(),
                a6_coverage_loss=cov["total"].detach(),
                a6_coverage_c=cov["c"].detach(),
                a6_coverage_n=cov["n"].detach(),
                a6_cov_c_pixels=torch.tensor(float(cov["c_pixels"]), device=dev),
                a6_cov_n_pixels=torch.tensor(float(cov["n_pixels"]), device=dev),
                a6_cov_n_enhanced=torch.tensor(float(cov["n_enhanced_pixels"]), device=dev),
                a6_cov_valid=torch.tensor(float(bool(cov["c_valid"] or cov["n_valid"])), device=dev),
                a6_input_distance_loss=weighted_geo["input_distance"].detach(),
                a6_target_depth_loss=weighted_geo["target_depth"].detach(),
                a6_coverage_weighted_loss=weighted_geo["target_coverage"].detach(),
                a6_chamfer_loss=weighted_geo["chamfer"].detach(),
                opacity_loss=zero.detach(),
            )
            if not bool(torch.isfinite(total)):
                print("⚠️ [A6] 非有限 loss，训练循环将跳过本步")
            return renders, lm

    return A6TwoExpert


def register(repo: str, verbose: bool = True) -> str:
    repo = os.path.abspath(repo)
    if not os.path.isfile(os.path.join(repo, "src", "model", "model.py")):
        raise FileNotFoundError(f"{repo} 不像 2Xplat 仓")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    A5.register(repo, verbose=False)
    A5Class = sys.modules[ENTRY_MODULE].A5TwoExpert
    sys.modules[ENTRY_MODULE].A6TwoExpert = _make_a6_class(A5Class)
    dotted = f"{ENTRY_MODULE}.{ENTRY_CLASS}"
    if verbose:
        print(f"✅ 已注册 {dotted}")
    return dotted


def _selfcheck(repo: str, cfg_path: str) -> int:
    from omegaconf import OmegaConf
    os.chdir(repo)
    cfg = OmegaConf.load(cfg_path)
    if float(getattr(cfg.training, "perceptual_loss_weight", 0.0)) > 0.0:
        cfg.training.perceptual_loss_weight = 0.0
    dotted = register(repo)
    M = sys.modules[ENTRY_MODULE].A6TwoExpert
    A5M = sys.modules[ENTRY_MODULE].A5TwoExpert
    m, a5 = M(cfg), A5M(cfg)
    if set(m.state_dict()) != set(a5.state_dict()):
        raise SystemExit("❌ A6 state_dict 与 A5 不同构")
    assert m._a6_context_views == 10 and m._a6_novel_views == 5
    print(f"🎉 156 A6 自检通过: {dotted} state_keys={len(m.state_dict())}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A6 注册器 / 构造自检")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    a = ap.parse_args()
    return _selfcheck(os.path.abspath(a.repo), os.path.abspath(a.cfg))


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 specialized evaluation (read-only, raw metrics, white background).

All metrics are unweighted raw values: the evaluator never calls the A6
training loss, never applies training weights and always renders on white.
Fixed domains: Hisilicon 34-case replay, UE paired common coverage, Hypersim
wall/floor geometry, DL3DV held-out, WildRGB-D original 30-scene validation and
the ScanNet++ 50-scene validation.  The WildRGB-D expanded set is explicitly
not_enabled (A6 only uses the existing cake/cellphone/razor split).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M145 = _load_file("_a6_eval_m145", HERE / "145_eval_a4.py")
A4 = M145.a4
M144 = M145.m144
M143 = A4
M156 = _load_file("_a6_eval_m156", HERE / "156_register_a6_model.py")

# A5 section 9.3 fixed rectangles in 704x704 output coordinates (right/bottom exclusive).
CASE25_RECTS = {
    "face": (140, 36, 344, 243),
    "frame": (140, 98, 329, 163),
    "hand": (215, 609, 397, 704),
    "watch": (390, 580, 471, 681),
}
CASE25_REQUIRED = ("face", "frame", "hand", "watch")
HISI_FULL_RES = 704
HISI_INPUT_RES = 768
LARGE_RADIUS_PX = 32.0


def log(*args: Any) -> None:
    print(*args, flush=True)


def _json_default(x):
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                              default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_paths(path: str | Path) -> list[Path]:
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(Path(line) if os.path.isabs(line) else (p.parent / line))
    return out


def _mean(vals: list[Any]) -> float | None:
    v = [float(x) for x in vals
         if x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None


# ---------------------------------------------------------------------------
# Pure metric helpers (unit tested in 159)
# ---------------------------------------------------------------------------

def parse_case_id(scene: str) -> int | None:
    """Parse the unique numeric case id from names like case25_nopose_recentered."""
    name = Path(str(scene)).name
    m = re.search(r"case[_-]?0*(\d+)", name, re.I)
    if m:
        return int(m.group(1))
    nums = re.findall(r"\d+", name)
    if len(nums) == 1:
        return int(nums[0])
    return None


def metric_direction(name: str) -> int | None:
    """+1 higher-is-better, -1 lower-is-better, None = not judged (counts/coverage)."""
    n = str(name).lower()
    if any(k in n for k in ("_n", "count", "pixels", "points", "views", "n_scenes", "n_targets")):
        return None
    if "psnr" in n:
        return 1
    for k in ("mae", "p95", "p90", "lpips", "floater", "absrel", "bad_rate", "err", "chamfer"):
        if k in n:
            return -1
    return None


def bootstrap_paired(diffs: list[Any], n_boot: int = 2000, seed: int = 777) -> dict[str, Any]:
    arr = np.asarray([float(d) for d in diffs
                      if d is not None and isinstance(d, (int, float)) and math.isfinite(float(d))],
                     dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(int(seed))
    boots = rng.integers(0, n, size=(int(n_boot), n))
    means = arr[boots].mean(axis=1)
    return {"n": n, "mean": float(arr.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def paired_stats(diffs: list[Any], direction: int | None, n_boot: int = 2000,
                 seed: int = 777) -> dict[str, Any]:
    """Raw cur-ref differences with bootstrap CI and direction-aware win/tie/loss."""
    base = bootstrap_paired(diffs, n_boot=n_boot, seed=seed)
    vals = [float(d) for d in diffs
            if d is not None and isinstance(d, (int, float)) and math.isfinite(float(d))]
    eps = 1e-9
    if direction in (1, -1) and vals:
        wins = sum(1 for d in vals if (d > eps if direction > 0 else d < -eps))
        losses = sum(1 for d in vals if (d < -eps if direction > 0 else d > eps))
        ties = len(vals) - wins - losses
    else:
        wins = ties = losses = None
    base.update({"direction": direction, "wins": wins, "ties": ties, "losses": losses})
    return base


def paired_domain(by_label: dict[str, list[dict]], metrics: list[str], ref_label: str,
                  unit: str = "scene", key_field: str | None = None) -> dict[str, Any]:
    """Pair each non-reference label against ref on the same scene/identity keys."""
    labels = list(by_label)
    if ref_label not in by_label or not labels:
        return {}
    def key_of(r: dict) -> str:
        return str(r.get(key_field or unit, r.get("identity", r.get("scene"))))
    ref_rows = {key_of(r): r for r in by_label[ref_label]}
    out: dict[str, Any] = {}
    for lab in labels:
        if lab == ref_label:
            continue
        cur_rows = {key_of(r): r for r in by_label[lab]}
        common = sorted(set(ref_rows) & set(cur_rows))
        ent: dict[str, Any] = {"n_common": len(common), "n_ref": len(ref_rows), "n_cur": len(cur_rows)}
        for m in metrics:
            diffs = []
            for k in common:
                a, b = cur_rows[k].get(m), ref_rows[k].get(m)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                        and math.isfinite(float(a)) and math.isfinite(float(b)):
                    diffs.append(float(a) - float(b))
            ent[m] = paired_stats(diffs, metric_direction(m))
        out[f"{lab}-{ref_label}"] = ent
    return out


def common_coverage_metrics(err_ref: torch.Tensor, err_cur: torch.Tensor,
                            reliable: torch.Tensor, alpha_ref: torch.Tensor,
                            alpha_cur: torch.Tensor, tau: torch.Tensor | float,
                            thr: float = 0.5) -> dict[str, Any]:
    """Pairwise common-coverage metrics on reliable GT masks.

    Common mask = reliable GT AND ref alpha > thr AND cur alpha > thr.
    Both models are re-scored on that exact same mask.
    """
    rel = reliable.bool()
    a_ref, a_cur = alpha_ref.float(), alpha_cur.float()
    e_ref, e_cur = err_ref.float().abs(), err_cur.float().abs()
    tau_t = torch.as_tensor(tau, dtype=torch.float32, device=rel.device)
    if tau_t.ndim == 0:
        tau_t = tau_t.expand_as(e_ref)
    valid_any = rel & torch.isfinite(e_ref) & torch.isfinite(e_cur)
    own_ref = valid_any & (a_ref > thr)
    own_cur = valid_any & (a_cur > thr)
    common = own_ref & own_cur
    out: dict[str, Any] = {
        "reliable_pixels": int(valid_any.sum().item()),
        "common_pixels": int(common.sum().item()),
    }
    for name, own, err, a in (("ref", own_ref, e_ref, a_ref), ("cur", own_cur, e_cur, a_cur)):
        n = int(own.sum().item())
        out[name] = {
            "coverage": (float(n) / float(valid_any.sum().item())) if int(valid_any.sum().item()) else None,
            "gap_pixels": int((valid_any & ~own).sum().item()),
            "mae": float(err[own].mean().item()) if n else None,
            "p95": float(torch.quantile(err[own], 0.95).item()) if n else None,
            "n": n,
        }
    nc = int(common.sum().item())
    for name, err, a in (("ref", e_ref, a_ref), ("cur", e_cur, a_cur)):
        out[name]["common_mae"] = float(err[common].mean().item()) if nc else None
        out[name]["common_p95"] = float(torch.quantile(err[common], 0.95).item()) if nc else None
        out[name]["common_n"] = nc
        out[name]["alpha_mean_on_common"] = float(a[common].mean().item()) if nc else None
    out["common_frac_of_reliable"] = (float(nc) / float(valid_any.sum().item())) if int(valid_any.sum().item()) else None
    return out


def _accounting(planned: int, ok_keys: dict[str, set], failures: list[dict],
                ref_label: str, labels: list[str]) -> dict[str, Any]:
    """Per-domain planned / succeeded / failed / common-paired accounting."""
    per_label = {}
    for lab in labels:
        ok = set(ok_keys.get(lab, set()))
        per_label[lab] = {"succeeded": len(ok), "failed": max(0, planned - len(ok))}
    common = set()
    if ref_label in ok_keys and ok_keys[ref_label]:
        common = set(ok_keys[ref_label])
        for lab in labels:
            if lab == ref_label:
                continue
            common &= set(ok_keys.get(lab, set()))
    reasons = Counter()
    for f in failures:
        err = str(f.get("error", ""))
        reasons[err.split(":", 1)[0] if ":" in err else err[:80]] += 1
    n_ok = sum(v["succeeded"] for v in per_label.values())
    if planned > 0 and all(v["succeeded"] == planned for v in per_label.values()):
        status = "ok"
    elif n_ok > 0:
        status = "partial"
    else:
        status = "failed"
    return {
        "status": status, "planned": int(planned), "labels": per_label,
        "n_common_paired": len(common), "failure_reasons": dict(reasons),
        "failures": failures[:50], "worst3": failures[:3],
        "complete": status == "ok" and len(common) == planned,
    }


# ---------------------------------------------------------------------------
# Small evaluation primitives
# ---------------------------------------------------------------------------

def _low_alpha_stats(alpha: torch.Tensor) -> dict[str, float | None]:
    if alpha.numel() == 0:
        return {"alpha_mean": None, "alpha_lt_0.90": None, "alpha_lt_0.99": None}
    a = alpha.detach().float().reshape(-1)
    return {"alpha_mean": float(a.mean()), "alpha_lt_0.90": float((a < 0.90).float().mean()),
            "alpha_lt_0.99": float((a < 0.99).float().mean()),
            "bg_diff_mean": float((1.0 - a).clamp(0, 1).mean())}


def _crop_metrics(pred: torch.Tensor, gt: torch.Tensor, rect: tuple[int, int, int, int],
                  alpha: torch.Tensor | None = None) -> dict[str, Any]:
    x0, y0, x1, y1 = rect
    H, W = gt.shape[-2:]
    x0, x1 = max(0, x0), min(W, x1)
    y0, y1 = max(0, y0), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return {"status": "empty_crop"}
    p = pred[..., y0:y1, x0:x1].detach().float().clamp(0, 1)
    g = gt[..., y0:y1, x0:x1].detach().float().clamp(0, 1)
    mse = (p - g).square().mean()
    rec = {"status": "ok", "psnr": M145._psnr_from_mse(mse),
           "mse": float(mse), "pixels": int((x1 - x0) * (y1 - y0))}
    if alpha is not None:
        rec.update(_low_alpha_stats(alpha[..., y0:y1, x0:x1]))
    return rec


def _load_cfg(cfg_path: Path):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(str(cfg_path))
    cfg.model.mvp_weights_path = ""
    for k, v in (("l2_loss_weight", 0.0), ("lpips_loss_weight", 0.0),
                 ("perceptual_loss_weight", 0.0), ("trans_loss_weight", 0.0),
                 ("rot_loss_weight", 0.0), ("intrinsics_loss_weight", 0.0)):
        if hasattr(cfg.training, k):
            cfg.training[k] = v
    if not hasattr(cfg.data, "depth_mode"):
        cfg.data.depth_mode = "on"
    if not hasattr(cfg.data, "depth_erode_px"):
        cfg.data.depth_erode_px = 1
    return cfg


def _manifest_val_paths(manifest: dict, key: str) -> list[Path]:
    validations = manifest.get("validations") or {}
    ent = validations.get(key)
    if isinstance(ent, dict) and ent.get("list"):
        rows = _read_paths(ent["list"])
        if rows:
            return rows
    if isinstance(ent, list) and ent:
        return [Path(x) for x in ent]
    sources = manifest.get("sources") or {}
    fallback = {
        "hypersim_val": ("hypersim", "val_list"),
        "wildrgbd_original": ("wildrgbd", "val_list"),
        "dl3dv_dev": ("dl3dv", "dev_list"),
        "dl3dv_test": ("dl3dv", "test_list"),
        "ue_dev": ("ue", "dev_list"),
        "ue_test": ("ue", "test_list"),
    }
    if key in fallback:
        src, sk = fallback[key]
        lp = (sources.get(src) or {}).get(sk)
        if lp:
            return _read_paths(lp)
    return []


def _forward_batch(model, batch: dict, device: torch.device):
    inp = {"image": batch["input_image"].to(device), "fxfycxcy": batch["input_fxfycxcy"].to(device),
           "c2w": batch["input_c2w"].to(device)}
    tgt = {"fxfycxcy": batch["target_fxfycxcy"].to(device), "c2w": batch["target_c2w"].to(device)}
    with torch.no_grad():
        g, cams, feats = A4.a4_forward(model, inp, tgt, amp=False, return_features=False, train_modes=False)
    return g, cams


def _alpha_map_for_cams(model, g, cams_c2w, cams_intr, h, w):
    with torch.no_grad():
        ed, al, metas = A4.rasterize_depth_or_z(
            g, cams_c2w, cams_intr, h, w, float(model.near_plane), float(model.far_plane),
            int(model.opacity_degree), mode="ray", return_meta=True)
    return ed, al, metas


def _unwrap_views(x: torch.Tensor | None) -> torch.Tensor | None:
    """Accept (1,V,...) or (V,...) and return (V,...)."""
    if x is None:
        return None
    return x[0] if x.ndim == 4 and x.shape[0] == 1 else x


def _gaussian_expansion(g, c2w: torch.Tensor, fxfy: torch.Tensor, h: int, w: int) -> dict[str, Any]:
    if g.xyz.numel() == 0:
        return {"gaussian_scale_mean": None, "gaussian_scale_p50": None,
                "gaussian_scale_p95": None, "opacity_mean": None,
                "proj_sigma_px_p50": None, "proj_sigma_px_p95": None}
    c2w_v = _unwrap_views(c2w)          # (V,4,4)
    fxfy_v = fxfy[0] if fxfy.ndim == 3 else fxfy   # (V,4)
    scale = g.scale[0].detach().float().exp()
    op = g.opacity[0].detach().float().sigmoid().mean(dim=(-1, -2)) if g.opacity.ndim >= 3 else g.opacity[0].detach().float()
    sigs = []
    xyz = g.xyz[0].detach().float()
    for v in range(int(c2w_v.shape[0])):
        cam = c2w_v[v, :3, 3].to(xyz.device).float()
        rel = xyz - cam[None, :]
        z = (rel * c2w_v[v, :3, 2].to(xyz.device).float()[None, :]).sum(dim=-1).abs().clamp_min(1e-4)
        f = float(torch.sqrt(fxfy_v[v, :2].to(xyz.device).float().prod()).clamp_min(1.0))
        sigs.append(f * scale.max(dim=-1).values / z)
    sig = torch.stack(sigs, 0).mean(dim=0) if sigs else torch.zeros(scale.shape[0], device=scale.device)
    return {
        "gaussian_scale_mean": float(scale.mean()),
        "gaussian_scale_p50": float(torch.quantile(scale.reshape(-1), 0.5)),
        "gaussian_scale_p95": float(torch.quantile(scale.reshape(-1), 0.95)),
        "opacity_mean": float(op.mean()),
        "proj_sigma_px_p50": float(torch.quantile(sig.reshape(-1), 0.5)),
        "proj_sigma_px_p95": float(torch.quantile(sig.reshape(-1), 0.95)),
        "proj_sigma_px_mean": float(sig.mean()),
    }


def _visible_contribution_stats(g, ed, al, target_c2w, target_fxfy, target_depth,
                                target_valid, sf: float, h: int, w: int,
                                metas, region_masks: dict[str, torch.Tensor] | None = None,
                                large_px: float = LARGE_RADIUS_PX) -> dict[str, Any]:
    """Visible-contribution statistics with consistent batch-dim unwrapping.

    Reports overall visible contribution, scale-weighted, large projected radius
    (sigma > large_px) and off-plane (|d - D_gt| > tau) contributions, plus
    wall / floor restricted contributions when region masks are supplied.
    """
    empty = {"visible_contrib_frac": None, "visible_contrib_scale_mean": None,
             "large_radius_contrib_frac": None, "off_plane_contrib_frac": None,
             "wall_contrib_frac": None, "floor_contrib_frac": None,
             "visible_contrib_pixels": 0}
    if not metas or target_depth is None or target_valid is None:
        return empty
    c2w = _unwrap_views(target_c2w)
    fxfy = target_fxfy[0] if target_fxfy.ndim == 3 else target_fxfy
    d_gt = _unwrap_views(target_depth)
    v_gt = _unwrap_views(target_valid)
    if c2w is None or d_gt is None or v_gt is None:
        return empty
    dev = g.xyz.device
    N = int(g.xyz.shape[1])
    scale_per = g.scale[0].detach().float().exp().max(dim=-1).values
    xyz = g.xyz[0].detach().float()
    by_sum = torch.zeros(N, device=dev)
    off_sum = torch.zeros(N, device=dev)
    region_sum = {k: torch.zeros(N, device=dev) for k in ("wall", "floor")}
    large_mask = torch.zeros(N, dtype=torch.bool, device=dev)
    any_pts = 0
    T = min(len(metas), int(d_gt.shape[0]))
    for t in range(T):
        reliable = v_gt[t].bool()
        if not bool(reliable.any()):
            continue
        dirs = xyz - c2w[t, :3, 3].to(dev)[None, :]
        gd = dirs.norm(dim=-1)
        Dmask = torch.where(reliable, d_gt[t], torch.full_like(d_gt[t], -1e6))
        taumask = torch.where(reliable, A4.tau_from_depth(d_gt[t], sf),
                              torch.full_like(d_gt[t], 0.01 * sf))
        _, _, by = A4.visible_front_from_meta(metas[t], N, gd, Dmask, taumask, (h, w),
                                              soft=True, return_by_gauss=True, pixel_mask=reliable)
        if by is None:
            continue
        by_sum += by
        any_pts += int(reliable.sum().item())
        # Project gaussian centres to this target view for off-plane / region splits.
        rel = xyz - c2w[t, :3, 3].to(dev)[None, :]
        pc = rel @ c2w[t, :3, :3].to(dev)
        z = pc[:, 2]
        zs = z.clamp_min(1e-6)
        fx, fy, cx, cy = [float(x) for x in fxfy[t, :4]]
        ui = torch.round(fx * pc[:, 0] / zs + cx - 0.5).long()
        vi = torch.round(fy * pc[:, 1] / zs + cy - 0.5).long()
        inside = (z > 1e-6) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        ic = vi.clamp(0, h - 1) * w + ui.clamp(0, w - 1)
        D_at = d_gt[t].reshape(-1)[ic]
        tau_at = taumask.reshape(-1)[ic]
        off = inside & ((D_at <= 0) | ((gd - D_at).abs() > tau_at))
        off_sum += torch.where(off, by, torch.zeros_like(by))
        f = float(torch.sqrt(fxfy[t, :2].to(dev).float().prod()).clamp_min(1.0))
        sig = f * scale_per / zs
        large_mask |= inside & (sig > float(large_px)) & (by > 0)
        for rn in ("wall", "floor"):
            if region_masks and rn in region_masks:
                rm = region_masks[rn].to(dev).bool()
                if rm.ndim == 3:
                    rm = rm[t] if t < rm.shape[0] else None
                if rm is not None:
                    sel = rm.reshape(-1)[ic] & inside
                    region_sum[rn] += torch.where(sel, by, torch.zeros_like(by))
    total = float(by_sum.sum().item())
    if total <= 0:
        return {**empty, "visible_contrib_pixels": any_pts}
    out = {
        "visible_contrib_frac": float((by_sum > 1e-6).float().mean()),
        "visible_contrib_scale_mean": float((by_sum * scale_per).sum() / by_sum.sum()),
        "large_radius_contrib_frac": float(by_sum[large_mask].sum() / by_sum.sum()),
        "off_plane_contrib_frac": float(off_sum.sum() / by_sum.sum()),
        "wall_contrib_frac": float(region_sum["wall"].sum() / by_sum.sum()),
        "floor_contrib_frac": float(region_sum["floor"].sum() / by_sum.sum()),
        "visible_contrib_pixels": any_pts,
    }
    return out


def _resolve_region_mask_path(scene_path: Path, frame: dict, region: str, fi: int) -> Path | None:
    key = f"{region}_mask_path"
    if frame.get(key):
        p = Path(str(frame[key]))
        return p if p.is_absolute() else scene_path.parent / p
    stems = [Path(str(frame.get("file_path", ""))).stem, f"frame.{fi:05d}", f"{fi:05d}", f"{fi:06d}"]
    dirs = [scene_path.parent / f"{region}_masks", scene_path.parent / "eval_masks"]
    for d in dirs:
        for stem in stems:
            for ext in (".png", ".npy", ".npz"):
                p = d / (stem + ext)
                if p.is_file():
                    return p
    return None


def _load_region_masks_for_targets(scene_path: Path, target_indices: list[int],
                                   cfg, h: int, w: int) -> dict[str, torch.Tensor]:
    if not scene_path.is_file():
        return {}
    obj = json.loads(scene_path.read_text(encoding="utf-8"))
    frames = obj.get("frames") or []
    out = {}
    for region in ("wall", "floor"):
        masks = []
        found = False
        for ti in target_indices:
            if ti < 0 or ti >= len(frames):
                masks.append(torch.zeros(h, w, dtype=torch.bool))
                continue
            p = _resolve_region_mask_path(scene_path, frames[ti], region, int(ti))
            if p is None or not p.is_file():
                masks.append(torch.zeros(h, w, dtype=torch.bool))
                continue
            found = True
            fr = frames[ti]
            masks.append(M144.load_mask_to_grid(p, int(fr.get("h", h)), int(fr.get("w", w)),
                                                h, w, bool(cfg.data.get("square_crop", True))))
        if found:
            out[region] = torch.stack(masks, dim=0)
    return out


def _region_depth_metrics(ed: torch.Tensor, al: torch.Tensor, Dn: torch.Tensor, V: torch.Tensor,
                          sf: float, masks: dict[str, torch.Tensor]) -> dict[str, Any]:
    out = {}
    if Dn is None or V is None:
        return out
    err = (ed - Dn) / max(sf, 1e-12)
    for region, mask in masks.items():
        m = mask.to(ed.device) & V.bool()
        if not bool(m.any()):
            out[region] = {"status": "no_valid_pixels", "pixels": 0}
            continue
        e = err[m].abs()
        out[region] = {
            "status": "ok", "pixels": int(m.sum().item()),
            "mae_m": float(e.mean()), "p95_m": float(torch.quantile(e, 0.95)),
            "coverage_0.5": float((al[m] > 0.5).float().mean()),
            "coverage_0.9": float((al[m] > 0.9).float().mean()),
            "alpha_mean": float(al[m].mean()),
            "low_alpha_lt_0.90": float((al[m] < 0.90).float().mean()),
            "low_alpha_lt_0.99": float((al[m] < 0.99).float().mean()),
        }
    return out


def evaluate_hypersim_a6(model, label: str, path: Path, cfg, device: torch.device, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sample = M144.load_window_sample(path, "hypersim", cfg, rng, num_inputs=10, num_targets=10,
                                     load_target_images=True, load_regions=False, eval_mode=True)
    batch = M144.collate_a4(sample)
    g, cams = _forward_batch(model, batch, device)
    h, w = int(model.height), int(model.width)
    target_c2w = batch["target_c2w"].to(device)
    target_fxfy = batch["target_fxfycxcy"].to(device)
    input_c2w = batch["input_c2w"].to(device)
    input_fxfy = batch["input_fxfycxcy"].to(device)
    ed, al, metas = _alpha_map_for_cams(model, g, target_c2w, target_fxfy, h, w)
    ed_in, al_in, _ = _alpha_map_for_cams(model, g, input_c2w, input_fxfy, h, w)
    Dn = batch["target_depth"][0].to(device) if "target_depth" in batch else None
    V = batch["target_depth_valid"][0].to(device).bool() if "target_depth_valid" in batch else None
    sf = float(batch["input_depth_scale_f"].reshape(-1)[0].item()) if "input_depth_scale_f" in batch else 1.0
    rec = {
        "scene": sample.get("scene_name"), "scene_path": str(path), "source": "hypersim", "label": label,
        "input_indices": [int(x) for x in sample.get("input_indices", [])],
        "target_indices": [int(x) for x in sample.get("target_indices", [])],
        "scale_f": sf, "input_alpha": _low_alpha_stats(al_in), "target_alpha": _low_alpha_stats(al),
        "gaussian_expansion": _gaussian_expansion(g, target_c2w, target_fxfy, h, w),
    }
    if Dn is not None and V is not None:
        err_m = (ed - Dn) / max(sf, 1e-12)
        valid_c = V.bool() & (al > 0.5)
        rec.update({
            "tgt_mae_m": float(err_m[valid_c].abs().mean()) if bool(valid_c.any()) else None,
            "tgt_p95_m": float(torch.quantile(err_m[valid_c].abs(), 0.95)) if bool(valid_c.any()) else None,
            # tgt_cov keeps the A5 full-image denominator; *_over_valid is the GT-valid one.
            "tgt_cov": float((al > 0.5).float().mean()),
            "tgt_cov_over_valid": float(valid_c.sum().item()) / max(1, int(V.sum().item())),
            "tgt_floater": (float((((err_m.abs() > torch.clamp(0.1 * (Dn / sf), min=0.5)) & valid_c).float().sum()
                                   / valid_c.float().sum().clamp_min(1))) if bool(valid_c.any()) else None),
            "n_target_valid": int(V.sum().item()), "n_target_covered": int(valid_c.sum().item()),
        })
        rmasks = _load_region_masks_for_targets(path, [int(x) for x in sample.get("target_indices", [])], cfg, h, w)
        rec["depth_region_masks"] = _region_depth_metrics(ed, al, Dn, V, sf, rmasks)
        rec["visible_contribution"] = _visible_contribution_stats(
            g, ed, al, target_c2w, target_fxfy, Dn, V, sf, h, w, metas, region_masks=rmasks)
    rec.update(M145._render_quality(model, g, batch, device))
    return rec


def _ue_side_metrics(ed: torch.Tensor, al: torch.Tensor, Dn: torch.Tensor, V: torch.Tensor,
                     Fmask: torch.Tensor, c2w: torch.Tensor, metas, g, sf: float,
                     h: int, w: int) -> dict[str, Any]:
    """Per-target UE metrics for one model (own coverage + F + tolerance-restricted F)."""
    N = int(g.xyz.shape[1])
    per_target = []
    for t in range(int(Dn.shape[0])):
        reliable = Fmask[t].bool() & V[t].bool()
        d_m = Dn[t] / sf
        ed_m = ed[t] / sf
        err_mm = (ed_m - d_m) * 1000.0
        tau_mm = A4.tau_from_depth(d_m, 1.0) * 1000.0
        alpha = al[t]
        n_rel = int(reliable.sum().item())
        cov05 = float((alpha[reliable] > 0.5).float().mean()) if n_rel else None
        cov09 = float((alpha[reliable] > 0.9).float().mean()) if n_rel else None
        own = reliable & (alpha > 0.5)
        e = err_mm[own].abs()
        Dmask = torch.where(reliable, Dn[t], torch.full_like(Dn[t], -1e6))
        taumask = torch.where(reliable, A4.tau_from_depth(Dn[t], sf), torch.full_like(Dn[t], 0.01 * sf))
        dirs = g.xyz[0] - c2w[0, t, :3, 3].to(g.xyz.device)[None, :]
        gd = dirs.norm(dim=-1)
        Fm, Am, by = A4.visible_front_from_meta(metas[t], N, gd, Dmask, taumask, (h, w),
                                                soft=False, return_by_gauss=True)
        fv = Fm[reliable] if n_rel else torch.empty(0, device=g.xyz.device)
        av = Am[reliable] if n_rel else torch.empty(0, device=g.xyz.device)
        in_tol = reliable & (err_mm.abs() <= tau_mm)
        per_target.append({
            "target": t, "face_valid_pixels": n_rel,
            "coverage_0.5": cov05, "coverage_0.9": cov09,
            "gap_rate": (1.0 - cov05) if cov05 is not None else None,
            "mae_mm": float(e.mean()) if e.numel() else None,
            "p95_mm": float(torch.quantile(e, 0.95)) if e.numel() else None,
            "n_own": int(own.sum().item()),
            "F_mean": float(fv.mean()) if fv.numel() else None,
            "F_frac_gt_0.05": float((fv > 0.05).float().mean()) if fv.numel() else None,
            "F_over_A": (float((fv[av > 0.5] / av[av > 0.5].clamp_min(1e-6)).mean())
                         if bool((av > 0.5).any()) else None),
            "F_tol_mean": float(Fm[in_tol].mean()) if bool(in_tol.any()) else None,
            "F_tol_pixels": int(in_tol.sum().item()),
        })
    return per_target


def evaluate_ue_pair_a6(model_ref, model_cur, ref_label: str, cur_label: str,
                        path: Path, cfg, device: torch.device, seed: int,
                        identity: str | None = None) -> dict[str, Any]:
    """Evaluate A5 (ref) and A6 (cur) on one UE scene with a shared common mask."""
    rng = np.random.default_rng(seed)
    meta = {"identity": identity} if identity else None
    sample = M144.load_window_sample(path, "ue", cfg, rng, num_inputs=10, num_targets=2,
                                     load_target_images=False, load_regions=True,
                                     eval_mode=True, meta=meta)
    batch = M144.collate_a4(sample)
    h, w = int(model_ref.height), int(model_ref.width)
    Dn = batch["target_depth"][0].to(device)
    V = batch["target_depth_valid"][0].to(device).bool()
    Fmask = batch["target_face_mask"][0].to(device).bool()
    sf = float(batch["input_depth_scale_f"].reshape(-1)[0].item())
    tgt_c2w = batch["target_c2w"].to(device)
    tgt_fxfy = batch["target_fxfycxcy"].to(device)
    out_side = {}
    for name, model in (("ref", model_ref), ("cur", model_cur)):
        g, cams = _forward_batch(model, batch, device)
        ed, al, metas = _alpha_map_for_cams(model, g, tgt_c2w, tgt_fxfy, h, w)
        out_side[name] = {"g": g, "ed": ed, "al": al, "metas": metas,
                          "per_target": _ue_side_metrics(ed, al, Dn, V, Fmask, tgt_c2w, metas, g,
                                                         sf, h, w)}
    common_per_target = []
    for t in range(int(Dn.shape[0])):
        reliable = Fmask[t].bool() & V[t].bool()
        m = common_coverage_metrics(
            (out_side["ref"]["ed"][t] - Dn[t]) / sf * 1000.0,
            (out_side["cur"]["ed"][t] - Dn[t]) / sf * 1000.0,
            reliable, out_side["ref"]["al"][t], out_side["cur"]["al"][t],
            A4.tau_from_depth(Dn[t] / sf, 1.0) * 1000.0)
        common_per_target.append(m)
    rec = {
        "scene": sample.get("scene_name"), "scene_path": str(path), "source": "ue",
        "identity": str(sample.get("identity") or identity or "unknown"),
        "labels": [ref_label, cur_label],
        "input_indices": [int(x) for x in sample.get("input_indices", [])],
        "target_indices": [int(x) for x in sample.get("target_indices", [])],
        "per_target": {
            "ref": out_side["ref"]["per_target"],
            "cur": out_side["cur"]["per_target"],
            "common": common_per_target,
        },
    }
    # Scene-level averages (all non-empty).
    for side in ("ref", "cur"):
        rec[f"{side}_scene"] = {
            k: _mean([t.get(k) for t in out_side[side]["per_target"]])
            for k in ("coverage_0.5", "coverage_0.9", "gap_rate", "mae_mm", "p95_mm",
                      "F_mean", "F_frac_gt_0.05", "F_over_A", "F_tol_mean")
        }
    rec["common_scene"] = {
        k: _mean([t.get(k) for t in common_per_target if isinstance(t.get(k), (int, float))])
        for k in ("common_pixels", "common_frac_of_reliable")}
    rec["common_scene"]["ref_common_mae"] = _mean([t["ref"]["common_mae"] for t in common_per_target])
    rec["common_scene"]["ref_common_p95"] = _mean([t["ref"]["common_p95"] for t in common_per_target])
    rec["common_scene"]["cur_common_mae"] = _mean([t["cur"]["common_mae"] for t in common_per_target])
    rec["common_scene"]["cur_common_p95"] = _mean([t["cur"]["common_p95"] for t in common_per_target])
    return rec


def evaluate_scannetpp_a6(model, label: str, path: Path, cfg, device: torch.device, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sample = M144.load_window_sample(path, "scannetpp", cfg, rng, num_inputs=10, num_targets=10,
                                     load_target_images=True, load_regions=False, eval_mode=True)
    batch = M144.collate_a4(sample)
    g, cams = _forward_batch(model, batch, device)
    h, w = int(model.height), int(model.width)
    target_c2w = batch["target_c2w"].to(device)
    target_fxfy = batch["target_fxfycxcy"].to(device)
    ed, al, metas = _alpha_map_for_cams(model, g, target_c2w, target_fxfy, h, w)
    ed_in, al_in, _ = _alpha_map_for_cams(model, g, batch["input_c2w"].to(device),
                                          batch["input_fxfycxcy"].to(device), h, w)
    Dn = batch["target_depth"][0].to(device)
    V = batch["target_depth_valid"][0].to(device).bool()
    sf = float(batch["input_depth_scale_f"].reshape(-1)[0].item())
    err_m = (ed - Dn) / max(sf, 1e-12)
    valid_c = V & (al > 0.5)
    rec = {
        "scene": sample.get("scene_name"), "scene_path": str(path), "source": "scannetpp", "label": label,
        "input_indices": [int(x) for x in sample.get("input_indices", [])],
        "target_indices": [int(x) for x in sample.get("target_indices", [])],
        "scale_f": sf,
        "input_alpha": _low_alpha_stats(al_in), "target_alpha": _low_alpha_stats(al),
        "tgt_mae_m": float(err_m[valid_c].abs().mean()) if bool(valid_c.any()) else None,
        "tgt_p95_m": float(torch.quantile(err_m[valid_c].abs(), 0.95)) if bool(valid_c.any()) else None,
        "tgt_cov": float((al > 0.5).float().mean()),
        "tgt_cov_over_valid": float(valid_c.sum().item()) / max(1, int(V.sum().item())),
        "valid_rate": float(V.float().mean()),
        "floater": (float((((err_m.abs() > torch.clamp(0.1 * (Dn / sf), min=0.5)) & valid_c).float().sum()
                           / valid_c.float().sum().clamp_min(1))) if bool(valid_c.any()) else None),
        "n_target_valid": int(V.sum().item()),
        "gaussian_expansion": _gaussian_expansion(g, target_c2w, target_fxfy, h, w),
    }
    # Input-distance geometry (C, stride-downsampled ray distance) and expected depth /
    # bidirectional visible Chamfer on the 10 held-out targets.
    stride = int(getattr(model.appearance_expert, "gaussian_stride", 1) or 1)
    gh, gw = h // stride, w // stride
    try:
        dist = A4.recover_dist_map(g.xyz, cams.pred_i_c2w, gh, gw)
        in_d = batch["input_depth"].to(device)
        in_v = batch["input_depth_valid"].to(device).bool()
        gt_d = A4.downsample_cells(in_d, stride)
        gt_v = A4.downsample_cells(in_v, stride)
        ok = gt_v & torch.isfinite(gt_d) & (gt_d > 0) & (gt_d < 0.95 * float(model.max_dist))
        err_in = (dist - gt_d).abs() / float(model.max_dist)
        loss_in, _, _ = A4._weighted_view_mean(err_in.reshape(-1, gh, gw), ok.float().reshape(-1, gh, gw))
        rec["input_distance_raw"] = float(loss_in.detach().item())
        rec["n_input_valid"] = int(ok.sum().item())
        rec["target_depth_raw"] = float(err_m[valid_c].abs().mean().item()) if bool(valid_c.any()) else None
        al_valid = al[0] if al.ndim == 4 else al
        ch = M156.A5.visible_chamfer_terms(
            ed, al_valid, Dn, V, cams.pred_t_c2w[0], cams.pred_t_fxfycxcy[0],
            float(model.max_dist), 0.05, 24, 0.20, 0.001)
        rec["chamfer_p_to_gt_raw"] = float(ch["pred_to_gt"].detach().item())
        rec["chamfer_gt_to_p_raw"] = float(ch["gt_to_pred"].detach().item())
        rec["chamfer_views"] = int(ch["valid_views"])
    except Exception as exc:  # geometry is diagnostic here, never hide the failure
        rec["geometry_error"] = f"{type(exc).__name__}: {exc}"
    rec.update(M145._render_quality(model, g, batch, device))
    rec["visible_contribution"] = _visible_contribution_stats(
        g, ed, al, target_c2w, target_fxfy, Dn, V, sf, h, w, metas)
    return rec


def _midpoint_cameras(c2w: torch.Tensor, intr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """9 midpoints between adjacent input cameras; rotation via SVD orthogonalization."""
    outs_c, outs_i = [], []
    for i in range(max(0, int(c2w.shape[0]) - 1)):
        r = c2w[i, :3, :3].float() + c2w[i + 1, :3, :3].float()
        u, _, vh = torch.linalg.svd(r)
        rot = u @ vh
        if float(torch.det(rot)) < 0.0:
            u = u.clone()
            u[:, -1] *= -1.0
            rot = u @ vh
        m = torch.eye(4, dtype=c2w.dtype, device=c2w.device)
        m[:3, :3] = rot
        m[:3, 3] = 0.5 * (c2w[i, :3, 3] + c2w[i + 1, :3, 3])
        outs_c.append(m)
        outs_i.append(0.5 * (intr[i] + intr[i + 1]))
    return torch.stack(outs_c, 0), torch.stack(outs_i, 0)


def midpoint_intrinsics_704(intr_768: torch.Tensor) -> torch.Tensor:
    """Convert 768-space input intrinsics to the 704x704 midpoint rendering space."""
    return intr_768.float() * (float(HISI_FULL_RES) / float(HISI_INPUT_RES))


def _load_roi_json(path: str) -> dict[str, dict[str, tuple[int, int, int, int]]]:
    if not path:
        return {}
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for case, ent in obj.items():
        out[str(case)] = {k: tuple(int(x) for x in v) for k, v in ent.items()}
    return out


def evaluate_hisilicon_a6(model, label: str, hisi_root: str, hisi_cases: str, cfg,
                          device: torch.device, roi_map: dict[str, Any],
                          save_dir: Path | None = None) -> dict[str, Any]:
    m140 = _load_file("_a6_eval_m140", HERE / "140_eval_dual_forward.py")
    targs = SimpleNamespace(hisi_root=hisi_root, hisi_cases=hisi_cases, hisi_limit=0,
                            hisi_skip_self704=False, hisi_skip_heldout82=True,
                            in_res=HISI_INPUT_RES, hisi_tgt_res=HISI_FULL_RES,
                            limit_dl=0, limit_hs=0)
    tasks = list(m140.iter_tasks("hisilicon", targs, {"windows": {}}))
    rows = []
    case25 = None
    for ti, task in enumerate(tasks, 1):
        cid = parse_case_id(task["scene"])
        inp, tgt, scale, gt_img = m140.build_scene_res(
            task["frames"], task["scene_dir"], task["in_idx"], task["out_idx"],
            HISI_INPUT_RES, HISI_FULL_RES, cfg, device)
        batch = {"input_image": inp["image"], "input_fxfycxcy": inp["fxfycxcy"], "input_c2w": inp["c2w"],
                 "target_image": tgt["image"], "target_fxfycxcy": tgt["fxfycxcy"], "target_c2w": tgt["c2w"]}
        g, cams = _forward_batch(model, batch, device)
        r = M145._render_rgb_views(model, g, batch["target_c2w"].to(device),
                                   batch["target_fxfycxcy"].to(device), HISI_FULL_RES, HISI_FULL_RES)
        ed, al, _ = _alpha_map_for_cams(model, g, batch["target_c2w"].to(device),
                                        batch["target_fxfycxcy"].to(device), HISI_FULL_RES, HISI_FULL_RES)
        psnr_grp = M145._psnr_group(r[0], gt_img)
        psnr_va = M145._psnr_viewavg(r[0], gt_img)
        lp = None if os.environ.get("A6_EVAL_NO_LPIPS", "0") == "1" else M145.scaled_lpips(gt_img, r[0], device)
        rec = {
            "scene": task["scene"], "case_id": cid, "task": task["task"], "label": label,
            "input_indices": list(task["in_idx"]), "target_indices": list(task["out_idx"]),
            "self_psnr": psnr_va, "self_psnr_group": psnr_grp, "self_lpips": lp,
            "input_alpha": _low_alpha_stats(al), "alpha": _low_alpha_stats(al),
        }
        # 9 midpoints between the 10 input cameras, rendered at 704: K must be in 704 space.
        mid_c, mid_i = _midpoint_cameras(batch["input_c2w"][0], batch["input_fxfycxcy"][0])
        mid_i_704 = midpoint_intrinsics_704(mid_i)
        _, al_mid, _ = _alpha_map_for_cams(model, g, mid_c[None].to(device), mid_i_704[None].to(device),
                                           HISI_FULL_RES, HISI_FULL_RES)
        rec["midpoint_alpha"] = _low_alpha_stats(al_mid)
        rec["n_inputs"] = int(len(task["in_idx"]))
        rec["n_midpoints"] = int(al_mid.shape[0])
        if cid == 25:
            rects = dict(CASE25_RECTS)
            rects.update(roi_map.get("case25", {}))
            pred0, gt0, a0 = r[0, 0], gt_img[0], al[0]
            rec["case25_crops"] = {}
            for name in CASE25_REQUIRED:
                rect = rects.get(name)
                rec["case25_crops"][name] = (_crop_metrics(pred0, gt0, rect, a0)
                                             if rect is not None else
                                             {"status": "missing_roi", "roi": name})
            case25 = {"scene": task["scene"], "case_id": 25, "label": label,
                      "input_alpha": rec["input_alpha"], "midpoint_alpha": rec["midpoint_alpha"],
                      "crops": rec["case25_crops"],
                      "n_midpoints": rec["n_midpoints"]}
            if save_dir is not None:
                try:
                    from PIL import Image
                    save_dir.mkdir(parents=True, exist_ok=True)
                    for nm, arr in (("gt0", gt0), ("pred0", pred0)):
                        Image.fromarray((arr.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(
                            save_dir / f"case25_{label}_{nm}.png")
                except Exception as exc:
                    rec["visual_save_error"] = f"{type(exc).__name__}: {exc}"
        if cid in (11, 16):
            key = f"case{cid}"
            rois = roi_map.get(key, {})
            if rois:
                rec["hand_rois"] = {name: _crop_metrics(r[0, 0], gt_img[0], rect, al[0])
                                    for name, rect in rois.items()}
            else:
                rec["hand_rois"] = {"status": "missing_rectangles",
                                    "reason": f"未提供 {key} 固定手部 ROI JSON"}
            if save_dir is not None:
                try:
                    from PIL import Image
                    save_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray((r[0, 0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(
                        save_dir / f"{task['scene']}_{label}_pred0.png")
                except Exception as exc:
                    rec["visual_save_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(rec)
        log(f"  [{ti}/{len(tasks)}] {task['scene']} (id={cid}) {label} self_psnr={psnr_grp:.3f} lpips={lp}")
    return {"label": label, "rows": rows, "case25": case25}


def _flatten_hypersim(r: dict[str, Any]) -> dict[str, Any]:
    out = dict(r)
    for k, v in (r.get("input_alpha") or {}).items():
        out[f"input_alpha_{k}"] = v
    for k, v in (r.get("target_alpha") or {}).items():
        out[f"target_alpha_{k}"] = v
    for k, v in (r.get("gaussian_expansion") or {}).items():
        out[f"g_{k}"] = v
    for k, v in (r.get("visible_contribution") or {}).items():
        out[f"vis_{k}"] = v
    for reg in ("wall", "floor"):
        rm = (r.get("depth_region_masks") or {}).get(reg) or {}
        out[f"{reg}_status"] = rm.get("status")
        out[f"{reg}_mae_m"] = rm.get("mae_m")
        out[f"{reg}_p95_m"] = rm.get("p95_m")
        out[f"{reg}_coverage_0.5"] = rm.get("coverage_0.5")
        out[f"{reg}_coverage_0.9"] = rm.get("coverage_0.9")
        out[f"{reg}_pixels"] = rm.get("pixels")
    return out


HYPER_METRICS = [
    "self_psnr", "heldout_psnr", "self_lpips", "heldout_lpips",
    "tgt_mae_m", "tgt_p95_m", "tgt_cov", "tgt_cov_over_valid", "tgt_floater",
    "g_gaussian_scale_mean", "g_opacity_mean", "g_proj_sigma_px_p95",
    "vis_visible_contrib_frac", "vis_visible_contrib_scale_mean",
    "vis_large_radius_contrib_frac", "vis_off_plane_contrib_frac",
    "vis_wall_contrib_frac", "vis_floor_contrib_frac",
    "input_alpha_alpha_lt_0.90", "input_alpha_alpha_lt_0.99",
    "target_alpha_alpha_lt_0.90", "target_alpha_alpha_lt_0.99",
    "wall_mae_m", "floor_mae_m", "wall_coverage_0.5", "floor_coverage_0.5",
]
SCANNET_METRICS = [
    "self_psnr", "heldout_psnr", "self_lpips", "heldout_lpips",
    "tgt_mae_m", "tgt_p95_m", "tgt_cov", "tgt_cov_over_valid", "valid_rate",
    "floater", "input_distance_raw", "target_depth_raw", "chamfer_p_to_gt_raw",
    "chamfer_gt_to_p_raw", "chamfer_gt_points", "chamfer_pred_points",
    "input_alpha_alpha_lt_0.90", "target_alpha_alpha_lt_0.90",
]
DL3DV_METRICS = ["self_psnr", "heldout_psnr", "self_lpips", "heldout_lpips",
                 "coverage_holdout", "cons_absrel", "cons_p90", "cons_n"]
WILD_METRICS = ["in_mae_m", "in_p95_m", "in_absrel", "valid_frac", "pred_valid_frac"]
UE_METRICS = ["coverage_0.5", "coverage_0.9", "gap_rate", "mae_mm", "p95_mm",
              "F_mean", "F_frac_gt_0.05", "F_over_A", "F_tol_mean"]
HISI_METRICS = ["self_psnr", "self_psnr_group", "self_lpips",
                "input_alpha_alpha_lt_0.90", "input_alpha_alpha_lt_0.99",
                "midpoint_alpha_alpha_lt_0.90", "midpoint_alpha_alpha_lt_0.99"]
REQUIRED_METRICS = {
    "hypersim": ["self_psnr", "heldout_psnr", "tgt_mae_m", "tgt_cov_over_valid"],
    "scannetpp": ["self_psnr", "heldout_psnr", "tgt_mae_m"],
    "dl3dv": ["self_psnr", "heldout_psnr"],
    "wildrgbd_original": ["in_mae_m"],
    "ue": ["coverage_0.5", "mae_mm"],
    "hisilicon": ["self_psnr"],
}


def _mean_metrics(rows: list[dict], metrics: list[str]) -> dict[str, float | None]:
    return {m: _mean([r.get(m) for r in rows]) for m in metrics}


def _identity_equal(rows: list[dict], metrics: list[str]) -> tuple[dict[str, float | None], list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get("identity", "unknown"))].append(r)
    id_rows = []
    for ident, rs in sorted(groups.items()):
        rec = {"identity": ident, "n_scenes": len(rs)}
        for m in metrics:
            rec[m] = _mean([r.get(m) for r in rs])
        id_rows.append(rec)
    return _mean_metrics(id_rows, metrics), id_rows


def _hisi_flatten(r: dict[str, Any]) -> dict[str, Any]:
    out = dict(r)
    for k, v in (r.get("input_alpha") or {}).items():
        out[f"input_alpha_{k}"] = v
    for k, v in (r.get("midpoint_alpha") or {}).items():
        out[f"midpoint_alpha_{k}"] = v
    return out


def _write_summary(out: Path, summary: dict[str, Any]) -> None:
    lines = ["# E6-2-A6 evaluation summary", "",
             f"- status: {summary.get('status')}",
             f"- split: {summary.get('split')}  reference_label: {summary.get('reference_label')}",
             f"- background: {summary.get('background')}  metrics_weighted: False", ""]
    for dom, ent in summary.get("domains", {}).items():
        acc = ent.get("accounting") or {}
        lines.append(f"## {dom}")
        lines.append(f"- status={ent.get('status')} planned={acc.get('planned')} "
                     f"common_paired={acc.get('n_common_paired')} "
                     f"failure_reasons={acc.get('failure_reasons')}")
        if ent.get("status") == "not_enabled":
            lines.append(f"- reason: {ent.get('reason')}")
        labels = ent.get("labels") or {}
        if labels:
            keys = list(next(iter(labels.values())).keys()) if labels else []
            lines.append("")
            lines.append("| metric | " + " | ".join(labels.keys()) + " |")
            lines.append("|---|" + "---|" * len(labels))
            for k in keys:
                lines.append("| " + k + " | " + " | ".join(
                    "None" if labels[l].get(k) is None else f"{labels[l].get(k):.4f}" for l in labels) + " |")
        if acc.get("worst3"):
            lines.append("")
            lines.append("worst3: " + json.dumps(acc["worst3"], ensure_ascii=False))
        lines.append("")
    md = "\n".join(lines) + "\n"
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(md, encoding="utf-8")
    os.replace(tmp, out)


def _domain_result(dom: str, planned: int, ok_keys: dict[str, set], failures: list[dict],
                   ref_label: str, labels: list[str], extra: dict[str, Any]) -> dict[str, Any]:
    acc = _accounting(planned, ok_keys, failures, ref_label, labels)
    ent = {"status": acc["status"], "planned": planned, "accounting": acc}
    ent.update(extra)
    return ent


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A6 specialized evaluation (raw metrics)")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="LABEL=PATH，可重复；第一个为参照")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--domains", default="ue,hypersim,dl3dv,wildrgbd_original,scannetpp")
    ap.add_argument("--hisi-root", default="")
    ap.add_argument("--hisi-cases", default="")
    ap.add_argument("--roi-json", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-visuals", action="store_true")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    repo, cfg_path, manifest_path, out = (Path(a.repo).resolve(), Path(a.cfg).resolve(),
                                          Path(a.manifest).resolve(), Path(a.out).resolve())
    out.mkdir(parents=True, exist_ok=True)
    M144._ensure_imports(repo)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = _load_cfg(cfg_path)
    Model = M144._model_class(repo)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts: dict[str, Path] = {}
    for item in a.ckpt:
        if "=" not in item:
            raise SystemExit(f"❌ --ckpt 格式应为 LABEL=PATH: {item}")
        lab, p = item.split("=", 1)
        if lab in ckpts:
            raise SystemExit(f"❌ 重复标签 {lab}")
        ckpts[lab] = Path(p).expanduser().resolve()
        if not ckpts[lab].is_file():
            raise SystemExit(f"❌ ckpt 不存在: {ckpts[lab]}")
    labels = list(ckpts)
    ref_label = labels[0]
    domains = [x.strip() for x in a.domains.split(",") if x.strip()]
    roi_map = _load_roi_json(a.roi_json)
    if a.hisi_root and "hisilicon" not in domains:
        domains.append("hisilicon")
    t0 = time.time()
    summary: dict[str, Any] = {
        "format": "E6-2-A6-eval-v2", "status": "running", "metrics_weighted": False,
        "background": "white", "split": a.split, "reference_label": ref_label,
        "ckpts": {l: {"path": str(p), "sha256": A4.sha256_file(p)} for l, p in ckpts.items()},
        "manifest": str(manifest_path), "manifest_sha256": A4.sha256_file(manifest_path),
        "domains": {},
    }
    seed_base = 777
    strict_problems: list[str] = []

    def load_model(lab: str):
        return M145.load_ckpt_model(lab, ckpts[lab], cfg, Model, device)

    for dom in domains:
        if dom == "wildrgbd_expanded":
            summary["domains"][dom] = {
                "status": "not_enabled",
                "reason": "A6 仅使用 cake/cellphone/razor 原始 30 例验证；全量扩展验证集未启用，禁止复制原 30 例冒充"}
            continue

        if dom == "ue":
            key = "ue_dev" if a.split == "dev" else "ue_test"
            paths = _manifest_val_paths(manifest, key)
            if a.limit:
                paths = paths[:a.limit]
            if not paths:
                summary["domains"][dom] = {"status": "missing", "reason": f"{key} 验证清单为空"}
                strict_problems.append(f"ue:{key} 清单为空")
                continue
            ue_id_map = manifest.get("ue_identity") or (manifest.get("scene_meta") or {})
            ref_model, _ = load_model(ref_label)
            label_rows: dict[str, list[dict]] = {ref_label: []}
            ok_keys: dict[str, set] = {ref_label: set()}
            failures: list[dict] = []
            for lab in labels[1:]:
                cur_model, _ = load_model(lab)
                ok_keys[lab] = set()
                label_rows[lab] = []
                for si, path in enumerate(paths):
                    ident = None
                    if isinstance(ue_id_map, dict):
                        ent = ue_id_map.get(str(path)) or ue_id_map.get(str(Path(path).resolve()))
                        if isinstance(ent, str):
                            ident = ent
                        elif isinstance(ent, dict):
                            ident = ent.get("identity")
                    try:
                        rec = evaluate_ue_pair_a6(ref_model, cur_model, ref_label, lab, path, cfg,
                                                  device, seed_base + 10000 + si, identity=ident)
                        (out / "per_scene" / "ue").mkdir(parents=True, exist_ok=True)
                        with open(out / "per_scene" / "ue" / f"{lab}.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")
                        ok_keys[lab].add(str(path))
                        ok_keys[ref_label].add(str(path))
                        r = {"scene": rec["scene"], "identity": rec["identity"], "path": str(path)}
                        r.update(rec["cur_scene"])
                        r["common_frac_of_reliable"] = rec["common_scene"].get("common_frac_of_reliable")
                        r["ref_common_mae"] = rec["common_scene"].get("ref_common_mae")
                        r["cur_common_mae"] = rec["common_scene"].get("cur_common_mae")
                        label_rows[lab].append(r)
                    except Exception as exc:
                        failures.append({"label": lab, "scene": str(path),
                                         "error": f"{type(exc).__name__}: {exc}"})
                        fail_p = out / "per_scene" / "ue" / "failures.jsonl"
                        fail_p.parent.mkdir(parents=True, exist_ok=True)
                        with open(fail_p, "a", encoding="utf-8") as f:
                            f.write(json.dumps(failures[-1], ensure_ascii=False) + "\n")
                del cur_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del ref_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            labels_summary = {}
            id_rows_by_label = {}
            for lab in labels[1:]:
                ident_avg, id_rows = _identity_equal(label_rows[lab], UE_METRICS)
                labels_summary[lab] = ident_avg
                id_rows_by_label[lab] = id_rows
            paired = paired_domain(id_rows_by_label, UE_METRICS, ref_label, unit="identity") \
                if id_rows_by_label else {}
            summary["domains"][dom] = _domain_result(
                dom, len(paths), ok_keys, failures, ref_label, labels,
                {"n_scenes": len(paths), "labels": labels_summary,
                 "paired_identity": paired,
                 "note": "labels = A6-side metrics on common coverage mask; per-pair common n in accounting"})
            continue

        if dom in ("hypersim", "dl3dv", "wildrgbd_original", "scannetpp"):
            key = {"hypersim": "hypersim_val",
                   "dl3dv": "dl3dv_dev" if a.split == "dev" else "dl3dv_test",
                   "wildrgbd_original": "wildrgbd_original",
                   "scannetpp": "scannetpp_val"}[dom]
            paths = _manifest_val_paths(manifest, key)
            if a.limit:
                paths = paths[:a.limit]
            if not paths:
                summary["domains"][dom] = {"status": "missing", "reason": f"{key} 验证清单为空"}
                strict_problems.append(f"{dom}:{key} 清单为空")
                continue
            metrics = {"hypersim": HYPER_METRICS, "dl3dv": DL3DV_METRICS,
                       "wildrgbd_original": WILD_METRICS, "scannetpp": SCANNET_METRICS}[dom]
            rows_by_label: dict[str, list[dict]] = {}
            ok_keys = {}
            failures = []
            for lab in labels:
                model, _ = load_model(lab)
                rows = []
                ok_keys[lab] = set()
                for si, path in enumerate(paths):
                    try:
                        if dom == "hypersim":
                            r = _flatten_hypersim(evaluate_hypersim_a6(
                                model, lab, path, cfg, device, seed_base + 20000 + si))
                        elif dom == "scannetpp":
                            r = _flatten_hypersim(evaluate_scannetpp_a6(
                                model, lab, path, cfg, device, seed_base + 25000 + si))
                        elif dom == "wildrgbd_original":
                            cat = path.parent.parent.name.lower()
                            r = M145.evaluate_wildrgbd_scene(model, lab, path, cfg, device,
                                                             seed_base + 30000 + si, cat)
                        else:
                            r = M145.evaluate_dl3dv_scene(model, lab, None, "", path, cfg, device,
                                                          seed_base + 40000 + si, want_features=False)
                        rows.append(r)
                        ok_keys[lab].add(str(path))
                        (out / "per_scene" / dom).mkdir(parents=True, exist_ok=True)
                        with open(out / "per_scene" / dom / f"{lab}.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")
                    except Exception as exc:
                        failures.append({"label": lab, "scene": str(path),
                                         "error": f"{type(exc).__name__}: {exc}"})
                        (out / "per_scene" / dom).mkdir(parents=True, exist_ok=True)
                        with open(out / "per_scene" / dom / "failures.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(failures[-1], ensure_ascii=False) + "\n")
                rows_by_label[lab] = rows
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            labels_summary = {l: _mean_metrics(rows_by_label[l], metrics) for l in labels}
            extra: dict[str, Any] = {
                "n_scenes": len(paths), "labels": labels_summary,
                "paired": paired_domain(rows_by_label, metrics, ref_label, unit="scene")}
            if dom == "wildrgbd_original":
                cats = sorted({str(r.get("category", "unknown")) for rows in rows_by_label.values() for r in rows})
                extra["by_category"] = {
                    c: {l: _mean_metrics([r for r in rows_by_label[l]
                                          if str(r.get("category", "unknown")) == c], metrics)
                        for l in labels} for c in cats}
            summary["domains"][dom] = _domain_result(dom, len(paths), ok_keys, failures,
                                                     ref_label, labels, extra)
            continue

        if dom == "hisilicon":
            if not a.hisi_root or not os.path.isdir(a.hisi_root):
                summary["domains"][dom] = {"status": "missing", "reason": "未提供 --hisi-root"}
                strict_problems.append("hisilicon: 未提供 --hisi-root")
                continue
            all_by_label: dict[str, list[dict]] = {}
            case25_by_label: dict[str, Any] = {}
            ok_keys: dict[str, set] = {}
            failures: list[dict] = []
            for lab in labels:
                model, _ = load_model(lab)
                try:
                    res = evaluate_hisilicon_a6(model, lab, a.hisi_root, a.hisi_cases, cfg, device,
                                                roi_map, out / "visuals" if a.save_visuals else None)
                except Exception as exc:
                    failures.append({"label": lab, "scene": "*",
                                     "error": f"{type(exc).__name__}: {exc}"})
                    res = {"rows": [], "case25": None}
                rows = [_hisi_flatten(r) for r in res["rows"]]
                all_by_label[lab] = rows
                ok_keys[lab] = {str(r["scene"]) for r in rows}
                if res.get("case25") is not None:
                    case25_by_label[lab] = res["case25"]
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            cases = sorted({str(r["scene"]) for rows in all_by_label.values() for r in rows})
            ids = sorted({int(r["case_id"]) for rows in all_by_label.values()
                          for r in rows if r.get("case_id") is not None})
            if a.strict and not a.hisi_cases and len(ids) != 34:
                strict_problems.append(f"hisilicon: 唯一 case id={len(ids)}，应为 34")
            labels_summary = {l: _mean_metrics(all_by_label[l], HISI_METRICS) for l in labels}
            norm_by_label = {l: [{**r, "case_key": str(r.get("case_id"))} for r in all_by_label[l]]
                             for l in labels}
            paired = paired_domain(norm_by_label, ["self_psnr", "self_lpips",
                                                   "input_alpha_alpha_lt_0.90",
                                                   "midpoint_alpha_alpha_lt_0.90"],
                                   ref_label, unit="case_key")
            summary["domains"][dom] = _domain_result(
                dom, len(ids), ok_keys, failures, ref_label, labels,
                {"n_cases": len(ids), "n_rows": len(all_by_label[labels[0]]),
                 "labels": labels_summary, "paired": paired, "case25": case25_by_label,
                 "case11_16": {l: [r for r in all_by_label[l] if r.get("case_id") in (11, 16)]
                               for l in labels}})
            continue

        raise SystemExit(f"❌ 未知域名: {dom}")

    # Required-metric + strict gating
    for dom, ent in summary["domains"].items():
        if ent.get("status") == "not_enabled":
            continue
        req = REQUIRED_METRICS.get(dom, [])
        missing = {}
        for lab, ms in (ent.get("labels") or {}).items():
            empty = [m for m in req if ms.get(m) is None]
            if empty:
                missing[lab] = empty
        ent["missing_required_metrics"] = missing
        if missing:
            strict_problems.append(f"{dom}: 必要指标为空 {missing}")
        acc = ent.get("accounting") or {}
        if a.strict:
            if acc.get("status") != "ok":
                strict_problems.append(f"{dom}: status={acc.get('status')} "
                                       f"planned={acc.get('planned')} "
                                       f"common={acc.get('n_common_paired')}")
            elif acc.get("n_common_paired", 0) != acc.get("planned", -1):
                strict_problems.append(f"{dom}: 共同配对 {acc.get('n_common_paired')} "
                                       f"!= 计划 {acc.get('planned')}")
    summary["status"] = "ok" if not strict_problems else ("blocked" if a.strict else "partial")
    summary["strict_problems"] = strict_problems
    summary["elapsed_s"] = time.time() - t0
    summary["lpips"] = {"net": "alex", "version": "0.1",
                        "state_sha256": getattr(M145.scaled_lpips, "_model_sha256", None)}
    _write_json(out / "run_config.json", {
        "format": "E6-2-A6-eval-run-v2", "metrics_weighted": False, "background": "white",
        "ckpts": summary["ckpts"], "manifest": summary["manifest"],
        "manifest_sha256": summary["manifest_sha256"], "split": a.split, "labels": labels})
    _write_summary(out / "summary.md", summary)
    _write_json(out / "summary.json", summary)
    _write_json(out / "paired.json", {k: (v.get("paired") or v.get("paired_identity"))
                                      for k, v in summary["domains"].items()})
    if strict_problems and a.strict:
        log("❌ [A6 eval] strict 门禁失败：")
        for p in strict_problems:
            log("   - " + p)
        return 2
    log(f"🎉 [A6 eval] 完成 out={out} status={summary['status']} domains={list(summary['domains'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

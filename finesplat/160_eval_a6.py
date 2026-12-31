#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 specialized evaluation (read-only, raw metrics, white background).

Second-round fixes:
  P1-F  UE pairing: every candidate is paired with A5 on the same reliable GT
        ∩ A5 alpha>0.5 ∩ A6 alpha>0.5 mask; both sides MAE/P95/n; identity-equal
        aggregation; paired A6-A5 with win/tie/loss and bootstrap CI;
  P1-G  per-domain/model/scene/metric coverage accounting; strict mode blocks
        on any failed scene, missing required metric (incl. NaN), empty
        denominator, insufficient pairing or missing reference;
  P1-H  visible contribution split by compositing weight into all / front /
        in-tolerance / off-plane / large-radius, with wall/floor shares;
  P1-I  ScanNet++ short (20-40) and long (40-75) windows, metre input MAE/P95,
        held-out expected depth, visibility distribution, chamfer points;
  P1-J  Hisilicon: uint8-aligned PSNR/LPIPS, 34 cases, 10 inputs + 9 midpoints,
        case25 four ROIs, case11/16 hand ROIs (missing -> explicit issue),
        black/white diff and blind crops.
"""
from __future__ import annotations

import argparse
import hashlib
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
HS_MASKS = _load_file("_a6_hs_masks", HERE / "162_prepare_a6_hs_masks.py")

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
LARGE_RADIUS_PX = float(getattr(A4, "LARGE_RADIUS_PX", 16.0))
SCAN_SHORT_SPAN = (20, 40)
SCAN_LONG_SPAN = (40, 75)

UE_METRICS = ["coverage_0.5", "coverage_0.9", "gap_rate", "mae_mm", "p95_mm",
              "common_mae", "common_p95", "common_pixels", "common_frac",
              "F_mean", "F_frac_gt_0.05", "F_over_A",
              "in_tol_frac", "off_plane_frac", "large_radius_frac", "front_share", "all_weight"]
HYPER_METRICS = [
    "self_psnr", "heldout_psnr", "self_lpips", "heldout_lpips",
    "tgt_mae_m", "tgt_p95_m", "tgt_cov", "tgt_cov_over_valid", "tgt_floater",
    "g_gaussian_scale_mean", "g_opacity_mean", "g_proj_sigma_px_p95",
    "vis_visible_contrib_frac", "vis_visible_contrib_scale_mean",
    "vis_front_contrib_frac", "vis_in_tol_contrib_frac", "vis_off_plane_contrib_frac",
    "vis_large_radius_contrib_frac",
    "wall_contrib_frac", "floor_contrib_frac",
    "wall_front_frac", "floor_front_frac", "wall_large_frac", "floor_large_frac",
    "input_alpha_alpha_lt_0.90", "input_alpha_alpha_lt_0.99",
    "target_alpha_alpha_lt_0.90", "target_alpha_alpha_lt_0.99",
    "wall_mae_m", "floor_mae_m", "wall_p95_m", "floor_p95_m",
    "wall_coverage_0.5", "floor_coverage_0.5",
    "wall_coverage_0.9", "floor_coverage_0.9",
    "wall_off_plane_frac", "floor_off_plane_frac",
    "wall_in_tol_frac", "floor_in_tol_frac",
]
SCANNET_METRICS = [
    "self_psnr", "heldout_psnr", "self_lpips", "heldout_lpips",
    "in_dist_mae_m", "in_dist_p95_m", "in_dist_valid_cells",
    "tgt_depth_mae_m", "tgt_depth_p95_m", "tgt_mae_covered_m",
    "tgt_cov", "tgt_cov_over_valid", "valid_rate", "coverage_0.5", "coverage_0.9",
    "floater", "chamfer_p_to_gt", "chamfer_gt_to_p", "chamfer_views",
    "chamfer_gt_points", "chamfer_pred_points",
    "vis_multi_frac", "vis_single_frac", "vis_occluded_frac", "vis_unknown_frac",
    "input_alpha_alpha_lt_0.90", "target_alpha_alpha_lt_0.90",
]
DL3DV_METRICS = ["self_psnr", "heldout_psnr", "self_lpips", "heldout_lpips",
                 "coverage_holdout", "cons_absrel", "cons_p90", "cons_n"]
WILD_METRICS = ["in_mae_m", "in_p95_m", "in_absrel", "valid_frac", "pred_valid_frac"]
HISI_METRICS = ["self_psnr", "self_psnr_group", "self_lpips",
                "input_alpha_alpha_lt_0.90", "input_alpha_alpha_lt_0.99",
                "input_alpha_bg_diff_mean", "input_alpha_bg_diff_p95",
                "midpoint_alpha_alpha_lt_0.90", "midpoint_alpha_alpha_lt_0.99",
                "midpoint_alpha_bg_diff_mean", "midpoint_alpha_bg_diff_p95"]
REQUIRED_METRICS = {
    "hypersim": list(HYPER_METRICS),
    "scannetpp": list(SCANNET_METRICS),
    "dl3dv": list(DL3DV_METRICS),
    "wildrgbd_original": list(WILD_METRICS),
    "ue": list(UE_METRICS),
    "hisilicon": list(HISI_METRICS),
}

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


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _mean(vals: list[Any]) -> float | None:
    v = [float(x) for x in vals if _finite(x)]
    return float(np.mean(v)) if v else None


def _view_planes(x, views, h, w):
    """The A4 loader adds batch=1, while rasterize_depth_or_z returns VHW."""
    expected = (views, h, w)
    shape = tuple(x.shape)
    if shape == (1, views, 1, h, w):
        return x[0, :, 0]
    if shape == (1, *expected):
        return x[0]
    if shape == (views, 1, h, w):
        return x[:, 0]
    if shape != expected:
        raise ValueError(f"expected {expected} with optional singleton batch/channel, got {shape}")
    return x


def _squeeze_ch(x: torch.Tensor | None) -> torch.Tensor | None:
    """(T,1,H,W) -> (T,H,W); (1,T,1,H,W) -> (T,H,W); (B,T,H,W) unchanged."""
    if x is None:
        return None
    if x.ndim == 5 and x.shape[0] == 1 and x.shape[2] == 1:
        return x[0, :, 0]
    if x.ndim == 4 and x.shape[1] == 1:
        return x[:, 0]
    if x.ndim == 5 and x.shape[2] == 1:
        return x[:, :, 0]
    return x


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
    if any(k in n for k in ("_n", "count", "pixels", "points", "views", "n_scenes", "n_targets",
                            "cells", "weight", "_frac", "coverage", "valid_rate")):
        return None
    if "psnr" in n:
        return 1
    for k in ("mae", "p95", "p90", "lpips", "floater", "absrel", "bad_rate", "chamfer"):
        if k in n:
            return -1
    return None


def bootstrap_paired(diffs: list[Any], n_boot: int = 2000, seed: int = 777) -> dict[str, Any]:
    arr = np.asarray([float(d) for d in diffs if _finite(d)], dtype=np.float64)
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
    vals = [float(d) for d in diffs if _finite(d)]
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
    if ref_label not in by_label or len(labels) < 2:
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
                if _finite(a) and _finite(b):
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
    n_valid = int(valid_any.sum().item())
    out: dict[str, Any] = {
        "reliable_pixels": n_valid,
        "common_pixels": int(common.sum().item()),
    }
    for name, own, err, a in (("ref", own_ref, e_ref, a_ref), ("cur", own_cur, e_cur, a_cur)):
        n = int(own.sum().item())
        out[name] = {
            "coverage": (float(n) / float(n_valid)) if n_valid else None,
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
    out["common_frac_of_reliable"] = (float(nc) / float(n_valid)) if n_valid else None
    return out


def _accounting(planned: int, ok_keys: dict[str, set], failures: list[dict],
                ref_label: str, labels: list[str],
                worst3_metrics: dict[str, list[dict]] | None = None) -> dict[str, Any]:
    """Per-domain planned / succeeded / failed / common-paired accounting.

    Success keys are never combined with an unaccounted failure.  The legacy
    ``worst3`` field is kept only as a metric-oriented alias; exception samples
    are exposed separately as ``failure_examples``.
    """
    fail_by_label = Counter(str(f.get("label")) for f in failures)
    per_label = {}
    for lab in labels:
        ok = set(ok_keys.get(lab, set()))
        n_fail_records = int(fail_by_label.get(lab, 0))
        failed = max(int(planned) - len(ok), n_fail_records)
        per_label[lab] = {
            "succeeded": len(ok), "failed": failed, "attempted": len(ok) + failed,
            "complete": len(ok) == int(planned) and n_fail_records == 0 and int(planned) > 0,
            "consistent": len(ok) <= int(planned) and not (ok and n_fail_records > 0),
        }
    common = set()
    if ref_label in ok_keys and ok_keys[ref_label]:
        common = set(ok_keys[ref_label])
        for lab in labels:
            if lab == ref_label:
                continue
            common &= set(ok_keys.get(lab, set()))
    common_pairs = {}
    for lab in labels:
        if lab == ref_label:
            continue
        common_pairs[lab] = len(set(ok_keys.get(ref_label, set())) & set(ok_keys.get(lab, set())))
    reasons = Counter()
    for f in failures:
        err = str(f.get("error", ""))
        reasons[err.split(":", 1)[0] if ":" in err else err[:80]] += 1
    n_ok = sum(v["succeeded"] for v in per_label.values())
    complete = (int(planned) > 0 and not failures
                and all(v["complete"] and v["consistent"] for v in per_label.values())
                and len(common) == int(planned))
    if complete:
        status = "ok"
    elif n_ok == 0:
        status = "failed"
    elif n_ok > 0 or failures:
        status = "partial"
    else:
        status = "failed"
    w3m = worst3_metrics or {}
    return {
        "status": status, "planned": int(planned), "labels": per_label,
        "n_common_paired": len(common), "common_pairs": common_pairs,
        "failure_reasons": dict(reasons),
        "failures": failures[:50], "failure_examples": failures[:3],
        "worst3_failures": failures[:3], "worst3": w3m,
        "worst3_metrics": w3m,
        "complete": bool(complete),
    }


def _metric_coverage(rows: list[dict], required: list[str], planned: int,
                     label: str, denominators=None) -> dict[str, Any]:
    """Count finite values per required metric across succeeded scenes (NaN = missing)."""
    out = {}
    for m in required:
        n_fin = sum(1 for r in rows if _finite(r.get(m)))
        expected = int((denominators or {}).get(m, planned))
        out[m] = {"n_finite": n_fin, "n_planned": expected,
                  "complete": n_fin == expected and expected > 0}
    return out


def _worst3(rows: list[dict], metric: str, label: str) -> list[dict]:
    """Three worst scenes by metric direction (separate from the exception list)."""
    direction = metric_direction(metric)
    if direction is None:
        return []
    vals = [(r.get(metric), r) for r in rows if _finite(r.get(metric))]
    if not vals:
        return []
    vals.sort(key=lambda x: float(x[0]), reverse=(direction < 0))   # worst first
    return [{"label": label, "scene": r.get("scene"), "metric": metric,
             "value": float(v)} for v, r in vals[:3]]


# ---------------------------------------------------------------------------
# Small evaluation primitives
# ---------------------------------------------------------------------------

def _low_alpha_stats(alpha: torch.Tensor) -> dict[str, float | None]:
    """Low-alpha area and white-vs-black background difference.

    For an unclamped white-background composite I_white - I_black = 1 - alpha,
    so mean/p95 |1 - alpha| is the exact black/white background gap.
    """
    if alpha.numel() == 0:
        return {"alpha_mean": None, "alpha_lt_0.90": None, "alpha_lt_0.99": None,
                "bg_diff_mean": None, "bg_diff_p95": None}
    a = alpha.detach().float().reshape(-1)
    gap = (1.0 - a).clamp(0.0, 1.0)
    return {"alpha_mean": float(a.mean()),
            "alpha_lt_0.90": float((a < 0.90).float().mean()),
            "alpha_lt_0.99": float((a < 0.99).float().mean()),
            "bg_diff_mean": float(gap.mean()),
            "bg_diff_p95": float(torch.quantile(gap, 0.95))}


def _to_u8(x: torch.Tensor) -> torch.Tensor:
    """8-bit export quantization (round-half-even via torch.round) for PSNR/LPIPS alignment."""
    return torch.round(x.detach().float().clamp(0.0, 1.0) * 255.0) / 255.0


def _crop_metrics(pred: torch.Tensor, gt: torch.Tensor, rect: tuple[int, int, int, int],
                  alpha: torch.Tensor | None = None) -> dict[str, Any]:
    """Crop PSNR/alpha metrics without silently clamping an invalid ROI."""
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        return {"status": "invalid_rect", "rect": rect}
    x0, y0, x1, y1 = [int(v) for v in rect]
    H, W = int(gt.shape[-2]), int(gt.shape[-1])
    out_rect = [x0, y0, x1, y1]
    if x1 <= x0 or y1 <= y0:
        return {"status": "empty_crop", "rect": out_rect}
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return {"status": "out_of_bounds", "rect": out_rect,
                "image_size": [W, H]}
    p = _to_u8(pred[..., y0:y1, x0:x1])
    g = _to_u8(gt[..., y0:y1, x0:x1])
    mse = (p - g).square().mean()
    rec = {"status": "ok", "rect": out_rect, "psnr": M145._psnr_from_mse(mse),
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
    # 157 stores final-test DL3DV scenes in excluded_scene_lists.  Only this
    # exact key is opened to evaluation; ScanNet++ test stays excluded.
    if key == "dl3dv_test":
        ex = (manifest.get("excluded_scene_lists") or {}).get("dl3dv_test")
        if isinstance(ex, list) and ex:
            return [Path(x) for x in ex]
        if isinstance(ex, str) and ex:
            return _read_paths(ex)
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
    c2w_v = _unwrap_views(c2w)
    fxfy_v = fxfy[0] if fxfy.ndim == 3 else fxfy
    scale = g.scale[0].detach().float().exp()
    op = (g.opacity[0].detach().float().sigmoid().mean(dim=(-1, -2))
          if g.opacity.ndim >= 3 else g.opacity[0].detach().float())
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
    """Per-view compositing-weight breakdown and region-restricted shares (P1-H)."""
    none_rec = {"visible_contrib_frac": None, "visible_contrib_scale_mean": None,
                "front_contrib_frac": None, "in_tol_contrib_frac": None,
                "off_plane_contrib_frac": None, "large_radius_contrib_frac": None,
                "total_compositing_weight": None, "visible_contrib_pixels": 0,
                "regions": {}}
    if not metas or target_depth is None or target_valid is None:
        return none_rec
    c2w = _unwrap_views(target_c2w)
    d_gt = _squeeze_ch(target_depth)
    v_gt = _squeeze_ch(target_valid)
    if d_gt is not None and d_gt.ndim == 4 and d_gt.shape[0] == 1:
        d_gt = d_gt[0]
    if v_gt is not None and v_gt.ndim == 4 and v_gt.shape[0] == 1:
        v_gt = v_gt[0]
    if c2w is None or d_gt is None or v_gt is None or not hasattr(A4, "visible_contribution_breakdown_from_meta"):
        return none_rec
    dev = g.xyz.device
    N = int(g.xyz.shape[1])
    scale_per = g.scale[0].detach().float().exp().max(dim=-1).values
    xyz = g.xyz[0].detach().float()
    keys = ("all", "front", "in_tol", "off", "large")
    by_sum = {k: torch.zeros(N, device=dev) for k in keys}
    maps_sum = {k: torch.zeros((h, w), device=dev) for k in keys}
    regions = {}
    if region_masks:
        for rn in ("wall", "floor"):
            if rn in region_masks:
                regions[rn] = {"all": 0.0, "front": 0.0, "in_tol": 0.0,
                               "off": 0.0, "large": 0.0, "pixels_mask": 0,
                               "views_mask": 0}
    any_pts = 0
    T = min(len(metas), int(d_gt.shape[0]))
    def _view_mask(rm, t: int):
        rm = rm.to(dev).bool()
        if rm.ndim == 2:
            return rm
        if rm.ndim == 3:
            if rm.shape[0] == T:
                return rm[t]
            if rm.shape[0] == 1:
                return rm[0]
            raise ValueError(f"region mask view dimension {rm.shape[0]} != {T}")
        raise ValueError(f"region mask rank must be 2 or 3, got {tuple(rm.shape)}")
    for t in range(T):
        if metas[t] is None:
            continue
        reliable = v_gt[t].bool()
        if not bool(reliable.any()):
            continue
        dirs = xyz - c2w[t, :3, 3].to(dev)[None, :]
        gd = dirs.norm(dim=-1)
        Dmask = torch.where(reliable, d_gt[t].to(dev), torch.full_like(d_gt[t].to(dev), -1e6))
        taumask = torch.where(reliable, A4.tau_from_depth(d_gt[t].to(dev), sf),
                              torch.full_like(d_gt[t].to(dev), 0.01 * sf))
        maps, by = A4.visible_contribution_breakdown_from_meta(
            metas[t], N, gd, Dmask, taumask, (h, w), large_px=float(large_px),
            pixel_mask=reliable)
        # ``pixel_mask`` only prunes tiles in the tile implementation; it does
        # not zero pixels outside reliable GT.  Apply the per-view reliable
        # mask explicitly before accumulating any denominator/numerator.
        rel_f = reliable.to(maps_sum["all"].device, dtype=torch.float32)
        maps_r = {k: maps[k].to(maps_sum[k].device) * rel_f for k in keys}
        for k in keys:
            by_sum[k] += by[k]
            maps_sum[k] += maps_r[k]
        for rn, acc in regions.items():
            # P1-H: intersect this view's region with this view's reliable GT
            # before summing.  Never aggregate contributions across views and
            # apply a union of region masks afterwards.
            rm = _view_mask(region_masks[rn], t) & reliable
            if not bool(rm.any()):
                continue
            acc["views_mask"] += 1
            acc["pixels_mask"] += int(rm.sum().item())
            for k in keys:
                acc[k] += float(maps_r[k][rm].sum().item())
        any_pts += int(reliable.sum().item())
    total = float(maps_sum["all"].sum().item())
    if total <= 0:
        return {**none_rec, "visible_contrib_pixels": any_pts, "regions": {}}
    out: dict[str, Any] = {
        "visible_contrib_frac": float((by_sum["all"] > 1e-6).float().mean()),
        "visible_contrib_scale_mean": float((by_sum["all"] * scale_per).sum() / by_sum["all"].sum()),
        "front_contrib_frac": float(maps_sum["front"].sum() / total),
        "in_tol_contrib_frac": float(maps_sum["in_tol"].sum() / total),
        "off_plane_contrib_frac": float(maps_sum["off"].sum() / total),
        "large_radius_contrib_frac": float(maps_sum["large"].sum() / total),
        "total_compositing_weight": total,
        "visible_contrib_pixels": any_pts,
        "regions": {},
    }
    for rn, acc in regions.items():
        r_all = float(acc["all"])
        if acc["pixels_mask"] <= 0 or r_all <= 0:
            out["regions"][rn] = {
                "status": "no_valid_pixels", "pixels_mask": int(acc["pixels_mask"]),
                "views_mask": int(acc["views_mask"]), "all_weight": 0.0,
                "frac_of_total": None, "front_frac": None, "in_tol_frac": None,
                "off_plane_frac": None, "large_radius_frac": None}
            continue
        out["regions"][rn] = {
            "status": "ok", "pixels_mask": int(acc["pixels_mask"]),
            "views_mask": int(acc["views_mask"]), "all_weight": r_all,
            "frac_of_total": r_all / total,
            "front_frac": float(acc["front"] / r_all),
            "in_tol_frac": float(acc["in_tol"] / r_all),
            "off_plane_frac": float(acc["off"] / r_all),
            "large_radius_frac": float(acc["large"] / r_all),
        }
    return out


def _scene_mask_dirs(scene_path: Path, region: str) -> list[Path]:
    stem = scene_path.stem
    return [scene_path.parent / f"{stem}_{region}_masks",
            scene_path.parent / "eval_masks" / stem,
            scene_path.parent / f"{region}_masks" / stem]


def _mask_native_stats(path: Path) -> tuple[tuple[int, int], int]:
    from PIL import Image
    if path.suffix == ".npz":
        with np.load(path) as data:
            if not data.files:
                raise ValueError(f"empty npz mask: {path}")
            arr = data[data.files[0]]
    elif path.suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("L"))
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError(f"invalid mask shape: {path} {arr.shape}")
    return (int(arr.shape[0]), int(arr.shape[1])), int(np.count_nonzero(arr > 0))


def _mask_native_shape(path: Path) -> tuple[int, int]:
    return _mask_native_stats(path)[0]


def _validate_mask_binding(scene_path: Path, frame: dict, region: str, fi: int,
                           path: Path) -> None:
    """Explicit masks outside scene-scoped dirs need a complete verifiable binding."""
    rp = path.resolve()
    scoped = any(rp.parent == d.resolve() for d in _scene_mask_dirs(scene_path, region))
    binding = frame.get(f"{region}_mask_binding")
    if binding is None:
        binding = frame.get("mask_binding")
    if binding is not None:
        if not isinstance(binding, dict):
            raise ValueError(f"{region} mask_binding 应为对象")
        missing = [k for k in ("scene", "region", "frame", "semantic")
                   if binding.get(k) is None or binding.get(k) == ""]
        if missing:
            raise ValueError(f"{region} mask_binding 缺字段: {missing}")
        scene_ids = {str(scene_path.stem), str(scene_path.name), str(scene_path.resolve())}
        if scene_path.is_file():
            try:
                scene_obj = json.loads(scene_path.read_text(encoding="utf-8"))
                if scene_obj.get("scene_name"):
                    scene_ids.add(str(scene_obj["scene_name"]))
            except Exception:
                pass
        if str(binding["scene"]) not in scene_ids:
            raise ValueError(f"{region} mask_binding scene 不匹配: {binding.get('scene')}")
        if str(binding["region"]) != region:
            raise ValueError(f"{region} mask_binding region 不匹配: {binding.get('region')}")
        fpath = str(frame.get("file_path", ""))
        frame_ids = {fpath, Path(fpath).stem, str(fi)}
        if frame.get("frame_id") is not None:
            frame_ids.add(str(frame["frame_id"]))
        if str(binding["frame"]) not in frame_ids:
            raise ValueError(f"{region} mask_binding frame 不匹配: {binding.get('frame')}")
        sem = binding["semantic"]
        if isinstance(sem, dict):
            if region not in sem:
                raise ValueError(f"{region} mask_binding semantic 缺类别映射: {sem}")
        elif str(sem) != region:
            raise ValueError(f"{region} mask_binding semantic 不匹配: {sem}")
    elif not scoped:
        raise ValueError(
            f"{region} 掩码不在场景私有目录且缺显式绑定: {path}")


def _resolve_region_mask_path(scene_path: Path, frame: dict, region: str, fi: int) -> Path | None:
    """Resolve a scene-bound mask; no identity-free shared fallback (P1-H)."""
    key = f"{region}_mask_path"
    if frame.get(key):
        raw = Path(str(frame[key]))
        p = raw if raw.is_absolute() else scene_path.parent / raw
        if not p.is_file():
            raise FileNotFoundError(f"{region} 显式掩码不存在: {p}")
        _validate_mask_binding(scene_path, frame, region, fi, p)
        return p
    stems = []
    for st in (Path(str(frame.get("file_path", ""))).stem,
               f"frame.{fi:05d}", f"{fi:05d}", f"{fi:06d}"):
        if st and st not in stems:
            stems.append(st)
    dirs = _scene_mask_dirs(scene_path, region)
    found: list[Path] = []
    for d in dirs:
        if not d.is_dir():
            continue
        for stem in stems:
            for ext in (".png", ".npy", ".npz"):
                p = d / (stem + ext)
                if p.is_file():
                    rp = p.resolve()
                    if rp not in found:
                        found.append(rp)
    if len(found) > 1:
        raise ValueError(f"{region} 掩码解析不唯一: " + ", ".join(str(x) for x in found))
    return found[0] if found else None


def _load_region_masks_for_targets(scene_path: Path, target_indices: list[int],
                                   cfg, h: int, w: int, mask_index=None) -> dict[str, torch.Tensor]:
    """Load scene/region-bound masks; partial masks are an explicit error (P1-H)."""
    if not scene_path.is_file() or not target_indices:
        return {}
    obj = json.loads(scene_path.read_text(encoding="utf-8"))
    frames = obj.get("frames") or []
    rows = HS_MASKS.scene_rows(mask_index, scene_path, obj) if mask_index is not None else None
    out: dict[str, torch.Tensor] = {}
    resolved_by_region: dict[str, set[str]] = {}
    for region in ("wall", "floor"):
        masks = []
        ptrs: set[str] = set()
        missing_idx: list[int] = []
        for ti in target_indices:
            if ti < 0 or ti >= len(frames):
                missing_idx.append(int(ti))
                continue
            fr = frames[ti]
            p = (HS_MASKS.bound_path(mask_index, rows, scene_path, obj, ti, region)
                 if rows is not None else _resolve_region_mask_path(scene_path, fr, region, int(ti)))
            if p is None:
                missing_idx.append(int(ti))
                continue
            ptrs.add(str(p.resolve()))
            if "h" in fr and "w" in fr:
                mh, mw = _mask_native_shape(p)
                if (mh, mw) != (int(fr["h"]), int(fr["w"])):
                    raise ValueError(
                        f"{region} 掩码尺寸 {(mh, mw)} != 帧尺寸 {(fr['h'], fr['w'])}: {p}")
            m = M144.load_mask_to_grid(p, int(fr.get("h", h)), int(fr.get("w", w)),
                                       h, w, bool(cfg.data.get("square_crop", True)))
            masks.append(m.bool())
        if missing_idx and masks:
            raise ValueError(
                f"{region} 部分目标视角缺掩码: present={len(masks)}/{len(target_indices)} "
                f"missing_indices={missing_idx[:8]}")
        if not missing_idx and len(masks) == len(target_indices):
            out[region] = torch.stack(masks, dim=0)
            resolved_by_region[region] = ptrs
    if "wall" in resolved_by_region and "floor" in resolved_by_region:
        shared = resolved_by_region["wall"] & resolved_by_region["floor"]
        if shared:
            raise ValueError(f"wall/floor 掩码混用同一文件: {sorted(shared)[:2]}")
    return out

def available_policy(manifest):
    if manifest.get("integrity_policy") != "A6-official-available-v1":
        return False
    prep = importlib.import_module("157_prepare_a6_data")
    if (manifest.get("experiment") != "E6-2-A6" or manifest.get("status") != "ok"
            or prep.digest(manifest) != manifest.get("integrity_sha256")):
        raise ValueError("invalid A6 available-data manifest")
    return True


def available_hs(rows):
    """Only waive documented GT absences. Files, registration and windows remain mandatory."""
    empty = {"ai_003_010__cam_00", "ai_003_010__cam_01", "ai_016_001__cam_01"}
    if len(rows) != 75 or len({Path(r["scene"]).stem for r in rows}) != 75:
        return False
    for row in rows:
        if len(set(row.get("target_indices", []))) != 10:
            return False
        sid = Path(row["scene"]).stem
        for region in ("wall","floor"):
            st = row.get(region, {})
            if st.get("complete"):
                continue
            if sid in empty and st.get("reason") == "empty_sequence":
                continue
            if sid == "ai_038_009__cam_01" and region == "floor" and st.get("reason") == "no_fixed_label":
                continue
            return False
    return True


def hs_denominators(rows):
    return {k: sum(r[k.split("_")[0]]["complete"] for r in rows)
            if k.startswith(("wall_", "floor_")) else len(rows) for k in HYPER_METRICS}


def apply_hs_support(rec, gt):
    if rec["target_indices"] != gt["target_indices"]:
        raise ValueError("fixed HS target indices changed")
    omitted = []
    for region in ("wall", "floor"):
        valid = gt[region]["complete"]
        pixels = rec[region+"_pixels"]
        if valid:
            if rec[region+"_status"] != "ok" or not pixels:
                raise ValueError(f"lost HS {region} support")
        else:
            if rec[region+"_status"] != "no_valid_pixels" or pixels != 0:
                raise ValueError(f"unexpected HS {region} support")
            for key in HYPER_METRICS:
                if key.startswith(region+"_"):
                    rec[key] = None
                    omitted.append(key)
    rec["gt_unavailable"] = omitted


def audit_region_masks(manifest: dict[str, Any], out_path: str | Path | None = None,
                       domains: tuple[str, ...] = ("hypersim_val",), mask_index=None) -> dict[str, Any]:
    """Audit scene/region-bound wall/floor masks and write a per-scene missing table.

    Uses exactly the same resolver as ``evaluate_hypersim_a6``; never falls back
    to shared, identity-free masks.  Missing/invalid masks are reported, not
    replaced with whole-image or synthetic masks.
    """
    scenes: list[dict[str, Any]] = []
    for key in domains:
        for sp in _manifest_val_paths(manifest, key):
            row: dict[str, Any] = {"scene": str(sp), "domain": key, "status": "ok"}
            if not sp.is_file():
                row["status"] = "missing_scene"
                scenes.append(row)
                continue
            try:
                obj = json.loads(sp.read_text(encoding="utf-8"))
                frames = obj.get("frames") or []
                rows = HS_MASKS.scene_rows(mask_index, sp, obj) if mask_index is not None else None
                if not frames:
                    raise ValueError("no frames")
            except Exception as exc:
                row["status"] = "invalid_scene"
                row["error"] = f"{type(exc).__name__}: {exc}"
                scenes.append(row)
                continue
            row["scene_name"] = obj.get("scene_name")
            row["frames"] = len(frames)
            used = set()
            # Verify native label availability separately from support on the
            # actual 768² validation targets. No relabeling or window search.
            targets = set()
            if rows is not None and len(frames) >= 20:
                _, t = M144._pick_window_indices(frames, obj, "hypersim", 10, 10,
                                                np.random.default_rng(20777+len(scenes)), eval_mode=True)
                targets = set(t)
                row["target_indices"] = t
            for region in ("wall", "floor"):
                st = row.setdefault(region, {"present": 0, "missing": 0, "invalid": 0,
                                             "nonempty_frames": 0, "target_valid_pixels": 0,
                                             "target_pixels": [], "diagnostic_only": [],
                                             "missing_examples": [], "invalid_examples": []})
                outside = []
                for fi, fr in enumerate(frames):
                    try:
                        p = (HS_MASKS.bound_path(mask_index, rows, sp, obj, fi, region)
                             if rows is not None else _resolve_region_mask_path(sp, fr, region, fi))
                        if p is None:
                            st["missing"] += 1
                            if len(st["missing_examples"]) < 5:
                                st["missing_examples"].append({"frame": fi,
                                                              "file": fr.get("file_path")})
                            continue
                        if p.resolve() in used:
                            raise ValueError(f"shared HS mask path: {p}")
                        used.add(p.resolve())
                        (mh, mw), pixels = _mask_native_stats(p)
                        if rows is not None and pixels != rows[fi][region]["pixels"]:
                            raise ValueError("HS mask pixel count changed")
                        if "h" in fr and "w" in fr:
                            if (mh, mw) != (int(fr["h"]), int(fr["w"])):
                                raise ValueError(
                                    f"mask size {(mh, mw)} != frame {(fr['h'], fr['w'])}")
                        st["nonempty_frames"] += int(pixels > 0)
                        if fi in targets:
                            m = M144.load_mask_to_grid(p, mh, mw, 768, 768, True)
                            _, valid = M144.load_depth_to_grid(fr, sp.parent, 768, 768, True, 1)
                            count = int((m & valid).sum())
                            st["target_pixels"].append(dict(frame=fi, native=pixels, valid=count))
                            st["target_valid_pixels"] += count
                        elif targets and pixels:
                            outside.append((fi, p, mh, mw))
                        st["present"] += 1
                    except Exception as exc:
                        st["invalid"] += 1
                        if len(st["invalid_examples"]) < 5:
                            st["invalid_examples"].append({"frame": fi,
                                                          "error": f"{type(exc).__name__}: {exc}"[:240]})
                st["complete"] = (st["present"] == len(frames) and st["nonempty_frames"] > 0
                                  and (not targets or st["target_valid_pixels"] > 0))
                if rows is not None and len(targets) != 10 and len(frames) >= 20:
                    st["complete"] = False
                if not st["complete"]:
                    st["reason"] = ("missing_or_invalid" if st["missing"] or st["invalid"]
                                    else "empty_sequence" if not st["nonempty_frames"]
                                    else "no_fixed_label" if not any(x["native"] for x in st["target_pixels"])
                                    else "no_valid_target_support")
                    # Additional GT frames are diagnostic only. Never change the
                    # selected views, completeness flag or denominator.
                    for fi, p, mh, mw in outside:
                        try:
                            mask = M144.load_mask_to_grid(p, mh, mw, 768, 768, True)
                            _, valid = M144.load_depth_to_grid(frames[fi], sp.parent, 768, 768, True, 1)
                            count = int((mask & valid).sum())
                            if count:
                                st["diagnostic_only"].append(dict(frame=fi, valid=count))
                        except Exception as exc:
                            st.setdefault("diagnostic_errors", []).append(dict(frame=fi, error=str(exc)))
                if not st["complete"] and row["status"] == "ok":
                    row["status"] = "incomplete"
            scenes.append(row)
    summary = {
        "n_scenes": len(scenes),
        "complete_wall": sum(1 for r in scenes if (r.get("wall") or {}).get("complete")),
        "complete_floor": sum(1 for r in scenes if (r.get("floor") or {}).get("complete")),
        "empty_regions": {k: [r["scene"] for r in scenes if r.get(k, {}).get("nonempty_frames") == 0
                              and r[k]["present"] == r["frames"]] for k in ("wall", "floor")},
        "incomplete_scenes": [r["scene"] for r in scenes if r.get("status") != "ok"],
    }
    report = {"format": "E6-2-A6-region-mask-audit-v1", "ok": bool(scenes) and not summary["incomplete_scenes"],
              "summary": summary, "scenes": scenes}
    report["eligible"] = (report["ok"] and mask_index is not None and len(scenes) == 75
                          and all(len(set(r.get("target_indices", []))) == 10 for r in scenes))
    if available_policy(manifest):
        report["available_eligible"] = mask_index is not None and available_hs(scenes)
        if report["available_eligible"]:
            report["planned_by_metric"] = hs_denominators(scenes)
    if out_path:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8", newline="\n")
    return report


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


def _flatten_hypersim(r: dict[str, Any]) -> dict[str, Any]:
    out = dict(r)
    for k, v in (r.get("input_alpha") or {}).items():
        out[f"input_alpha_{k}"] = v
    for k, v in (r.get("target_alpha") or {}).items():
        out[f"target_alpha_{k}"] = v
    for k, v in (r.get("gaussian_expansion") or {}).items():
        out[f"g_{k}"] = v
    vc = r.get("visible_contribution") or {}
    for k in ("visible_contrib_frac", "visible_contrib_scale_mean", "front_contrib_frac",
              "in_tol_contrib_frac", "off_plane_contrib_frac", "large_radius_contrib_frac"):
        out[f"vis_{k}"] = vc.get(k)
    regs = vc.get("regions") or {}
    for rn in ("wall", "floor"):
        reg = regs.get(rn) or {}
        out[f"{rn}_contrib_frac"] = reg.get("frac_of_total")
        out[f"{rn}_front_frac"] = reg.get("front_frac")
        out[f"{rn}_large_frac"] = reg.get("large_radius_frac")
        out[f"{rn}_off_plane_frac"] = reg.get("off_plane_frac")
        out[f"{rn}_in_tol_frac"] = reg.get("in_tol_frac")
    for reg in ("wall", "floor"):
        rm = (r.get("depth_region_masks") or {}).get(reg) or {}
        out[f"{reg}_status"] = rm.get("status")
        out[f"{reg}_mae_m"] = rm.get("mae_m")
        out[f"{reg}_p95_m"] = rm.get("p95_m")
        out[f"{reg}_coverage_0.5"] = rm.get("coverage_0.5")
        out[f"{reg}_coverage_0.9"] = rm.get("coverage_0.9")
        out[f"{reg}_pixels"] = rm.get("pixels")
    return out


def evaluate_hypersim_a6(model, label: str, path: Path, cfg, device: torch.device, seed: int,
                         mask_index=None) -> dict[str, Any]:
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
    ed, al, al_in = (_view_planes(x, 10, h, w) for x in (ed, al, al_in))
    Dn = _view_planes(batch["target_depth"].to(device), 10, h, w)
    V = _view_planes(batch["target_depth_valid"].to(device), 10, h, w).bool()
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
        n_valid = int(V.sum().item())
        rec.update({
            "tgt_mae_m": float(err_m[valid_c].abs().mean()) if bool(valid_c.any()) else None,
            "tgt_p95_m": float(torch.quantile(err_m[valid_c].abs(), 0.95)) if bool(valid_c.any()) else None,
            "tgt_cov": float((al > 0.5).float().mean()),
            "tgt_cov_over_valid": (float(valid_c.sum().item()) / n_valid) if n_valid else None,
            "tgt_floater": (float((((err_m.abs() > torch.clamp(0.1 * (Dn / sf), min=0.5)) & valid_c).float().sum()
                                   / valid_c.float().sum().clamp_min(1))) if bool(valid_c.any()) else None),
            "n_target_valid": n_valid, "n_target_covered": int(valid_c.sum().item()),
        })
        rmasks = _load_region_masks_for_targets(path, [int(x) for x in sample["target_indices"]],
                                                cfg, h, w, mask_index)
        rec["depth_region_masks"] = _region_depth_metrics(ed, al, Dn, V, sf, rmasks)
        rec["visible_contribution"] = _visible_contribution_stats(
            g, ed, al, target_c2w, target_fxfy, Dn, V, sf, h, w, metas, region_masks=rmasks)
    rec.update(M145._render_quality(model, g, batch, device))
    return rec


def _ue_side_metrics(ed: torch.Tensor, al: torch.Tensor, Dn: torch.Tensor, V: torch.Tensor,
                     Fmask: torch.Tensor, c2w: torch.Tensor, metas, g, sf: float,
                     h: int, w: int) -> dict[str, Any]:
    """Per-target UE metrics for one model (own coverage + old F + P1-H breakdown)."""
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
        row = {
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
        }
        # P1-H: compositing-weight breakdown on the reliable face mask.
        if hasattr(A4, "visible_contribution_breakdown_from_meta") and n_rel:
            maps, _ = A4.visible_contribution_breakdown_from_meta(
                metas[t], N, gd, Dmask, taumask, (h, w), large_px=LARGE_RADIUS_PX,
                pixel_mask=reliable)
            tot = float(maps["all"].sum().item())
            if tot > 0:
                row.update({
                    "all_weight": tot,
                    "front_share": float(maps["front"].sum() / tot),
                    "in_tol_frac": float(maps["in_tol"].sum() / tot),
                    "off_plane_frac": float(maps["off"].sum() / tot),
                    "large_radius_frac": float(maps["large"].sum() / tot),
                })
            else:
                row.update({"all_weight": 0.0, "front_share": None, "in_tol_frac": None,
                            "off_plane_frac": None, "large_radius_frac": None})
        else:
            row.update({"all_weight": None, "front_share": None, "in_tol_frac": None,
                        "off_plane_frac": None, "large_radius_frac": None})
        per_target.append(row)
    return per_target


def plan_ue_window(path: Path, cfg, seed: int) -> dict:
    """Freeze the first GT-qualified window. Model outputs never enter selection."""
    from functools import lru_cache
    obj = json.loads(path.read_text(encoding="utf-8"))
    frames = obj["frames"]
    h, w = int(cfg.data.resize_h), int(cfg.data.resize_w)
    crop = bool(cfg.data.get("square_crop", True))
    cameras = M144._c2ws_from_frames(frames)
    rejected = []

    @lru_cache(None)
    def reliable_pixels(i):
        fr = frames[i]
        mp = M144._mask_path_for(fr, path.parent, obj, i)
        if mp is None:
            raise M144.SampleRejected(f"UE missing mask {path} frame={i}")
        m = M144.load_mask_to_grid(mp, int(fr["w"]), int(fr["h"]), h, w, crop, erode_px=2)
        if not m.any():
            return 0
        _, valid = M144.load_depth_to_grid(fr, path.parent, h, w, crop, int(cfg.data.depth_erode_px))
        return int((m & valid).sum())

    for attempt in range(128):
        actual_seed = seed + 100 * attempt
        c, _ = M144._pick_window_indices(frames, obj, "ue", 10, 2,
                                         np.random.default_rng(actual_seed), eval_mode=True)
        count = sum(reliable_pixels(i) > 0 for i in c)
        if count < 3:
            rejected.append({"seed": actual_seed, "reliable_inputs": count})
            continue
        pool = [i for i in range(c[0]+1, c[-1]) if i not in c and reliable_pixels(i) > 0]
        if len(pool) < 2:
            rejected.append({"seed": actual_seed, "reliable_targets": len(pool)})
            continue
        score = cameras[pool, :3, 2] @ cameras[c, :3, 2].mean(0)
        if not torch.isfinite(score).all():
            raise ValueError(f"UE invalid camera {path}")
        order = score.argsort(stable=True).tolist()
        t = [pool[order[-1]], pool[order[0]]]
        if len({(path.parent / frames[i]["file_path"]).resolve(strict=True) for i in c+t}) != 12:
            raise ValueError(f"UE duplicate RGB {path}")
        return {"scene_sha256": A4.sha256_file(path), "seed": actual_seed, "rejected": rejected,
                "inputs": c, "targets": t, "reliable_inputs": count,
                "target_pixels": [reliable_pixels(i) for i in t]}
    raise M144.SampleRejected(f"UE no qualified 10+2 window: {path}, rejected={rejected}")


def evaluate_ue_pair_a6(model_ref, model_cur, ref_label: str, cur_label: str,
                        path: Path, cfg, device: torch.device, seed: int,
                        identity: str | None = None, locked_window=None) -> dict[str, Any]:
    """Evaluate A5 (ref) and A6 (cur) on one UE scene with a shared common mask."""
    window = plan_ue_window(path, cfg, seed)
    if locked_window is not None and locked_window != window:
        raise ValueError(f"UE frozen GT window changed: {path}")
    rng = np.random.default_rng(window["seed"])
    meta = {"identity": identity} if identity else None
    sample = M144.load_window_sample(path, "ue", cfg, rng, num_inputs=10, num_targets=2,
                                     load_target_images=False, load_regions=True,
                                     eval_mode=True, meta=meta,
                                     index_override=(window["inputs"], window["targets"]))
    batch = M144.collate_a4(sample)
    h, w = int(model_ref.height), int(model_ref.width)
    Dn = _squeeze_ch(batch["target_depth"][0].to(device))
    V = _squeeze_ch(batch["target_depth_valid"][0].to(device)).bool()
    Fmask = _squeeze_ch(batch["target_face_mask"][0].to(device)).bool()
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
        "window": window,
        "identity": str(sample.get("identity") or identity or "unknown"),
        "labels": [ref_label, cur_label],
        "input_indices": [int(x) for x in sample.get("input_indices", [])],
        "target_indices": [int(x) for x in sample.get("target_indices", [])],
        "per_target": {"ref": out_side["ref"]["per_target"],
                       "cur": out_side["cur"]["per_target"],
                       "common": common_per_target},
    }
    for side in ("ref", "cur"):
        rec[f"{side}_scene"] = {
            k: _mean([t.get(k) for t in out_side[side]["per_target"]])
            for k in ("coverage_0.5", "coverage_0.9", "gap_rate", "mae_mm", "p95_mm",
                      "F_mean", "F_frac_gt_0.05", "F_over_A",
                      "in_tol_frac", "off_plane_frac", "large_radius_frac", "front_share",
                      "all_weight")}
    cp_list = [t.get("common_pixels") for t in common_per_target]
    rec["common_scene"] = {
        "common_pixels": _mean(cp_list),
        "min_common_pixels": (min(float(x) for x in cp_list if _finite(x))
                              if any(_finite(x) for x in cp_list) else None),
        "all_targets_common": all(_finite(x) and float(x) > 0 for x in cp_list),
        "common_frac_of_reliable": _mean([t.get("common_frac_of_reliable") for t in common_per_target]),
        "ref_common_mae": _mean([t["ref"]["common_mae"] for t in common_per_target]),
        "ref_common_p95": _mean([t["ref"]["common_p95"] for t in common_per_target]),
        "cur_common_mae": _mean([t["cur"]["common_mae"] for t in common_per_target]),
        "cur_common_p95": _mean([t["cur"]["common_p95"] for t in common_per_target]),
    }
    return rec


def _cfg_vis_tolerances(cfg: Any, src: str) -> tuple[float, float]:
    """Read training's per-source visibility tolerances so eval uses the same lock."""
    def _val(path: str, default: float) -> float:
        cur = cfg
        for part in path.split("."):
            if cur is None:
                return float(default)
            cur = cur.get(part) if hasattr(cur, "get") else getattr(cur, part, None)
        return float(default if cur is None else cur)
    amap = {}
    try:
        amap = cfg.training.get("a6_visibility_tau_abs_m_by_source", {}) or {}
    except Exception:
        amap = {}
    try:
        rmap = cfg.training.get("a6_visibility_tau_rel_by_source", {}) or {}
    except Exception:
        rmap = {}
    def _mget(m: Any, key: str, default: float) -> float:
        if hasattr(m, "get"):
            v = m.get(key, None)
            if v is not None:
                return float(v)
        return float(default)
    ta = _mget(amap, src, _val("training.a6_visibility_tau_abs_m", 0.01))
    tr = _mget(rmap, src, _val("training.a6_visibility_tau_rel", 0.005))
    return float(ta), float(tr)


def _camera_signature(batch: dict[str, Any], in_idx: list[int], tg_idx: list[int],
                      span: int, window_kind: str, sf: float) -> str:
    """Stable signature for paired-window frame order and camera/intrinsics equality."""
    h = hashlib.sha256()
    h.update(f"window={window_kind}|span={int(span)}|sf={float(sf):.9g}|".encode("utf-8"))
    h.update(("in=" + ",".join(str(int(x)) for x in in_idx) + "|").encode("utf-8"))
    h.update(("tg=" + ",".join(str(int(x)) for x in tg_idx) + "|").encode("utf-8"))
    for k in ("input_c2w", "target_c2w", "input_fxfycxcy", "target_fxfycxcy"):
        x = batch.get(k)
        if torch.is_tensor(x):
            a = x.detach().float().cpu().contiguous().numpy()
            h.update(k.encode("utf-8") + b":" + a.tobytes())
    return h.hexdigest()


def _pick_scannetpp_window(frames: list[dict], rng: np.random.Generator,
                           span_range: tuple[int, int] = SCAN_SHORT_SPAN,
                           n_in: int = 10, n_tgt: int = 10) -> tuple[list[int], list[int], int]:
    """ScanNet++ eval window: contiguous span (converted-frame interval) + 10+10 disjoint."""
    n = len(frames)
    low = min(int(span_range[0]), n - 1)
    high = min(int(span_range[1]), n - 1)
    if high < low:
        raise ValueError(f"scene too short for span {span_range}: n={n}")
    span = int(rng.integers(low, high + 1))
    start = int(rng.integers(0, max(1, n - span)))
    window = list(range(start, start + span + 1))
    good = [i for i in window if frames[i].get("depth_path")]
    if len(good) < n_in + n_tgt:
        raise ValueError(f"ScanNet++ window span={span} has {len(good)} depth frames < {n_in + n_tgt}")
    perm = rng.permutation(len(good))
    ins = sorted(int(good[perm[k]]) for k in range(n_in))
    tgt = sorted(int(good[perm[k]]) for k in range(n_in, n_in + n_tgt))
    return ins, tgt, span


def evaluate_scannetpp_a6(model, label: str, path: Path, cfg, device: torch.device, seed: int,
                          window_kind: str = "short") -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    span_range = SCAN_SHORT_SPAN if window_kind == "short" else SCAN_LONG_SPAN
    in_idx, tg_idx, span = _pick_scannetpp_window(obj.get("frames") or [], rng, span_range)
    sample = M144.load_window_sample(path, "scannetpp", cfg, rng, num_inputs=10, num_targets=10,
                                     load_target_images=True, load_regions=False, eval_mode=True,
                                     index_override=(in_idx, tg_idx))
    batch = M144.collate_a4(sample)
    g, cams = _forward_batch(model, batch, device)
    h, w = int(model.height), int(model.width)
    target_c2w = batch["target_c2w"].to(device)
    target_fxfy = batch["target_fxfycxcy"].to(device)
    ed, al, metas = _alpha_map_for_cams(model, g, target_c2w, target_fxfy, h, w)
    ed_in, al_in, _ = _alpha_map_for_cams(model, g, batch["input_c2w"].to(device),
                                          batch["input_fxfycxcy"].to(device), h, w)
    ed, al, al_in = (_view_planes(x, 10, h, w) for x in (ed, al, al_in))
    Dn = _view_planes(batch["target_depth"].to(device), 10, h, w)
    V = _view_planes(batch["target_depth_valid"].to(device), 10, h, w).bool()
    inp_d = _view_planes(batch["input_depth"].to(device), 10, h, w)
    inp_v = _view_planes(batch["input_depth_valid"].to(device), 10, h, w).bool()
    sf = float(batch["input_depth_scale_f"].reshape(-1)[0].item())
    err_m = (ed - Dn) / max(sf, 1e-12)
    valid_c = V & (al > 0.5)
    n_valid = int(V.sum().item())
    coverage_05 = float((al[V] > 0.5).float().mean()) if n_valid else None
    coverage_09 = float((al[V] > 0.9).float().mean()) if n_valid else None
    vis_abs, vis_rel = _cfg_vis_tolerances(cfg, "scannetpp")
    cam_sig = _camera_signature(batch, in_idx, tg_idx, int(span), window_kind, sf)
    rec: dict[str, Any] = {
        "scene": sample.get("scene_name"), "scene_path": str(path), "source": "scannetpp",
        "label": label, "window_kind": window_kind, "span": int(span),
        "input_indices": [int(x) for x in in_idx], "target_indices": [int(x) for x in tg_idx],
        "camera_signature": cam_sig,
        "visibility_tau_abs_m": vis_abs, "visibility_tau_rel": vis_rel,
        "scale_f": sf,
        "input_alpha": _low_alpha_stats(al_in), "target_alpha": _low_alpha_stats(al),
        "tgt_depth_mae_m": float(err_m[V].abs().mean()) if n_valid else None,
        "tgt_depth_p95_m": float(torch.quantile(err_m[V].abs(), 0.95)) if n_valid else None,
        "tgt_mae_covered_m": float(err_m[valid_c].abs().mean()) if bool(valid_c.any()) else None,
        "tgt_cov": float((al > 0.5).float().mean()),
        "tgt_cov_over_valid": (float(valid_c.sum().item()) / n_valid) if n_valid else None,
        "valid_rate": float(V.float().mean()) if V.numel() else None,
        "coverage_0.5": coverage_05, "coverage_0.9": coverage_09,
        "floater": (float((((err_m.abs() > torch.clamp(0.1 * (Dn / sf), min=0.5)) & valid_c).float().sum()
                           / valid_c.float().sum().clamp_min(1))) if bool(valid_c.any()) else None),
        "n_target_valid": n_valid,
        "gaussian_expansion": _gaussian_expansion(g, target_c2w, target_fxfy, h, w),
    }
    # Input distance (C) in metres (stride-downsampled ray distance, same cells as training).
    stride = int(getattr(model.appearance_expert, "gaussian_stride", 1) or 1)
    gh, gw = h // stride, w // stride
    dist = A4.recover_dist_map(g.xyz, cams.pred_i_c2w, gh, gw)
    dist = _view_planes(dist, 10, gh, gw)
    gt = A4.downsample_cells(inp_d, stride)
    vv = A4.downsample_cells(inp_v, stride)
    ok = vv & torch.isfinite(gt) & (gt > 0) & (gt < 0.95 * float(model.max_dist))
    err_in_m = (dist - gt).abs() / max(sf, 1e-12)
    rec["in_dist_mae_m"] = float(err_in_m[ok].mean()) if bool(ok.any()) else None
    rec["in_dist_p95_m"] = float(torch.quantile(err_in_m[ok], 0.95)) if bool(ok.any()) else None
    rec["in_dist_valid_cells"] = int(ok.sum().item())
    # Bidirectional visible Chamfer on the 10 held-out targets (must exist, no swallowing).
    ch = M156.A5.visible_chamfer_terms(ed, al, Dn, V, cams.pred_t_c2w[0], cams.pred_t_fxfycxcy[0],
                                       float(model.max_dist), 0.05, 24, 0.20, 0.001)
    rec["chamfer_p_to_gt"] = float(ch["pred_to_gt"].detach().item())
    rec["chamfer_gt_to_p"] = float(ch["gt_to_pred"].detach().item())
    rec["chamfer_views"] = int(ch["valid_views"])
    rec["chamfer_gt_points"] = int(ch.get("gt_points", ch.get("valid_points")) or 0)
    rec["chamfer_pred_points"] = int(ch.get("pred_points", ch.get("valid_points")) or 0)
    # Visibility distribution for the held-out targets.
    vis = M156.compute_gt_visibility(
        Dn.unsqueeze(0), V.unsqueeze(0), inp_d.unsqueeze(0), inp_v.unsqueeze(0),
        target_c2w, target_fxfy, batch["input_c2w"].to(device), batch["input_fxfycxcy"].to(device),
        sf, float(model.max_dist), tau_abs_m=vis_abs, tau_rel=vis_rel)
    code = vis["code"]
    rec["vis_multi_frac"] = float((code == 0).float().mean())
    rec["vis_single_frac"] = float((code == 1).float().mean())
    rec["vis_occluded_frac"] = float((code == 2).float().mean())
    rec["vis_unknown_frac"] = float((code >= 3).float().mean())
    rec.update(M145._render_quality(model, g, batch, device))
    rec["visible_contribution"] = _visible_contribution_stats(
        g, ed, al, target_c2w, target_fxfy, Dn, V, sf, h, w, metas)
    # Fail the scene if required geometry is missing (strict accounting catches it).
    bad = [k for k in ("in_dist_mae_m", "tgt_depth_mae_m", "tgt_cov_over_valid",
                       "chamfer_p_to_gt", "chamfer_gt_to_p")
           if not _finite(rec.get(k))]
    if rec["chamfer_views"] <= 0 or rec["chamfer_gt_points"] <= 0:
        bad.append("chamfer_views/points")
    if bad:
        raise RuntimeError(f"ScanNet++ geometry metrics missing: {bad}")
    return rec


def midpoint_intrinsics_704(intr_768: torch.Tensor) -> torch.Tensor:
    """Convert 768-space input intrinsics to the 704x704 midpoint rendering space."""
    return intr_768.float() * (float(HISI_FULL_RES) / float(HISI_INPUT_RES))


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


def _load_roi_json(path: str) -> dict[str, Any]:
    """Load raw ROI specs; view/rect validation happens per crop (P1-J)."""
    if not path:
        return {}
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"ROI JSON 顶层必须为对象: {path}")
    return {str(k): v for k, v in obj.items()}


def _parse_roi_spec(entry: Any) -> dict[str, Any]:
    """ROI entries must carry an explicit view and an in-bounds rectangle."""
    if isinstance(entry, dict):
        if "view" not in entry:
            rect = entry.get("rect")
            return {"status": "missing_view", "rect": rect,
                    "reason": "ROI 缺显式 view；禁止静默取第 0 视角"}
        view = entry.get("view")
        if isinstance(view, bool) or not isinstance(view, (int, np.integer)):
            return {"status": "invalid_view", "view": view,
                    "reason": "ROI view 必须为非负整数"}
        view = int(view)
        if view < 0:
            return {"status": "invalid_view", "view": view,
                    "reason": "ROI view 不能为负"}
        rect = entry.get("rect")
        if rect is None and all(k in entry for k in ("x0", "y0", "x1", "y1")):
            rect = [entry["x0"], entry["y0"], entry["x1"], entry["y1"]]
        if not isinstance(rect, (list, tuple)) or len(rect) != 4:
            return {"status": "invalid_rect", "view": view, "rect": rect}
        try:
            r = [int(x) for x in rect]
        except Exception:
            return {"status": "invalid_rect", "view": view, "rect": rect}
        return {"status": "ok", "view": view, "rect": r}
    if isinstance(entry, (list, tuple)) and len(entry) == 4:
        return {"status": "missing_view", "rect": [int(x) for x in entry],
                "reason": "旧式 [x0,y0,x1,y1] 缺 view；请显式提供 {view, rect}"}
    return {"status": "invalid_roi_spec", "rect": entry}


def _view_item(x: torch.Tensor, view: int) -> torch.Tensor | None:
    """Select a view from (1,V,C,H,W), (V,C,H,W) RGB or (V,H,W) alpha."""
    if not torch.is_tensor(x) or x.ndim < 3:
        return None
    y = x[0] if (x.ndim == 5 and x.shape[0] == 1) else x
    if y.ndim == 4:  # V,C,H,W
        if view < 0 or view >= y.shape[0]:
            return None
        return y[view]
    if y.ndim == 3:  # V,H,W
        if view < 0 or view >= y.shape[0]:
            return None
        return y[view]
    return None


def _save_rgb(path: Path, arr: torch.Tensor) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((arr.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(path)


def _read_blind_key(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"format": "E6-2-A6-blind-key-v1", "crops": {}}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"format": "E6-2-A6-blind-key-v1", "crops": {}}
    if isinstance(obj, dict) and isinstance(obj.get("crops"), dict):
        return obj
    if isinstance(obj, dict):
        return {"format": "E6-2-A6-blind-key-v1", "crops": obj}
    return {"format": "E6-2-A6-blind-key-v1", "crops": {}}


def _merge_blind_entries(save_dir: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-model crop mappings into one durable blind_key.json."""
    path = save_dir / "blind_key.json"
    obj = _read_blind_key(path)
    crops = obj.setdefault("crops", {})
    for ent in entries:
        key = str(ent.get("key") or ent.get("tag"))
        crops[key] = {k: v for k, v in ent.items() if k != "key"}
    _write_json(path, obj)
    return obj


def _blind_key_issues(path: Path, labels: list[str]) -> list[str]:
    """Verify every model has traceable crops for the fixed Hisilicon ROIs."""
    issues: list[str] = []
    if not path.is_file():
        return [f"hisilicon: 缺盲评映射 {path}"]
    try:
        obj = _read_blind_key(path)
    except Exception as exc:
        return [f"hisilicon: 盲评映射不可读: {exc}"]
    crops = obj.get("crops") or {}
    entries = [v for v in crops.values() if isinstance(v, dict)]
    required_c25 = list(CASE25_REQUIRED)
    for lab in labels:
        for name in required_c25:
            hit = [e for e in entries if e.get("label") == lab and e.get("case_id") == 25
                   and e.get("roi") == name]
            if not hit:
                issues.append(f"hisilicon {lab}: 盲评映射缺 case25 {name}")
                continue
            e = hit[0]
            if e.get("view") != 0 or list(e.get("rect") or []) != list(CASE25_RECTS[name]):
                issues.append(f"hisilicon {lab}: case25 {name} 盲评视角/框不符")
            for k in ("pred", "gt"):
                if not e.get(k) or not (path.parent / str(e[k])).is_file():
                    issues.append(f"hisilicon {lab}: case25 {name} 盲评 {k} 文件缺失")
        c11 = [e for e in entries if e.get("label") == lab and e.get("case_id") == 11]
        c11_names = {str(e.get("roi")) for e in c11}
        if not {"left", "right"}.issubset(c11_names) and len(c11_names) < 2:
            issues.append(f"hisilicon {lab}: 盲评映射 case11 双手不足两个")
        near = [e for e in entries if e.get("label") == lab and e.get("case_id") == 16
                and e.get("roi") in ("near", "near_hand", "hand")]
        if not near:
            issues.append(f"hisilicon {lab}: 盲评映射缺 case16 近手 ROI")
        for e in entries:
            if e.get("label") != lab:
                continue
            for k in ("pred", "gt"):
                if not e.get(k) or not (path.parent / str(e[k])).is_file():
                    issues.append(f"hisilicon {lab}: 盲评条目 {e.get('key', e.get('tag'))} 缺 {k} 文件")
    return list(dict.fromkeys(issues))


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
    blind_entries: list[dict[str, Any]] = []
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
        # Input-view alpha is distinct from rendered target alpha; input K is
        # in 768 space while the 704 output render uses the scaled intrinsics.
        in_k704 = batch["input_fxfycxcy"].to(device) * (float(HISI_FULL_RES) / float(HISI_INPUT_RES))
        _, al_in, _ = _alpha_map_for_cams(model, g, batch["input_c2w"].to(device),
                                          in_k704, HISI_FULL_RES, HISI_FULL_RES)
        # 8-bit aligned PSNR/LPIPS for BOTH sides (P1-J).
        r8 = _to_u8(r[0])
        gt8 = _to_u8(gt_img)
        psnr_grp = M145._psnr_group(r8, gt8)
        psnr_va = M145._psnr_viewavg(r8, gt8)
        lp = None if os.environ.get("A6_EVAL_NO_LPIPS", "0") == "1" else M145.scaled_lpips(gt8, r8, device)
        rec = {
            "scene": task["scene"], "case_id": cid, "task": task["task"], "label": label,
            "input_indices": list(task["in_idx"]), "target_indices": list(task["out_idx"]),
            "target_view_count": int(gt_img.shape[0]),
            "self_psnr": psnr_va, "self_psnr_group": psnr_grp, "self_lpips": lp,
            "quantization": "uint8_round",
            "input_alpha": _low_alpha_stats(al_in), "alpha": _low_alpha_stats(al),
        }
        mid_c, mid_i = _midpoint_cameras(batch["input_c2w"][0], batch["input_fxfycxcy"][0])
        mid_i_704 = midpoint_intrinsics_704(mid_i)
        _, al_mid, _ = _alpha_map_for_cams(model, g, mid_c[None].to(device), mid_i_704[None].to(device),
                                           HISI_FULL_RES, HISI_FULL_RES)
        rec["midpoint_alpha"] = _low_alpha_stats(al_mid)
        rec["n_inputs"] = int(len(task["in_idx"]))
        rec["n_midpoints"] = int(al_mid.shape[0])
        if cid == 25:
            # Fixed case25 boxes are locked; external ROI overrides are ignored.
            pred0, gt0, a0 = _view_item(r, 0), _view_item(gt_img, 0), _view_item(al, 0)
            rec["case25_crops"] = {}
            for name in CASE25_REQUIRED:
                crop = _crop_metrics(pred0, gt0, CASE25_RECTS[name], a0)
                crop["roi"] = name
                crop["view"] = 0
                if save_dir is not None and crop.get("status") == "ok":
                    tag = hashlib_code(label, cid, name, 777)
                    x0, y0, x1, y1 = CASE25_RECTS[name]
                    pred_rel = f"blind/{cid}_{name}_{tag}_pred.png"
                    gt_rel = f"blind/{cid}_{name}_{tag}_gt.png"
                    _save_rgb(save_dir / pred_rel, pred0[:, y0:y1, x0:x1])
                    _save_rgb(save_dir / gt_rel, gt0[:, y0:y1, x0:x1])
                    crop["blind_tag"] = tag
                    blind_entries.append({
                        "key": f"{cid}_{name}_{tag}", "tag": tag, "label": label,
                        "case_id": cid, "roi": name, "view": 0,
                        "rect": list(CASE25_RECTS[name]), "pred": pred_rel, "gt": gt_rel})
                rec["case25_crops"][name] = crop
            case25 = {"scene": task["scene"], "case_id": 25, "label": label,
                      "input_alpha": rec["input_alpha"], "midpoint_alpha": rec["midpoint_alpha"],
                      "crops": rec["case25_crops"], "n_inputs": rec["n_inputs"],
                      "n_midpoints": rec["n_midpoints"], "target_view_count": rec["target_view_count"]}
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                _save_rgb(save_dir / f"case25_{label}_gt0.png", gt0)
                _save_rgb(save_dir / f"case25_{label}_pred0.png", pred0)
        if cid in (11, 16):
            key = f"case{cid}"
            raw_rois = roi_map.get(key, {})
            if isinstance(raw_rois, dict) and raw_rois:
                rec["hand_rois"] = {}
                for name, spec_raw in raw_rois.items():
                    spec = _parse_roi_spec(spec_raw)
                    if spec.get("status") != "ok":
                        rec["hand_rois"][str(name)] = {**spec, "roi": str(name)}
                        continue
                    view = int(spec["view"])
                    rect = tuple(int(x) for x in spec["rect"])
                    pred_v = _view_item(r, view)
                    gt_v = _view_item(gt_img, view)
                    a_v = _view_item(al, view)
                    if pred_v is None or gt_v is None or a_v is None:
                        rec["hand_rois"][str(name)] = {
                            "status": "invalid_view", "roi": str(name), "view": view,
                            "rect": list(rect), "target_view_count": rec["target_view_count"]}
                        continue
                    crop = _crop_metrics(pred_v, gt_v, rect, a_v)
                    crop["roi"] = str(name)
                    crop["view"] = view
                    if save_dir is not None and crop.get("status") == "ok":
                        tag = hashlib_code(label, cid, str(name), 777)
                        x0, y0, x1, y1 = rect
                        pred_rel = f"blind/{cid}_{name}_{tag}_pred.png"
                        gt_rel = f"blind/{cid}_{name}_{tag}_gt.png"
                        _save_rgb(save_dir / pred_rel, pred_v[:, y0:y1, x0:x1])
                        _save_rgb(save_dir / gt_rel, gt_v[:, y0:y1, x0:x1])
                        crop["blind_tag"] = tag
                        blind_entries.append({
                            "key": f"{cid}_{name}_{tag}", "tag": tag, "label": label,
                            "case_id": cid, "roi": str(name), "view": view,
                            "rect": list(rect), "pred": pred_rel, "gt": gt_rel})
                    rec["hand_rois"][str(name)] = crop
            else:
                rec["hand_rois"] = {"status": "missing_rectangles",
                                    "reason": f"未提供 {key} 固定手部 ROI JSON"}
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                _save_rgb(save_dir / f"{task['scene']}_{label}_pred0.png", _view_item(r, 0))
        rows.append(rec)
        log(f"  [{ti}/{len(tasks)}] {task['scene']} (id={cid}) {label} self_psnr={psnr_grp:.3f} lpips={lp}")
    if save_dir is not None and blind_entries:
        _merge_blind_entries(save_dir, blind_entries)
    return {"label": label, "rows": rows, "case25": case25}


def hashlib_code(label: str, cid: int, roi: str, seed: int) -> str:
    import hashlib
    return hashlib.sha1(f"{label}|{cid}|{roi}|{seed}".encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Evaluation aggregation helpers
# ---------------------------------------------------------------------------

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


def _hisi_requested_ids(hisi_cases: str) -> set[int]:
    if not str(hisi_cases or "").strip():
        return set(range(1, 35))
    out: set[int] = set()
    for tok in str(hisi_cases).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.lower().startswith("case"):
            tok = tok[4:]
        out.add(int(tok))
    return out


def _expected_hisi_ids(hisi_cases: str) -> set[int]:
    """Full Hisilicon acceptance is always the frozen 1..34 corpus (P1-J)."""
    return set(range(1, 35))


def _hisi_row_issues(r: dict[str, Any], lab: str) -> list[str]:
    issues: list[str] = []
    cid = r.get("case_id")
    if cid is None:
        issues.append(f"hisilicon {lab} {r.get('scene')}: case_id 缺失")
        return issues
    cid = int(cid)
    tag = f"hisilicon {lab} {r.get('scene')}"
    if int(r.get("n_inputs", -1)) != 10:
        issues.append(f"{tag}: n_inputs={r.get('n_inputs')} != 10")
    if int(r.get("n_midpoints", -1)) != 9:
        issues.append(f"{tag}: n_midpoints={r.get('n_midpoints')} != 9")
    ins = r.get("input_indices")
    if not isinstance(ins, list) or len(ins) != 10 or len(set(ins)) != 10:
        issues.append(f"{tag}: input_indices 必须为 10 个不重复帧")
    for m in HISI_METRICS:
        if not _finite(r.get(m)):
            issues.append(f"{tag}: {m} 缺失/非有限")
    tvc = r.get("target_view_count")
    if isinstance(tvc, bool) or not isinstance(tvc, int) or tvc != 10:
        issues.append(f"{tag}: target_view_count={tvc!r} != 10")
    tgs = r.get("target_indices")
    if not isinstance(tgs, list) or len(tgs) != 10 or len(set(tgs)) != 10:
        issues.append(f"{tag}: target_indices 必须为 10 个不重复帧")
    if cid == 25:
        crops = r.get("case25_crops") or {}
        for name in CASE25_REQUIRED:
            c = crops.get(name) or {}
            if c.get("status") != "ok":
                issues.append(f"hisilicon {lab}: case25 ROI {name} 缺失/未命中")
                continue
            if c.get("view") != 0:
                issues.append(f"hisilicon {lab}: case25 ROI {name} 视角不是固定 0")
            if list(c.get("rect") or []) != list(CASE25_RECTS[name]):
                issues.append(f"hisilicon {lab}: case25 ROI {name} 矩形不等于固定框")
    if cid in (11, 16):
        hr = r.get("hand_rois") or {}
        if not isinstance(hr, dict):
            issues.append(f"hisilicon {lab}: case{cid} 手部 ROI 结构非法")
        else:
            for nm, v in hr.items():
                if not isinstance(v, dict) or v.get("status") != "ok":
                    issues.append(f"hisilicon {lab}: case{cid} ROI {nm} 无效/缺失")
                    continue
                vw = v.get("view")
                if isinstance(vw, bool) or not isinstance(vw, int) or vw < 0:
                    issues.append(f"hisilicon {lab}: case{cid} ROI {nm} 缺显式合法 view")
                elif isinstance(tvc, int) and vw >= tvc:
                    issues.append(f"hisilicon {lab}: case{cid} ROI {nm} view={vw} 越界")
                rect = v.get("rect")
                if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                    issues.append(f"hisilicon {lab}: case{cid} ROI {nm} rect 缺失")
            if cid == 11:
                valid_names = [str(nm) for nm, v in hr.items()
                               if isinstance(v, dict) and v.get("status") == "ok"]
                if {"left", "right"}.issubset(set(valid_names)):
                    pass
                elif len(valid_names) < 2:
                    issues.append(
                        f"hisilicon {lab}: case11 双手 ROI 不足两个（建议 left/right，实得 {valid_names}）")
            else:
                if not any(isinstance(hr.get(nm), dict) and hr[nm].get("status") == "ok"
                           for nm in ("near", "near_hand", "hand")):
                    issues.append(f"hisilicon {lab}: case16 近手 ROI 缺失（需 near/near_hand）")
    return issues


def validate_hisilicon_rows(rows_by_label: dict[str, list[dict]], labels: list[str],
                            hisi_cases: str) -> list[str]:
    """Required Hisilicon gates (P1-J): exact 34 IDs, 10/9, all alpha/LPIPS, fixed ROIs."""
    issues: list[str] = []
    expected = _expected_hisi_ids(hisi_cases)
    for lab in labels:
        rows = rows_by_label.get(lab, [])
        ids = [int(r["case_id"]) for r in rows if r.get("case_id") is not None]
        if len(ids) != len(set(ids)):
            issues.append(f"hisilicon {lab}: case_id 重复")
        got = set(ids)
        if got != expected:
            miss = sorted(expected - got)
            extra = sorted(got - expected)
            issues.append(f"hisilicon {lab}: 唯一 case id={len(got)}，应为 {len(expected)}"
                          + (f" 缺={miss[:8]}" if miss else "")
                          + (f" 多={extra[:8]}" if extra else ""))
        for r in rows:
            issues.extend(_hisi_row_issues(r, lab))
    return list(dict.fromkeys(issues))


def _write_summary(out: Path, summary: dict[str, Any]) -> None:
    lines = ["# E6-2-A6 evaluation summary", "",
             f"- status: {summary.get('status')}",
             f"- split: {summary.get('split')}  reference_label: {summary.get('reference_label')}",
             f"- background: {summary.get('background')}  metrics_weighted: False  quantization: uint8",
             f"- issues: {len(summary.get('issues') or [])}", ""]
    for dom, ent in summary.get("domains", {}).items():
        acc = ent.get("accounting") or {}
        lines.append(f"## {dom}")
        lines.append(f"- status={ent.get('status')} planned={acc.get('planned')} "
                     f"common_paired={acc.get('n_common_paired')} "
                     f"failure_reasons={acc.get('failure_reasons')}")
        if ent.get("status") == "not_enabled":
            lines.append(f"- reason: {ent.get('reason')}")
        if ent.get("validation_issues"):
            lines.append(f"- validation_issues: {ent['validation_issues'][:5]}")
        tables = [(None, ent.get("labels") or {})]
        if "clean_49" in ent:
            tables = [("原 50 例（含异常位姿）", ent["labels"]),
                      ("正常 49 例", ent["clean_49"]["labels"])]
        for title, labels in tables:
            if not labels:
                continue
            if title:
                lines.append(f"\n### {title}")
            keys = list(next(iter(labels.values())).keys())
            lines.append("")
            lines.append("| metric | " + " | ".join(labels.keys()) + " |")
            lines.append("|---|" + "---|" * len(labels))
            for k in keys:
                count = ent.get("gt_denominators", {}).get(k)
                name = f"{k} (n={count})" if count is not None else k
                lines.append("| " + name + " | " + " | ".join(
                    "None" if labels[l].get(k) is None else f"{labels[l].get(k):.4f}" for l in labels) + " |")
        if acc.get("worst3"):
            lines.append("")
            lines.append("worst3_failures: " + json.dumps(acc["worst3"], ensure_ascii=False))
        if acc.get("worst3_metrics"):
            lines.append("worst3_metrics: " + json.dumps(acc["worst3_metrics"], ensure_ascii=False)[:1500])
        lines.append("")
    md = "\n".join(lines) + "\n"
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(md, encoding="utf-8")
    os.replace(tmp, out)


def _get_identity(ue_id_map: Any, path: Path) -> str | None:
    if isinstance(ue_id_map, dict):
        ent = ue_id_map.get(str(path)) or ue_id_map.get(str(Path(path).resolve()))
        if isinstance(ent, str):
            return ent
        if isinstance(ent, dict):
            return ent.get("identity")
    return None


def _norm_scene_path(p: Any) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(p))))


def _manifest_norm_list(manifest: dict, key: str) -> list[str]:
    ent = manifest.get(key)
    if isinstance(ent, list):
        return [_norm_scene_path(x) for x in ent]
    if isinstance(ent, str) and ent:
        if os.path.isfile(ent):
            return [_norm_scene_path(x) for x in _read_paths(ent)]
    return []


def _plan_scale_gate(paths: list[Path], expected: int, label: str, limit: int,
                     required_note: str) -> tuple[dict[str, Any], list[str], list[str]]:
    """Validate a full evaluation plan; a diagnostic subset may not pass strict."""
    issues: list[str] = []
    blockers: list[str] = []
    norms = [_norm_scene_path(p) for p in paths]
    if not norms:
        blockers.append(f"{label}: 场景清单为空")
        return {"scope": "missing", "n_unique": 0}, issues, blockers
    if len(set(norms)) != len(norms):
        blockers.append(f"{label}: 清单含重复场景（{len(norms)} -> {len(set(norms))}）")
    missing = [str(p) for p, n in zip(paths, norms) if not Path(n).is_file()]
    if missing:
        blockers.append(f"{label}: {len(missing)} 个场景文件不存在，例如 {missing[:2]}")
    full = (not limit and len(norms) == expected and len(set(norms)) == expected and not missing)
    scope = "full" if full else "subset"
    if not full:
        issues.append(f"{label}: diagnostic subset {len(norms)}/{expected} 单元，{required_note}；"
                      "不得作为完整验收")
    return {"scope": scope, "n_planned_list": len(norms), "n_unique": len(set(norms)),
            "expected": int(expected)}, issues, blockers


DOMAIN_FULL_COUNTS = {"hypersim": 75, "wildrgbd_original": 30,
                       "dl3dv": 24, "scannetpp": 50}


def _validate_generic_plan(manifest: dict, dom: str, split: str, paths: list[Path],
                           limit: int) -> tuple[dict[str, Any], list[str], list[str]]:
    """P1-G: frozen full-domain plan (HS 75, Wild 30, DL dev/test 24)."""
    expected = DOMAIN_FULL_COUNTS[dom]
    label = f"{dom}_{split}" if dom == "dl3dv" else dom
    plan, issues, blockers = _plan_scale_gate(
        paths, expected, label, limit,
        f"完整门禁需要 {expected} 个唯一场景")
    norms = {_norm_scene_path(p) for p in paths}
    pools = manifest.get("source_scene_lists") or {}
    train_key = "dl3dv" if dom == "dl3dv" else ("hypersim" if dom == "hypersim" else "wildrgbd")
    train = {_norm_scene_path(x) for x in (pools.get(train_key) or [])}
    if norms & train:
        blockers.append(f"{label}: 与训练池重叠 {len(norms & train)} 例")
    if dom == "dl3dv":
        other_key = "dl3dv_dev" if split == "test" else "dl3dv_test"
        other = {_norm_scene_path(x) for x in _manifest_val_paths(manifest, other_key)}
        if not other:
            ex = manifest.get("excluded_scene_lists") or {}
            other = {_norm_scene_path(x) for x in (ex.get(other_key) or [])}
        if norms & other:
            blockers.append(f"{label}: 与 {other_key} 重叠 {len(norms & other)} 例")
        plan["n_train_overlap"] = len(norms & train)
        plan["n_other_split_overlap"] = len(norms & other)
    elif dom == "wildrgbd_original":
        cats = ("cake", "cellphone", "razor")
        by_cat = Counter()
        bad = []
        for p in paths:
            cat = Path(p).parent.parent.name.lower()
            if cat not in cats:
                bad.append(str(p))
            else:
                by_cat[cat] += 1
        if bad:
            blockers.append(f"{label}: 非三类 Wild 路径 {bad[:2]}")
        expected_cat = {c: 10 for c in cats}
        if len(paths) == expected and not limit and dict(by_cat) != expected_cat:
            issues.append(f"{label}: 类别分布 {dict(by_cat)} != {expected_cat}")
        plan["by_category"] = dict(by_cat)
        plan["n_train_overlap"] = len(norms & train)
    else:
        plan["n_train_overlap"] = len(norms & train)
    return plan, issues, blockers


def _validate_ue_plan(manifest: dict, split: str, paths: list[Path],
                      limit: int) -> tuple[dict[str, Any], list[str], list[str]]:
    """P1-G: UE dev=9/3 identities, final test=34/5 identities."""
    expected = 9 if split == "dev" else 34
    expected_ids = 3 if split == "dev" else 5
    key = "ue_dev" if split == "dev" else "ue_test"
    plan, issues, blockers = _plan_scale_gate(
        paths, expected, key, limit, f"完整 UE {split} 需要 {expected} 个场景")
    id_map = manifest.get("ue_identity") or (manifest.get("scene_meta") or {})
    ids = []
    missing = []
    for p in paths:
        ident = _get_identity(id_map, Path(p))
        if not ident:
            missing.append(str(p))
        else:
            ids.append(str(ident))
    if missing:
        blockers.append(f"{key}: {len(missing)} 个场景缺身份，例如 {missing[:2]}")
    seen_ids = set(ids)
    if len(seen_ids) != expected_ids:
        blockers.append(f"{key}: 唯一身份={len(seen_ids)}，应为 {expected_ids}")
    pools = manifest.get("source_scene_lists") or {}
    train_ids = {str(_get_identity(id_map, Path(x))) for x in (pools.get("ue") or [])}
    other_split = "test" if split == "dev" else "dev"
    other_key = "ue_test" if split == "dev" else "ue_dev"
    other_paths = _manifest_val_paths(manifest, other_key)
    other_ids = {str(_get_identity(id_map, Path(x))) for x in other_paths}
    if seen_ids & train_ids:
        blockers.append(f"{key}: 与 UE train 身份重叠 {sorted(seen_ids & train_ids)[:3]}")
    if seen_ids & other_ids:
        blockers.append(f"{key}: 与 UE {other_split} 身份重叠 {sorted(seen_ids & other_ids)[:3]}")
    plan.update({"n_identities": len(seen_ids), "expected_identities": expected_ids,
                 "identities": sorted(seen_ids)})
    return plan, issues, blockers


def _validate_scannetpp_plan(manifest: dict, paths: list[Path], limit: int) -> tuple[dict[str, Any], list[str], list[str]]:
    from a6_data import scan_pose_stats
    plan, issues, blockers = _plan_scale_gate(paths, 50, "scannetpp", limit,
                                               "完整门禁需要 50 个唯一 val × short/long = 100 单元")
    norm_paths = {_norm_scene_path(p) for p in paths}
    pools = manifest.get("source_scene_lists") or {}
    train = {_norm_scene_path(x) for x in (pools.get("scannetpp") or [])}
    excl = (manifest.get("excluded_scene_lists") or {})
    test = {_norm_scene_path(x) for x in (excl.get("scannetpp_test") or [])}
    if not test:
        issues.append("scannetpp: excluded_scene_lists.scannetpp_test 缺失/为空，无法证明 RGB-only test 隔离")
    leak_test = sorted(norm_paths & test)
    leak_train = sorted(norm_paths & train)
    if leak_test:
        blockers.append(f"scannetpp: val 与 RGB-only test 重叠 {len(leak_test)} 例")
    if leak_train:
        blockers.append(f"scannetpp: val 与 train 重叠 {len(leak_train)} 例")
    if test and len(test) != 50:
        issues.append(f"scannetpp: test 隔离清单为 {len(test)} 例（期望 50）")
    plan["pose_review"] = {}
    for path in paths:
        try:
            pose = scan_pose_stats(json.loads(path.read_text())["frames"])
            if pose["review_required"]:
                plan["pose_review"][str(path)] = pose
        except Exception as exc:
            plan["pose_review"][str(path)] = {"error": str(exc)}
    diagnostic = manifest.get("scan_diagnostic") if available_policy(manifest) else None
    if diagnostic:
        p = Path(diagnostic[0])
        review = plan["pose_review"].get(str(p), {})
        if (diagnostic == [str(p)] and len(plan["pose_review"]) == 1 and review.get("review_required")
                and A4.sha256_file(p) == manifest["scan_sha256"].get(str(p))
                and json.loads(p.read_text())["scene_name"] == "d755b3d9d8"):
            plan["diagnostic_only"] = str(p)
        else:
            issues.append("scannetpp: diagnostic scene or pose changed")
    if plan["pose_review"] and not plan.get("diagnostic_only"):
        issues.append(f"scannetpp: {len(plan['pose_review'])} trajectories require pose review")
    plan.update({"n_train_overlap": len(leak_train), "n_test_overlap": len(leak_test),
                 "n_test_isolation": len(test)})
    return plan, issues, blockers


def _validate_dl3dv_test_plan(manifest: dict, paths: list[Path], limit: int) -> tuple[dict[str, Any], list[str], list[str]]:
    plan, issues, blockers = _plan_scale_gate(paths, 24, "dl3dv_test", limit,
                                               "完整 DL3DV test 门禁需要 24 个唯一场景")
    norm_paths = {_norm_scene_path(p) for p in paths}
    pools = manifest.get("source_scene_lists") or {}
    train = {_norm_scene_path(x) for x in (pools.get("dl3dv") or [])}
    dev_paths = _manifest_val_paths(manifest, "dl3dv_dev")
    dev = {_norm_scene_path(x) for x in dev_paths}
    leak_train = sorted(norm_paths & train)
    leak_dev = sorted(norm_paths & dev)
    if leak_train:
        blockers.append(f"dl3dv_test: 与训练池重叠 {len(leak_train)} 例")
    if leak_dev:
        blockers.append(f"dl3dv_test: 与 dev 重叠 {len(leak_dev)} 例")
    plan.update({"n_train_overlap": len(leak_train), "n_dev_overlap": len(leak_dev)})
    return plan, issues, blockers


def _missing_required(r: dict[str, Any], required: list[str]) -> list[str]:
    return [m for m in required if not _finite(r.get(m))]


def main(*, expanded_wild=None) -> int:
    ap = argparse.ArgumentParser(description="E6-2-A6 specialized evaluation (raw metrics)")
    ap.add_argument("--repo", default="")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hs-mask-index", type=Path, help="162 导出的 hs_masks.json，逐帧核对绑定与摘要")
    ap.add_argument("--prepare-ue-windows", action="store_true", help="仅按 GT 预先冻结 UE 全部评测窗")
    ap.add_argument("--ue-windows", type=Path, help="重放并核对已冻结的 UE 评测窗")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", action="append", default=[], help="LABEL=PATH，可重复；第一个为参照")
    ap.add_argument("--audit-region-masks", action="store_true",
                    help="仅审计 Hypersim 墙地掩码并写 region_mask_audit.json，不需要模型")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--domains", default="ue,hypersim,dl3dv,wildrgbd_original,scannetpp")
    ap.add_argument("--hisi-root", default="")
    ap.add_argument("--hisi-cases", default="")
    ap.add_argument("--roi-json", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-visuals", action="store_true")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    manifest_path, out = Path(a.manifest).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    available = available_policy(manifest)
    mask_index = None
    if a.hs_mask_index:
        mask_index = json.loads(a.hs_mask_index.read_text(encoding="utf8"))
        scenes = _manifest_val_paths(manifest, "hypersim_val")
        names = {str(p.resolve()) for p in scenes}
        if (len(scenes) != 75 or len(names) != 75
                or list(mask_index["scenes"]) != [str(p.resolve()) for p in scenes]):
            raise ValueError("HS mask index must cover the same 75 unique validation scenes")
    if a.audit_region_masks:
        rep = audit_region_masks(manifest, out / "region_mask_audit.json", mask_index=mask_index)
        print(f"🔍 [A6 mask audit] scenes={rep['summary']['n_scenes']} "
              f"wall_complete={rep['summary']['complete_wall']} "
              f"floor_complete={rep['summary']['complete_floor']} ok={rep['ok']}", flush=True)
        scope = "eligible" if mask_index is not None or rep["summary"]["n_scenes"] == 75 else "ok"
        if available:
            scope = "available_eligible"
            print(f"A6 available_eligible={rep[scope]} (original 75/75 eligible={rep['eligible']})")
        return 0 if rep[scope] else 2
    if not a.repo or not a.cfg or (not a.ckpt and not a.prepare_ue_windows):
        raise SystemExit("❌ 正常评测需要 --repo --cfg --ckpt；仅审计可用 --audit-region-masks")
    repo, cfg_path = Path(a.repo).resolve(), Path(a.cfg).resolve()
    if a.ue_windows:
        a.ue_windows = a.ue_windows.resolve(strict=True)
    M144._ensure_imports(repo)
    cfg = _load_cfg(cfg_path)
    ue_windows = {}
    if a.prepare_ue_windows or a.ue_windows:
        if a.limit or (a.prepare_ue_windows and a.ue_windows):
            raise ValueError("UE window lock requires one mode and the complete split")
        paths = _manifest_val_paths(manifest, "ue_" + a.split)
        _, issues, blockers = _validate_ue_plan(manifest, a.split, paths, 0)
        if issues or blockers:
            raise ValueError(issues + blockers)
        if a.prepare_ue_windows:
            ue_windows = {str(p): plan_ue_window(p, cfg, 10777+i) for i, p in enumerate(paths)}
            _write_json(out / "ue_windows.json", ue_windows)
            return 0
        ue_windows = json.loads(a.ue_windows.read_text(encoding="utf-8"))
        if set(ue_windows) != set(map(str, paths)) or not all(isinstance(x, dict) for x in ue_windows.values()):
            raise ValueError("UE window lock mismatch")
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
    # Only the A7 wrapper supplies a checked, fixed-window extension.
    expanded = "wildrgbd_expanded"
    if expanded_wild is not None and "wildrgbd_original" in domains and expanded not in domains:
        domains.append(expanded)
    roi_map = _load_roi_json(a.roi_json)
    if a.hisi_root and "hisilicon" not in domains:
        domains.append("hisilicon")
    t0 = time.time()
    summary: dict[str, Any] = {
        "format": "E6-2-A6-eval-v3", "status": "running", "metrics_weighted": False,
        "background": "white", "quantization": "uint8_round", "split": a.split,
        "reference_label": ref_label,
        "hs_mask_index_sha256": A4.sha256_file(a.hs_mask_index) if a.hs_mask_index else None,
        "ue_windows_sha256": A4.sha256_file(a.ue_windows) if a.ue_windows else None,
        "ckpts": {l: {"path": str(p), "sha256": A4.sha256_file(p)} for l, p in ckpts.items()},
        "manifest": str(manifest_path), "manifest_sha256": A4.sha256_file(manifest_path),
        "domains": {}, "issues": [],
    }
    issues: list[str] = []
    seed_base = 777

    def load_model(lab: str):
        return M145.load_ckpt_model(lab, ckpts[lab], cfg, Model, device)

    for dom in domains:
        if dom == expanded and expanded_wild is None:
            summary["domains"][dom] = {
                "status": "not_enabled",
                "reason": "A6 仅使用 cake/cellphone/razor 原始 30 例验证；全量扩展验证集未启用，禁止复制原 30 例冒充"}
            continue

        if dom == "ue":
            key = "ue_dev" if a.split == "dev" else "ue_test"
            raw_paths = _manifest_val_paths(manifest, key)
            if not raw_paths:
                summary["domains"][dom] = {"status": "missing", "reason": f"{key} 验证清单为空"}
                issues.append(f"ue: {key} 清单为空")
                continue
            plan_meta, plan_issues, blockers = _validate_ue_plan(manifest, a.split, raw_paths, a.limit)
            if blockers:
                summary["domains"][dom] = {"status": "blocked", "reason": "; ".join(blockers),
                                           "plan": plan_meta, "validation_issues": blockers}
                issues.extend(blockers)
                continue
            issues.extend(plan_issues)
            paths = raw_paths[:a.limit] if a.limit else raw_paths
            if len(labels) < 2:
                acc = _accounting(len(paths), {l: set() for l in labels}, [], ref_label, labels)
                summary["domains"][dom] = {
                    "status": "missing_reference", "planned": len(paths), "accounting": acc,
                    "reason": "UE 配对至少需要 2 个 --ckpt（参照 + 候选）；缺参照不得通过"}
                issues.append("ue: 缺参照模型（至少需要 2 个 --ckpt）")
                continue
            ue_id_map = manifest.get("ue_identity") or (manifest.get("scene_meta") or {})
            ref_model, _ = load_model(ref_label)
            ok_keys = {lab: set() for lab in labels}
            failures: list[dict] = []
            rows_by_label: dict[str, list[dict]] = {lab: [] for lab in labels}
            ref_rows_for: dict[str, list[dict]] = {}
            for lab in labels[1:]:
                cur_model, _ = load_model(lab)
                ref_rows_for[lab] = []
                for si, path in enumerate(paths):
                    ident = _get_identity(ue_id_map, path)
                    try:
                        rec = evaluate_ue_pair_a6(ref_model, cur_model, ref_label, lab, path, cfg,
                                                  device, seed_base + 10000 + si, identity=ident,
                                                  **({"locked_window": ue_windows[str(path)]} if ue_windows else {}))
                        (out / "per_scene" / "ue").mkdir(parents=True, exist_ok=True)
                        common = rec.get("common_scene") or {}
                        cp = common.get("common_pixels")
                        mcp = common.get("min_common_pixels")
                        if (not _finite(cp) or float(cp) <= 0
                                or (mcp is not None and (not _finite(mcp) or float(mcp) <= 0))
                                or common.get("all_targets_common") is False):
                            raise RuntimeError(f"UE common mask empty (common_pixels={cp!r}, min={mcp!r})")
                        cur_row = {"scene": rec["scene"], "identity": rec["identity"], **rec["cur_scene"],
                                   "common_mae": common.get("cur_common_mae"),
                                   "common_p95": common.get("cur_common_p95"),
                                   "common_pixels": common.get("common_pixels"),
                                   "common_frac": common.get("common_frac_of_reliable")}
                        ref_row = {"scene": rec["scene"], "identity": rec["identity"], **rec["ref_scene"],
                                   "common_mae": common.get("ref_common_mae"),
                                   "common_p95": common.get("ref_common_p95"),
                                   "common_pixels": common.get("common_pixels"),
                                   "common_frac": common.get("common_frac_of_reliable")}
                        miss_cur = _missing_required(cur_row, REQUIRED_METRICS["ue"])
                        miss_ref = _missing_required(ref_row, REQUIRED_METRICS["ue"])
                        if miss_cur or miss_ref:
                            raise RuntimeError(f"UE required metrics missing: cur={miss_cur} ref={miss_ref}")
                        # Only count a scene after common-mask and required-metric checks pass.
                        ok_keys[lab].add(str(path))
                        ok_keys[ref_label].add(str(path))
                        rows_by_label[lab].append(cur_row)
                        ref_rows_for[lab].append(ref_row)
                        (out / "per_scene" / "ue").mkdir(parents=True, exist_ok=True)
                        with open(out / "per_scene" / "ue" / f"{lab}.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")
                    except Exception as exc:
                        failures.append({"label": lab, "scene": str(path),
                                         "error": f"{type(exc).__name__}: {exc}"})
                        (out / "per_scene" / "ue").mkdir(parents=True, exist_ok=True)
                        with open(out / "per_scene" / "ue" / "failures.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(failures[-1], ensure_ascii=False) + "\n")
                del cur_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del ref_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            labels_summary: dict[str, Any] = {}
            paired_identity: dict[str, Any] = {}
            ref_acc: dict[str, list[float]] = defaultdict(list)
            worst_metrics: dict[str, list[dict]] = {}
            for lab in labels[1:]:
                cur_avg, cur_id_rows = _identity_equal(rows_by_label[lab], UE_METRICS)
                ref_avg, ref_id_rows = _identity_equal(ref_rows_for[lab], UE_METRICS)
                labels_summary[lab] = cur_avg
                for k, v in ref_avg.items():
                    if v is not None:
                        ref_acc[k].append(v)
                pd = paired_domain({ref_label: ref_id_rows, lab: cur_id_rows}, UE_METRICS,
                                   ref_label, unit="identity")
                paired_identity.update(pd)
                worst_metrics[lab] = _worst3(rows_by_label[lab], "common_mae", lab)
            labels_summary[ref_label] = {k: _mean(v) for k, v in ref_acc.items()}
            acc = _accounting(len(paths), ok_keys, failures, ref_label, labels,
                              worst3_metrics=worst_metrics)
            cov = {lab: _metric_coverage(rows_by_label[lab], REQUIRED_METRICS["ue"], len(paths), lab)
                   for lab in labels[1:]}
            if labels[1:]:
                ref_cov = {}
                for m in REQUIRED_METRICS["ue"]:
                    ns = [_metric_coverage(ref_rows_for[lab], [m], len(paths), ref_label)[m]["n_finite"]
                          for lab in labels[1:]]
                    nfin = min(ns) if ns else 0
                    ref_cov[m] = {"n_finite": int(nfin), "n_planned": len(paths),
                                  "complete": nfin >= len(paths) and len(paths) > 0}
                cov[ref_label] = ref_cov
            summary["domains"][dom] = {
                "status": acc["status"], "planned": len(paths), "accounting": acc,
                "n_scenes": len(paths), "scope": plan_meta.get("scope"),
                "plan": plan_meta, "validation_issues": plan_issues,
                "labels": labels_summary,
                "paired_identity": paired_identity,
                "metric_coverage": cov,
                "missing_required_metrics": {lab: [m for m, c in cv.items() if not c["complete"]]
                                             for lab, cv in cov.items()
                                             if any(not c["complete"] for c in cv.values())},
                "note": "labels = A6-side identity-equal metrics on the common mask; "
                        "paired_identity = A6-A5 on common identities",
            }
            continue

        if dom in ("hypersim", "dl3dv", "wildrgbd_original", "scannetpp", expanded):
            metric_domain = "wildrgbd_original" if dom == expanded else dom
            key = {"hypersim": "hypersim_val",
                   expanded: expanded,
                   "dl3dv": "dl3dv_dev" if a.split == "dev" else "dl3dv_test",
                   "wildrgbd_original": "wildrgbd_original",
                   "scannetpp": "scannetpp_val"}[dom]
            raw_paths = _manifest_val_paths(manifest, key)
            if dom == "scannetpp" and a.split == "test":
                summary["domains"][dom] = {"status": "blocked",
                    "reason": "ScanNet++ test 为 RGB-only，仅开放 50 例 dev val；禁止冒充 test"}
                issues.append("scannetpp: test 为 RGB-only，禁止评测")
                continue
            plan_meta: dict[str, Any] = {"scope": "full", "expected": len(raw_paths)}
            plan_issues: list[str] = []
            blockers: list[str] = []
            if not raw_paths:
                summary["domains"][dom] = {"status": "missing", "reason": f"{key} 验证清单为空"}
                issues.append(f"{dom}: {key} 验证清单为空")
                continue
            if dom == expanded:
                plan_meta, plan_issues, blockers = _plan_scale_gate(
                    raw_paths, 430, dom, a.limit, "Wild46 requires all 430 new validation scenes")
            elif dom == "scannetpp":
                plan_meta, plan_issues, blockers = _validate_scannetpp_plan(manifest, raw_paths, a.limit)
            elif dom == "dl3dv" and a.split == "test":
                plan_meta, plan_issues, blockers = _validate_dl3dv_test_plan(manifest, raw_paths, a.limit)
            else:
                plan_meta, plan_issues, blockers = _validate_generic_plan(
                    manifest, dom, a.split, raw_paths, a.limit)
            if blockers:
                summary["domains"][dom] = {"status": "blocked", "reason": "; ".join(blockers),
                                           "plan": plan_meta, "validation_issues": blockers}
                issues.extend(blockers)
                continue
            issues.extend(plan_issues)
            paths = raw_paths[:a.limit] if a.limit else raw_paths
            if dom == "scannetpp":
                units = [(p, wk) for p in paths for wk in ("short", "long")]
            else:
                units = [(p, None) for p in paths]
            planned = len(units)
            window_meta_by_unit: dict[str, dict[str, Any]] = {}
            metrics = {"hypersim": HYPER_METRICS, "dl3dv": DL3DV_METRICS,
                       "wildrgbd_original": WILD_METRICS, "scannetpp": SCANNET_METRICS}[metric_domain]
            hs_gt, denominators = {}, None
            if available and dom == "hypersim":
                report = audit_region_masks(manifest, out/"region_mask_audit.json", mask_index=mask_index)
                if not report["available_eligible"]:
                    issues.append("hypersim: missing or changed registered GT support")
                    summary["domains"][dom] = {"status":"blocked","reason":issues[-1]}
                    continue
                hs_gt = {r["scene"]:r for r in report["scenes"]}
                denominators = report["planned_by_metric"]
            rows_by_label: dict[str, list[dict]] = {lab: [] for lab in labels}
            ok_keys = {lab: set() for lab in labels}
            failures = []
            for lab in labels:
                model, _ = load_model(lab)
                for ui, (path, wk) in enumerate(units):
                    unit_key = f"{path}:{wk}" if wk else str(path)
                    try:
                        if dom == "hypersim":
                            r = _flatten_hypersim(evaluate_hypersim_a6(
                                model, lab, path, cfg, device, seed_base + 20000 + ui,
                                **({"mask_index": mask_index} if mask_index is not None else {})))
                        elif dom == "scannetpp":
                            r = evaluate_scannetpp_a6(model, lab, path, cfg, device,
                                                      seed_base + 25000 + ui, window_kind=wk)
                            r = _flatten_hypersim(r)
                        elif dom == expanded:
                            r = expanded_wild(model, lab, path, cfg, device, seed_base + 30000 + ui)
                            signature = (r["input_indices"], r["input_hash"])
                            if window_meta_by_unit.setdefault(unit_key, signature) != signature:
                                raise ValueError("unpaired Wild46 input")
                        elif dom == "wildrgbd_original":
                            cat = path.parent.parent.name.lower()
                            r = M145.evaluate_wildrgbd_scene(model, lab, path, cfg, device,
                                                             seed_base + 30000 + ui, cat)
                        else:
                            r = M145.evaluate_dl3dv_scene(model, lab, None, "", path, cfg, device,
                                                          seed_base + 40000 + ui, want_features=False)
                        r["unit_key"] = unit_key
                        if hs_gt:
                            apply_hs_support(r, hs_gt[str(path)])
                        if wk:
                            r["window_kind"] = wk
                        if dom == "scannetpp":
                            meta_now = {k: r.get(k) for k in (
                                "input_indices", "target_indices", "span", "window_kind",
                                "camera_signature", "scale_f")}
                            prev = window_meta_by_unit.get(unit_key)
                            if prev is not None and prev != meta_now:
                                diff = [k for k in meta_now if prev.get(k) != meta_now.get(k)]
                                raise RuntimeError(f"ScanNet++ 配对窗口不一致: {diff}")
                            window_meta_by_unit.setdefault(unit_key, meta_now)
                        rows_by_label[lab].append(r)
                        (out / "per_scene" / dom).mkdir(parents=True, exist_ok=True)
                        with open(out / "per_scene" / dom / f"{lab}.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")
                        required = REQUIRED_METRICS[metric_domain]
                        if hs_gt:
                            required = [k for k in required if k not in r["gt_unavailable"]]
                        miss = _missing_required(r, required)
                        if miss:
                            failures.append({"label": lab, "scene": str(path), "window": wk,
                                             "error": f"MissingRequiredMetrics: {miss}"})
                            with open(out / "per_scene" / dom / "failures.jsonl", "a", encoding="utf-8") as f:
                                f.write(json.dumps(failures[-1], ensure_ascii=False) + "\n")
                            continue
                        ok_keys[lab].add(unit_key)
                    except Exception as exc:
                        failures.append({"label": lab, "scene": str(path), "window": wk,
                                         "error": f"{type(exc).__name__}: {exc}"})
                        (out / "per_scene" / dom).mkdir(parents=True, exist_ok=True)
                        with open(out / "per_scene" / dom / "failures.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(failures[-1], ensure_ascii=False) + "\n")
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            labels_summary = {l: _mean_metrics(rows_by_label[l], metrics) for l in labels}
            primary = {"hypersim": "tgt_mae_m", "scannetpp": "tgt_depth_mae_m",
                       "wildrgbd_original": "in_mae_m", "dl3dv": "heldout_psnr"}[metric_domain]
            worst = {l: _worst3(rows_by_label[l], primary, l) for l in labels}
            acc = _accounting(planned, ok_keys, failures, ref_label, labels, worst3_metrics=worst)
            cov = {l: _metric_coverage(rows_by_label[l], REQUIRED_METRICS[metric_domain], planned, l, denominators)
                   for l in labels}
            extra: dict[str, Any] = {
                "n_scenes": len(paths), "n_units": planned, "scope": plan_meta.get("scope"),
                "plan": plan_meta, "validation_issues": plan_issues, "labels": labels_summary,
                "paired": paired_domain(rows_by_label, metrics, ref_label, unit="unit_key"),
                "metric_coverage": cov,
                "missing_required_metrics": {l: [m for m, c in cv.items() if not c["complete"]]
                                             for l, cv in cov.items()
                                             if any(not c["complete"] for c in cv.values())},
            }
            if metric_domain == "wildrgbd_original":
                cats = sorted({str(r.get("category", "unknown")) for rows in rows_by_label.values() for r in rows})
                extra["by_category"] = {
                    c: {l: _mean_metrics([r for r in rows_by_label[l]
                                          if str(r.get("category", "unknown")) == c], metrics)
                        for l in labels} for c in cats}
            if dom == "scannetpp":
                extra["by_window"] = {
                    wk: {l: _mean_metrics([r for r in rows_by_label[l] if r.get("window_kind") == wk],
                                          metrics) for l in labels}
                    for wk in ("short", "long")}
                extra["paired_by_window"] = {
                    wk: paired_domain({l: [r for r in rows_by_label[l] if r.get("window_kind") == wk]
                                       for l in labels}, metrics, ref_label, unit="unit_key")
                    for wk in ("short", "long")}
            if denominators is not None:
                extra["gt_denominators"] = denominators
            if dom == "scannetpp" and plan_meta.get("diagnostic_only"):
                omit = {plan_meta["diagnostic_only"]+":"+wk for wk in ("short","long")}
                clean = {l:[r for r in rows if r["unit_key"] not in omit] for l,rows in rows_by_label.items()}
                extra["clean_49"] = {
                    "labels":{l:_mean_metrics(rows,metrics) for l,rows in clean.items()},
                    "by_window":{wk:{l:_mean_metrics([r for r in rows if r["window_kind"]==wk],metrics)
                                     for l,rows in clean.items()} for wk in ("short","long")},
                    "paired":paired_domain(clean,metrics,ref_label,unit="unit_key")}
                if any(len(ok_keys[l]-omit)!=98 for l in labels):
                    issues.append("scannetpp: incomplete 49x2 clean subset")
            summary["domains"][dom] = {"status": acc["status"], "planned": planned, "accounting": acc, **extra}
            if dom == "scannetpp" and plan_meta.get("pose_review") and not plan_meta.get("diagnostic_only"):
                summary["domains"][dom]["status"] = "blocked"
            continue

        if dom == "hisilicon":
            if not a.hisi_root or not os.path.isdir(a.hisi_root):
                summary["domains"][dom] = {"status": "missing", "reason": "未提供 --hisi-root"}
                issues.append("hisilicon: 未提供 --hisi-root")
                continue
            all_by_label: dict[str, list[dict]] = {}
            case25_by_label: dict[str, Any] = {}
            ok_keys = {}
            failures = []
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
                if res.get("case25") is not None:
                    case25_by_label[lab] = res["case25"]
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            cases = sorted({str(r["scene"]) for rows in all_by_label.values() for r in rows})
            ids = sorted({int(r["case_id"]) for rows in all_by_label.values()
                          for r in rows if r.get("case_id") is not None})
            requested_h = _hisi_requested_ids(a.hisi_cases)
            hisi_scope = "full" if requested_h == set(range(1, 35)) else "subset"
            hisi_plan_issues: list[str] = []
            if hisi_scope != "full":
                hisi_plan_issues.append(
                    f"hisilicon: diagnostic subset {len(requested_h)}/34 case，不是完整验收全集")
            hisi_issues = validate_hisilicon_rows(all_by_label, labels, "")
            hisi_issues.extend(hisi_plan_issues)
            # Success keys only for rows whose metrics, fixed ROIs and views pass.
            ok_keys = {}
            for l in labels:
                ok_keys[l] = {str(r.get("case_id")) for r in all_by_label[l]
                              if r.get("case_id") is not None and not _hisi_row_issues(r, l)}
            if a.save_visuals:
                hisi_issues.extend(_blind_key_issues(out / "visuals" / "blind_key.json", labels))
            planned_h = 34
            labels_summary = {l: _mean_metrics(all_by_label[l], HISI_METRICS) for l in labels}
            norm_by_label = {l: [{**r, "case_key": str(r.get("case_id"))} for r in all_by_label[l]]
                             for l in labels}
            paired = paired_domain(norm_by_label, ["self_psnr", "self_lpips",
                                                   "input_alpha_alpha_lt_0.90",
                                                   "midpoint_alpha_alpha_lt_0.90"],
                                   ref_label, unit="case_key")
            hs_worst = {l: _worst3(all_by_label[l], "self_psnr", l) for l in labels}
            acc = _accounting(planned_h, ok_keys, failures, ref_label, labels,
                              worst3_metrics=hs_worst)
            hs_cov = {l: _metric_coverage(all_by_label[l], REQUIRED_METRICS["hisilicon"],
                                          planned_h, l) for l in labels}
            summary["domains"][dom] = {
                "status": acc["status"], "planned": planned_h, "accounting": acc,
                "n_cases": len(ids), "n_rows": len(all_by_label[labels[0]]),
                "scope": hisi_scope, "plan": {"expected": 34, "requested": sorted(requested_h)},
                "validation_issues": hisi_issues,
                "labels": labels_summary, "paired": paired, "case25": case25_by_label,
                "case11_16": {l: [r for r in all_by_label[l] if r.get("case_id") in (11, 16)]
                              for l in labels},
                "metric_coverage": hs_cov,
                "missing_required_metrics": {l: [m for m, c in cv.items() if not c["complete"]]
                                             for l, cv in hs_cov.items()
                                             if any(not c["complete"] for c in cv.values())},
                "validation_issues": hisi_issues,
            }
            continue

        raise SystemExit(f"❌ 未知域名: {dom}")

    # ---------------- final gating (strict: any issue blocks) ----------------
    paired_domains = {"ue", "hypersim", "dl3dv", "wildrgbd_original", "scannetpp", "hisilicon", expanded}
    for dom, ent in summary["domains"].items():
        if ent.get("status") == "not_enabled":
            continue
        if dom in paired_domains and len(labels) < 2:
            issues.append(f"{dom}: 缺参照模型（至少需要 2 个 --ckpt）")
        acc = ent.get("accounting") or {}
        if acc:
            if acc.get("status") != "ok":
                issues.append(f"{dom}: status={acc.get('status')} planned={acc.get('planned')} "
                              f"common_paired={acc.get('n_common_paired')}")
            if acc.get("n_common_paired", 0) != acc.get("planned", -1):
                issues.append(f"{dom}: 共同配对 {acc.get('n_common_paired')} != 计划 {acc.get('planned')}")
        for lab, miss in (ent.get("missing_required_metrics") or {}).items():
            issues.append(f"{dom} {lab}: 必要指标不完整/为 NaN/空分母: {miss}")
        for v in (ent.get("validation_issues") or []):
            issues.append(v)
    # dedupe preserving order
    seen_i = set()
    issues = [x for x in issues if not (x in seen_i or seen_i.add(x))]
    summary["issues"] = issues
    summary["status"] = "ok" if not issues else ("blocked" if a.strict else "partial")
    summary["strict"] = bool(a.strict)
    summary["elapsed_s"] = time.time() - t0
    summary["lpips"] = {"net": "alex", "version": "0.1",
                        "state_sha256": getattr(M145.scaled_lpips, "_model_sha256", None)}
    _write_json(out / "run_config.json", {
        "format": "E6-2-A6-eval-run-v3", "metrics_weighted": False, "background": "white",
        "quantization": "uint8_round",
        "ckpts": summary["ckpts"], "manifest": summary["manifest"],
        "manifest_sha256": summary["manifest_sha256"], "split": a.split, "labels": labels})
    _write_summary(out / "summary.md", summary)
    _write_json(out / "summary.json", summary)
    _write_json(out / "paired.json", {k: (v.get("paired") or v.get("paired_identity"))
                                      for k, v in summary["domains"].items()})
    if a.strict and issues:
        log("❌ [A6 eval] strict 门禁失败：")
        for p in issues:
            log("   - " + p)
        return 2
    log(f"🎉 [A6 eval] 完成 out={out} status={summary['status']} domains={list(summary['domains'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 fixed-window gradient calibration (single GPU, no optimizer update).

Second-round fixes:
  P0-D  one autograd.grad call per loss term over BOTH parameter groups (the
        groups share the graph; a second backward would raise or be freed);
  P1-A  per-source means first, then recipe-weighted overall: geometry terms
        use the six depth sources with weights renormalised to 65%, RGB uses
        all seven sources (100%);
  P1-C  separate suggested_weights / locked_weights (+ adjustment note) and
        hash binding of start EMA, manifest, recipe, code snapshot and the
        actual 32 windows (including retries and real frame indices).

Runs the 32 fixed training windows from a6_step_sampler.fixed_windows in the
recipe order (4/6/4/4/3/6/5; WildRGB-D one per class) at step 3000 so the
2K->3K Chamfer ramp is fully on.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
A6 = None

GROUPS = ("dpt_head", "gaussian_head")
RGB_TERMS = ("rgb", "rgb_c", "rgb_n", "mse_c", "mse_n", "perceptual_c", "perceptual_n")
GEOM_TERMS = ("input_distance", "target_depth", "target_coverage",
              "chamfer", "chamfer_p_to_gt", "chamfer_gt_to_p")
ALL_TERMS = RGB_TERMS + GEOM_TERMS
SOURCES = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv")
DEPTH_SOURCES = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp")
WEIGHTS = {"hypersim": 0.15, "ue": 0.20, "gobjaverse": 0.10, "blendedmvs": 0.05,
           "wildrgbd": 0.05, "scannetpp": 0.10, "dl3dv": 0.35}
GEOM_WEIGHT_SUM = 0.65
WINDOW_COUNTS = {"hypersim": 4, "ue": 6, "gobjaverse": 4, "blendedmvs": 4,
                 "wildrgbd": 3, "scannetpp": 6, "dl3dv": 5}
RATIOS = {"target_depth": 0.5, "target_coverage": 0.3, "chamfer": 0.2}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _runtime():
    return _load("_a6_runtime_cal", HERE / "a6_runtime.py")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256_obj(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _sanitize_json(x: Any) -> Any:
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _sanitize_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sanitize_json(v) for v in x]
    return x


def _median(xs: list[float]) -> float | None:
    v = sorted(float(x) for x in xs if x is not None and math.isfinite(float(x)) and float(x) > 0)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _mean(xs: list[Any]) -> float | None:
    v = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return (sum(v) / len(v)) if v else None


def grad_norms_shared(loss: Any, groups: dict[str, list[torch.nn.Parameter]],
                      retain: bool) -> dict[str, float | None]:
    """Gradient L2 norm per parameter group in ONE autograd.grad call (P0-D).

    Both groups share the same graph. Calling autograd.grad once per group
    with retain_graph=False on the last call frees the graph after the first
    group and crashes on the second. This helper requests all parameters at
    once and splits the returned gradients by group.
    """
    out: dict[str, float | None] = {g: None for g in groups}
    if not torch.is_tensor(loss) or not loss.requires_grad:
        return {g: 0.0 for g in groups}
    params: list[torch.nn.Parameter] = []
    spans: list[tuple[str, int, int]] = []
    for g in GROUPS:
        ps = list(groups[g])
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


def measure_terms(raw: dict[str, Any], groups: dict[str, list[torch.nn.Parameter]],
                  applicable: tuple[str, ...]) -> dict[str, dict[str, float | None]]:
    """Measure every applicable raw term for both groups (frees graph on last)."""
    out: dict[str, dict[str, float | None]] = {g: {} for g in GROUPS}
    for ti, term in enumerate(applicable):
        retain = ti < len(applicable) - 1
        gn = grad_norms_shared(raw.get(term), groups, retain=retain)
        for g in GROUPS:
            out[g][term] = gn[g]
    return out


def _aggregate(rows: list[dict[str, Any]], sources: list[str]) -> dict[str, Any]:
    """Per-source means first, then recipe-weighted overall (P1-A).

    Geometry terms: six depth sources, weights renormalised to 65%.
    RGB terms: all seven sources, weights sum to 100%.
    Missing source data is recorded and blocks the gate (never renormalised).
    """
    per_source: dict[str, Any] = {}
    missing: list[str] = []
    for src in sources:
        sub = [r for r in rows if r["source"] == src]
        if not sub:
            missing.append(src)
            continue
        geo = [r for r in sub if src != "dl3dv"]
        rec: dict[str, Any] = {
            "windows": len(sub), "geometry_applicable_windows": len(geo),
            "weight": WEIGHTS[src],
            "grad_mean": {g: {} for g in GROUPS},
            "nonzero_fraction": {g: {} for g in GROUPS},
            "finite_fraction": {g: {} for g in GROUPS},
        }
        for g in GROUPS:
            for term in ALL_TERMS:
                vals = []
                for r in sub:
                    if term in GEOM_TERMS and src == "dl3dv":
                        continue          # not applicable for DL3DV
                    v = (r.get("grad_norm", {}).get(g) or {}).get(term)
                    if v is not None:
                        vals.append(v)
                if not vals:
                    rec["grad_mean"][g][term] = None
                    rec["nonzero_fraction"][g][term] = None
                    rec["finite_fraction"][g][term] = None
                    continue
                rec["grad_mean"][g][term] = _mean(vals)
                rec["nonzero_fraction"][g][term] = sum(
                    1 for v in vals if math.isfinite(v) and v > 0) / len(vals)
                rec["finite_fraction"][g][term] = sum(
                    1 for v in vals if math.isfinite(v)) / len(vals)
        rec["bg_eligible_views"] = sum(int((r["stats"].get("bg") or {}).get("eligible_views", 0)) for r in sub)
        rec["bg_enabled_views"] = sum(int((r["stats"].get("bg") or {}).get("enabled_views", 0)) for r in sub)
        rec["coverage_c_needed_sum"] = sum(int(((r["stats"].get("coverage") or {}).get("c_needed_pixels") or 0)) for r in sub)
        rec["coverage_n_needed_sum"] = sum(int(((r["stats"].get("coverage") or {}).get("n_needed_pixels") or 0)) for r in sub)
        rec["coverage_needed_pixels_sum"] = rec["coverage_c_needed_sum"] + rec["coverage_n_needed_sum"]
        rec["coverage_valid_pixels_sum"] = sum(
            int(((r["stats"].get("coverage") or {}).get("c_pixels") or 0)) +
            int(((r["stats"].get("coverage") or {}).get("n_pixels") or 0)) for r in sub)
        rec["gate_notes"] = []
        rec["bg_hit_frac"] = (rec["bg_enabled_views"] / rec["bg_eligible_views"]
                              if rec["bg_eligible_views"] else None)
        rec["n_input_valid_sum"] = sum(int(r["stats"].get("n_input_valid") or 0) for r in geo)
        rec["n_target_valid_sum"] = sum(int(r["stats"].get("n_target_valid") or 0) for r in geo)
        rec["chamfer_gt_points_sum"] = sum(int(r["stats"].get("chamfer_gt_points") or 0) for r in geo)
        rec["chamfer_pred_points_sum"] = sum(int(r["stats"].get("chamfer_pred_points") or 0) for r in geo)
        rec["chamfer_views_sum"] = sum(int(r["stats"].get("chamfer_views") or 0) for r in geo)
        if src == "dl3dv":
            rec["geometry_note"] = "dl3dv_has_no_gt_depth_excluded_from_geometry"
        per_source[src] = rec

    def weighted(term: str, g: str, geom: bool) -> float | None:
        denom = GEOM_WEIGHT_SUM if geom else 1.0
        num = 0.0
        for src in (DEPTH_SOURCES if geom else sources):
            rec = per_source.get(src)
            if rec is None:
                return None
            v = rec["grad_mean"][g].get(term)
            if v is None or not math.isfinite(v):
                return None
            num += WEIGHTS[src] * v
        return num / denom

    def weighted_frac(key: str, term: str, g: str, geom: bool) -> float | None:
        denom = GEOM_WEIGHT_SUM if geom else 1.0
        num = 0.0
        for src in (DEPTH_SOURCES if geom else sources):
            rec = per_source.get(src)
            if rec is None:
                return None
            v = rec[key][g].get(term)
            if v is None:
                return None
            num += WEIGHTS[src] * v
        return num / denom

    overall: dict[str, Any] = {
        "geometry_sources": list(DEPTH_SOURCES), "geometry_weight_sum": GEOM_WEIGHT_SUM,
        "rgb_sources": list(sources), "rgb_weight_sum": 1.0,
        "missing_sources": missing,
        "grad_mean": {g: {} for g in GROUPS},
        "nonzero_fraction": {g: {} for g in GROUPS},
        "finite_fraction": {g: {} for g in GROUPS},
    }
    for g in GROUPS:
        for term in ALL_TERMS:
            geom = term in GEOM_TERMS
            overall["grad_mean"][g][term] = weighted(term, g, geom)
            overall["nonzero_fraction"][g][term] = weighted_frac("nonzero_fraction", term, g, geom)
            overall["finite_fraction"][g][term] = weighted_frac("finite_fraction", term, g, geom)
    return {"per_source": per_source, "overall": overall}


def _gradient_weights(overall: dict[str, Any], w_in: float,
                      ratios: dict[str, float]) -> tuple[dict[str, Any], dict[str, float | None]]:
    by_group: dict[str, dict[str, float | None]] = {g: {} for g in GROUPS}
    for g in GROUPS:
        ref = overall["grad_mean"][g].get("input_distance")
        for term, ratio in ratios.items():
            val = overall["grad_mean"][g].get(term)
            if ref and ref > 0 and val and val > 0 and math.isfinite(val):
                by_group[g][term] = float(ratio) * float(w_in) * float(ref) / float(val)
            else:
                by_group[g][term] = None
    suggested = {term: _median([by_group[g][term] for g in GROUPS if by_group[g][term] is not None])
                 for term in ratios}
    return by_group, suggested


def calibration_gate(agg: dict[str, Any], suggested: dict[str, Any]) -> list[str]:
    """Fail-closed checks per source/group/term (P1-A)."""
    warnings: list[str] = []
    ov = agg["overall"]
    if ov.get("missing_sources"):
        warnings.append(f"missing sources: {ov['missing_sources']} (never renormalise to pass)")
        return warnings
    for g in GROUPS:
        for term in ALL_TERMS:
            fin = ov["finite_fraction"][g].get(term)
            if fin is None or fin < 1.0 - 1e-9:
                warnings.append(f"{g}.{term}: finite_fraction={fin} < 1.0")
            if term == "target_coverage":
                # Per-source checks below distinguish alpha_goal_reached from a
                # broken gradient; an aggregate nonzero ratio cannot.
                continue
            nz = ov["nonzero_fraction"][g].get(term)
            need = 0.5 if term in ("input_distance", "target_depth", "rgb") else 0.3
            if nz is None or nz < need:
                warnings.append(f"{g}.{term}: nonzero_fraction={nz} < {need}")
        if not ov["grad_mean"][g].get("input_distance"):
            warnings.append(f"{g}.input_distance: zero/missing gradient")

    # P1-A: a single source cannot be hidden by the weighted overall mean.
    for src in SOURCES:
        rec = (agg.get("per_source") or {}).get(src)
        if rec is None:
            warnings.append(f"{src}: missing per-source calibration record")
            continue
        applicable_geo = src in DEPTH_SOURCES
        # P1-A: every source must prove its RGB terms; the six depth sources
        # additionally prove all geometry terms.  DL3DV never fabricates GT
        # geometry, but its RGB/stop-gradient path is still mandatory.
        applicable_terms = tuple(RGB_TERMS) + (tuple(GEOM_TERMS) if applicable_geo else ())
        for g in GROUPS:
            for term in applicable_terms:
                fin = (rec.get("finite_fraction", {}).get(g) or {}).get(term)
                if fin is None or fin < 1.0 - 1e-9:
                    warnings.append(f"{src}.{g}.{term}: finite_fraction={fin} < 1.0")
                nz = (rec.get("nonzero_fraction", {}).get(g) or {}).get(term)
                if nz is None:
                    warnings.append(f"{src}.{g}.{term}: missing nonzero_fraction")
                    continue
                if nz > 0:
                    continue
                # Explain the cause rather than treating an inactive objective as a broken gradient.
                if term == "target_coverage":
                    valid = int(rec.get("coverage_valid_pixels_sum", 0))
                    needed = int(rec.get("coverage_needed_pixels_sum", 0))
                    if valid <= 0:
                        warnings.append(f"{src}.{g}.{term}: no_applicable_pixels (coverage_valid=0)")
                    elif needed == 0:
                        note = f"{src}.{g}.{term}: alpha_goal_reached (needed=0, valid={valid})"
                        notes = rec.setdefault("gate_notes", [])
                        if note not in notes:
                            notes.append(note)
                    else:
                        warnings.append(
                            f"{src}.{g}.{term}: broken_gradient (needed={needed}, valid={valid})")
                    continue
                if term in ("input_distance",):
                    n_app = int(rec.get("n_input_valid_sum", 0))
                elif term in ("target_depth", "chamfer", "chamfer_p_to_gt", "chamfer_gt_to_p"):
                    n_app = int(rec.get("n_target_valid_sum", 0))
                    pts = int(rec.get("chamfer_gt_points_sum", 0))
                    n_app = min(n_app, pts) if term.startswith("chamfer") or term == "chamfer" else n_app
                else:
                    n_app = (int(rec.get("windows", 0)) if term in RGB_TERMS else
                             int(rec.get("n_input_valid_sum", 0)) + int(rec.get("n_target_valid_sum", 0)))
                if n_app <= 0:
                    warnings.append(f"{src}.{g}.{term}: no_applicable_pixels (n_applicable=0)")
                else:
                    warnings.append(f"{src}.{g}.{term}: broken_gradient (n_applicable={n_app})")
    for term, val in suggested.items():
        if val is None or not math.isfinite(float(val)) or float(val) <= 0:
            warnings.append(f"suggested.{term}: 无法给出有限正系数")
    bg_elig = sum(v.get("bg_eligible_views", 0) for v in agg["per_source"].values())
    bg_en = sum(v.get("bg_enabled_views", 0) for v in agg["per_source"].values())
    if bg_elig <= 0:
        warnings.append("random_background: 32 窗没有任何合格不透明输入视角（bg_eligible_views=0）")
    elif bg_en <= 0:
        warnings.append("random_background: 有合格视角但 32 窗命中 0 次")
    return warnings


def local_checks() -> dict[str, Any]:
    """CPU-only checks: recipe weighting example and shared-graph double-group grad."""
    # --- P1-A recipe weighting: ScanNet++ grad=2, all others=1 ---------------
    rows = []
    for src in SOURCES:
        for j in range(WINDOW_COUNTS[src]):
            gn = {}
            for g in GROUPS:
                gn[g] = {}
                for t in ALL_TERMS:
                    if t in GEOM_TERMS and src == "dl3dv":
                        gn[g][t] = None
                    else:
                        gn[g][t] = 2.0 if src == "scannetpp" else 1.0
            rows.append({"source": src, "grad_norm": gn,
                         "stats": {"bg": {"eligible_views": 1 if src != "dl3dv" else 0,
                                          "enabled_views": 1 if src not in ("dl3dv", "gobjaverse") else 0},
                                   "n_input_valid": 1, "n_target_valid": 1,
                                   "chamfer_gt_points": 1, "chamfer_pred_points": 1, "chamfer_views": 1,
                                   "coverage": {"c_pixels": 1, "n_pixels": 1,
                                                "c_needed_pixels": 1, "n_needed_pixels": 1}}})
    agg = _aggregate(rows, list(SOURCES))
    assert len(rows) == 32
    geo_expected = (0.15 + 0.20 + 0.10 + 0.05 + 0.05 + 2 * 0.10) / 0.65
    rgb_expected = 0.15 + 0.20 + 0.10 + 0.05 + 0.05 + 2 * 0.10 + 0.35
    for g in GROUPS:
        got_geo = agg["overall"]["grad_mean"][g]["input_distance"]
        got_rgb = agg["overall"]["grad_mean"][g]["rgb"]
        assert abs(got_geo - geo_expected) < 1e-9, (got_geo, geo_expected)
        assert abs(got_rgb - rgb_expected) < 1e-9, (got_rgb, rgb_expected)
        # window-average would have been 1 + 6/27 = 1.2222 for geometry
        assert abs(got_geo - 1.2222222) > 1e-3
    # DL geometry must be None (not 0.0) and excluded from geometry denominator
    assert agg["per_source"]["dl3dv"]["grad_mean"]["gaussian_head"]["chamfer"] is None
    assert agg["overall"]["grad_mean"]["gaussian_head"]["rgb"] is not None
    by_group, suggested = _gradient_weights(agg["overall"], 1000.0, RATIOS)
    block = calibration_gate(agg, suggested)
    assert not block, block
    # missing source must block, not renormalise
    rows_missing = [r for r in rows if r["source"] != "wildrgbd"]
    agg_m = _aggregate(rows_missing, list(SOURCES))
    _, sug_m = _gradient_weights(agg_m["overall"], 1000.0, RATIOS)
    assert any("missing sources" in w for w in calibration_gate(agg_m, sug_m))
    rows_src = copy.deepcopy(rows)
    for r in rows_src:
        if r["source"] == "scannetpp":
            for g in GROUPS:
                for t in GEOM_TERMS:
                    if r["grad_norm"][g].get(t) is not None:
                        r["grad_norm"][g][t] = 0.0
    agg_src = _aggregate(rows_src, list(SOURCES))
    _, sug_src = _gradient_weights(agg_src["overall"], 1000.0, RATIOS)
    block_src = calibration_gate(agg_src, sug_src)
    assert any("scannetpp" in w and "broken_gradient" in w for w in block_src), block_src

    # --- P0-D shared graph: two groups, one autograd.grad call ---------------
    p = torch.tensor(2.0, requires_grad=True)
    q = torch.tensor(3.0, requires_grad=True)
    groups = {"dpt_head": [p], "gaussian_head": [q]}
    loss = (torch.sigmoid(p * q) - 0.7) ** 2
    gn = grad_norms_shared(loss, groups, retain=False)
    # independent recomputation
    p2 = torch.tensor(2.0, requires_grad=True)
    q2 = torch.tensor(3.0, requires_grad=True)
    l2 = (torch.sigmoid(p2 * q2) - 0.7) ** 2
    gp = torch.autograd.grad(l2, p2, retain_graph=True)[0]
    gq = torch.autograd.grad(l2, q2)[0]
    assert abs(gn["dpt_head"] - abs(float(gp))) < 1e-6, (gn, gp)
    assert abs(gn["gaussian_head"] - abs(float(gq))) < 1e-6, (gn, gq)
    assert gn["dpt_head"] > 0 and gn["gaussian_head"] > 0

    # --- P0-D full 32-window loop over a shared graph ------------------------
    p = torch.tensor(2.0, requires_grad=True)
    q = torch.tensor(3.0, requires_grad=True)
    groups = {"dpt_head": [p], "gaussian_head": [q]}
    n_terms = 0
    for wi in range(32):
        base = (torch.sigmoid(p * q) - 0.7) ** 2
        raw = {t: base * (1.0 + 0.01 * k) for k, t in enumerate(ALL_TERMS)}
        meas = measure_terms(raw, groups, ALL_TERMS)
        for g in GROUPS:
            for t in ALL_TERMS:
                assert meas[g][t] is not None and math.isfinite(meas[g][t]), (wi, g, t, meas[g][t])
        n_terms += len(ALL_TERMS) * len(GROUPS)
    # DL3DV: geometry terms not applicable -> only RGB measured, graph freed
    p = torch.tensor(2.0, requires_grad=True)
    q = torch.tensor(3.0, requires_grad=True)
    groups = {"dpt_head": [p], "gaussian_head": [q]}
    base = (torch.sigmoid(p * q) - 0.7) ** 2
    raw = {t: base for t in ALL_TERMS}
    meas = measure_terms(raw, groups, RGB_TERMS)
    assert all(meas[g][t] is not None for g in GROUPS for t in RGB_TERMS)
    assert meas["dpt_head"].get("input_distance") is None

    # --- zero gradient must be blocked --------------------------------------
    bad = copy.deepcopy(rows)
    for r in bad:
        for g in GROUPS:
            for t in ALL_TERMS:
                if r["grad_norm"][g].get(t) is not None:
                    r["grad_norm"][g][t] = 0.0 if t == "target_depth" else 1.0
    agg_bad = _aggregate(bad, list(SOURCES))
    _, sug_bad = _gradient_weights(agg_bad["overall"], 1000.0, RATIOS)
    block_bad = calibration_gate(agg_bad, sug_bad)
    assert any("target_depth" in b for b in block_bad), block_bad

    # P1-A: every source/group/term must fail closed when its value is zeroed.
    # RGB is applicable to all seven sources; geometry to the six depth sources.
    tested_terms = 0
    for src in SOURCES:
        applicable_terms = tuple(RGB_TERMS) + (tuple(GEOM_TERMS) if src in DEPTH_SOURCES else ())
        for g in GROUPS:
            for term in applicable_terms:
                rows_i = copy.deepcopy(rows)
                for r in rows_i:
                    if r["source"] == src:
                        r["grad_norm"][g][term] = 0.0
                agg_i = _aggregate(rows_i, list(SOURCES))
                _, sug_i = _gradient_weights(agg_i["overall"], 1000.0, RATIOS)
                w_i = calibration_gate(agg_i, sug_i)
                hit = [w for w in w_i if src in w and f"{g}.{term}" in w
                       and ("broken_gradient" in w or "nonzero_fraction" in w)]
                assert hit, (src, g, term, w_i)
                tested_terms += 1

    # Legal zero value: target_coverage is already at the 0.98 goal for
    # ScanNet++ only.  Other depth sources still supply a nonzero gradient, so
    # this is a valid calibration (gate_notes, not broken_gradient).
    rows_goal_one = copy.deepcopy(rows)
    for r in rows_goal_one:
        if r["source"] == "scannetpp":
            for g in GROUPS:
                r["grad_norm"][g]["target_coverage"] = 0.0
            r["stats"]["coverage"]["c_needed_pixels"] = 0
            r["stats"]["coverage"]["n_needed_pixels"] = 0
    agg_goal_one = _aggregate(rows_goal_one, list(SOURCES))
    _, sug_goal_one = _gradient_weights(agg_goal_one["overall"], 1000.0, RATIOS)
    w_goal_one = calibration_gate(agg_goal_one, sug_goal_one)
    assert not any("broken_gradient" in w for w in w_goal_one), w_goal_one
    notes_goal = agg_goal_one["per_source"]["scannetpp"].get("gate_notes", [])
    assert any("alpha_goal_reached" in n for n in notes_goal), notes_goal
    assert w_goal_one == [], w_goal_one

    # Legal zero value when ALL sources reach the coverage goal: the gate must
    # not call this a broken gradient; only the missing suggested coefficient
    # remains a lock warning.
    rows_goal_all = copy.deepcopy(rows)
    for r in rows_goal_all:
        for g in GROUPS:
            r["grad_norm"][g]["target_coverage"] = 0.0
        r["stats"]["coverage"]["c_needed_pixels"] = 0
        r["stats"]["coverage"]["n_needed_pixels"] = 0
    agg_goal_all = _aggregate(rows_goal_all, list(SOURCES))
    _, sug_goal_all = _gradient_weights(agg_goal_all["overall"], 1000.0, RATIOS)
    w_goal_all = calibration_gate(agg_goal_all, sug_goal_all)
    assert not any("broken_gradient" in w or "nonzero_fraction" in w for w in w_goal_all), w_goal_all
    assert any("suggested.target_coverage" in w for w in w_goal_all), w_goal_all
    all_notes = [n for rec in agg_goal_all["per_source"].values() for n in rec.get("gate_notes", [])]
    assert any("alpha_goal_reached" in n for n in all_notes), all_notes

    # Blocked JSON is a first-class, inspectable artifact.
    import tempfile
    from pathlib import Path as _Path
    with tempfile.TemporaryDirectory(prefix="a6_gate_json_") as td:
        bp = _Path(td) / "blocked.json"
        payload = {"format": "E6-2-A6-calibration-v3", "status": "blocked",
                   "warnings": block_bad[:4], "rows": []}
        rc_b = _write_calibration_payload(bp, payload)
        obj_b = json.loads(bp.read_text(encoding="utf-8"))
        assert rc_b == 2 and obj_b["status"] == "blocked" and len(obj_b["payload_sha256"]) == 64
        assert any("target_depth" in w for w in obj_b["warnings"])

    return {"geometry_weighted": geo_expected, "rgb_weighted": rgb_expected,
            "suggested": suggested, "shared_graph_terms": n_terms,
            "gate_ok": block, "gate_blocked": block_bad,
            "single_source_blocked": block_src,
            "per_source_group_term_zero_injections": tested_terms,
            "legal_goal_zero_positive": True,
            "all_goal_zero_not_broken": True,
            "blocked_json_written": True}


def _valid_weight(v: Any) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) and x > 0 else None


def _load_lock_file(path: Path, suggested: dict[str, float | None],
                    w_in: float) -> tuple[dict[str, float | None], str, str]:
    """Merge an operator lock file without float(None) crashes (P1-A)."""
    keys = ("input_distance", "target_depth", "target_coverage", "chamfer")
    if path is None:
        raw = {"input_distance": w_in, **{k: suggested.get(k) for k in keys[1:]}}
        return {k: _valid_weight(raw.get(k)) for k in keys}, "suggested", ""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    lw = obj.get("locked_weights") or {}
    note = str(obj.get("adjustment_note") or "").strip()
    raw = {"input_distance": w_in, **{k: lw.get(k) for k in keys[1:]}}
    locked = {k: _valid_weight(raw.get(k)) for k in keys}
    changed = any(suggested.get(k) is not None and locked.get(k) is not None
                  and abs(float(suggested[k]) - float(locked[k])) > 1e-9
                  for k in keys[1:])
    if changed and not note:
        raise SystemExit("❌ lock file changed suggested weights but adjustment_note is empty")
    return locked, "manual" if changed else "suggested", note


def _write_calibration_payload(out: Path, payload: dict[str, Any]) -> int:
    """Write a self-hashed calibration payload; blocked payloads stay inspectable."""
    body = {k: v for k, v in dict(payload).items() if k != "payload_sha256"}
    if body.get("status") not in ("ok", "blocked"):
        raise ValueError(f"invalid calibration status: {body.get('status')!r}")
    body["payload_sha256"] = _sha256_obj(body)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8", newline="\n")
    return 0 if body["status"] == "ok" else 2


def run(a: argparse.Namespace) -> int:
    repo = os.path.abspath(a.repo)
    man = Path(a.manifest).resolve()
    ck = Path(a.init).resolve()
    cfg_path = Path(a.cfg).resolve()
    if not ck.is_file():
        raise SystemExit(f"❌ A6 标定 checkpoint 不存在: {ck}")
    os.chdir(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    runtime = _runtime()
    try:
        run_repo_sha = runtime.run_repo_hash(repo)
        vgg_sha = runtime.vgg_sha256(repo)
    except Exception as exc:
        raise SystemExit(f"❌ 161 运行仓/VGG 校验失败: {type(exc).__name__}: {exc}")
    global A6
    A6 = _load("_a6_cal_reg", HERE / "156_register_a6_model.py")
    os.environ["HISI_B200_A6_CALIBRATE"] = "1"
    os.environ["HISI_B200_A6_PARITY"] = "0"
    A6.register(repo, verbose=False)
    from src.commands.exp448_entry import A6TwoExpert
    from src.commands.train import build_input_target_dicts
    from src.datasets.dynamic_dataset import DynamicInputDataset
    from a6_step_sampler import A6StepSampler, fixed_windows
    from torch.utils.data._utils.collate import default_collate

    cfg = OmegaConf.load(str(cfg_path))
    cfg.data.a6_manifest = str(man)
    cfg.data.a6_mode = "on"
    data_list = Path(str(cfg.data.get("data_path", ""))).resolve()
    if not data_list.is_file() or data_list.stat().st_size <= 0:
        raise SystemExit(f"❌ 161 需要非空有序训练清单 data.data_path: {data_list}")
    data_list_sha = _sha256_file(data_list)
    cfg.training.batch_size_per_gpu = [1]
    cfg.training.stop_steps = 20
    cfg.training.train_steps = max(int(cfg.training.get("train_steps", 20000)), 20)
    cfg.training.a6_code_dir = str(HERE)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("❌ 161 标定需要 CUDA；当前无 GPU，不能用 CPU 伪造锁定系数")
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ds = DynamicInputDataset(cfg)
    sampler = A6StepSampler(ds, cfg, world_size=1, rank=0)
    windows = fixed_windows(sampler)
    if len(windows) != 32:
        raise SystemExit(f"❌ fixed_windows 应为 32 窗，实际 {len(windows)}")
    if a.batches and int(a.batches) != 32:
        print(f"⚠️ --batches={a.batches} 被忽略：标定固定为 32 窗", flush=True)

    model = A6TwoExpert(cfg).to(device)
    if model.load_ckpt(str(ck)) != 0:
        raise SystemExit(f"❌ 加载标定起点失败: {ck}")
    model.train()
    model._a6_calibrate = True
    model._a6_parity = False
    groups: dict[str, list[torch.nn.Parameter]] = {g: [] for g in GROUPS}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "dpt_head." in name:
            groups["dpt_head"].append(p)
        elif "gaussian_decoder." in name:
            groups["gaussian_head"].append(p)
    if not groups["dpt_head"] or not groups["gaussian_head"]:
        raise SystemExit(f"❌ 找不到标定参数组: dpt={len(groups['dpt_head'])} gauss={len(groups['gaussian_head'])}")
    use_amp = bool(cfg.training.get("use_amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg.training.get("amp_dtype", "bf16")) == "bf16" else torch.float16
    print(f"🧪 [A6 cal] windows={len(windows)} device={device} amp={use_amp} "
          f"dpt_params={len(groups['dpt_head'])} gauss_params={len(groups['gaussian_head'])}", flush=True)

    rows: list[dict[str, Any]] = []
    window_records: list[dict[str, Any]] = []
    for wi, (src, (idx, bucket, seed)) in enumerate(windows):
        sample = ds[(idx, bucket, seed)]
        actual_scene = sample.get("scene_path") or ds.data_path[idx]
        planned_scene = sample.get("planned_path") or ds.data_path[idx]
        actual_seed = int(sample.get("sample_seed", seed))
        retries_raw = sample.get("retries")
        try:
            retries = json.loads(retries_raw) if isinstance(retries_raw, str) else (retries_raw or [])
        except Exception:
            retries = retries_raw
        batch = default_collate([sample])
        inp, tgt = build_input_target_dicts(batch, device)
        model.set_training_step(3000)
        model.zero_grad(set_to_none=True)
        ctx = torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp)
        with ctx:
            _ = model(inp, tgt)
        raw = dict(model._a6_last_raw)
        applicable = ALL_TERMS if src != "dl3dv" else RGB_TERMS
        grad = measure_terms(raw, groups, applicable)
        stats = dict(getattr(model, "_a6_last_stats", {}) or {})
        row: dict[str, Any] = {
            "window": wi, "source": src, "scene": actual_scene,
            "planned_scene": planned_scene, "planned_seed": int(seed),
            "sample_seed": actual_seed,
            "retries": len(retries) if isinstance(retries, (list, tuple)) else 0,
            "geometry_applicable": src != "dl3dv",
            "grad_norm": grad,
            "stats": {k: stats.get(k) for k in (
                "source", "bg", "bg_frac", "vis_weight_mean", "vis_multi_frac", "vis_single_frac",
                "vis_occluded_frac", "vis_unknown_frac", "vis_reason", "coverage", "coverage_total",
                "mse_c", "mse_n", "rgb_c", "rgb_n", "input_distance_raw", "target_depth_raw",
                "chamfer_p_to_gt_raw", "chamfer_gt_to_p_raw", "chamfer_ramp", "chamfer_views",
                "chamfer_gt_points", "chamfer_pred_points", "n_input_valid", "n_target_valid",
                "alpha_mean", "opacity_mean", "scale_mean", "regions")},
        }
        input_indices = [int(x) for x in sample.get("input_indices", [])]
        target_indices = [int(x) for x in sample.get("target_indices", [])]
        scene_meta = (getattr(ds, "a6_scene_meta", {}) or {}).get(
            os.path.abspath(str(actual_scene)), {})
        category = scene_meta.get("category") if isinstance(scene_meta, dict) else None
        row["input_indices"] = input_indices
        row["target_indices"] = target_indices
        row["category"] = category
        rows.append(row)
        window_records.append({
            "index": wi, "source": src, "planned_scene": planned_scene,
            "actual_scene": actual_scene, "planned_seed": int(seed),
            "sample_seed": actual_seed, "retries": retries,
            "category": category,
            "input_indices": input_indices,
            "target_indices": target_indices,
        })
        print(f"🧪 [A6 cal] {wi + 1:02d}/32 {src:11s} "
              f"dpt={ {k: (round(v, 6) if isinstance(v, float) else v) for k, v in grad['dpt_head'].items() if v is not None} } "
              f"gauss={ {k: (round(v, 6) if isinstance(v, float) else v) for k, v in grad['gaussian_head'].items() if v is not None} }",
              flush=True)
        del raw, inp, tgt, batch, sample
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    agg = _aggregate(rows, list(SOURCES))
    w_in = float(cfg.training.get("a6_input_distance_weight", 1000.0))
    by_group, suggested = _gradient_weights(agg["overall"], w_in, RATIOS)
    locked, locked_basis, adjustment_note = _load_lock_file(
        Path(a.lock_file) if a.lock_file else None, suggested, w_in)
    warnings = calibration_gate(agg, suggested)
    for k in ("input_distance", "target_depth", "target_coverage", "chamfer"):
        if locked.get(k) is None:
            warnings.append(f"locked.{k}: 缺失或非有限正数（不得锁定/不得训练）")
    warnings = list(dict.fromkeys(warnings))
    status = "ok" if not warnings else "blocked"

    cfg_locked = copy.deepcopy(cfg)
    for k, field in (("input_distance", "a6_input_distance_weight"),
                     ("target_depth", "a6_target_depth_weight"),
                     ("target_coverage", "a6_coverage_weight"),
                     ("chamfer", "a6_chamfer_weight")):
        if locked.get(k) is not None:
            setattr(cfg_locked.training, field, locked[k])
    recipe_sha = runtime.config_fingerprint(cfg_locked)["sha256"]
    payload = {
        "format": "E6-2-A6-calibration-v3",
        "status": status,
        "windows_fixed": 32,
        "window_source_counts": WINDOW_COUNTS,
        "step_equivalent": 3000,
        "checkpoint": str(ck), "checkpoint_sha256": _sha256_file(ck),
        "manifest": str(man), "manifest_sha256": _sha256_file(man),
        "data_list": str(data_list), "data_list_sha256": data_list_sha,
        "run_repo": str(Path(repo).resolve()), "run_repo_sha256": run_repo_sha,
        "vgg_sha256": vgg_sha,
        "config": str(cfg_path),
        "recipe_sha256": recipe_sha,
        "code_sha256": runtime.code_hash(HERE),
        "windows": window_records, "windows_sha256": _sha256_obj(window_records),
        "input_weight": w_in,
        "relative_gradient_targets": RATIOS,
        "aggregate": _sanitize_json(agg),
        "suggested_weights": suggested,
        "suggested_weights_by_group": by_group,
        "locked_weights": locked,
        "locked_basis": locked_basis,
        "adjustment_note": adjustment_note,
        "warnings": warnings,
        "rows": _sanitize_json(rows),
    }
    out = Path(a.out)
    _write_calibration_payload(out, payload)
    print(f"✅ [A6 cal] {out} status={status} suggested={suggested} locked={locked} warnings={len(warnings)}",
          flush=True)
    for w in warnings:
        print(f"⚠️ [A6 cal] {w}", flush=True)
    return 0 if status == "ok" else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A6 fixed 32-window gradient calibration")
    ap.add_argument("--repo", default="")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--init", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--lock-file", default="", help="operator lock JSON: {locked_weights:{...}, adjustment_note}")
    ap.add_argument("--batches", type=int, default=32, help="固定 32 窗（仅兼容旧参数，必须为 32）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--self-check", action="store_true", help="仅跑 CPU helper 自检")
    a = ap.parse_args()
    if a.self_check:
        res = local_checks()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    for k in ("repo", "cfg", "init", "manifest", "out"):
        if not getattr(a, k):
            raise SystemExit(f"❌ 缺 --{k}")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 fixed-window gradient calibration (single GPU, no optimizer update).

Runs the 32 fixed training windows from a6_step_sampler.fixed_windows in the
recipe order (4/6/4/4/3/6/5; WildRGB-D one per class) at step 3000 so the
2K->3K Chamfer ramp is fully on.  For each window it measures the pre-clip
gradient norm of every geometry term on two parameter groups (shared DPT head
and Gaussian decoder head), then reports per-source numbers and a recipe
weighted overall result.  Suggested coefficients follow the A5 0.5/0.3/0.2
relative-gradient targets and are NEVER applied automatically.  Non-finite or
zero/low-hit results mark the run blocked and exit non-zero.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
A6 = None
TERMS = ("input_distance", "target_depth", "target_coverage",
         "chamfer", "chamfer_p_to_gt", "chamfer_gt_to_p")
GROUPS = ("dpt_head", "gaussian_head")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256_obj(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _median(xs: list[float]) -> float | None:
    v = sorted(float(x) for x in xs if x is not None and math.isfinite(float(x)) and float(x) > 0)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _mean(xs: list[float]) -> float | None:
    v = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return (sum(v) / len(v)) if v else None


def _norm_grad(loss: Any, params: list[torch.nn.Parameter], retain: bool) -> float | None:
    if not torch.is_tensor(loss) or not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    sq = 0.0
    for g in grads:
        if g is None:
            continue
        if not torch.isfinite(g).all():
            return float("nan")
        sq += float(g.detach().float().pow(2).sum().item())
    return math.sqrt(sq)


def _param_groups(model: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    out = {"dpt_head": [], "gaussian_head": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "dpt_head." in name:
            out["dpt_head"].append(p)
        elif "gaussian_decoder." in name:
            out["gaussian_head"].append(p)
    return out


def _aggregate(rows: list[dict[str, Any]], sources: list[str]) -> dict[str, Any]:
    """Per-source and recipe-weighted overall statistics (DL excluded from geometry)."""
    geometry_rows = [r for r in rows if r["source"] != "dl3dv"]
    per_source: dict[str, Any] = {}
    for src in sources:
        sub = [r for r in rows if r["source"] == src]
        if not sub:
            continue
        geo = [r for r in sub if src != "dl3dv"]
        rec: dict[str, Any] = {
            "windows": len(sub),
            "geometry_applicable_windows": len(geo),
            "grad_mean": {g: {} for g in GROUPS},
            "grad_median": {g: {} for g in GROUPS},
            "nonzero_fraction": {g: {} for g in GROUPS},
            "finite_fraction": {g: {} for g in GROUPS},
            "rgb_grad_mean": {g: None for g in GROUPS},
        }
        for g in GROUPS:
            for term in TERMS:
                vals = [r["grad_norm"][g].get(term) for r in geo]
                vals_num = [v for v in vals if v is not None]
                rec["grad_mean"][g][term] = _mean(vals_num)
                rec["grad_median"][g][term] = _median(vals_num)
                n = max(1, len(vals))
                rec["nonzero_fraction"][g][term] = sum(
                    1 for v in vals if v is not None and math.isfinite(v) and v > 0) / n
                rec["finite_fraction"][g][term] = sum(
                    1 for v in vals if v is not None and math.isfinite(v)) / n
            rgb_vals = [r["grad_norm"][g].get("rgb") for r in sub]
            rec["rgb_grad_mean"][g] = _mean([v for v in rgb_vals if v is not None])
        rec["bg_eligible_views"] = sum(int(r["stats"].get("bg", {}).get("eligible_views", 0)) for r in sub)
        rec["bg_enabled_views"] = sum(int(r["stats"].get("bg", {}).get("enabled_views", 0)) for r in sub)
        rec["bg_hit_frac"] = (rec["bg_enabled_views"] / rec["bg_eligible_views"]
                              if rec["bg_eligible_views"] else None)
        rec["n_input_valid_sum"] = sum(int(r["stats"].get("n_input_valid", 0)) for r in geo)
        rec["n_target_valid_sum"] = sum(int(r["stats"].get("n_target_valid", 0)) for r in geo)
        rec["chamfer_gt_points_sum"] = sum(int(r["stats"].get("chamfer_gt_points", 0)) for r in geo)
        rec["chamfer_pred_points_sum"] = sum(int(r["stats"].get("chamfer_pred_points", 0)) for r in geo)
        rec["chamfer_views_sum"] = sum(int(r["stats"].get("chamfer_views", 0)) for r in geo)
        if src == "dl3dv":
            rec["geometry_note"] = "dl3dv_has_no_gt_depth_excluded_from_geometry_denominator"
        per_source[src] = rec

    # Recipe weights are exactly the window counts / total windows.
    total_w = len(rows)
    overall: dict[str, Any] = {
        "windows": total_w,
        "geometry_windows": len(geometry_rows),
        "grad_weighted_mean": {g: {} for g in GROUPS},
        "nonzero_fraction": {g: {} for g in GROUPS},
        "finite_fraction": {g: {} for g in GROUPS},
        "rgb_grad_weighted_mean": {g: None for g in GROUPS},
    }
    for g in GROUPS:
        for term in TERMS:
            # recipe-weighted mean over the 32 windows, DL windows excluded
            # from the geometry denominator (they carry no depth).
            num, den = 0.0, 0
            nz, fin, cnt = 0, 0, 0
            for r in geometry_rows:
                v = r["grad_norm"][g].get(term)
                if v is None:
                    continue
                cnt += 1
                if math.isfinite(v):
                    fin += 1
                    num += v
                    den += 1
                    if v > 0:
                        nz += 1
            overall["grad_weighted_mean"][g][term] = (num / den) if den else None
            overall["nonzero_fraction"][g][term] = (nz / cnt) if cnt else 0.0
            overall["finite_fraction"][g][term] = (fin / cnt) if cnt else 0.0
        rgb_vals = [r["grad_norm"][g].get("rgb") for r in rows]
        overall["rgb_grad_weighted_mean"][g] = _mean([v for v in rgb_vals if v is not None])
    return {"per_source": per_source, "overall": overall}


def _gradient_weights(overall: dict[str, Any], w_in: float,
                      ratios: dict[str, float]) -> tuple[dict[str, Any], dict[str, Any]]:
    by_group: dict[str, dict[str, float | None]] = {g: {} for g in GROUPS}
    for g in GROUPS:
        ref = overall["grad_weighted_mean"][g].get("input_distance")
        for term, ratio in ratios.items():
            val = overall["grad_weighted_mean"][g].get(term)
            if ref and ref > 0 and val and val > 0 and math.isfinite(val):
                by_group[g][term] = float(ratio) * float(w_in) * float(ref) / float(val)
            else:
                by_group[g][term] = None
    suggested = {term: _median([by_group[g][term] for g in GROUPS if by_group[g][term] is not None])
                 for term in ratios}
    return by_group, suggested


def calibration_gate(agg: dict[str, Any], suggested: dict[str, Any]) -> list[str]:
    """Fail-closed checks; returns blocking warnings (empty == OK)."""
    warnings: list[str] = []
    ov = agg["overall"]
    for g in GROUPS:
        for term in TERMS:
            fin = ov["finite_fraction"][g].get(term, 0.0)
            if fin < 1.0:
                warnings.append(f"{g}.{term}: finite_fraction={fin:.3f} < 1.0")
            nz = ov["nonzero_fraction"][g].get(term, 0.0)
            need = 0.5 if term in ("input_distance", "target_depth") else 0.3
            if nz < need:
                warnings.append(f"{g}.{term}: nonzero_fraction={nz:.3f} < {need}")
        if not ov["grad_weighted_mean"][g].get("input_distance"):
            warnings.append(f"{g}.input_distance: zero/missing gradient")
    for term, val in suggested.items():
        if val is None or not math.isfinite(float(val)) or float(val) <= 0:
            warnings.append(f"suggested.{term}: 无法给出有限正系数")
    # background hits: require at least some eligible opaque views to have fired
    bg_elig = sum(v.get("bg_eligible_views", 0) for v in agg["per_source"].values())
    bg_en = sum(v.get("bg_enabled_views", 0) for v in agg["per_source"].values())
    if bg_elig <= 0:
        warnings.append("random_background: 32 窗没有任何合格不透明输入视角（bg_eligible_views=0）")
    elif bg_en <= 0:
        warnings.append("random_background: 有合格视角但 32 窗命中 0 次")
    return warnings


def local_checks() -> dict[str, Any]:
    """CPU-only unit checks for the aggregation/gating helpers (no GPU needed)."""
    rows = []
    for i, src in enumerate(("hypersim", "ue", "gobjaverse", "blendedmvs",
                             "wildrgbd", "scannetpp", "dl3dv")):
        for j in range(2):
            base = 1.0 if src != "dl3dv" else 0.0
            gn = {}
            for g in GROUPS:
                gn[g] = {t: (base * (1.0 + 0.1 * i + 0.01 * j) if src != "dl3dv" else 0.0) for t in TERMS}
                gn[g]["chamfer"] = gn[g]["chamfer_p_to_gt"]
                gn[g]["rgb"] = 1.0
            rows.append({
                "source": src, "grad_norm": gn,
                "stats": {"bg": {"eligible_views": 1 if src != "dl3dv" else 0,
                                 "enabled_views": 1 if src not in ("dl3dv", "gobjaverse") else 0},
                          "n_input_valid": 10, "n_target_valid": 5,
                          "chamfer_gt_points": 4, "chamfer_pred_points": 4, "chamfer_views": 1},
            })
    agg = _aggregate(rows, ["hypersim", "ue", "gobjaverse", "blendedmvs",
                            "wildrgbd", "scannetpp", "dl3dv"])
    by_group, suggested = _gradient_weights(agg["overall"], 1000.0,
                                            {"target_depth": 0.5, "target_coverage": 0.3, "chamfer": 0.2})
    block = calibration_gate(agg, suggested)
    assert agg["overall"]["geometry_windows"] == 12, agg["overall"]["geometry_windows"]
    assert all(s is not None and s > 0 for s in suggested.values()), suggested
    # zero gradient must be blocked
    bad = [dict(r) for r in rows]
    for r in bad:
        r["grad_norm"] = {g: {t: (0.0 if t == "target_depth" else v) for t, v in r["grad_norm"][g].items()}
                          for g in GROUPS}
    agg_bad = _aggregate(bad, ["hypersim", "ue", "gobjaverse", "blendedmvs",
                               "wildrgbd", "scannetpp", "dl3dv"])
    _, sug_bad = _gradient_weights(agg_bad["overall"], 1000.0,
                                   {"target_depth": 0.5, "target_coverage": 0.3, "chamfer": 0.2})
    block_bad = calibration_gate(agg_bad, sug_bad)
    assert any("target_depth" in b for b in block_bad), block_bad
    assert any("suggested.target_depth" in b for b in block_bad), block_bad
    return {"suggested": suggested, "gate_ok": block, "gate_blocked": block_bad}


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
    cfg.training.batch_size_per_gpu = [1]
    cfg.training.stop_steps = 20
    cfg.training.train_steps = max(int(cfg.training.get("train_steps", 20000)), 20)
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
    groups = _param_groups(model)
    if not groups["dpt_head"] or not groups["gaussian_head"]:
        raise SystemExit(f"❌ 找不到标定参数组: dpt={len(groups['dpt_head'])} gauss={len(groups['gaussian_head'])}")
    use_amp = bool(cfg.training.get("use_amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg.training.get("amp_dtype", "bf16")) == "bf16" else torch.float16
    print(f"🧪 [A6 cal] windows={len(windows)} device={device} amp={use_amp} "
          f"dpt_params={len(groups['dpt_head'])} gauss_params={len(groups['gaussian_head'])}", flush=True)

    rows: list[dict[str, Any]] = []
    window_records: list[list[Any]] = []
    for wi, (src, (idx, bucket, seed)) in enumerate(windows):
        window_records.append([src, int(idx), int(bucket), int(seed)])
        sample = ds[(idx, bucket, seed)]
        batch = default_collate([sample])
        inp, tgt = build_input_target_dicts(batch, device)
        model.set_training_step(3000)
        model.zero_grad(set_to_none=True)
        ctx = torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp)
        with ctx:
            _ = model(inp, tgt)
        raw = dict(model._a6_last_raw)
        row: dict[str, Any] = {
            "window": wi, "source": src, "scene": ds.data_path[idx], "sample_seed": int(seed),
            "grad_norm": {g: {} for g in GROUPS},
        }
        all_terms = TERMS + ("rgb",)
        for ti, term in enumerate(all_terms):
            loss = raw.get(term)
            retain = ti < len(all_terms) - 1
            for g in GROUPS:
                row["grad_norm"][g][term] = _norm_grad(loss, groups[g], retain=retain)
        stats = dict(getattr(model, "_a6_last_stats", {}) or {})
        row["stats"] = {k: stats.get(k) for k in (
            "source", "bg", "bg_frac", "vis_weight_mean", "vis_multi_frac", "vis_single_frac",
            "vis_occluded_frac", "vis_unknown_frac", "coverage", "coverage_total",
            "mse_c", "mse_n", "rgb_c", "rgb_n", "input_distance_raw", "target_depth_raw",
            "chamfer_p_to_gt_raw", "chamfer_gt_to_p_raw", "chamfer_ramp", "chamfer_views",
            "chamfer_gt_points", "chamfer_pred_points", "n_input_valid", "n_target_valid",
            "alpha_mean", "opacity_mean", "scale_mean", "regions")}
        rows.append(row)
        print(f"🧪 [A6 cal] {wi + 1:02d}/32 {src:11s} dpt={ {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row['grad_norm']['dpt_head'].items()} } "
              f"gauss={ {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row['grad_norm']['gaussian_head'].items()} }",
              flush=True)
        del raw, inp, tgt, batch, sample
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sources = ["hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv"]
    agg = _aggregate(rows, sources)
    w_in = float(cfg.training.get("a6_input_distance_weight", 1000.0))
    ratios = {"target_depth": 0.5, "target_coverage": 0.3, "chamfer": 0.2}
    by_group, suggested = _gradient_weights(agg["overall"], w_in, ratios)
    warnings = calibration_gate(agg, suggested)
    status = "ok" if not warnings else "blocked"
    payload = {
        "format": "E6-2-A6-calibration-v2",
        "status": status,
        "windows_fixed": 32,
        "window_source_counts": {
            "hypersim": 4, "ue": 6, "gobjaverse": 4, "blendedmvs": 4,
            "wildrgbd": 3, "scannetpp": 6, "dl3dv": 5},
        "step_equivalent": 3000,
        "checkpoint": str(ck), "checkpoint_sha256": _sha256_file(ck),
        "manifest": str(man), "manifest_sha256": _sha256_file(man),
        "config": str(cfg_path), "config_sha256": _sha256_file(cfg_path),
        "windows": window_records, "windows_sha256": _sha256_obj(window_records),
        "input_weight": w_in,
        "relative_gradient_targets": ratios,
        "aggregate": agg,
        "suggested_weights_by_group": by_group,
        "suggested_weights": suggested,
        "warnings": warnings,
        "rows": rows,
    }
    payload["payload_sha256"] = _sha256_obj(payload)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"✅ [A6 cal] {out} status={status} suggested={suggested} warnings={len(warnings)}", flush=True)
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

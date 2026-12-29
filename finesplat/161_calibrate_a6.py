#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 gradient calibration (single GPU, no optimizer update).

For a fixed A6 training window, runs only forward/autograd and measures raw
gradient norms of the four geometry terms on shared DPT and Gaussian-head
parameters.  It also records source counts, visibility classes, coverage masks
and background hits.  Suggested coefficients use A5's 0.5 / 0.3 / 0.2 relative
gradient targets and are never auto-applied to a checkpoint or YAML.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
A6 = None


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _median(xs: list[float]) -> float | None:
    v = sorted(float(x) for x in xs if x is not None and math.isfinite(float(x)) and float(x) > 0)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _norm_grad(loss: torch.Tensor, params: list[torch.nn.Parameter],
               retain: bool) -> float | None:
    if not torch.is_tensor(loss) or not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    sq = 0.0
    saw = False
    for g in grads:
        if g is None:
            continue
        saw = True
        if not torch.isfinite(g).all():
            return float("nan")
        sq += float(g.detach().float().pow(2).sum().item())
    return math.sqrt(sq) if saw else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A6 fixed-window gradient calibration")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    man = Path(a.manifest).resolve()
    if not Path(a.init).is_file():
        raise SystemExit(f"❌ A6 标定 checkpoint 不存在: {a.init}")
    os.chdir(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    global A6
    A6 = _load("_a6_cal_reg", HERE / "156_register_a6_model.py")
    os.environ["HISI_B200_A6_CALIBRATE"] = "1"
    A6.register(repo, verbose=False)
    from src.commands.exp448_entry import A6TwoExpert
    from src.commands.train import build_input_target_dicts
    from src.datasets import get_train_data_loader

    cfg = OmegaConf.load(a.cfg)
    cfg.data.a6_manifest = os.path.abspath(a.manifest)
    cfg.training.num_workers = 0
    cfg.training.stop_steps = max(int(a.batches), 1)
    device = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    model = A6TwoExpert(cfg).to(device)
    model.load_ckpt(a.init)
    model.train()
    tmp_loader = get_train_data_loader(cfg, num_workers=0, shuffle=True, drop_last=False, pin_mem=False)
    dpt_params = [p for n, p in model.named_parameters() if n.startswith("dpt_head.") and p.requires_grad]
    gauss_params = [p for n, p in model.named_parameters() if n.startswith("gaussian_decoder.") and p.requires_grad]
    if not dpt_params or not gauss_params:
        raise SystemExit(f"❌ 找不到标定参数组: dpt={len(dpt_params)} gauss={len(gauss_params)}")
    terms = ("rgb", "mse_c", "mse_n", "perceptual_c", "perceptual_n",
             "input_distance", "target_depth", "target_coverage",
             "chamfer_p_to_gt", "chamfer_gt_to_p", "chamfer")
    rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    use_amp = bool(cfg.training.get("use_amp", True)) and device.type == "cuda"
    for i, batch in enumerate(tmp_loader):
        if i >= int(a.batches):
            break
        inp, tgt = build_input_target_dicts(batch, device)
        model.set_training_step(3000)  # full 2K->3K Chamfer weight
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            _ = model(inp, tgt)
        raw = dict(model._a6_last_raw)
        row: dict[str, Any] = {"batch": i + 1, "grad_norm": {"dpt_head": {}, "gaussian_head": {}},
                               "source_id": inp.get("source_id").detach().cpu().tolist() if inp.get("source_id") is not None else None}
        for ti, term in enumerate(terms):
            loss = raw.get(term)
            if loss is None:
                row["grad_norm"]["dpt_head"][term] = None
                row["grad_norm"]["gaussian_head"][term] = None
            else:
                row["grad_norm"]["dpt_head"][term] = _norm_grad(loss, dpt_params, retain=True)
                row["grad_norm"]["gaussian_head"][term] = _norm_grad(loss, gauss_params, retain=ti < len(terms) - 1)
        stats = getattr(model, "_a6_last_stats", {})
        row["stats"] = {k: stats.get(k) for k in ("bg_frac", "vis_multi_frac", "vis_single_frac",
                                                  "vis_occluded_frac", "vis_unknown_frac",
                                                  "coverage_total", "coverage", "mse_c", "mse_n",
                                                  "input_distance_raw", "target_depth_raw",
                                                  "chamfer_p_to_gt_raw", "chamfer_gt_to_p_raw",
                                                  "alpha_mean", "opacity_mean", "scale_mean")}
        for sid in (row["source_id"] or []):
            source_counts[str(sid)] = source_counts.get(str(sid), 0) + 1
        rows.append(row)
        print(f"🧪 [A6 cal] {i+1}/{a.batches} dpt={row['grad_norm']['dpt_head']} gauss={row['grad_norm']['gaussian_head']}",
              flush=True)
        del raw, inp, tgt, _
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    med: dict[str, dict[str, float | None]] = {"dpt_head": {}, "gaussian_head": {}}
    nonzero_frac: dict[str, dict[str, float]] = {"dpt_head": {}, "gaussian_head": {}}
    for group in ("dpt_head", "gaussian_head"):
        for term in terms:
            vals = [r["grad_norm"][group].get(term) for r in rows]
            med[group][term] = _median([v for v in vals if v is not None])
            good = [v for v in vals if v is not None and math.isfinite(float(v)) and float(v) > 0]
            nonzero_frac[group][term] = float(len(good)) / max(1, len(vals))
    ratios = {"target_depth": 0.5, "target_coverage": 0.3, "chamfer": 0.2}
    w_in = float(cfg.training.get("a6_input_distance_weight", 1000.0))
    by_group: dict[str, dict[str, float | None]] = {"dpt_head": {}, "gaussian_head": {}}
    for group in ("dpt_head", "gaussian_head"):
        ref = med[group].get("input_distance")
        for term, ratio in ratios.items():
            val = med[group].get(term)
            by_group[group][term] = (float(ratio) * w_in * ref / val) if ref and val else None
    suggested = {term: _median([by_group[g].get(term) for g in by_group if by_group[g].get(term) is not None])
                 for term in ratios}
    warnings = []
    for group in ("dpt_head", "gaussian_head"):
        for term in ("input_distance", "target_depth", "target_coverage", "chamfer"):
            if nonzero_frac[group].get(term, 0.0) < 0.5:
                warnings.append(f"{group}.{term}: 非零梯度比例 {nonzero_frac[group].get(term, 0.0):.2f} < 0.5；不据此放大系数")
    out = {
        "format": "E6-2-A6-calibration-v1", "batches": len(rows),
        "checkpoint": str(Path(a.init).resolve()),
        "checkpoint_sha256": hashlib.sha256(Path(a.init).read_bytes()).hexdigest(),
        "manifest": str(man), "manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(),
        "step_equivalent": 3000, "input_weight": w_in,
        "relative_gradient_targets": ratios,
        "gradient_norm_median": med, "nonzero_fraction": nonzero_frac,
        "suggested_weights_by_group": by_group,
        "suggested_weights": suggested, "source_counts": source_counts,
        "warnings": warnings, "rows": rows,
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                 encoding="utf-8", newline="\n")
    print(f"✅ [A6 cal] {p} suggested={suggested} warnings={warnings}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A5 200 步之前/之内的梯度标定：固定窗口测各项梯度范数并给系数建议。"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from statistics import median
from typing import Any

import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _finite_median(xs: list[float]) -> float | None:
    vals = [float(x) for x in xs if x is not None and math.isfinite(float(x)) and float(x) > 0]
    return float(median(vals)) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=16)
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    os.chdir(repo)
    reg = _load("_a5_reg_cal", HERE / "147_register_a5_model.py")
    reg.register(repo, verbose=True)
    from src.datasets import get_train_data_loader
    from src.commands.train import build_input_target_dicts
    from torch import autocast

    cfg = OmegaConf.load(args.cfg)
    cfg.training.num_workers = 0
    Model = sys.modules[reg.ENTRY_MODULE].A5TwoExpert
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ["HISI_B200_A5_CALIBRATE"] = "1"
    model = Model(cfg).to(device)
    rc = model.load_ckpt(args.init)
    if rc != 0:
        raise RuntimeError(f"加载 A2 checkpoint 失败: {args.init}")
    model.train()
    # 2Xplat sampler 明确只允许 shuffle=True；固定随机种子下仍可复现标定窗口。
    loader = get_train_data_loader(cfg, num_workers=0, shuffle=True, drop_last=False, pin_mem=False)
    amp = bool(cfg.training.get("use_amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg.training.get("amp_dtype", "bf16")).lower() == "bf16" else torch.float16
    matches = [(n, p) for n, p in model.named_parameters() if n.endswith("gaussian_decoder.1.weight")]
    if not matches:
        names = [n for n, _ in model.named_parameters() if "gaussian_decoder" in n]
        raise RuntimeError(f"未找到标定参数 gaussian_decoder.1.weight；候选={names[:8]}")
    pname, p = matches[0]
    keys = ("rgb", "input_distance", "target_depth", "target_coverage",
            "chamfer_p_to_gt", "chamfer_gt_to_p")
    rows: list[dict[str, Any]] = []
    for i, batch in enumerate(loader):
        if i >= int(args.batches):
            break
        inp, tgt = build_input_target_dicts(batch, device)
        model.set_training_step(3000)  # 标定 Chamfer 已完全启用后的满权重梯度
        model.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=amp_dtype) if amp else torch.autocast("cpu", enabled=False):
            _ = model(inp, tgt)
        raw = dict(model._a5_last_raw)
        row: dict[str, Any] = {"batch": i + 1}
        for key in keys:
            loss = raw.get(key)
            if loss is None or not torch.isfinite(loss):
                row[key] = None
                continue
            gg = torch.autograd.grad(loss, p, retain_graph=True, allow_unused=True)[0]
            row[key] = None if gg is None else float(gg.detach().float().norm().item())
        rows.append(row)
        print(f"🧪 [A5 cal] {i+1}/{args.batches} " + " ".join(f"{k}={row[k]}" for k in keys), flush=True)
        del raw, inp, tgt, _
        if device.type == "cuda":
            torch.cuda.empty_cache()
    med = {k: _finite_median([r.get(k) for r in rows]) for k in keys}
    ref = med.get("input_distance")
    w_in = float(cfg.training.get("a5_input_distance_weight", 1000.0))
    # model 的 Chamfer 原始项是 0.5*(p+g)；两方向各取 0.2 后，平均项总强度约 0.2×输入项。
    ratios = {"target_depth": 0.5, "target_coverage": 0.3,
              "chamfer_p_to_gt": 0.2, "chamfer_gt_to_p": 0.2}
    suggested: dict[str, float | None] = {}
    for k, ratio in ratios.items():
        if ref and med.get(k):
            suggested[k] = float(ratio * w_in * ref / med[k])
        else:
            suggested[k] = None
    ch_vals = [suggested.get("chamfer_p_to_gt"), suggested.get("chamfer_gt_to_p")]
    suggested["chamfer"] = (sum(v for v in ch_vals if v is not None) / 2.0
                             if all(v is not None for v in ch_vals) else None)
    out = {"format": "E6-2-A5-calibration-v1", "batches": len(rows), "param": pname,
           "gradient_norm_median": med, "input_weight": w_in,
           "target_ratio_to_input": ratios, "suggested_weights": suggested, "rows": rows}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"✅ [A5 cal] {path} suggested={suggested}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

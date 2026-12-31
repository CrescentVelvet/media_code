#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A4 评测：UE 人脸几何/F、Hypersim/WildRGB-D、DL3DV 图像域遗忘。

评测口径见 finesplat/E6_2_A4_FACE_GEOMETRY.md §4。只读权重，不训练；
A4 checkpoint 导出格式与 E8/A1/A2 相同，直接 strict load 原模型。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a4 = _load_file("_a4_core", HERE / "143_a4_geometry_core.py")
m144 = _load_file("_a4_144", HERE / "144_train_a4.py")


def log(*args: Any) -> None:
    print(*args, flush=True)


def fail(msg: str) -> None:
    raise RuntimeError(f"❌ {msg}")


# ---------------------------------------------------------------------------
# 通用工具 / 指标
# ---------------------------------------------------------------------------


def _q(x: torch.Tensor, q: float) -> float:
    if x.numel() == 0:
        return float("nan")
    return float(torch.quantile(x.float().reshape(-1), q))


def _mean(x: torch.Tensor) -> float:
    return float(x.float().mean()) if x.numel() else float("nan")


def _safe_ratio(a: float, b: float) -> float:
    return float(a / b) if b and math.isfinite(b) and math.isfinite(a) else float("nan")


def _psnr_from_mse(mse: torch.Tensor | float) -> float:
    if torch.is_tensor(mse):
        mse = float(mse.detach().float())
    return float(-10.0 * math.log10(max(float(mse), 1e-12)))


def _psnr_group(pred: torch.Tensor, gt: torch.Tensor) -> float:
    return _psnr_from_mse((pred.clamp(0, 1) - gt.clamp(0, 1)).square().mean())


def _psnr_viewavg(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = (pred.clamp(0, 1) - gt.clamp(0, 1)).square().mean(dim=(-3, -2, -1))
    return float((-10.0 * mse.clamp_min(1e-12).log10()).mean())


def _mm(x_norm: torch.Tensor, scale_f: float) -> torch.Tensor:
    return x_norm.float() / float(scale_f) * 1000.0


def _tau_m(d_m: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.full_like(d_m, 0.01), 0.005 * d_m)


def _json_default(x):
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def _write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, default=_json_default) + "\n")


def bootstrap_paired(diffs: list[float], n_boot: int = 2000, seed: int = 777) -> dict[str, Any]:
    vals = np.asarray([d for d in diffs if d is not None and math.isfinite(float(d))], dtype=np.float64)
    if vals.size == 0:
        return {"n": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    boots = vals[idx].mean(axis=1)
    return {"n": int(vals.size), "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "wins": int((vals > 0).sum()), "losses": int((vals < 0).sum()),
            "ties": int((vals == 0).sum())}


def scaled_lpips(gt: torch.Tensor, pred: torch.Tensor, device: torch.device) -> float:
    """固定 AlexNet v0.1，输入 [0,1] 映射到 [-1,1]；逐视角后平均。"""
    if os.environ.get("A4_EVAL_NO_LPIPS", "0") == "1":
        scaled_lpips._disabled = True
        return 0.0
    from lpips import LPIPS
    # 每个进程只建一次；权重散列在 run_config 里记录。
    if not hasattr(scaled_lpips, "_model"):
        model = LPIPS(net="alex", version="0.1").to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        scaled_lpips._model = model
        scaled_lpips._model_sha256 = a4.state_sha256({k: v.detach().cpu() for k, v in model.state_dict().items() if torch.is_tensor(v)})
    fn = scaled_lpips._model
    g = gt.to(device).float().clamp(0, 1) * 2.0 - 1.0
    p = pred.to(device).float().clamp(0, 1) * 2.0 - 1.0
    if g.ndim == 5:  # (B,V,3,H,W)
        g = g.reshape(g.shape[0] * g.shape[1], g.shape[2], g.shape[3], g.shape[4])
        p = p.reshape(p.shape[0] * p.shape[1], p.shape[2], p.shape[3], p.shape[4])
    if g.ndim == 4:
        return float(fn(g, p).mean().detach())
    if g.ndim == 3:
        vals = [float(fn(g[i:i + 1], p[i:i + 1]).mean().detach()) for i in range(g.shape[0])]
        return float(np.mean(vals))
    fail(f"LPIPS 输入维度异常 {tuple(g.shape)}")


def load_ckpt_model(label: str, path: Path, cfg, Model, device: torch.device):
    if not path.is_file():
        fail(f"ckpt 不存在: {label}={path}")
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(ck, dict) and "ema" in ck:
        state = ck["ema"]
        step = int(ck.get("step", ck.get("fwdbwd_pass_step", -1)) or -1)
    elif isinstance(ck, dict):
        state = ck
        step = -1
    else:
        fail(f"无法识别 ckpt 格式: {path}")
    m = Model(cfg)
    info = a4.load_state_compatible(m, state, f"checkpoint {label}")
    m.to(device)
    m.eval()
    m.requires_grad_(False)
    return m, {"label": label, "path": str(path), "sha256": a4.sha256_file(path),
               "step": step, "n_keys": len(state), "missing": list(info["missing"]),
               "unexpected": list(info["unexpected"]),
               "ignored_stale_keys": list(info.get("ignored_stale_keys", []))}


def _forward_a4_eval(model, batch: dict, device: torch.device, return_features: bool = True):
    """只读 A4 兼容前向（同时可加载 E8/A1/A2 原模型）。"""
    inp = {"image": batch["input_image"].to(device), "fxfycxcy": batch["input_fxfycxcy"].to(device),
           "c2w": batch["input_c2w"].to(device)}
    tgt = {"fxfycxcy": batch["target_fxfycxcy"].to(device), "c2w": batch["target_c2w"].to(device)}
    with torch.no_grad():
        g, cams, feats = a4.a4_forward(model, inp, tgt, amp=False, return_features=return_features, train_modes=False)
    return g, cams, feats, inp, tgt


def _target_depth_alpha(g, cams_target, h: int, w: int, model, mode: str = "ray"):
    with torch.no_grad():
        ed, al, metas = a4.rasterize_depth_or_z(
            g, cams_target["c2w"], cams_target["fxfycxcy"], h, w,
            float(model.near_plane), float(model.far_plane),
            int(model.opacity_degree), mode=mode, return_meta=True,
        )
    return ed, al, metas


def _render_rgb_views(model, g, c2w: torch.Tensor, fxfy: torch.Tensor, h: int, w: int):
    with torch.no_grad():
        return model._render_target_views(g, c2w, fxfy, w, h)


def _load_scene_sample(dataset, desc, source, num_targets: int, cfg, rng: np.random.Generator,
                       load_target_images: bool = False, load_regions: bool = False, eval_mode: bool = True):
    return m144.load_window_sample(dataset.scene_paths[source][int(desc["scene_idx"])], source, cfg, rng,
                                   num_inputs=10, num_targets=num_targets,
                                   load_target_images=load_target_images, load_regions=load_regions,
                                   eval_mode=eval_mode, meta=dataset.scene_meta.get(str(dataset.scene_paths[source][int(desc["scene_idx"])]), {}))


# ---------------------------------------------------------------------------
# UE 人脸几何 / 前方贡献 F
# ---------------------------------------------------------------------------


def eval_scene_paths(manifest: dict, source: str, split: str) -> list[Path]:
    ent = manifest["sources"].get(source, {})
    key = {"dev": "dev_list", "test": "test_list", "val": "val_list"}.get(split, "val_list")
    lp = ent.get(key) or ent.get("val_list") or ent.get("dev_list") or ent.get("test_list")
    if not lp:
        return []
    return a4.read_list(lp)


def _fixed_windows(manifest, domain, split, limit=None):
    """Use 91b scene de-duplication, seeds and view selection on the locked lists."""
    selector = _load_file("_a4_91b", HERE / "91b_eval_color_only.py")
    hs = domain == "hypersim"
    key = "val_list" if hs else {"dev": "dev_list", "test": "test_list"}[split]
    count = 12 if hs else 24
    if limit:
        count = min(count, limit)
    cases = selector.windows(manifest["sources"][domain][key], count, hs)
    return {path: (inp, tgt) for _, path, _, inp, tgt in cases}


def _mask_metrics(err_mm: torch.Tensor, mask: torch.Tensor, tau_mm: torch.Tensor, alpha: torch.Tensor):
    n = int(mask.sum().item())
    if n == 0:
        return {"n": 0, "mae_mm": None, "p95_mm": None, "bias_mm": None,
                "front_frac": None, "back_frac": None, "bad_rate": None}
    e = err_mm[mask]
    tm = tau_mm[mask]
    ai = alpha[mask]
    return {
        "n": n,
        "mae_mm": _mean(e.abs()),
        "p95_mm": _q(e.abs(), 0.95),
        "bias_mm": _mean(e),
        "front_frac": _mean(e < -tm),
        "back_frac": _mean(e > tm),
        "bad_rate": _mean(((ai <= 0.5) | (e.abs() > tm)).float()),
    }


def _save_ue_panel(path: Path, D_m: np.ndarray, ED_m: np.ndarray, alpha: np.ndarray,
                   Fm: np.ndarray, valid: np.ndarray, face: np.ndarray):
    from PIL import Image
    valid = valid & face
    if not valid.any():
        return
    ys, xs = np.where(valid)
    y0, y1 = max(0, int(ys.min()) - 8), min(D_m.shape[0], int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(D_m.shape[1], int(xs.max()) + 9)
    d = D_m[y0:y1, x0:x1]
    e = ED_m[y0:y1, x0:x1]
    a = alpha[y0:y1, x0:x1]
    f = Fm[y0:y1, x0:x1]
    lo, hi = float(np.percentile(d[valid[y0:y1, x0:x1]], 2)), float(np.percentile(d[valid[y0:y1, x0:x1]], 98))
    span = max(hi - lo, 1e-6)

    def gray(x, a_, b_):
        return np.clip((x - a_) / max(b_ - a_, 1e-9), 0, 1)

    err = (e - d) * 1000.0
    err_img = np.clip(err / 50.0 * 0.5 + 0.5, 0, 1)
    # 简单连续色带（蓝→白→红）
    def cmap(v):
        v = np.clip(v, 0, 1)
        r = np.clip(2 * v, 0, 1)
        b = np.clip(2 * (1 - v), 0, 1)
        g = 1 - np.abs(2 * v - 1)
        return np.stack([r, g, b], -1)

    panels = [
        cmap(gray(d, lo, hi)),
        cmap(gray(e, lo - 0.05, hi + 0.05)),
        cmap(err_img),
        cmap(np.clip(a, 0, 1)),
        cmap(np.clip(f, 0, 1)),
    ]
    img = np.concatenate(panels, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(img * 255).astype(np.uint8)).save(path)


def _save_ply(path: Path, xyz: np.ndarray, score: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    s = np.clip(score / max(float(np.max(score)), 1e-6), 0, 1) if score.size else np.zeros(len(xyz))
    # 蓝→红；score 0 的点保持灰色，便于看全量场。
    r = np.where(score > 0, np.round(255 * np.clip(2 * s, 0, 1)), 110).astype(np.uint8)
    b = np.where(score > 0, np.round(255 * np.clip(2 * (1 - s), 0, 1)), 110).astype(np.uint8)
    g = np.where(score > 0, np.round(255 * (1 - np.abs(2 * s - 1))), 110).astype(np.uint8)
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, rr, gg, bb in zip(xyz, r, g, b):
            f.write(f"{p[0]:.7g} {p[1]:.7g} {p[2]:.7g} {int(rr)} {int(gg)} {int(bb)}\n")


def _ue_target_mean(targets, key):
    """Average views, keeping decimal thresholds in top-level and nested keys."""
    values = []
    parent, _, field = key.partition(".")
    for row in targets:
        value = row.get(key) if key in row else row.get(parent, {}).get(field)
        if isinstance(value, (int, float)) and math.isfinite(value):
            values.append(value)
    return float(np.mean(values)) if values else None


def _paired_errors(err, reliable, alpha, reference):
    """Use the same intersection for both models, including the reference P95."""
    common = reliable & (alpha > 0.5)
    ref_err = err
    if reference is not None:
        ref_covered, ref_err = reference
        common = common & ref_covered.to(err.device)
        ref_err = ref_err.to(err.device)
    vals = ref_err[common].abs()
    return common, {"mae_mm": _mean(vals) if vals.numel() else None,
                    "p95_mm": _q(vals, 0.95) if vals.numel() else None}


def evaluate_ue_scene(model, label: str, path: Path, cfg, device: torch.device, seed: int,
                      pair_masks: dict | None = None, collect_pair: bool = False,
                      save_visuals: bool = False, visual_dir: Path | None = None, meta=None) -> dict:
    rng = np.random.default_rng(seed)
    sample = m144.load_window_sample(path, "ue", cfg, rng, num_inputs=10, num_targets=2,
                                     load_target_images=save_visuals, load_regions=True, eval_mode=True, meta=meta)
    batch = m144.collate_a4(sample)
    g, cams, feats, inp, tgt = _forward_a4_eval(model, batch, device, return_features=False)
    h, w = int(model.height), int(model.width)
    ed, al, metas = _target_depth_alpha(g, {"c2w": batch["target_c2w"].to(device),
                                            "fxfycxcy": batch["target_fxfycxcy"].to(device)}, h, w, model, "ray")
    Dn = batch["target_depth"][0].to(device)
    V = batch["target_depth_valid"][0].to(device).bool()
    Fmask = batch["target_face_mask"][0].to(device).bool()
    sf = float(batch["input_depth_scale_f"].reshape(-1)[0].item())
    N = int(g.xyz.shape[1])
    per_target = []
    own_masks = {}
    input_hash = m144.input_tensor_hash(batch)
    contrib_total = torch.zeros(N, device=device)
    any_face = Fmask & V
    for t in range(int(Dn.shape[0])):
        reliable = any_face[t]
        d_m = Dn[t] / sf
        ed_m = ed[t] / sf
        err_mm = (ed_m - d_m) * 1000.0
        tau_m = _tau_m(d_m)
        tau_mm = tau_m * 1000.0
        alpha = al[t]
        cov05 = _mean((alpha[reliable] > 0.5).float()) if bool(reliable.any()) else None
        cov09 = _mean((alpha[reliable] > 0.9).float()) if bool(reliable.any()) else None
        own = alpha > 0.5
        key = (str(path), input_hash, int(sample["target_indices"][t]))
        reference = None
        if collect_pair:
            own_masks[key] = ((own & reliable).cpu(), err_mm.cpu())
        elif pair_masks is not None:
            if key not in pair_masks:
                fail(f"UE 缺配对参考窗口 {key}")
            reference = pair_masks[key]
        common, ref_common = _paired_errors(err_mm, reliable, alpha, reference)
        own_m = _mask_metrics(err_mm, reliable & own, tau_mm, alpha)
        all_m = _mask_metrics(err_mm, reliable, tau_mm, alpha)
        common_m = _mask_metrics(err_mm, reliable & common, tau_mm, alpha)
        # F：只让可靠脸内的像素进入 front，by_gauss 也只统计脸区贡献。
        Dmask = torch.where(reliable, Dn[t], torch.full_like(Dn[t], -1e6))
        taumask = torch.where(reliable, a4.tau_from_depth(Dn[t], sf), torch.full_like(Dn[t], 0.01 * sf))
        dirs = g.xyz[0] - batch["target_c2w"][0, t, :3, 3].to(device)[None, :]
        gd = dirs.norm(dim=-1)
        Fm, Am, by = a4.visible_front_from_meta(
            metas[t], N, gd, Dmask, taumask, (h, w), soft=False, return_by_gauss=True, pixel_mask=reliable,
        )
        if by is not None and bool(reliable.any()):
            contrib_total = contrib_total + by
        fvals = Fm[reliable] if bool(reliable.any()) else torch.empty(0, device=device)
        aval = Am[reliable] if bool(reliable.any()) else torch.empty(0, device=device)
        F_stats = {
            "mean": _mean(fvals), "frac_gt_0.05": _mean((fvals > 0.05).float()) if fvals.numel() else None,
            "p95": _q(fvals, 0.95) if fvals.numel() else None,
            "coverage_area_mean": _mean((fvals[aval > 0.5] / aval[aval > 0.5].clamp_min(1e-6)))
            if bool((aval > 0.5).any()) else None,
            "pixels": int(reliable.sum().item()), "nonzero": int((fvals > 1e-6).sum().item()),
        }
        reg = {}
        regs = sample.get("target_regions", [])
        if t < len(regs) and isinstance(regs[t], dict):
            for rn in ("nose", "eyes", "mouth", "contour"):
                if rn in regs[t]:
                    rm = regs[t][rn].to(device) & reliable
                    reg[rn] = _mask_metrics(err_mm, rm, tau_mm, alpha)
                    reg[rn]["coverage"] = _mean((alpha[rm] > 0.5).float()) if bool(rm.any()) else None
        rec = {
            "target": t, "face_valid_pixels": int(reliable.sum().item()),
            "coverage_A_gt_0.5": cov05, "coverage_A_gt_0.9": cov09,
            "all_reliable": all_m, "own_coverage": own_m, "common_coverage": common_m,
            "F": F_stats, "regions": reg, "reference_common": ref_common,
            "mean_F_hotspot": _mean(Fm[reliable]) if bool(reliable.any()) else None,
        }
        per_target.append(rec)
        if save_visuals and t == 0:
            _vdir = Path(visual_dir) if visual_dir is not None else (Path.cwd() / "eval_visuals")
            _vdir.mkdir(parents=True, exist_ok=True)
            _save_ue_panel(_vdir / f"ue_{label}_t0_panel.png",
                           d_m.cpu().numpy(), ed_m.cpu().numpy(), alpha.cpu().numpy(),
                           Fm.cpu().numpy(), V[t].cpu().numpy(), reliable.cpu().numpy())
    # 汇总逐视角 → 场景（仅非空项均值）。
    def avg_nested(key_path: str):
        return _ue_target_mean(per_target, key_path)

    scal = {
        "coverage_A_gt_0.5": avg_nested("coverage_A_gt_0.5"),
        "coverage_A_gt_0.9": avg_nested("coverage_A_gt_0.9"),
        "mae_mm": avg_nested("own_coverage.mae_mm"),
        "p95_mm": avg_nested("own_coverage.p95_mm"),
        "common_mae_mm": avg_nested("common_coverage.mae_mm"),
        "common_p95_mm": avg_nested("common_coverage.p95_mm"),
        "reference_common_mae_mm": avg_nested("reference_common.mae_mm"),
        "reference_common_p95_mm": avg_nested("reference_common.p95_mm"),
        "common_n": avg_nested("common_coverage.n"),
        "bias_mm": avg_nested("own_coverage.bias_mm"),
        "front_frac": avg_nested("own_coverage.front_frac"),
        "back_frac": avg_nested("own_coverage.back_frac"),
        "bad_rate": avg_nested("all_reliable.bad_rate"),
        "F_mean": avg_nested("F.mean"), "F_frac_gt_0.05": avg_nested("F.frac_gt_0.05"),
        "F_p95": avg_nested("F.p95"), "F_over_A": avg_nested("F.coverage_area_mean"),
        "F_pixels": avg_nested("F.pixels"), "F_nonzero": avg_nested("F.nonzero"),
        "n_targets": len(per_target),
    }
    for rn in ("nose", "eyes", "mouth", "contour"):
        scal[f"{rn}_mae_mm"] = None
        scal[f"{rn}_bad_rate"] = None
        vals = [r["regions"][rn]["mae_mm"] for r in per_target if rn in r.get("regions", {}) and r["regions"][rn].get("mae_mm") is not None]
        vals2 = [r["regions"][rn]["bad_rate"] for r in per_target if rn in r.get("regions", {}) and r["regions"][rn].get("bad_rate") is not None]
        scal[f"{rn}_mae_mm"] = float(np.mean(vals)) if vals else None
        scal[f"{rn}_bad_rate"] = float(np.mean(vals2)) if vals2 else None
    # 多视角最高贡献点（按高斯 ID 累加 F，包含来源输入视角）。
    top = []
    if contrib_total.numel():
        k = min(20, N)
        vals, ids = torch.topk(contrib_total, k)
        per_view = max(1, N // int(batch["input_c2w"].shape[1]))
        for val, gid in zip(vals.detach().cpu().tolist(), ids.detach().cpu().tolist()):
            if val <= 0:
                continue
            vi = min(int(gid) // per_view, int(batch["input_indices"].shape[1]) - 1)
            top.append({"gaussian_id": int(gid), "F_total": float(val),
                        "input_view": vi, "input_frame": int(batch["input_indices"].reshape(-1)[vi].item()),
                        "source_view": vi, "hit_count": int((contrib_total > 0).sum().item()) if False else None})
    rec = {
        "scene": sample["scene_name"], "scene_path": str(path), "identity": sample["identity"],
        "source": "ue", "label": label, "scale_f": sf, "input_hash": input_hash,
        "input_indices": [int(x) for x in sample["input_indices"]],
        "target_indices": [int(x) for x in sample["target_indices"]],
        "metrics": scal, "per_target": per_target, "top_gaussians": top,
        "attempts": int(sample.get("attempts", 1)),
    }
    if save_visuals:
        _vdir = Path(visual_dir) if visual_dir is not None else (Path.cwd() / "eval_visuals")
        _vdir.mkdir(parents=True, exist_ok=True)
        xyz = g.xyz[0].detach().cpu().numpy()
        _save_ply(_vdir / f"ue_{label}_all_points.ply", xyz, contrib_total.detach().cpu().numpy())
    if collect_pair:
        rec["_pair_masks"] = own_masks
    return rec


def aggregate_ue(rows: list[dict], value_keys: tuple[str, ...]) -> dict[str, Any]:
    keys = ("coverage_A_gt_0.5", "coverage_A_gt_0.9", "mae_mm", "p95_mm", "common_mae_mm",
            "common_p95_mm", "common_n", "reference_common_mae_mm", "reference_common_p95_mm",
            "bias_mm", "front_frac", "back_frac", "bad_rate",
            "F_mean", "F_frac_gt_0.05", "F_p95", "F_over_A", "F_pixels", "F_nonzero",
            "nose_mae_mm", "eyes_mae_mm", "mouth_mae_mm", "contour_mae_mm",
            "nose_bad_rate", "eyes_bad_rate", "mouth_bad_rate", "contour_bad_rate") + tuple(value_keys)
    by_id: dict[str, list[dict]] = {}
    for r in rows:
        by_id.setdefault(str(r.get("identity", "?")), []).append(r)

    def mean_key(rs, k):
        vals = [float(r["metrics"].get(k)) for r in rs if isinstance(r.get("metrics", {}).get(k), (int, float)) and math.isfinite(float(r["metrics"][k]))]
        return float(np.mean(vals)) if vals else None

    ident_summary = {}
    for ident, rs in sorted(by_id.items()):
        ident_summary[ident] = {k: mean_key(rs, k) for k in keys}
        ident_summary[ident]["n_scenes"] = len(rs)
    identity_equal = {}
    for k in keys:
        vals = [v[k] for v in ident_summary.values() if v.get(k) is not None]
        identity_equal[k] = float(np.mean(vals)) if vals else None
    return {"n_scenes": len(rows), "n_identities": len(by_id),
            "identity_equal": identity_equal, "identities": ident_summary,
            "scene_equal": {k: mean_key(rows, k) for k in keys},
            "worst_scene": sorted([{"scene": r["scene"], "identity": r["identity"], "metrics": r["metrics"]} for r in rows],
                                  key=lambda x: (x["metrics"].get("bad_rate") is None, -(x["metrics"].get("bad_rate") or -1)))[:3]}


# ---------------------------------------------------------------------------
# Hypersim / WildRGB-D / DL3DV
# ---------------------------------------------------------------------------


def reproj_consistency(z_in, a_in, c2w_in, k_in, z_t, a_t, c2w_t, k_t, stride=4):
    """91 号同口径：输入 z 深度反投影→target 投影，与 target 自渲染 z 比较。"""
    H, W = z_in.shape[-2:]
    dev = z_in.device
    ys, xs = torch.meshgrid(torch.arange(0, H, stride, device=dev), torch.arange(0, W, stride, device=dev), indexing="ij")
    ys, xs = ys.reshape(-1), xs.reshape(-1)
    all_rel = []
    for i in range(z_in.shape[0]):
        z = z_in[i][ys, xs]
        ok = (a_in[i][ys, xs] > 0.5) & (z > 1e-6)
        if not bool(ok.any()):
            continue
        fx, fy, cx, cy = [float(v) for v in k_in[i]]
        x = (xs - cx) / fx * z
        y = (ys - cy) / fy * z
        pc = torch.stack([x, y, z], -1)
        pw = pc @ c2w_in[i, :3, :3].T + c2w_in[i, :3, 3]
        for t in range(z_t.shape[0]):
            q = (pw - c2w_t[t, :3, 3]) @ c2w_t[t, :3, :3]
            zq = q[:, 2]
            ok_t = ok & (zq > 1e-6)
            if not bool(ok_t.any()):
                continue
            fxt, fyt, cxt, cyt = [float(v) for v in k_t[t]]
            u = torch.round(q[:, 0] / zq * fxt + cxt).long()
            v = torch.round(q[:, 1] / zq * fyt + cyt).long()
            inb = ok_t & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if not bool(inb.any()):
                continue
            uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
            zt = z_t[t][vc, uc]
            m = inb & (a_t[t][vc, uc] > 0.5) & (zt > 1e-6)
            if bool(m.any()):
                all_rel.append(((zq - zt).abs() / zt)[m])
    if not all_rel:
        return {"cons_absrel": None, "cons_p90": None, "cons_n": 0}
    rel = torch.cat(all_rel)
    return {"cons_absrel": _mean(rel), "cons_p90": _q(rel, 0.9), "cons_n": int(rel.numel())}


def _render_quality(model, g, batch, device):
    h, w = int(model.height), int(model.width)
    r_in = _render_rgb_views(model, g, batch["input_c2w"].to(device), batch["input_fxfycxcy"].to(device), h, w)
    r_out = _render_rgb_views(model, g, batch["target_c2w"].to(device), batch["target_fxfycxcy"].to(device), h, w)
    gi, gt = batch["input_image"].to(device), batch["target_image"].to(device)
    return {
        "self_psnr": _psnr_group(r_in, gi),
        "self_psnr_viewavg": _psnr_viewavg(r_in, gi),
        "heldout_psnr": _psnr_group(r_out, gt),
        "heldout_psnr_viewavg": _psnr_viewavg(r_out, gt),
        "self_lpips": scaled_lpips(gi, r_in, device),
        "heldout_lpips": scaled_lpips(gt, r_out, device),
        "self_mse": float((r_in.clamp(0, 1) - gi).square().mean()),
        "heldout_mse": float((r_out.clamp(0, 1) - gt).square().mean()),
    }


def evaluate_hypersim_scene(model, label: str, path: Path, cfg, device: torch.device, seed: int,
                            index_override=None):
    rng = np.random.default_rng(seed)
    sample = m144.load_window_sample(path, "hypersim", cfg, rng, num_inputs=10, num_targets=10,
                                     load_target_images=True, load_regions=False, eval_mode=True,
                                     index_override=index_override)
    batch = m144.collate_a4(sample)
    g, cams, feats, inp, tgt = _forward_a4_eval(model, batch, device, return_features=False)
    h, w = int(model.height), int(model.width)
    ed, al, _ = _target_depth_alpha(g, {"c2w": batch["target_c2w"].to(device),
                                        "fxfycxcy": batch["target_fxfycxcy"].to(device)}, h, w, model, "ray")
    Dn = batch["target_depth"][0].to(device)
    V = batch["target_depth_valid"][0].to(device).bool()
    sf = float(batch["input_depth_scale_f"].reshape(-1)[0].item())
    valid_c = V & (al > 0.5)
    valid_d = V & (al > 0.05)
    err_m = (ed - Dn) / sf
    absrel = (ed - Dn).abs() / Dn.clamp_min(1e-8)
    floater = ((err_m.abs() > torch.clamp(0.1 * (Dn / sf), min=0.5)) & valid_c).float().sum() / valid_c.float().sum().clamp_min(1)
    q_native = _render_quality(model, g, batch, device)
    rec = {
        "scene": sample["scene_name"], "scene_path": str(path), "source": "hypersim", "label": label,
        "scale_f": sf, "input_hash": m144.input_tensor_hash(batch),
        "input_indices": [int(x) for x in sample["input_indices"]],
        "target_indices": [int(x) for x in sample["target_indices"]],
        "tgt_mae_m": _mean(err_m[valid_c].abs()) if bool(valid_c.any()) else None,
        "tgt_p95_m": _q(err_m[valid_c].abs(), 0.95) if bool(valid_c.any()) else None,
        "tgt_absrel": _mean(absrel[valid_c]) if bool(valid_c.any()) else None,
        "tgt_mae_all_m": _mean(err_m[valid_d].abs()) if bool(valid_d.any()) else None,
        "tgt_cov": _mean(valid_c.float()) if V.numel() else None,
        "tgt_cov_over_valid": float(valid_c.sum().item()) / max(1, int(V.sum().item())),
        "tgt_floater": float(floater.detach()),
        "n_target_valid": int(V.sum().item()),
        "n_target_covered": int(valid_c.sum().item()),
        **q_native,
    }
    return rec


def evaluate_wildrgbd_scene(model, label: str, path: Path, cfg, device: torch.device, seed: int,
                           category: str | None = None, *, index_override=None):
    rng = np.random.default_rng(seed)
    sample = m144.load_window_sample(path, "wildrgbd", cfg, rng, num_inputs=10, num_targets=0,
                                     load_target_images=False, load_regions=False, eval_mode=True,
                                     index_override=index_override)
    batch = m144.collate_a4(sample)
    g, cams, feats, inp, tgt = _forward_a4_eval(model, batch, device, return_features=False)
    h, w = int(model.height), int(model.width)
    s = int(getattr(model.appearance_expert, "gaussian_stride", 1) or 1)
    dist = a4.recover_dist_map(g.xyz, batch["input_c2w"].to(device), h // s, w // s)
    gt = a4.downsample_cells(batch["input_depth"].to(device), s)
    valid = a4.downsample_cells(batch["input_depth_valid"].to(device).bool(), s)
    sf = float(batch["input_depth_scale_f"].reshape(-1)[0].item())
    ok = valid & torch.isfinite(dist) & (gt > 0)
    err_m = (dist - gt).abs() / sf
    absrel = (dist - gt).abs() / gt.clamp_min(1e-8)
    rec = {
        "scene": sample["scene_name"], "scene_path": str(path), "source": "wildrgbd", "label": label,
        "category": category or sample.get("identity") or "unknown", "scale_f": sf,
        "input_hash": m144.input_tensor_hash(batch),
        "input_indices": [int(x) for x in sample["input_indices"]],
        "in_mae_m": _mean(err_m[ok]) if bool(ok.any()) else None,
        "in_p95_m": _q(err_m[ok], 0.95) if bool(ok.any()) else None,
        "in_absrel": _mean(absrel[ok]) if bool(ok.any()) else None,
        "valid_frac": _mean(valid.float()) if valid.numel() else None,
        "pred_valid_frac": _mean((torch.isfinite(dist) & (dist > 0)).float()) if dist.numel() else None,
        "n_valid_cells": int(ok.sum().item()),
    }
    return rec


def feature_drift(model, ref_model, batch: dict, device: torch.device) -> dict[str, Any]:
    g, _c, f1, inp, tgt = _forward_a4_eval(model, batch, device, return_features=True)
    gr, _cr, f0, _i, _t = _forward_a4_eval(ref_model, batch, device, return_features=True)
    out = {}
    for name in ("s3_patch_tokens", "dpt_out"):
        a = f1[name].float()
        b = f0[name].float()
        if tuple(a.shape) != tuple(b.shape):
            fail(f"feature {name} shape 不一致 {tuple(a.shape)} vs {tuple(b.shape)}")
        # (V, L, D) -> per-view cosine / norm ratio
        v = int(f1["v"])
        a = a.reshape(v, -1, a.shape[-1])
        b = b.reshape(v, -1, b.shape[-1])
        cos = F.cosine_similarity(a, b, dim=-1)
        na = a.norm(dim=-1)
        nb = b.norm(dim=-1)
        ratios = na / nb.clamp_min(1e-8)
        per_view = []
        for i in range(v):
            per_view.append({
                "cos_mean": _mean(cos[i]), "cos_p10": _q(cos[i], 0.10),
                "norm_ratio_median": float(torch.median(ratios[i]).item()) if ratios[i].numel() else None,
            })
        out[name] = {
            "cos_mean": float(np.mean([x["cos_mean"] for x in per_view])),
            "cos_p10": float(np.mean([x["cos_p10"] for x in per_view])),
            "norm_ratio_median": float(np.median([x["norm_ratio_median"] for x in per_view])),
            "per_view": per_view,
            "shape": list(f1[name].shape),
        }
    return out


def evaluate_dl3dv_scene(model, label: str, ref_model, ref_label: str, path: Path, cfg,
                         device: torch.device, seed: int, want_features: bool = True, index_override=None):
    rng = np.random.default_rng(seed)
    sample = m144.load_window_sample(path, "dl3dv", cfg, rng, num_inputs=10, num_targets=10,
                                     load_target_images=True, load_regions=False, eval_mode=True,
                                     index_override=index_override)
    batch = m144.collate_a4(sample)
    g, _c, _f, inp, tgt = _forward_a4_eval(model, batch, device, return_features=False)
    h, w = int(model.height), int(model.width)
    z_in, a_in, _ = _target_depth_alpha(
        g, {"c2w": batch["input_c2w"].to(device), "fxfycxcy": batch["input_fxfycxcy"].to(device)},
        h, w, model, "z")
    z_t, a_t, _ = _target_depth_alpha(
        g, {"c2w": batch["target_c2w"].to(device), "fxfycxcy": batch["target_fxfycxcy"].to(device)},
        h, w, model, "z")
    # batch 是 B=1 的 collate 张量，reproj_consistency 按 (V,4,4)/(V,4) 遍历。
    cons = reproj_consistency(z_in, a_in, batch["input_c2w"][0].to(device), batch["input_fxfycxcy"][0].to(device),
                              z_t, a_t, batch["target_c2w"][0].to(device), batch["target_fxfycxcy"][0].to(device))
    cov = _mean((a_t > 0.5).float())
    zvals = z_t[a_t > 0.5]
    stats = {
        "z_p5": _q(zvals, 0.05), "z_p50": _q(zvals, 0.5), "z_p95": _q(zvals, 0.95),
        "z_cv": float(zvals.std() / zvals.mean().clamp_min(1e-8)) if zvals.numel() else None,
    }
    q = _render_quality(model, g, batch, device)
    rec = {
        "scene": sample["scene_name"], "scene_path": str(path), "source": "dl3dv", "label": label,
        "input_indices": [int(x) for x in sample["input_indices"]],
        "target_indices": [int(x) for x in sample["target_indices"]],
        "coverage_holdout": cov, **stats, **cons, **q,
        "failed": False,
    }
    if want_features and ref_model is not None and os.environ.get("A4_EVAL_NO_FEATURES", "0") != "1":
        rec["feature_drift_vs_" + ref_label] = feature_drift(model, ref_model, batch, device)
    return rec


def _merge_field(g, c):
    from dataclasses import replace
    for k in ("xyz", "feature", "scale", "rotation", "opacity"):
        if tuple(getattr(g, k).shape) != tuple(getattr(c, k).shape):
            fail(f"swap field {k} shape mismatch")
    return replace(g, feature=c.feature)


def evaluate_swap_scene(model_a, model_b, path: Path, cfg, device: torch.device, seed: int,
                        index_override=None):
    """固定颜色/几何交叉组合（G/C）；验证 alpha/ED 与 G 侧逐字段逐位一致。"""
    rng = np.random.default_rng(seed)
    sample = m144.load_window_sample(path, "dl3dv", cfg, rng, num_inputs=10, num_targets=10,
                                     load_target_images=True, load_regions=False, eval_mode=True,
                                     index_override=index_override)
    batch = m144.collate_a4(sample)
    ga, _c, _f, _i, _t = _forward_a4_eval(model_a, batch, device, return_features=False)
    gb, _c2, _f2, _i2, _t2 = _forward_a4_eval(model_b, batch, device, return_features=False)
    h, w = int(model_a.height), int(model_a.width)
    # 记录 A/B 两个几何源各自的 alpha/ED 基准（不把 B 的几何与 A 的基准混比）。
    base = {}
    for side, g, m in (("A", ga, model_a), ("B", gb, model_b)):
        ed, al, _ = _target_depth_alpha(
            g, {"c2w": batch["target_c2w"].to(device), "fxfycxcy": batch["target_fxfycxcy"].to(device)},
            h, w, m, "ray")
        base[side] = {"ed": ed, "al": al, "geom": {k: getattr(g, k).detach().clone() for k in ("xyz", "scale", "rotation", "opacity")}}
    combined = {
        "A/A": ("A", model_a, ga), "B/B": ("B", model_b, gb),
        "A_geom_B_color": ("A", model_a, _merge_field(ga, gb)),
        "B_geom_A_color": ("B", model_b, _merge_field(gb, ga)),
    }
    gi = batch["input_image"].to(device)
    gt = batch["target_image"].to(device)
    out = {}
    for name, (gside, m, g) in combined.items():
        r_out = _render_rgb_views(m, g, batch["target_c2w"].to(device), batch["target_fxfycxcy"].to(device), h, w)
        r_in = _render_rgb_views(m, g, batch["input_c2w"].to(device), batch["input_fxfycxcy"].to(device), h, w)
        ed, al, _ = _target_depth_alpha(
            g, {"c2w": batch["target_c2w"].to(device), "fxfycxcy": batch["target_fxfycxcy"].to(device)},
            h, w, m, "ray")
        geom_diff = {k: (a4._max_abs(getattr(g, k), base[gside]["geom"][k]) or 0.0)
                     for k in ("xyz", "scale", "rotation", "opacity")}
        out[name] = {
            "geom_side": gside, "color_side": "A" if name in ("A/A", "A_geom_B_color") else "B",
            "self_psnr": _psnr_group(r_in, gi), "heldout_psnr": _psnr_group(r_out, gt),
            "self_lpips": scaled_lpips(gi, r_in, device), "heldout_lpips": scaled_lpips(gt, r_out, device),
            "alpha_max_abs_vs_G_base": a4._max_abs(al, base[gside]["al"]) or 0.0,
            "ed_max_abs_vs_G_base": a4._max_abs(ed, base[gside]["ed"]) or 0.0,
            "geom_max_abs_vs_G_base": max(geom_diff.values()),
            "geom_field_max_abs_vs_G_base": geom_diff,
        }
    return {"scene": sample["scene_name"], "scene_path": str(path), "combinations": out}


# ---------------------------------------------------------------------------
# 汇总 / 主入口
# ---------------------------------------------------------------------------


def _metric_deltas(metric, diffs):
    report = bootstrap_paired(diffs)
    if report["n"]:
        if metric == "bias_mm" or metric.startswith("z_"):
            # Signed bias and depth quantiles have no monotone direction.
            report["wins"] = report["losses"] = None
        elif (metric.endswith(("_mm", "_mae_m", "_p95_m", "_lpips", "_absrel", "_rate", "_floater", "_p90"))
              or metric.startswith("F_") or metric in ("front_frac", "back_frac")):
            report["wins"], report["losses"] = report["losses"], report["wins"]
    return report


def _ue_paired_metric(rows, refs, metric):
    by_id = {}
    by_scene = {}
    for row in rows:
        path, cur = row["scene_path"], row["metrics"]
        if path not in refs:
            continue
        x = cur.get(metric)
        y = (cur.get("reference_" + metric) if metric in ("common_mae_mm", "common_p95_mm")
             else refs[path].get(metric))
        if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
            continue
        by_scene[path] = float(x - y)
        by_id.setdefault(row["identity"], []).append(by_scene[path])
    means = {k: float(np.mean(v)) for k, v in by_id.items()}
    return dict(_metric_deltas(metric, list(means.values())), by_identity=means, by_scene=by_scene)


def _paired_summary(by_label: dict[str, list[dict]], ref_label: str | None,
                    metrics: tuple[str, ...]) -> dict[str, Any]:
    labels = list(by_label)
    out = {}
    for label in labels:
        rows = by_label[label]
        out[label] = {}
        for k in metrics:
            vals = [float(r.get(k)) for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
            out[label][k] = float(np.mean(vals)) if vals else None
    pairs = {}
    if ref_label and ref_label in by_label:
        ref_rows = {r["scene_path"]: r for r in by_label[ref_label]}
        for label in labels:
            if label == ref_label:
                continue
            cur_rows = {r["scene_path"]: r for r in by_label[label]}
            pairs[f"{label}-{ref_label}"] = {}
            for k in metrics:
                ds = []
                for s in sorted(set(ref_rows) & set(cur_rows)):
                    a, b = cur_rows[s].get(k), ref_rows[s].get(k)
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(float(a)) and math.isfinite(float(b)):
                        ds.append(float(a) - float(b))
                pairs[f"{label}-{ref_label}"][k] = _metric_deltas(k, ds)
    return {"labels": out, "paired_vs": pairs}


def _write_summary(out: Path, summary: dict):
    _write_json(out / "summary.json", summary)
    lines = ["# E6-2-A4 评测汇总", ""]
    for dom, data in summary.get("domains", {}).items():
        lines += [f"## {dom}", ""]
        if data.get("status") != "ok":
            lines.append(f"- 状态：{data.get('status')}（{data.get('reason', '')}）")
            lines.append("")
            continue
        if "labels" in data:
            lines.append("| 模型 | 关键指标 |")
            lines.append("|---|---|")
            for lab, vals in data["labels"].items():
                lines.append(f"| {lab} | " + ", ".join(f"{k}={v}" for k, v in vals.items() if v is not None) + " |")
            lines.append("")
            if data.get("paired_vs"):
                for pair, pd in data["paired_vs"].items():
                    lines.append(f"### 配对差 {pair}（A4/候选 − 参照）")
                    for k, v in pd.items():
                        if v.get("n"):
                            lines.append(f"- {k}: mean={v['mean']:.6g}, CI95={v['ci95']}, n={v['n']}, wins/losses={v['wins']}/{v['losses']}")
                    lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A4 UE/Hypersim/WildRGB-D/DL3DV 评测")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="LABEL=PATH，可重复；第一个为参照")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--domains", default="ue,hypersim,wildrgbd,dl3dv")
    ap.add_argument("--pair-ref", default="", help="UE 共同覆盖 / 配对参照标签（通常 A2_60K）")
    ap.add_argument("--feature-ref", default="", help="DL3DV 特征漂移参照（默认第一个 ckpt）")
    ap.add_argument("--swap-model", default="", help="DL3DV 固定颜色交叉组合的候选模型标签")
    ap.add_argument("--swap-ref", default="", help="DL3DV 固定颜色交叉组合的参照标签")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-visuals", action="store_true")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    repo, cfg_path, manifest_path, out = (Path(a.repo).resolve(), Path(a.cfg).resolve(),
                                          Path(a.manifest).resolve(), Path(a.out).resolve())
    out.mkdir(parents=True, exist_ok=True)
    m144._ensure_imports(repo)
    manifest = m144.load_manifest(manifest_path)
    cfg = m144.load_config(cfg_path, manifest, repo)
    Model = m144._model_class(repo)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {}
    for item in a.ckpt:
        if "=" not in item:
            raise SystemExit(f"❌ --ckpt 格式应为 LABEL=PATH: {item}")
        lab, p = item.split("=", 1)
        if lab in ckpts:
            raise SystemExit(f"❌ 重复标签 {lab}")
        ckpts[lab] = Path(p).expanduser().resolve()
    labels = list(ckpts)
    ref_label = labels[0]
    domains = [x.strip() for x in a.domains.split(",") if x.strip()]
    t0 = time.time()
    summary: dict[str, Any] = {"format": "E6-2-A4-eval-v1", "split": a.split,
                               "ckpts": {l: {"path": str(p), "sha256": a4.sha256_file(p)} for l, p in ckpts.items()},
                               "reference_label": ref_label, "domains": {}}
    metric_sets = {
        "ue": ("coverage_A_gt_0.5", "coverage_A_gt_0.9", "mae_mm", "p95_mm",
               "common_mae_mm", "common_p95_mm", "bias_mm", "front_frac", "back_frac",
               "bad_rate", "F_mean", "F_frac_gt_0.05", "F_p95", "F_over_A",
               "nose_mae_mm", "eyes_mae_mm", "mouth_mae_mm", "contour_mae_mm"),
        "hypersim": ("tgt_mae_m", "tgt_p95_m", "tgt_absrel", "tgt_cov", "tgt_cov_over_valid",
                     "tgt_floater", "self_psnr", "heldout_psnr", "self_lpips", "heldout_lpips"),
        "wildrgbd": ("in_mae_m", "in_p95_m", "in_absrel", "valid_frac", "pred_valid_frac"),
        "dl3dv": ("coverage_holdout", "z_p5", "z_p50", "z_p95", "z_cv",
                  "cons_absrel", "cons_p90", "cons_n", "self_psnr", "heldout_psnr",
                  "self_lpips", "heldout_lpips"),
    }
    pair_ref_label = a.pair_ref or ("A2_60K" if "A2_60K" in labels else ref_label)
    if "ue" in domains and pair_ref_label not in labels:
        fail(f"UE 缺配对参考权重 {pair_ref_label}")
    pair_masks = {}
    models_cache_meta = {}
    # 域循环：每域只保留当前 + 参照，避免多个大模型常驻显存。
    for domain in domains:
        if domain == "ue":
            paths = eval_scene_paths(manifest, "ue", a.split)
            if a.limit:
                paths = paths[:a.limit]
            if not paths:
                summary["domains"]["ue"] = {"status": "missing", "reason": "UE dev/test list 为空"}
                if a.strict:
                    fail("strict: UE dev/test list 为空")
                continue
            order = list(labels)
            if pair_ref_label and pair_ref_label in order:
                order.remove(pair_ref_label)
                order.insert(0, pair_ref_label)
            by_label = {}
            all_fail = {}
            for lab in order:
                model, meta = load_ckpt_model(lab, ckpts[lab], cfg, Model, device)
                models_cache_meta[lab] = meta
                rows = []
                collect = lab == pair_ref_label
                for si, path in enumerate(paths):
                    try:
                        r = evaluate_ue_scene(model, lab, path, cfg, device, a4.TRAIN_SEED + 10000 + si,
                                              pair_masks=pair_masks, collect_pair=collect,
                                              save_visuals=a.save_visuals,
                                              visual_dir=out / "eval_visuals" / f"ue_{si:03d}",
                                              meta=manifest.get("scene_meta", {}).get(str(path)))
                        if collect:
                            for k, v in r.pop("_pair_masks", {}).items():
                                pair_masks[k] = v
                        else:
                            r.pop("_pair_masks", None)
                        rows.append(r)
                        _append_jsonl(out / "per_scene" / "ue" / f"{lab}.jsonl", r)
                    except Exception as exc:
                        all_fail[lab] = f"{type(exc).__name__}: {exc}"
                        _append_jsonl(out / "per_scene" / "ue" / "failures.jsonl",
                                      {"label": lab, "scene": str(path), "error": f"{type(exc).__name__}: {exc}"})
                by_label[lab] = rows
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if a.strict and all_fail:
                fail(f"strict: UE 有失败窗口 {all_fail}")
            if sum(len(v) for v in by_label.values()) == 0:
                summary["domains"]["ue"] = {"status": "failed", "reason": str(all_fail)[:1000]}
                if a.strict:
                    fail(f"strict: UE 评测全部失败: {all_fail}")
                continue
            # 以各模型场景级 metrics 做身份等权汇总。
            label_agg = {}
            for lab, rows in by_label.items():
                if not rows:
                    continue
                label_agg[lab] = aggregate_ue(rows, metric_sets["ue"])
            # Average matched cases per identity before bootstrapping identities.
            ref = pair_ref_label if pair_ref_label in by_label and by_label[pair_ref_label] else ref_label
            paired = {}
            if ref in by_label and by_label[ref]:
                rr = {r["scene_path"]: r["metrics"] for r in by_label[ref]}
                for lab, rows in by_label.items():
                    if lab == ref:
                        continue
                    paired[f"{lab}-{ref}"] = {}
                    for k in metric_sets["ue"]:
                        paired[f"{lab}-{ref}"][k] = _ue_paired_metric(rows, rr, k)
            summary["domains"]["ue"] = {
                "status": "ok", "n_scenes": len(paths), "labels": {},
                "identity_equal": {lab: v["identity_equal"] for lab, v in label_agg.items()},
                "identities": {lab: v["identities"] for lab, v in label_agg.items()},
                "pair_reference": ref, "paired_vs": paired, "failures": all_fail,
            }
            # 兼容 _write_summary 的 label 表。
            summary["domains"]["ue"]["labels"] = {lab: v["identity_equal"] for lab, v in label_agg.items()}
            _write_json(out / "ue_summary.json", summary["domains"]["ue"])
            log(f"✅ UE dev 场景 {len(paths)}，模型 {list(label_agg)}")
            continue
        if domain == "hypersim":
            windows = _fixed_windows(manifest, domain, a.split, a.limit)
            paths = list(windows)
            if not paths:
                summary["domains"]["hypersim"] = {"status": "missing", "reason": "Hypersim val_list 为空"}
                if a.strict:
                    fail("strict: Hypersim val_list 为空")
                continue
            by_label = {}
            for lab in labels:
                model, meta = load_ckpt_model(lab, ckpts[lab], cfg, Model, device)
                models_cache_meta[lab] = meta
                rows = []
                for si, p in enumerate(paths):
                    try:
                        r = evaluate_hypersim_scene(model, lab, p, cfg, device, a4.TRAIN_SEED + 20000 + si,
                                                   index_override=windows[p])
                        rows.append(r)
                        _append_jsonl(out / "per_scene" / "hypersim" / f"{lab}.jsonl", r)
                    except Exception as exc:
                        _append_jsonl(out / "per_scene" / "hypersim" / "failures.jsonl",
                                      {"label": lab, "scene": str(p), "error": f"{type(exc).__name__}: {exc}"})
                by_label[lab] = rows
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            summary["domains"]["hypersim"] = {"status": "ok", "n_scenes": len(paths),
                                               **_paired_summary(by_label, ref_label, metric_sets["hypersim"])}
            if a.strict and any(len(rows) != len(paths) for rows in by_label.values()):
                fail("strict: Hypersim 存在漏评窗口")
            continue
        if domain == "wildrgbd":
            paths = eval_scene_paths(manifest, "wildrgbd", "val")
            if a.limit:
                paths = paths[:a.limit]
            if not paths:
                summary["domains"]["wildrgbd"] = {"status": "missing", "reason": "WildRGB-D val_list 为空"}
                if a.strict:
                    fail("strict: WildRGB-D val_list 为空")
                continue
            by_label = {}
            for lab in labels:
                model, meta = load_ckpt_model(lab, ckpts[lab], cfg, Model, device)
                models_cache_meta[lab] = meta
                rows = []
                for si, p in enumerate(paths):
                    cat = (manifest.get("scene_meta") or {}).get(str(p), {}).get("category")
                    try:
                        r = evaluate_wildrgbd_scene(model, lab, p, cfg, device, a4.TRAIN_SEED + 30000 + si, cat)
                        rows.append(r)
                        _append_jsonl(out / "per_scene" / "wildrgbd" / f"{lab}.jsonl", r)
                    except Exception as exc:
                        _append_jsonl(out / "per_scene" / "wildrgbd" / "failures.jsonl",
                                      {"label": lab, "scene": str(p), "error": f"{type(exc).__name__}: {exc}"})
                by_label[lab] = rows
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            cats = {}
            for lab, rows in by_label.items():
                for r in rows:
                    cats.setdefault(str(r.get("category", "unknown")), []).append(r)
            summary["domains"]["wildrgbd"] = {"status": "ok", "n_scenes": len(paths),
                                               **_paired_summary(by_label, ref_label, metric_sets["wildrgbd"]),
                                               "by_category": {c: _paired_summary({l: [r for r in bbylab if r.get("category") == c]
                                                                                   for l, bbylab in by_label.items()},
                                                                                  ref_label, metric_sets["wildrgbd"])
                                                               for c in sorted({str(r.get("category", "unknown")) for rr in by_label.values() for r in rr})}}
            if a.strict and any(len(rows) != len(paths) for rows in by_label.values()):
                fail("strict: WildRGB-D 存在漏评窗口")
            continue
        if domain == "dl3dv":
            key = "dev_list" if a.split == "dev" else "test_list"
            windows = _fixed_windows(manifest, domain, a.split, a.limit)
            paths = list(windows)
            if not paths:
                summary["domains"]["dl3dv"] = {"status": "missing",
                                               "reason": f"DL3DV {key} 为空；DL3DV 只用于评测，不进入训练"}
                if a.strict:
                    fail(f"strict: DL3DV {key} 为空")
                continue
            fref = a.feature_ref or ref_label
            ref_model, meta_r = load_ckpt_model(fref, ckpts[fref], cfg, Model, device)
            models_cache_meta[fref] = meta_r
            by_label = {}
            for lab in labels:
                if lab == fref:
                    model = ref_model
                else:
                    model, meta = load_ckpt_model(lab, ckpts[lab], cfg, Model, device)
                    models_cache_meta[lab] = meta
                rows = []
                for si, p in enumerate(paths):
                    try:
                        r = evaluate_dl3dv_scene(model, lab, ref_model, fref, p, cfg, device,
                                                 a4.TRAIN_SEED + 40000 + si, want_features=True,
                                                 index_override=windows[p])
                        rows.append(r)
                        _append_jsonl(out / "per_scene" / "dl3dv" / f"{lab}.jsonl", r)
                    except Exception as exc:
                        _append_jsonl(out / "per_scene" / "dl3dv" / "failures.jsonl",
                                      {"label": lab, "scene": str(p), "error": f"{type(exc).__name__}: {exc}"})
                by_label[lab] = rows
                if lab != fref:
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            # 特征漂移单独汇总（嵌套字段）。
            feat_sum = {}
            for lab, rows in by_label.items():
                fd = {}
                for fk in ("s3_patch_tokens", "dpt_out"):
                    keyn = f"feature_drift_vs_{fref}"
                    vals = [r.get(keyn, {}).get(fk) for r in rows if r.get(keyn, {}).get(fk)]
                    if vals:
                        fd[fk] = {
                            "cos_mean": float(np.mean([v["cos_mean"] for v in vals])),
                            "cos_p10": float(np.mean([v["cos_p10"] for v in vals])),
                            "norm_ratio_median": float(np.median([v["norm_ratio_median"] for v in vals])),
                            "worst_scene_cos": min(vals, key=lambda v: v["cos_mean"])["cos_mean"],
                        }
                feat_sum[lab] = fd
            summary["domains"]["dl3dv"] = {"status": "ok", "n_scenes": len(paths),
                                            "feature_ref": fref,
                                            **_paired_summary(by_label, ref_label, metric_sets["dl3dv"]),
                                            "feature_drift": feat_sum}
            # 固定颜色/几何交换。
            if a.swap_model and a.swap_ref and all(l in ckpts for l in (a.swap_model, a.swap_ref)):
                ma, _ = load_ckpt_model(a.swap_model, ckpts[a.swap_model], cfg, Model, device)
                mb, _ = load_ckpt_model(a.swap_ref, ckpts[a.swap_ref], cfg, Model, device)
                swaps = []
                for si, p in enumerate(paths[:min(len(paths), 4)]):
                    try:
                        swaps.append(evaluate_swap_scene(ma, mb, p, cfg, device, a4.TRAIN_SEED + 50000 + si,
                                                         index_override=windows[p]))
                    except Exception as exc:
                        swaps.append({"scene": str(p), "error": f"{type(exc).__name__}: {exc}"})
                summary["domains"]["dl3dv"]["swap"] = swaps
                _append_jsonl(out / "swap_combinations.jsonl", swaps)
                del ma, mb
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del ref_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if a.strict and any(len(rows) != len(paths) for rows in by_label.values()):
                fail("strict: DL3DV 存在漏评窗口")
            continue
        raise SystemExit(f"❌ 未知域名 {domain}")
    # LPIPS 权重散列、运行配置、汇总。
    summary["lpips"] = {"net": "alex", "version": "0.1",
                        "state_sha256": getattr(scaled_lpips, "_model_sha256", None)}
    summary["elapsed_s"] = time.time() - t0
    summary["ckpt_load_info"] = models_cache_meta
    summary["manifest"] = str(manifest_path)
    summary["manifest_sha256"] = manifest.get("_sha256")
    _write_json(out / "run_config.json", {k: summary[k] for k in ("format", "split", "ckpts", "reference_label", "manifest", "manifest_sha256", "lpips")})
    _write_summary(out, summary)
    _write_json(out / "timing.json", {"elapsed_s": summary["elapsed_s"]})
    log(f"✅ E6-2-A4 eval 完成：{summary['elapsed_s']:.1f}s → {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        pass

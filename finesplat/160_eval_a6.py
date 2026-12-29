#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 specialized evaluation (read-only, raw metrics, white background).

The evaluator never calls the A6 training loss and never applies training
weights.  It reuses the A4/A5 raw forward protocol and adds:
  * Hisilicon 34-case 10-input 704 replay PSNR/LPIPS, case25 fixed crops and
     9 adjacent-camera midpoints, input/midpoint low-alpha areas;
  * UE identity-equal foreground coverage/F/geometry;
  * Hypersim depth/coverage/floater plus optional wall/floor mask metrics and
    Gaussian expansion / visible-contribution proxies;
  * DL3DV held-out PSNR/LPIPS and cross-view depth consistency;
  * WildRGB-D original 30-scene validation and expanded category validation
    reported separately with per-category metrics.

All metrics are raw (no mask weighting, no random background in evaluation).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict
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

# A5 §9.3 fixed rectangles in the 704x704 output coordinate system (right/bottom exclusive).
CASE25_RECTS = {
    "face": (140, 36, 344, 243),
    "frame": (140, 98, 329, 163),
    "hand": (215, 609, 397, 704),
    "watch": (390, 580, 471, 681),
    "face_rect": (140, 36, 344, 243),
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


def _mean(vals: list[float | None]) -> float | None:
    v = [float(x) for x in vals if x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None


def _low_alpha_stats(alpha: torch.Tensor) -> dict[str, float | None]:
    if alpha.numel() == 0:
        return {"alpha_mean": None, "alpha_lt_0.90": None, "alpha_lt_0.99": None}
    a = alpha.detach().float().reshape(-1)
    return {"alpha_mean": float(a.mean()), "alpha_lt_0.90": float((a < 0.90).float().mean()),
            "alpha_lt_0.99": float((a < 0.99).float().mean())}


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
    # Evaluation uses raw A4/A6 forward only; disable training loss modules.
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
    if isinstance(ent, list):
        return [Path(x) for x in ent]
    # Compatibility with A4 manifest and direct keys.
    sources = manifest.get("sources") or {}
    fallback = {
        "hypersim_val": ("hypersim", "val_list"),
        "wildrgbd_original": ("wildrgbd", "val_list"),
        "wildrgbd_expanded": ("wildrgbd", "val_list"),
        "dl3dv_dev": ("dl3dv", "dev_list"),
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


def _gaussian_expansion(g, c2w: torch.Tensor, fxfy: torch.Tensor, h: int, w: int) -> dict[str, Any]:
    if g.xyz.numel() == 0:
        return {"gaussian_scale_mean": None, "gaussian_scale_p50": None,
                "gaussian_scale_p95": None, "opacity_mean": None,
                "proj_sigma_px_p50": None, "proj_sigma_px_p95": None}
    scale = g.scale[0].detach().float().exp()
    op = g.opacity[0].detach().float().sigmoid().mean(dim=(-1, -2)) if g.opacity.ndim >= 3 else g.opacity[0].detach().float()
    cam = c2w[0, :3, 3].float()
    xyz = g.xyz[0].detach().float()
    rel = xyz - cam[None, :]
    z = rel @ c2w[0, :3, 2].float()
    z = z.abs().clamp_min(1e-4)
    f = torch.sqrt(fxfy[0, :2].float().prod()).clamp_min(1.0)
    sig = f * scale.max(dim=-1).values / z
    return {
        "gaussian_scale_mean": float(scale.mean()),
        "gaussian_scale_p50": float(torch.quantile(scale.reshape(-1), 0.5)),
        "gaussian_scale_p95": float(torch.quantile(scale.reshape(-1), 0.95)),
        "opacity_mean": float(op.mean()),
        "proj_sigma_px_p50": float(torch.quantile(sig.reshape(-1), 0.5)),
        "proj_sigma_px_p95": float(torch.quantile(sig.reshape(-1), 0.95)),
    }


def _visible_contribution_stats(g, ed, al, target_c2w, target_fxfy, target_depth,
                                target_valid, sf: float, h: int, w: int,
                                metas) -> dict[str, Any]:
    if not metas or target_depth is None or target_valid is None:
        return {"visible_contrib_frac": None, "visible_contrib_scale_mean": None}
    N = int(g.xyz.shape[1])
    c2w = target_c2w[0] if target_c2w.ndim == 4 else target_c2w
    d_gt = target_depth[0] if target_depth.ndim == 4 else target_depth
    v_gt = target_valid[0] if target_valid.ndim == 4 else target_valid
    scale_per = g.scale[0].detach().float().exp().max(dim=-1).values
    by_sum = torch.zeros(N, device=g.xyz.device)
    any_pts = 0
    for t in range(min(len(metas), int(d_gt.shape[0]))):
        reliable = v_gt[t].bool()
        if not bool(reliable.any()):
            continue
        dirs = g.xyz[0].detach() - c2w[t, :3, 3].to(g.xyz.device)[None, :]
        gd = dirs.norm(dim=-1)
        Dmask = torch.where(reliable, d_gt[t], torch.full_like(d_gt[t], -1e6))
        taumask = torch.where(reliable, A4.tau_from_depth(d_gt[t], sf),
                              torch.full_like(d_gt[t], 0.01 * sf))
        _, _, by = A4.visible_front_from_meta(metas[t], N, gd, Dmask, taumask, (h, w),
                                              soft=True, return_by_gauss=True, pixel_mask=reliable)
        if by is not None:
            by_sum += by
            any_pts += int(reliable.sum().item())
    if by_sum.sum() <= 0:
        return {"visible_contrib_frac": 0.0, "visible_contrib_scale_mean": None, "visible_contrib_pixels": any_pts}
    return {
        "visible_contrib_frac": float((by_sum > 1e-6).float().mean()),
        "visible_contrib_scale_mean": float((by_sum * scale_per).sum() / by_sum.sum()),
        "visible_contrib_pixels": any_pts,
    }


def _resolve_region_mask_path(scene_path: Path, frame: dict, region: str, fi: int) -> Path | None:
    key = f"{region}_mask_path"
    if frame.get(key):
        p = Path(str(frame[key]))
        return p if p.is_absolute() else scene_path.parent / p
    stems = [f"frame.{fi:05d}", Path(str(frame.get("file_path", ""))).stem, f"{fi:05d}", f"{fi:06d}"]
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
                masks.append(torch.zeros(h, w, dtype=torch.bool)); continue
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
            "tgt_cov": float((al[V.bool()] > 0.5).float().mean()) if bool(V.any()) else None,
            "tgt_floater": (float((((err_m.abs() > torch.clamp(0.1 * (Dn / sf), min=0.5)) & valid_c).float().sum()
                                   / valid_c.float().sum().clamp_min(1))) if bool(valid_c.any()) else None),
            "n_target_valid": int(V.sum().item()), "n_target_covered": int(valid_c.sum().item()),
        })
        rec["depth_region_masks"] = _region_depth_metrics(
            ed, al, Dn, V, sf,
            _load_region_masks_for_targets(path, [int(x) for x in sample.get("target_indices", [])], cfg, h, w))
        rec["visible_contribution"] = _visible_contribution_stats(
            g, ed, al, target_c2w, target_fxfy, Dn, V, sf, h, w, metas)
    rec.update(M145._render_quality(model, g, batch, device))
    return rec


def evaluate_ue_a6(model, label: str, path: Path, cfg, device: torch.device, seed: int,
                   pair_masks=None, collect_pair=False, save_visuals=False) -> dict[str, Any]:
    rec = M145.evaluate_ue_scene(model, label, path, cfg, device, seed, pair_masks=pair_masks,
                                 collect_pair=collect_pair, save_visuals=save_visuals)
    rng = np.random.default_rng(seed)
    sample = M144.load_window_sample(path, "ue", cfg, rng, num_inputs=10, num_targets=2,
                                     load_target_images=False, load_regions=False, eval_mode=True)
    batch = M144.collate_a4(sample)
    g, cams = _forward_batch(model, batch, device)
    h, w = int(model.height), int(model.width)
    _, al_in, _ = _alpha_map_for_cams(model, g, batch["input_c2w"].to(device),
                                      batch["input_fxfycxcy"].to(device), h, w)
    _, al_t, _ = _alpha_map_for_cams(model, g, batch["target_c2w"].to(device),
                                     batch["target_fxfycxcy"].to(device), h, w)
    extra = {"input_alpha": _low_alpha_stats(al_in), "target_alpha": _low_alpha_stats(al_t)}
    if "target_face_mask" in batch:
        fm = batch["target_face_mask"][0].to(device).bool()
        extra["target_face_alpha"] = _low_alpha_stats(al_t[fm])
    if "input_face_mask" in batch:
        fm = batch["input_face_mask"][0].to(device).bool()
        extra["input_face_alpha"] = _low_alpha_stats(al_in[fm])
    rec["alpha_stats"] = extra
    return rec

def _midpoint_cameras(c2w: torch.Tensor, intr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """9 midpoints between adjacent input cameras; rotation via SVD orthogonalization."""
    outs_c, outs_i = [], []
    for i in range(max(0, int(c2w.shape[0]) - 1)):
        r = c2w[i, :3, :3].float() + c2w[i + 1, :3, :3].float()
        u, _, vh = torch.linalg.svd(r)
        rot = u @ vh
        if float(torch.det(rot)) < 0.0:
            u = u.clone(); u[:, -1] *= -1.0
            rot = u @ vh
        m = torch.eye(4, dtype=c2w.dtype, device=c2w.device)
        m[:3, :3] = rot
        m[:3, 3] = 0.5 * (c2w[i, :3, 3] + c2w[i + 1, :3, 3])
        outs_c.append(m)
        outs_i.append(0.5 * (intr[i] + intr[i + 1]))
    return torch.stack(outs_c, 0), torch.stack(outs_i, 0)


def _load_roi_json(path: str) -> dict[str, dict[str, tuple[int, int, int, int]]]:
    if not path:
        return {}
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for case, ent in obj.items():
        out[case] = {k: tuple(int(x) for x in v) for k, v in ent.items()}
    return out


def evaluate_hisilicon_a6(model, label: str, hisi_root: str, hisi_cases: str, cfg,
                          device: torch.device, roi_map: dict[str, Any], save_dir: Path | None = None) -> dict[str, Any]:
    m140 = _load_file("_a6_eval_m140", HERE / "140_eval_dual_forward.py")
    targs = SimpleNamespace(hisi_root=hisi_root, hisi_cases=hisi_cases, hisi_limit=0,
                            hisi_skip_self704=False, hisi_skip_heldout82=True,
                            in_res=768, hisi_tgt_res=704, limit_dl=0, limit_hs=0)
    tasks = list(m140.iter_tasks("hisilicon", targs, {"windows": {}}))
    rows = []
    case25 = None
    for ti, task in enumerate(tasks, 1):
        inp, tgt, scale, gt_img = m140.build_scene_res(
            task["frames"], task["scene_dir"], task["in_idx"], task["out_idx"],
            768, 704, cfg, device)
        batch = {"input_image": inp["image"], "input_fxfycxcy": inp["fxfycxcy"], "input_c2w": inp["c2w"],
                 "target_image": tgt["image"], "target_fxfycxcy": tgt["fxfycxcy"], "target_c2w": tgt["c2w"]}
        g, cams = _forward_batch(model, batch, device)
        r = M145._render_rgb_views(model, g, batch["target_c2w"].to(device),
                                   batch["target_fxfycxcy"].to(device), 704, 704)
        ed, al, _ = _alpha_map_for_cams(model, g, batch["target_c2w"].to(device),
                                        batch["target_fxfycxcy"].to(device), 704, 704)
        psnr_grp = M145._psnr_group(r[0], gt_img)
        psnr_va = M145._psnr_viewavg(r[0], gt_img)
        lp = None if os.environ.get("A6_EVAL_NO_LPIPS", "0") == "1" else M145.scaled_lpips(gt_img, r[0], device)
        rec = {
            "scene": task["scene"], "task": task["task"], "label": label,
            "input_indices": list(task["in_idx"]), "target_indices": list(task["out_idx"]),
            "self_psnr": psnr_va, "self_psnr_group": psnr_grp, "self_lpips": lp,
            "input_alpha": _low_alpha_stats(al), "alpha": _low_alpha_stats(al),
        }
        if task["scene"] == "case25":
            pred0, gt0, a0 = r[0, 0], gt_img[0], al[0]
            rec["case25_crops"] = {name: _crop_metrics(pred0, gt0, rect, a0)
                                   for name, rect in CASE25_RECTS.items() if name != "face_rect"}
            mid_c, mid_i = _midpoint_cameras(batch["input_c2w"][0], batch["input_fxfycxcy"][0])
            _, al_mid, _ = _alpha_map_for_cams(model, g, mid_c[None].to(device), mid_i[None].to(device), 704, 704)
            rec["case25_midpoints"] = _low_alpha_stats(al_mid)
            case25 = {"scene": "case25", "label": label,
                      "input_alpha": rec["input_alpha"], "midpoints": rec["case25_midpoints"],
                      "crops": rec["case25_crops"]}
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                try:
                    from PIL import Image
                    for nm, arr in (("gt0", gt0), ("pred0", pred0)):
                        Image.fromarray((arr.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(
                            save_dir / f"case25_{label}_{nm}.png")
                except Exception as exc:
                    rec["visual_save_error"] = f"{type(exc).__name__}: {exc}"
        if task["scene"] in ("case11", "case16"):
            rois = roi_map.get(task["scene"], {})
            if rois:
                rec["hand_rois"] = {name: _crop_metrics(r[0, 0], gt_img[0], rect, al[0])
                                    for name, rect in rois.items()}
            else:
                rec["hand_rois"] = {"status": "missing_rectangles", "reason": "未提供 case11/16 固定手部 ROI JSON"}
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                try:
                    from PIL import Image
                    Image.fromarray((r[0, 0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(
                        save_dir / f"{task['scene']}_{label}_pred0.png")
                except Exception as exc:
                    rec["visual_save_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(rec)
        log(f"  [{ti}/{len(tasks)}] {task['scene']} {label} self_psnr={psnr_grp:.3f} lpips={lp}")
    return {"label": label, "rows": rows, "case25": case25}


def _unit_average_rows(rows: list[dict], metrics: list[str], unit: str = "scene") -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        key = r.get(unit, r.get("identity", r.get("scene")))
        groups[str(key)].append(r)
    out = []
    for key, rs in sorted(groups.items()):
        rec = {unit: key}
        for m in metrics:
            vals = [float(x[m]) for x in rs if isinstance(x.get(m), (int, float)) and math.isfinite(float(x[m]))]
            rec[m] = float(np.mean(vals)) if vals else None
        out.append(rec)
    return out


def _paired_domain(by_label: dict[str, list[dict]], metrics: list[str], ref_label: str,
                   unit: str = "scene") -> dict[str, Any]:
    labels = list(by_label)
    if ref_label not in by_label or not labels:
        return {}
    ref_rows = {str(r.get(unit, r.get("identity", r.get("scene")))): r for r in by_label[ref_label]}
    out = {}
    for lab in labels:
        if lab == ref_label:
            continue
        cur_rows = {str(r.get(unit, r.get("identity", r.get("scene")))): r for r in by_label[lab]}
        out[f"{lab}-{ref_label}"] = {}
        for m in metrics:
            diffs = []
            for k in sorted(set(ref_rows) & set(cur_rows)):
                a, b = cur_rows[k].get(m), ref_rows[k].get(m)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(float(a)) and math.isfinite(float(b)):
                    diffs.append(float(a) - float(b))
            out[f"{lab}-{ref_label}"][m] = M145.bootstrap_paired(diffs)
    return out


def _write_summary(out: Path, summary: dict[str, Any]) -> None:
    _write_json(out / "summary.json", summary)
    lines = ["# E6-2-A6 评测汇总（原始、未加权训练指标）", ""]
    for dom, ent in summary.get("domains", {}).items():
        lines += [f"## {dom}", ""]
        if ent.get("status") != "ok":
            lines.append(f"- 状态：{ent.get('status')} ({ent.get('reason', '')})")
            lines.append("")
            continue
        for lab, vals in (ent.get("labels") or {}).items():
            lines.append(f"- {lab}: " + ", ".join(f"{k}={v}" for k, v in vals.items() if v is not None))
        if ent.get("paired"):
            for pair, pd in ent["paired"].items():
                lines.append(f"- 配对 {pair}: " + ", ".join(
                    f"{k}(n={v.get('n')},mean={v.get('mean'):.5g},CI={v.get('ci95')})"
                    for k, v in pd.items() if v.get("n")))
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

def _flatten_hypersim(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    ge = rec.get("gaussian_expansion") or {}
    for k, v in ge.items():
        out[f"g_{k}"] = v
    vc = rec.get("visible_contribution") or {}
    for k, v in vc.items():
        out[f"vis_{k}"] = v
    for region, ent in (rec.get("depth_region_masks") or {}).items():
        if isinstance(ent, dict):
            for k in ("mae_m", "p95_m", "coverage_0.5", "coverage_0.9",
                      "low_alpha_lt_0.90", "low_alpha_lt_0.99"):
                out[f"{region}_{k}"] = ent.get(k)
    for k in ("alpha_mean", "alpha_lt_0.90", "alpha_lt_0.99"):
        out[f"input_{k}"] = (rec.get("input_alpha") or {}).get(k)
        out[f"target_{k}"] = (rec.get("target_alpha") or {}).get(k)
    return out


def _mean_nested(rows: list[dict], keys: list[str]) -> dict[str, float | None]:
    return {k: _mean([r.get(k) for r in rows]) for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A6 specialized evaluation (raw metrics)")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="LABEL=PATH，可重复；第一个为参照")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--domains", default="ue,hypersim,wildrgbd_original,wildrgbd_expanded,dl3dv")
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
        "format": "E6-2-A6-eval-v1", "metrics_weighted": False, "background": "white",
        "split": a.split, "reference_label": ref_label,
        "ckpts": {l: {"path": str(p), "sha256": A4.sha256_file(p)} for l, p in ckpts.items()},
        "manifest": str(manifest_path), "manifest_sha256": A4.sha256_file(manifest_path),
        "domains": {},
    }
    seed_base = 777
    for dom in domains:
        if dom == "ue":
            paths = _manifest_val_paths(manifest, "ue_dev" if a.split == "dev" else "ue_test")
            if a.limit:
                paths = paths[:a.limit]
            if not paths:
                summary["domains"][dom] = {"status": "missing", "reason": "UE 验证清单为空"}
                if a.strict:
                    raise SystemExit("❌ strict: UE 验证清单为空")
                continue
            by_label, per_label = {}, {}
            for lab in labels:
                model, meta = M145.load_ckpt_model(lab, ckpts[lab], cfg, Model, device)
                rows = []
                for si, path in enumerate(paths):
                    try:
                        r = evaluate_ue_a6(model, lab, path, cfg, device, seed_base + 10000 + si,
                                           save_visuals=a.save_visuals)
                        rows.append(r)
                        M145._append_jsonl(out / "per_scene" / "ue" / f"{lab}.jsonl", r)
                    except Exception as exc:
                        M145._append_jsonl(out / "per_scene" / "ue" / "failures.jsonl",
                                           {"label": lab, "scene": str(path), "error": f"{type(exc).__name__}: {exc}"})
                by_label[lab] = rows
                agg = M145.aggregate_ue(rows, ()) if rows else {"identity_equal": {}, "scene_equal": {}, "n_scenes": 0}
                per_label[lab] = {"n_scenes": len(rows), "scene_equal": agg.get("scene_equal", {}),
                                   "identity_equal": agg.get("identity_equal", {})}
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            # Paired by identity for the key UE metrics.
            ue_metrics = ["coverage_A_gt_0.5", "coverage_A_gt_0.9", "mae_mm", "p95_mm",
                          "F_mean", "F_frac_gt_0.05", "F_over_A", "bad_rate"]
            paired = {}
            id_rows = {}
            for lab, rows in by_label.items():
                id_rows[lab] = []
                by_id = defaultdict(list)
                for r in rows:
                    by_id[str(r.get("identity", "?"))].append(r.get("metrics", {}))
                for ident, ms in by_id.items():
                    rec = {"identity": ident}
                    for k in ue_metrics:
                        rec[k] = _mean([m.get(k) for m in ms])
                    id_rows[lab].append(rec)
            paired = _paired_domain(id_rows, ue_metrics, ref_label, unit="identity")
            summary["domains"][dom] = {"status": "ok", "n_scenes": len(paths),
                                        "labels": {l: per_label[l]["identity_equal"] for l in labels},
                                        "scene_equal": {l: per_label[l]["scene_equal"] for l in labels},
                                        "paired_identity": paired}
            continue

        if dom in ("hypersim", "wildrgbd_original", "wildrgbd_expanded", "dl3dv"):
            key = {"hypersim": "hypersim_val", "wildrgbd_original": "wildrgbd_original",
                   "wildrgbd_expanded": "wildrgbd_expanded", "dl3dv": "dl3dv_dev"}[dom]
            paths = _manifest_val_paths(manifest, key)
            if a.limit:
                paths = paths[:a.limit]
            if not paths:
                summary["domains"][dom] = {"status": "missing", "reason": f"{key} 验证清单为空"}
                if a.strict:
                    raise SystemExit(f"❌ strict: {key} 验证清单为空")
                continue
            by_label = {}
            for lab in labels:
                model, meta = M145.load_ckpt_model(lab, ckpts[lab], cfg, Model, device)
                rows = []
                for si, path in enumerate(paths):
                    try:
                        if dom == "hypersim":
                            r = _flatten_hypersim(evaluate_hypersim_a6(model, lab, path, cfg, device, seed_base + 20000 + si))
                        elif dom in ("wildrgbd_original", "wildrgbd_expanded"):
                            cat = path.parent.parent.name.lower()
                            r = M145.evaluate_wildrgbd_scene(model, lab, path, cfg, device, seed_base + 30000 + si, cat)
                        else:
                            r = M145.evaluate_dl3dv_scene(model, lab, None, "", path, cfg, device,
                                                          seed_base + 40000 + si, want_features=False)
                        rows.append(r)
                        M145._append_jsonl(out / "per_scene" / dom / f"{lab}.jsonl", r)
                    except Exception as exc:
                        M145._append_jsonl(out / "per_scene" / dom / "failures.jsonl",
                                           {"label": lab, "scene": str(path), "error": f"{type(exc).__name__}: {exc}"})
                by_label[lab] = rows
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            metric_map = {
                "hypersim": ["tgt_mae_m", "tgt_p95_m", "tgt_cov", "tgt_floater", "self_psnr", "heldout_psnr",
                             "self_lpips", "heldout_lpips", "g_gaussian_scale_mean", "g_proj_sigma_px_p95",
                             "vis_visible_contrib_frac", "vis_visible_contrib_scale_mean",
                             "input_alpha_lt_0.90", "input_alpha_lt_0.99",
                             "target_alpha_lt_0.90", "target_alpha_lt_0.99",
                             "wall_mae_m", "floor_mae_m", "wall_coverage_0.5", "floor_coverage_0.5"],
                "wildrgbd_original": ["in_mae_m", "in_p95_m", "in_absrel", "valid_frac", "pred_valid_frac"],
                "wildrgbd_expanded": ["in_mae_m", "in_p95_m", "in_absrel", "valid_frac", "pred_valid_frac"],
                "dl3dv": ["self_psnr", "heldout_psnr", "self_lpips", "heldout_lpips", "coverage_holdout",
                          "cons_absrel", "cons_p90", "cons_n", "z_p50"],
            }
            metrics = metric_map[dom]
            labels_summary = {l: _mean_nested(by_label[l], metrics) for l in labels}
            ent = {"status": "ok", "n_scenes": len(paths), "labels": labels_summary,
                   "paired": _paired_domain(by_label, metrics, ref_label, unit="scene")}
            if dom.startswith("wildrgbd"):
                cats = sorted({str(r.get("category", "unknown")) for rows in by_label.values() for r in rows})
                ent["by_category"] = {
                    c: {l: _mean_nested([r for r in by_label[l] if str(r.get("category", "unknown")) == c], metrics)
                        for l in labels} for c in cats}
            summary["domains"][dom] = ent
            continue

        if dom == "hisilicon":
            if not a.hisi_root or not os.path.isdir(a.hisi_root):
                summary["domains"][dom] = {"status": "missing", "reason": "未提供 --hisi-root"}
                if a.strict:
                    raise SystemExit("❌ strict: 未提供海思数据根")
                continue
            all_by_label = {}
            case25_by_label = {}
            for lab in labels:
                model, meta = M145.load_ckpt_model(lab, ckpts[lab], cfg, Model, device)
                res = evaluate_hisilicon_a6(model, lab, a.hisi_root, a.hisi_cases, cfg, device,
                                            roi_map, out / "visuals" if a.save_visuals else None)
                all_by_label[lab] = res["rows"]
                if res["case25"] is not None:
                    case25_by_label[lab] = res["case25"]
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            cases = sorted({r["scene"] for rows in all_by_label.values() for r in rows})
            if a.strict and not a.hisi_cases and len(cases) != 34:
                raise SystemExit(f"❌ strict: 海思唯一 case={len(cases)}，应为 34")
            hmetrics = ["self_psnr", "self_psnr_group", "self_lpips"]
            labels_summary = {}
            for lab, rows in all_by_label.items():
                flat = []
                for r in rows:
                    flat.append({**r, "a_lt90": (r.get("input_alpha") or {}).get("alpha_lt_0.90"),
                                 "a_lt99": (r.get("input_alpha") or {}).get("alpha_lt_0.99"),
                                 "m_lt90": (r.get("case25_midpoints") or {}).get("alpha_lt_0.90"),
                                 "m_lt99": (r.get("case25_midpoints") or {}).get("alpha_lt_0.99")})
                lab_metrics = hmetrics + ["a_lt90", "a_lt99", "m_lt90", "m_lt99"]
                labels_summary[lab] = _mean_nested(flat, lab_metrics)
            summary["domains"][dom] = {
                "status": "ok", "n_cases": len(cases), "n_rows": len(all_by_label[labels[0]]),
                "labels": labels_summary, "by_scene": {
                    l: {r["scene"]: r for r in all_by_label[l]} for l in labels},
                "paired": _paired_by_scene_hisi(all_by_label, ["self_psnr", "self_lpips", "a_lt90", "a_lt99"], ref_label),
                "case25": case25_by_label,
                "case11_16": {l: [r for r in all_by_label[l] if r["scene"] in ("case11", "case16")] for l in labels},
            }
            continue

        raise SystemExit(f"❌ 未知域名: {dom}")

    summary["elapsed_s"] = time.time() - t0
    summary["lpips"] = {"net": "alex", "version": "0.1",
                        "state_sha256": getattr(M145.scaled_lpips, "_model_sha256", None)}
    _write_json(out / "run_config.json", {
        "format": "E6-2-A6-eval-run-v1", "metrics_weighted": False, "background": "white",
        "ckpts": summary["ckpts"], "manifest": summary["manifest"],
        "manifest_sha256": summary["manifest_sha256"], "split": a.split, "labels": labels})
    _write_summary(out, summary)
    _write_json(out / "paired.json", {k: v.get("paired") or v.get("paired_identity")
                                       for k, v in summary["domains"].items()})
    log(f"🎉 [A6 eval] 完成 out={out} domains={list(summary['domains'])}")
    return 0


def _paired_by_scene_hisi(by_label: dict[str, list[dict]], metrics: list[str], ref_label: str) -> dict[str, Any]:
    normalized = {}
    for lab, rows in by_label.items():
        normalized[lab] = []
        for r in rows:
            normalized[lab].append({**r,
                                    "a_lt90": (r.get("input_alpha") or {}).get("alpha_lt_0.90"),
                                    "a_lt99": (r.get("input_alpha") or {}).get("alpha_lt_0.99")})
    return _paired_domain(normalized, metrics, ref_label, unit="scene")


if __name__ == "__main__":
    raise SystemExit(main())
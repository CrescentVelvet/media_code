#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""151_e6_5_2_diagnostics.py — E6-5-2 后续诊断（只评测，不训练）。

执行 `E6_5_DUAL_FORWARD.md` §4.5：
  1. 同进程重算原始 A1、B4 8K，以及 E6-5-2 8K 的 A/B/C/D 组件交叉消融；
  2. 核对 B4 非颜色参数与 A1 一致、A1/B4 原生输出可由共享路径复现；
  3. 测试 36 场景 + 开发 8 场景 + 各训练域 8 场景（10+10 独立窗口 seed 777）；
  4. 对测试集按 A1 heldout alpha 分 <0.1 / 0.1–<0.9 / >=0.9，统计分区 MSE
     和对全图 ΔMSE 的加权贡献；
  5. 导出指定案例 GT/A1/B4/D/E8 的同位置裁图与统一色标误差图。

输出目录必须独立；不修改原训练/143/22 输出。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
m143 = _load_file("_e652_143", HERE / "143_eval_e6_5_2.py")
m140 = m143.m140
m141 = m143.m141
m70 = m140.m70

LABELS = ["A1", "B4_8K", "A", "B", "C", "D", "B4_shared"]
PRIMARY_LABELS = ["A1", "B4_8K", "A", "B", "C", "D"]
CONTRASTS = [
    ("D", "B4_8K", "D − B4_8K"),
    ("D", "A1", "D − A1"),
    ("D", "B", "D − B"),
    ("C", "A", "C − A"),
    ("D", "C", "D − C"),
    ("B", "A", "B − A"),
    ("B4_shared", "B4_8K", "B4_shared − B4_8K（回放对照）"),
]
PARTITION_PAIRS = [
    ("D", "B4_8K", "D − B4_8K"),
    ("D", "A1", "D − A1"),
    ("D", "B", "D − B"),
    ("C", "A", "C − A"),
    ("D", "C", "D − C"),
]
BINS = [
    ("alpha<0.1", 0.0, 0.1),
    ("0.1<=alpha<0.9", 0.1, 0.9),
    ("alpha>=0.9", 0.9, 1.000001),
]
TARGET_FIGURES = {
    ("dl3dv", "032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7"): [157],
    ("dl3dv", "06da796666297fe4c683c231edf56ec00148a6a52ab5bb159fe1be31f53a58df"): [100],
    ("hypersim", "ai_013_010"): [17, 18],
}


def log(*args):
    print(*args, flush=True)


def _fail(msg: str):
    raise RuntimeError(f"❌ {msg}")


def _require(cond: bool, msg: str):
    if not cond:
        _fail(msg)


def _write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _read_json(path: Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _domain_of_path(p: Path) -> str | None:
    s = str(p)
    # 训练清单是 dl3dv_2k_fs_768 / hypersim_fs；开发验证清单 val.txt 是 dl3dv_960_fs（test 目录）
    if "/dl3dv_2k_fs_768/" in s or "/dl3dv_960_fs/" in s:
        return "dl3dv"
    if "/hypersim_fs/" in s:
        return "hypersim"
    return None


def _alpha_to_hw(a: torch.Tensor, h: int, w: int, label: str) -> torch.Tensor:
    x = a.detach().float()
    while x.ndim > 2:
        if x.shape[0] == 1:
            x = x[0]
        elif x.shape[-1] == 1:
            x = x[..., 0]
        elif x.ndim == 4 and x.shape[1] == 1:
            x = x[:, 0]
        else:
            _fail(f"{label}: alpha 形状无法归一化: {tuple(a.shape)}")
    if x.ndim != 2 or tuple(x.shape) != (h, w):
        _fail(f"{label}: alpha 归一化后形状 {tuple(x.shape)} != {(h, w)}，原 {tuple(a.shape)}")
    return x


def _alpha_stack(alphas: list[torch.Tensor], h: int, w: int, label: str) -> torch.Tensor:
    return torch.stack([_alpha_to_hw(a, h, w, f"{label}[{i}]") for i, a in enumerate(alphas)], 0)


def _geom_compare(snap_a, snap_b, label: str) -> dict:
    out = {}
    for k in m140.GEOM_FIELDS:
        a, b = getattr(snap_a, k), getattr(snap_b, k)
        m140._require_equal(a, b, f"{label}.{k}")
        out[k] = float(m140._max_abs(a, b) or 0.0)
    if snap_a.opacity_precompute is None and snap_b.opacity_precompute is None:
        out["opacity_precompute"] = None
    else:
        m140._require_equal(snap_a.opacity_precompute, snap_b.opacity_precompute,
                            f"{label}.opacity_precompute")
        out["opacity_precompute"] = float(m140._max_abs(snap_a.opacity_precompute,
                                                        snap_b.opacity_precompute) or 0.0)
    return out


def _hook_geom_max(hook: dict) -> float:
    return float(max(hook["max_abs"][k] for k in ("xyz", "rotation", "scale", "opacity")))


def _state_compare_noncolor(model_a: torch.nn.Module, model_b: torch.nn.Module,
                            row_ids: torch.Tensor) -> dict:
    sa, sb = model_a.state_dict(), model_b.state_dict()
    _require(set(sa) == set(sb), "A1/B4 state_dict 键集合不一致")
    mismatches = []
    color_rows_max = None
    noncolor_count = 0
    for k in sorted(sa):
        ta, tb = sa[k], sb[k]
        if k == "gaussian_decoder.1.weight":
            ids = row_ids.to(ta.device)
            mask = torch.ones(ta.shape[0], dtype=torch.bool, device=ta.device)
            mask[ids] = False
            d = float((ta[mask].float() - tb[mask].float()).abs().max()) if mask.any() else 0.0
            dc = float((ta[ids].float() - tb[ids].float()).abs().max()) if ids.numel() else 0.0
            noncolor_count += 1
            color_rows_max = dc
            if d != 0.0 or not torch.equal(ta[mask], tb[mask]):
                mismatches.append({"key": k, "noncolor_max_abs": d})
            continue
        if tuple(ta.shape) != tuple(tb.shape):
            mismatches.append({"key": k, "shape": [list(ta.shape), list(tb.shape)]})
            continue
        noncolor_count += 1
        if not torch.equal(ta, tb):
            d = float((ta.float() - tb.float()).abs().max()) if ta.numel() else 0.0
            mismatches.append({"key": k, "max_abs": d})
    return {
        "key_count": len(sa),
        "noncolor_tensor_count": noncolor_count,
        "noncolor_mismatches": mismatches,
        "noncolor_equal": len(mismatches) == 0,
        "color_rows_max_abs": color_rows_max,
    }


def _new_branch(model_a1, device: torch.device):
    b = m141.ColorBranch(model_a1).to(device)
    b.train(False)
    b.requires_grad_(False)
    return b


def _copy_conv(branch, ema: dict, device: torch.device):
    with torch.no_grad():
        branch.output_conv1.weight.copy_(ema["output_conv1.weight"].to(device))
        branch.output_conv1.bias.copy_(ema["output_conv1.bias"].to(device))


def _copy_rows(branch, rows: torch.Tensor, device: torch.device):
    with torch.no_grad():
        branch.rgb.copy_(rows.detach().to(device))


def _install_c_into_full_model(model, row_ids, ema: dict, device: torch.device):
    ids = row_ids.to(device)
    with torch.no_grad():
        model.dpt_head.scratch.output_conv1.weight.copy_(ema["output_conv1.weight"].to(device))
        model.dpt_head.scratch.output_conv1.bias.copy_(ema["output_conv1.bias"].to(device))
        model.gaussian_decoder[1].weight[ids] = ema["gaussian_decoder_color_rows"].to(device)


def _make_task(domain: str, task_tag: str, split: str, source: Path, frames: list,
               in_idx, out_idx, self_idx, geom: str | None) -> dict:
    return {
        "domain": domain, "task": task_tag, "split": split,
        "scene": source.parent.name, "source": str(source),
        "scene_dir": str(source.parent), "frames": frames,
        "in_idx": [int(x) for x in in_idx], "out_idx": [int(x) for x in out_idx],
        "self_idx": None if self_idx is None else [int(x) for x in self_idx],
        "in_res": 768, "tgt_res": 768, "geom": geom,
    }


def _build_dev_tasks(val_list: Path, domains: list[str]) -> list[dict]:
    paths = m141.read_list(val_list)[-8:]
    _require(len(paths) == 8, f"val_list 末尾不足 8 个开发场景: {len(paths)}")
    tasks = []
    ev = m140.e90
    for p in paths:
        dom = _domain_of_path(p)
        if dom is None or dom not in domains:
            continue
        frames = m70.load_frames(str(p))
        pv = ev.pick_views(len(frames), 10, 10, np.random.default_rng(777))
        _require(pv is not None, f"开发场景 {p} 无法取 10+10 窗口")
        ins, tgts = pv
        _require(not (set(ins) & set(tgts)), f"开发场景 {p} 10+10 不独立")
        tasks.append(_make_task(dom, "dev", "dev", p, frames, ins, tgts, ins, None))
    return tasks


def _build_train_fit_tasks(train_list: Path, domains: list[str], per_domain: int) -> list[dict]:
    all_paths = m141.read_list(train_list)
    by_dom = {}
    for p in all_paths:
        d = _domain_of_path(p)
        if d in domains:
            by_dom.setdefault(d, []).append(p)
    rng = np.random.default_rng(777)
    ev = m140.e90
    tasks = []
    for dom in domains:
        paths = sorted(by_dom.get(dom, []))
        _require(paths, f"train_list 没有 {dom} 场景")
        order = rng.permutation(len(paths))
        got = 0
        for oi in order:
            p = paths[int(oi)]
            try:
                frames = m70.load_frames(str(p))
            except Exception:
                continue
            if len(frames) < 20:
                continue
            pv = ev.pick_views(len(frames), 10, 10, np.random.default_rng(777))
            if pv is None:
                continue
            ins, tgts = pv
            if set(ins) & set(tgts):
                continue
            tasks.append(_make_task(dom, "train_fit", "train_fit", p, frames, ins, tgts, ins, None))
            got += 1
            if got >= per_domain:
                break
        _require(got >= per_domain, f"{dom} 合格训练场景不足 {per_domain}: {got}")
    return tasks

def _partition_stats(err_x: torch.Tensor, err_y: torch.Tensor, alpha: torch.Tensor) -> dict:
    """err_x/err_y/alpha 均为 [T,H,W]；返回三分区统计和全图 ΔMSE。"""
    _require(tuple(err_x.shape) == tuple(err_y.shape) == tuple(alpha.shape),
             f"partition 形状不一致: {tuple(err_x.shape)} / {tuple(err_y.shape)} / {tuple(alpha.shape)}")
    total = int(alpha.numel())
    full_delta = float((err_x - err_y).mean())
    out = {
        "total_pixels": total,
        "full_delta_mse": full_delta,
        "bins": [],
        "raw": [],
    }
    recon = 0.0
    for name, lo, hi in BINS:
        mask = (alpha >= lo) & (alpha < hi)
        cnt = int(mask.sum())
        if cnt:
            sx = float(err_x[mask].sum())
            sy = float(err_y[mask].sum())
            sd = float((err_x[mask] - err_y[mask]).sum())
            mse_x = sx / cnt
            mse_y = sy / cnt
            delta = sd / cnt
            contrib = sd / float(total)
        else:
            sx = sy = sd = mse_x = mse_y = delta = contrib = 0.0
        frac = cnt / float(total) if total else 0.0
        recon += contrib
        out["bins"].append({
            "name": name, "count": cnt, "pixel_fraction": frac,
            "mse_x": mse_x, "mse_y": mse_y, "delta_mse": delta,
            "weighted_contribution": contrib,
        })
        out["raw"].append({
            "name": name, "count": cnt, "sum_x": sx, "sum_y": sy,
            "sum_delta": sd, "weighted_contribution": contrib,
        })
    out["reconstructed_delta_mse"] = float(recon)
    out["reconstruction_abs_error"] = float(abs(recon - full_delta))
    return out


def _aggregate_partition_rows(scene_parts: list[dict]) -> dict:
    """把多个场景的 raw count/sum 按域汇总，场景像素数相同。"""
    if not scene_parts:
        return {"n_scenes": 0, "total_pixels": 0, "full_delta_mse": 0.0, "bins": [], "reconstruction_abs_error": 0.0}
    total = sum(int(r["total_pixels"]) for r in scene_parts)
    full_delta = sum(float(r["full_delta_mse"]) * int(r["total_pixels"]) for r in scene_parts) / float(total)
    sums = []
    for i, (name, _lo, _hi) in enumerate(BINS):
        cnt = sum(int(r["raw"][i]["count"]) for r in scene_parts)
        sx = sum(float(r["raw"][i]["sum_x"]) for r in scene_parts)
        sy = sum(float(r["raw"][i]["sum_y"]) for r in scene_parts)
        sd = sum(float(r["raw"][i]["sum_delta"]) for r in scene_parts)
        sums.append((name, cnt, sx, sy, sd))
    bins = []
    recon = 0.0
    for name, cnt, sx, sy, sd in sums:
        frac = cnt / float(total)
        mse_x = sx / cnt if cnt else 0.0
        mse_y = sy / cnt if cnt else 0.0
        delta = sd / cnt if cnt else 0.0
        contrib = sd / float(total)
        recon += contrib
        bins.append({
            "name": name, "count": cnt, "pixel_fraction": frac,
            "mse_x": mse_x, "mse_y": mse_y, "delta_mse": delta,
            "weighted_contribution": contrib,
        })
    return {
        "n_scenes": len(scene_parts),
        "total_pixels": total,
        "full_delta_mse": full_delta,
        "bins": bins,
        "reconstructed_delta_mse": float(recon),
        "reconstruction_abs_error": float(abs(recon - full_delta)),
    }


def _best_crop(err_hw: np.ndarray, crop: int = 256) -> tuple[int, int, int, int]:
    h, w = err_hw.shape
    c = min(int(crop), h, w)
    if c >= h and c >= w:
        return 0, 0, w, h
    # integral image: ii[y, x] = sum(err[:y, :x])
    ii = np.pad(err_hw.astype(np.float64), ((1, 0), (1, 0)), mode="constant")
    ii = ii.cumsum(0).cumsum(1)
    hh, ww = ii.shape
    best = (-1.0, 0, 0)
    for y in range(0, h - c + 1):
        for x in range(0, w - c + 1):
            s = ii[y + c, x + c] - ii[y, x + c] - ii[y + c, x] + ii[y, x]
            if s > best[0]:
                best = (float(s), x, y)
    _, x, y = best
    return int(x), int(y), int(x + c), int(y + c)


def _font(size=14):
    return m140._font(size)


def _pil_rgb(chw: np.ndarray) -> np.ndarray:
    hwc = np.transpose(np.clip(np.asarray(chw, dtype=np.float32), 0.0, 1.0), (1, 2, 0))
    return m140._to_uint8(hwc)


def _make_panel(path: Path, title: str, labels: list[str], images: list[np.ndarray],
                tile: int = 320, is_error: bool = False):
    from PIL import Image, ImageDraw
    path.parent.mkdir(parents=True, exist_ok=True)
    head_h, lab_h = 28, 22
    w = len(images) * tile
    h = head_h + lab_h + tile
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    font = _font(14)
    dr.text((6, 4), title, fill=(0, 0, 0), font=font)
    for i, (lab, img) in enumerate(zip(labels, images)):
        x = i * tile
        dr.rectangle([x, head_h, x + tile - 1, head_h + lab_h - 1], fill=(235, 235, 235))
        dr.text((x + 6, head_h + 3), lab, fill=(0, 0, 0), font=font)
        arr = _pil_rgb(img)
        im = m140._resize_img(arr, tile)
        canvas.paste(im, (x, head_h + lab_h))
    canvas.save(path)


def _save_figures(out_dir: Path, figure_cases: list[dict]) -> list[dict]:
    if not figure_cases:
        return []
    # 统一色标：所有指定案例、所有模型使用同一 error max
    vmax = 0.0
    for c in figure_cases:
        for m in ("A1", "B4_8K", "D", "E8_50K"):
            vmax = max(vmax, float(np.max(c["errors"][m])))
    vmax = max(vmax, 1e-12)
    manifest = []
    for c in figure_cases:
        dom, scene, frame = c["domain"], c["scene"], int(c["frame"])
        x0, y0, x1, y1 = c["crop"]
        crop_labels = []
        crop_imgs = []
        for m in ("GT", "A1", "B4_8K", "D", "E8_50K"):
            if m == "GT":
                img = c["gt"][:, y0:y1, x0:x1]
                ps = float("nan")
            else:
                img = c["renders"][m][:, y0:y1, x0:x1]
                ps = c["psnr"][m]
            crop_labels.append(f"{m} {ps:.3f}" if np.isfinite(ps) else m)
            crop_imgs.append(img)
        crop_path = out_dir / "figures" / dom / scene / f"frame{frame:03d}_crop5.png"
        title = f"E6-5-2 diagnostics | {dom}/{scene} | frame {frame} | crop x=[{x0},{x1}) y=[{y0},{y1}) | GT/A1/B4/D/E8"
        _make_panel(crop_path, title, crop_labels, crop_imgs, tile=320)
        full_labels = []
        full_imgs = []
        for m in ("A1", "B4_8K", "D", "E8_50K"):
            err = c["errors"][m]
            v = np.clip(err / vmax, 0.0, 1.0)
            rgb = np.stack([v, np.power(v, 1.4) * 0.75, np.power(v, 3.0) * 0.25], -1)
            full_labels.append(f"{m} err max={float(np.max(err)):.4f}")
            full_imgs.append(np.transpose(rgb, (2, 0, 1)))
        err_path = out_dir / "figures" / dom / scene / f"frame{frame:03d}_errmap5.png"
        title_e = f"E6-5-2 diagnostics | {dom}/{scene} | frame {frame} | unified error scale [0,{vmax:.4g}] | GT-A1/B4/D/E8"
        _make_panel(err_path, title_e, full_labels, full_imgs, tile=320)
        manifest.append({
            "domain": dom, "scene": scene, "frame": frame,
            "crop_xyxy": [x0, y0, x1, y1],
            "crop_path": str(crop_path),
            "error_path": str(err_path),
            "unified_vmax": float(vmax),
            "per_view_psnr": c["psnr"],
        })
    return manifest


def _eval_task(task: dict, models: dict, branches: dict, device: torch.device,
               cfg, args, model_e8=None):
    dom, split, scene = task["domain"], task["split"], task["scene"]
    label0 = f"{split}/{dom}/{scene}"
    h = w = int(task["tgt_res"])
    inp, tgt, scale, gt_img = m140.build_scene_res(
        task["frames"], task["scene_dir"], task["in_idx"], task["out_idx"],
        int(task["in_res"]), int(task["tgt_res"]), cfg, device,
    )
    self_idx = task["self_idx"] if task["self_idx"] is not None else list(task["in_idx"])
    sinp, self_tgt, _, self_gt = m140.build_scene_res(
        task["frames"], task["scene_dir"], task["in_idx"], self_idx,
        int(task["in_res"]), int(task["in_res"]), cfg, device,
    )
    for k in ("image", "fxfycxcy", "c2w"):
        m140._require_equal(sinp[k], inp[k], f"{label0} self_ctx.inp.{k}")
    del sinp

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_task = time.perf_counter()

    t0 = time.perf_counter()
    meta = m141.shared_prefix_and_g_field(models["A1"], inp, tgt)
    torch.cuda.synchronize()
    t_shared = time.perf_counter() - t0
    g_field = meta["g_field"]
    g_snap = m140.snapshot_field(g_field)

    t0 = time.perf_counter()
    _cam_a1, raw_a1_f = m141.full_model_field(models["A1"], inp, tgt, amp=False)
    _cam_b4, raw_b4_f = m141.full_model_field(models["B4_8K"], inp, tgt, amp=False)
    # 完整 C 模型（A1 非颜色参数 + 8K 卷积 + 8K SH 行）只用于独立复核 C 侧 feature；
    # 它装了 8K 卷积，几何解码行也随之变化，绝不能当作 D 的几何；D 的几何始终来自 G/A1。
    _cam_c, raw_c_full_f = m141.full_model_field(models["C_full"], inp, tgt, amp=False)
    torch.cuda.synchronize()
    t_raw = time.perf_counter() - t0
    raw_a1 = m140.snapshot_field(raw_a1_f)
    raw_b4 = m140.snapshot_field(raw_b4_f)
    raw_c_full_feature = raw_c_full_f.feature.detach().clone()

    g_base_info = m143._check_g_matches_raw_a1(g_snap, raw_a1, label0)
    geom_b4 = _geom_compare(raw_a1, raw_b4, f"{label0} B4_vs_A1")

    # C 侧共享前段：A=A1/A1, B=A1 conv+8K rows, C=8K conv+A1 rows, D=8K/8K
    t0 = time.perf_counter()
    with torch.no_grad():
        feat_A = branches["A"].decode_feature_from_shared(
            meta["shared"], models["A1"].dpt_head, models["A1"].gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=models["A1"].patch_size, v=meta["v"],
        )
        feat_B = branches["B"].decode_feature_from_shared(
            meta["shared"], models["A1"].dpt_head, models["A1"].gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=models["A1"].patch_size, v=meta["v"],
        )
        feat_C = branches["C"].decode_feature_from_shared(
            meta["shared"], models["A1"].dpt_head, models["A1"].gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=models["A1"].patch_size, v=meta["v"],
        )
        feat_D = branches["D"].decode_feature_from_shared(
            meta["shared"], models["A1"].dpt_head, models["A1"].gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=models["A1"].patch_size, v=meta["v"],
        )
        feat_B4s = branches["B4_shared"].decode_feature_from_shared(
            meta["shared"], models["A1"].dpt_head, models["A1"].gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=models["A1"].patch_size, v=meta["v"],
        )
    torch.cuda.synchronize()
    t_decode = time.perf_counter() - t0

    fields = {
        "A1": raw_a1,
        "B4_8K": raw_b4,
    }
    expects = {
        "A1": raw_a1,
        "B4_8K": raw_b4,
    }
    merge_reps = {}
    for lab, feat in (("A", feat_A), ("B", feat_B), ("C", feat_C), ("D", feat_D), ("B4_shared", feat_B4s)):
        merged = m141.merge_with_color(g_field, feat)
        csnap = m143._make_c_snapshot(g_snap, feat)
        merge_reps[lab] = m143._zero_geom_check(g_snap, merged, f"{label0} {lab}")
        m140._require_equal(merged.feature, csnap.feature, f"{label0} {lab} merged.feature vs C")
        fields[lab] = merged
        expects[lab] = csnap

    # 原生 A1 / B4 / C_full 与共享路径特征回放
    feat_eq = {
        "A_vs_raw_A1": float(m140._max_abs(feat_A, raw_a1.feature)),
        "B4_shared_vs_raw_B4": float(m140._max_abs(feat_B4s, raw_b4.feature)),
        "D_feature_vs_full_C": float(m140._max_abs(feat_D, raw_c_full_feature)),
    }
    for k, v in feat_eq.items():
        _require(v == 0.0, f"{label0} {k} feature max_abs={v} 非零")

    model_for = {
        "A1": models["A1"], "B4_8K": models["B4_8K"],
        "A": models["A1"], "B": models["A1"], "C": models["A1"], "D": models["A1"],
        "B4_shared": models["A1"],
    }
    renders = {}
    hooks = {}
    alphas = {}
    t0 = time.perf_counter()
    for lab in LABELS:
        rp, hp, ap = m140.render_field(
            model_for[lab], fields[lab], tgt["c2w"], tgt["fxfycxcy"], w, h,
            expect_field=expects[lab], capture_alpha=True, label=f"{label0} {lab} heldout",
        )
        rs, hs, as_ = m140.render_field(
            model_for[lab], fields[lab], self_tgt["c2w"], self_tgt["fxfycxcy"],
            int(task["in_res"]), int(task["in_res"]),
            expect_field=expects[lab], capture_alpha=True, label=f"{label0} {lab} self",
        )
        renders[lab] = (rp, rs)
        hooks[lab] = (hp, hs)
        alphas[lab] = (ap, as_)
    torch.cuda.synchronize()
    t_render = time.perf_counter() - t0

    # 回放差值：A/A1, B4_shared/B4（heldout + self）；D 的 C feature 对独立完整 C 模型
    replay = {
        "A_vs_A1_heldout_max_abs": float(m140._max_abs(renders["A"][0], renders["A1"][0])),
        "A_vs_A1_self_max_abs": float(m140._max_abs(renders["A"][1], renders["A1"][1])),
        "B4_shared_vs_B4_heldout_max_abs": float(m140._max_abs(renders["B4_shared"][0], renders["B4_8K"][0])),
        "B4_shared_vs_B4_self_max_abs": float(m140._max_abs(renders["B4_shared"][1], renders["B4_8K"][1])),
        "D_feature_vs_full_C_max_abs": float(feat_eq["D_feature_vs_full_C"]),
    }
    for k, v in replay.items():
        _require(math.isfinite(v) and v == 0.0, f"{label0} replay {k}={v} 非零")

    # 几何指标只算一次（仅测试集）
    geom = {}
    if task.get("geom") is not None:
        if dom == "dl3dv":
            geom = m140.compute_geom_dl(task, models["A1"], inp, tgt, raw_a1,
                                        int(models["A1"].opacity_degree),
                                        float(models["A1"].near_plane), float(models["A1"].far_plane))
        elif dom == "hypersim":
            geom = m140.compute_geom_hs(task, models["A1"], inp, tgt, scale, raw_a1, cfg, device,
                                        int(models["A1"].opacity_degree),
                                        float(models["A1"].near_plane), float(models["A1"].far_plane))

    metrics = {}
    for lab in LABELS:
        rp, rs = renders[lab]
        p_grp = m140.psnr_mse(rp[0], gt_img)
        p_va, _ = m140.psnr_viewavg(rp[0], gt_img)
        s_grp = m140.psnr_mse(rs[0], self_gt)
        s_va, _ = m140.psnr_viewavg(rs[0], self_gt)
        metrics[lab] = m140._assemble_metrics(dom, "main", p_grp, p_va, s_grp, s_va, geom)

    # 所有候选/对照保持几何、alpha、ED 严格零差
    alpha_a1_h, alpha_a1_s = alphas["A1"]
    ed_base, eda_base = m140._ed_of(models["A1"], raw_a1, tgt["c2w"], tgt["fxfycxcy"],
                                    w, h, int(models["A1"].opacity_degree),
                                    float(models["A1"].near_plane), float(models["A1"].far_plane))
    check_acc = {
        "geometry_vs_A1": {}, "hook_geom": {}, "alpha": {}, "ed": {},
    }
    for lab in LABELS:
        if lab in ("A1", "B4_8K"):
            # raw B4/D 已由 geom_b4/geom_d 逐位核对；A1 由 _check_g_matches_raw_a1
            pass
        else:
            # 共享组合：几何 max_abs 应为 0（merge_reps 已断言）
            pass
        hp, hs = hooks[lab]
        hg = max(_hook_geom_max(hp), _hook_geom_max(hs))
        check_acc["hook_geom"][lab] = hg
        _require(hg == 0.0, f"{label0} {lab} hook geom max={hg}")
        if lab == "A1":
            ah_max = as_max = 0.0
        elif lab == "B4_shared":
            # B4/共享路径 geometry 相同，alpha 仍应与 A1 相同
            ah = m140._alpha_compare(alpha_a1_h, alphas[lab][0], f"{label0} {lab} heldout alpha")
            as_ = m140._alpha_compare(alpha_a1_s, alphas[lab][1], f"{label0} {lab} self alpha")
            ah_max = ah["alpha_max_abs_vs_baseline"]
            as_max = as_["alpha_max_abs_vs_baseline"]
        else:
            ah = m140._alpha_compare(alpha_a1_h, alphas[lab][0], f"{label0} {lab} heldout alpha")
            as_ = m140._alpha_compare(alpha_a1_s, alphas[lab][1], f"{label0} {lab} self alpha")
            ah_max = ah["alpha_max_abs_vs_baseline"]
            as_max = as_["alpha_max_abs_vs_baseline"]
        check_acc["alpha"][lab] = {"heldout": ah_max, "self": as_max}
        _require(ah_max == 0.0 and as_max == 0.0, f"{label0} {lab} alpha 非零 {ah_max}/{as_max}")
        ed_l, eda_l = m140._ed_of(models["A1"], fields[lab], tgt["c2w"], tgt["fxfycxcy"],
                                  w, h, int(models["A1"].opacity_degree),
                                  float(models["A1"].near_plane), float(models["A1"].far_plane))
        ed_m = float(m140._max_abs(ed_l, ed_base))
        eda_m = float(m140._max_abs(eda_l, eda_base))
        check_acc["ed"][lab] = {"ed": ed_m, "alpha": eda_m}
        _require(ed_m == 0.0 and eda_m == 0.0, f"{label0} {lab} ED 非零 {ed_m}/{eda_m}")

    # G live 场完整性
    for k in m140.ALL_FIELDS:
        m140._require_equal(getattr(g_field, k), getattr(g_snap, k), f"{label0} G_integrity_after.{k}")

    # 覆盖分区（仅 test；固定 A1 heldout alpha）
    coverage = None
    if split == "test":
        H, W = w, h
        alpha_h = _alpha_stack(alpha_a1_h, H, W, f"{label0} A1 heldout alpha").to(device=gt_img.device)
        errs = {}
        g = gt_img.clamp(0, 1)  # [T,3,H,W]
        for lab in ("A1", "B4_8K", "A", "B", "C", "D"):
            # render_field 返回 (1,T,3,H,W)：先去掉 batch 维，再按通道求 MSE -> [T,H,W]
            r = renders[lab][0][0].clamp(0, 1)
            _require(tuple(r.shape) == tuple(g.shape),
                     f"{label0} {lab} coverage 渲染/GT 形状不一致 {tuple(r.shape)} vs {tuple(g.shape)}")
            errs[lab] = (r - g).square().mean(dim=1)  # [T,H,W]
            _require(tuple(errs[lab].shape) == (int(r.shape[0]), H, W),
                     f"{label0} {lab} coverage 误差形状 {tuple(errs[lab].shape)} != {(int(r.shape[0]), H, W)}")
        coverage = {}
        for xlab, ylab, cname in PARTITION_PAIRS:
            coverage[cname] = _partition_stats(errs[xlab], errs[ylab], alpha_h)
            _require(coverage[cname]["reconstruction_abs_error"] < 1e-7,
                     f"{label0} {cname} 分区重构误差 {coverage[cname]['reconstruction_abs_error']}")

    # 指定案例裁图：同进程再跑 E8 原始前向（只 heldout）
    fig_cases = []
    target_frames = TARGET_FIGURES.get((dom, scene), []) if split == "test" and args.figures else []
    if target_frames:
        _require(model_e8 is not None, f"{label0} 缺 E8 模型，无法生成指定裁图")
        _cam_e8, e8_f = m141.full_model_field(model_e8, inp, tgt, amp=False)
        e8_snap = m140.snapshot_field(e8_f)
        rp_e8, _hp_e8, _ap_e8 = m140.render_field(
            model_e8, e8_snap, tgt["c2w"], tgt["fxfycxcy"], w, h,
            expect_field=e8_snap, capture_alpha=False, label=f"{label0} E8 heldout",
        )
        for frame in target_frames:
            if frame not in task["out_idx"]:
                continue
            vi = task["out_idx"].index(frame)
            g_chw = gt_img[vi].detach().float().cpu().numpy()
            rr = {
                "A1": renders["A1"][0][0, vi].detach().float().cpu().numpy(),
                "B4_8K": renders["B4_8K"][0][0, vi].detach().float().cpu().numpy(),
                "D": renders["D"][0][0, vi].detach().float().cpu().numpy(),
                "E8_50K": rp_e8[0, vi].detach().float().cpu().numpy(),
            }
            errs_np = {
                k: np.abs(np.clip(v, 0.0, 1.0) - np.clip(g_chw, 0.0, 1.0)).mean(axis=0).astype(np.float32)
                for k, v in rr.items()
            }
            crop = _best_crop(errs_np["D"], 256)
            psnr = {}
            for k, v in rr.items():
                mse = float(np.mean((np.clip(v, 0.0, 1.0) - np.clip(g_chw, 0.0, 1.0)) ** 2))
                psnr[k] = float(-10.0 * math.log10(max(mse, 1e-12)))
            fig_cases.append({
                "domain": dom, "scene": scene, "frame": int(frame),
                "view_index": int(vi), "crop": crop,
                "gt": g_chw, "renders": rr, "errors": errs_np, "psnr": psnr,
            })

    timing = {
        "shared_forward_s": t_shared, "raw_a1_b4_d_s": t_raw,
        "feature_decode_5_s": t_decode, "render_8labels_16views_s": t_render,
        "total_task_s": time.perf_counter() - t_task,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / float(2 ** 30),
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / float(2 ** 30),
    }
    rec = {
        "split": split, "domain": dom, "task": task.get("task"), "scene": scene,
        "source": task["source"], "inputs": task["in_idx"], "targets": task["out_idx"],
        "self_idx": self_idx, "in_res": task["in_res"], "tgt_res": task["tgt_res"],
        "metrics": metrics,
        "replay": {
            "g_vs_raw_a1": g_base_info,
            "a1_b4_geom": {"B4_vs_A1": geom_b4},
            "feature": feat_eq,
            "render": replay,
            **check_acc,
        },
        "coverage": coverage,
        "timing": timing,
    }
    del meta, g_field, g_snap, raw_a1_f, raw_b4_f, raw_c_full_f, raw_c_full_feature, raw_a1, raw_b4, fields, expects, renders, hooks, alphas
    if coverage is not None:
        del coverage
    torch.cuda.empty_cache()
    return rec, fig_cases

def _interaction_summary(domain: str, rows: list[dict], labels: list[str]) -> dict:
    keys, _ = m143._ordered_metric_keys(domain, rows, labels)
    out = {}
    for k in keys:
        d = np.asarray([
            float(r["metrics"]["D"][k]) - float(r["metrics"]["B"][k])
            - float(r["metrics"]["C"][k]) + float(r["metrics"]["A"][k])
            for r in rows
        ], dtype=np.float64)
        out[k] = {
            "mean": float(d.mean()),
            "ci95": m143._boot_ci(d),
            "positive": int((d > 0).sum()),
            "negative": int((d < 0).sum()),
            "zeros": int((d == 0).sum()),
            "n": int(len(d)),
        }
    return out


def _split_summary(domain: str, rows: list[dict], labels: list[str],
                   contrasts: list[tuple[str, str, str]]) -> dict:
    ds = m143.build_domain_summary(domain, rows, labels, contrasts)
    ds["interaction"] = _interaction_summary(domain, rows, labels)
    return ds


def _contrast_entry(ds: dict, a: str, b: str, metric: str):
    cd = ds.get("contrasts", {}).get(f"{a} - {b}")
    if cd is None:
        return None
    return cd["metrics"].get(metric)


def _numeric_control(domains: list[str], rows_test: dict[str, list[dict]],
                     ref_dir: Path, prev_eval_dir: Path) -> dict:
    out = {"performed": True, "domains": {}, "missing": []}
    for dom in domains:
        rows = rows_test.get(dom, [])
        if not rows:
            continue
        per_label = {
            "A1": ref_dir / "per_scene" / dom,
            "B4_8K": ref_dir / "per_scene" / dom,
            "D": prev_eval_dir / "per_scene" / dom,
        }
        metric_names = ("self", "heldout", "self_viewavg", "heldout_viewavg")
        diffs = {lab: {m: [] for m in metric_names} for lab in per_label}
        old_vals = {lab: {m: [] for m in metric_names} for lab in per_label}
        new_vals = {lab: {m: [] for m in metric_names} for lab in per_label}
        missing = 0
        for row in rows:
            scene = row["scene"]
            files = {
                "A1": per_label["A1"] / scene / "main__A1_A1.json",
                "B4_8K": per_label["B4_8K"] / scene / "main__ref_B4_8K.json",
                "D": per_label["D"] / scene / "main__E6_5_2_8K.json",
            }
            for lab, p in files.items():
                if not p.is_file():
                    missing += 1
                    out["missing"].append(str(p))
                    continue
                old = _read_json(p).get("metrics", {})
                for m in metric_names:
                    if m in old and m in row["metrics"][lab]:
                        old_vals[lab][m].append(float(old[m]))
                        new_vals[lab][m].append(float(row["metrics"][lab][m]))
                        diffs[lab][m].append(float(row["metrics"][lab][m]) - float(old[m]))
        if missing:
            out["missing"].append(f"{dom}: {missing} files missing")
        dout = {"labels": {}, "d_minus_b4": {}}
        for lab in per_label:
            dout["labels"][lab] = {}
            for m in metric_names:
                ds = np.asarray(diffs[lab][m], dtype=np.float64)
                dout["labels"][lab][m] = {
                    "n": int(ds.size),
                    "mean_abs": float(np.abs(ds).mean()) if ds.size else None,
                    "max_abs": float(np.abs(ds).max()) if ds.size else None,
                    "mean_signed": float(ds.mean()) if ds.size else None,
                }
        for m in ("self", "heldout"):
            old_d_b = np.asarray(old_vals["D"][m], dtype=np.float64) - np.asarray(old_vals["B4_8K"][m], dtype=np.float64)
            new_d_b = np.asarray(new_vals["D"][m], dtype=np.float64) - np.asarray(new_vals["B4_8K"][m], dtype=np.float64)
            if old_d_b.size and new_d_b.size:
                old_mean = float(old_d_b.mean())
                new_mean = float(new_d_b.mean())
                change = new_mean - old_mean
                sign_flip = (old_mean > 0) != (new_mean > 0)
                same_order = abs(change) >= 0.5 * max(abs(old_mean), abs(new_mean), 1e-12)
                b4_diff = dout["labels"]["B4_8K"][m]["mean_abs"] or 0.0
                ratio = b4_diff / max(abs(old_mean), 1e-12)
                dout["d_minus_b4"][m] = {
                    "n": int(old_d_b.size), "old_mean": old_mean, "new_mean": new_mean,
                    "change": change, "old_ci95": m143._boot_ci(old_d_b),
                    "new_ci95": m143._boot_ci(new_d_b),
                    "sign_flip": bool(sign_flip), "same_order": bool(same_order),
                    "b4_recompute_mean_abs": b4_diff,
                    "b4_recompute_vs_gain_ratio": float(ratio),
                    "needs_investigation": bool(sign_flip or same_order or ratio >= 0.5),
                }
        out["domains"][dom] = dout
    return out


def _aggregate_coverage(rows_test: dict[str, list[dict]], domains: list[str]) -> dict:
    out = {}
    for dom in domains:
        rows = rows_test.get(dom, [])
        out[dom] = {}
        for xlab, ylab, cname in PARTITION_PAIRS:
            parts = [r["coverage"][cname] for r in rows if r.get("coverage") and cname in r["coverage"]]
            if parts:
                out[dom][cname] = _aggregate_partition_rows(parts)
    return out


def _mean_task_stats(records: list[dict], key: str) -> dict:
    vals = [float(r["timing"][key]) for r in records if key in r.get("timing", {})]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "max": None}
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(len(vals)), "mean": float(a.mean()), "median": float(np.median(a)), "max": float(a.max())}


def _all_replay_acceptance(records: list[dict]) -> dict:
    max_geom = max_hook = max_alpha = max_ed = max_feat = max_render = 0.0
    n = 0
    for r in records:
        n += 1
        rp = r["replay"]
        max_geom = max(max_geom, max(float(v or 0.0) for v in rp["a1_b4_geom"]["B4_vs_A1"].values()))
        max_feat = max(max_feat, max(float(v) for v in rp["feature"].values()))
        max_render = max(max_render, max(float(v) for v in rp["render"].values()))
        for lab, v in rp["hook_geom"].items():
            max_hook = max(max_hook, float(v))
        for lab, v in rp["alpha"].items():
            max_alpha = max(max_alpha, float(v["heldout"]), float(v["self"]))
        for lab, v in rp["ed"].items():
            max_ed = max(max_ed, float(v["ed"]), float(v["alpha"]))
    return {
        "n_tasks": n,
        "max_geometry_abs": float(max_geom),
        "max_hook_geom_abs": float(max_hook),
        "max_alpha_abs": float(max_alpha),
        "max_ed_abs": float(max_ed),
        "max_replay_feature_abs": float(max_feat),
        "max_replay_render_abs": float(max_render),
        "all_zero": bool(max_geom == 0.0 and max_hook == 0.0 and max_alpha == 0.0
                         and max_ed == 0.0 and max_feat == 0.0 and max_render == 0.0),
    }


def _fmt_stats(st: dict | None) -> str:
    if not st:
        return "—"
    ci = st.get("ci95", [float("nan"), float("nan")])
    w = "" if st.get("wins") is None else f" {st['wins']}/{st['n']}"
    return f"{st.get('mean_delta', float('nan')):+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]{w}"


def _write_summary_md(path: Path, report: dict, split_summaries: dict,
                      coverage: dict, numeric: dict, figure_manifest: list[dict]):
    L = []
    L.append("# E6-5-2 §4.5 诊断实验")
    L.append("")
    L.append(f"> 生成：{report['generated_at']} ｜ 代码版本：`{report.get('git_commit', '')}` ｜ 输出：`{report['out']}`")
    L.append("")
    L.append("## 1. 权重与回放控制")
    L.append("")
    b4cmp = report["b4_vs_a1_noncolor"]
    L.append(f"- B4 8K 非颜色参数 vs A1：noncolor_equal=**{b4cmp['noncolor_equal']}**，"
             f"noncolor mismatch={len(b4cmp['noncolor_mismatches'])}，"
             f"颜色行最大差={b4cmp['color_rows_max_abs']:.6g}。")
    L.append(f"- 权重：A1 `{report['weights']['A1']['path']}` (sha256 前 16 `{report['weights']['A1']['sha256'][:16]}`)；"
             f"B4_8K `{report['weights']['B4_8K']['path']}` (`{report['weights']['B4_8K']['sha256'][:16]}`)；"
             f"E6-5-2 8K C `{report['weights']['C_8K']['path']}` (`{report['weights']['C_8K']['sha256'][:16]}`)。")
    acc = report["acceptance"]
    L.append(f"- 全部任务 {acc['n_tasks']} 个：geometry/hook/alpha/ED max_abs = "
             f"**{acc['max_geometry_abs']:.3g} / {acc['max_hook_geom_abs']:.3g} / "
             f"{acc['max_alpha_abs']:.3g} / {acc['max_ed_abs']:.3g}**；"
             f"replay feature/render max_abs = **{acc['max_replay_feature_abs']:.3g} / "
             f"{acc['max_replay_render_abs']:.3g}**。")
    L.append("- A 复现 A1、B4_shared 复现 B4 8K：所有场景 feature/render 逐位检查通过；D 的 C feature 与独立完整 C 模型 feature 逐位一致，D 几何由 G/A1 冻结检查。")
    L.append("")
    if numeric and numeric.get("performed") and numeric.get("domains"):
        L.append("### 同进程重算 vs 旧存档（test）")
        L.append("")
        L.append("| 域 | label | self mean/max abs diff | heldout mean/max abs diff |")
        L.append("|---|---|---:|---:|")
        for dom, nd in numeric.get("domains", {}).items():
            for lab in ("A1", "B4_8K", "D"):
                a = nd["labels"][lab]["self"]
                b = nd["labels"][lab]["heldout"]
                L.append(f"| {dom} | {lab} | {a['mean_abs']:.3e}/{a['max_abs']:.3e} | {b['mean_abs']:.3e}/{b['max_abs']:.3e} |")
        L.append("")
        L.append("| 域 | D−B4 heldout 旧→新 | D−B4 self 旧→新 | 新−旧 heldout | 需排查 |")
        L.append("|---|---:|---:|---:|:---:|")
        for dom, nd in numeric.get("domains", {}).items():
            h = nd["d_minus_b4"]["heldout"]
            s = nd["d_minus_b4"]["self"]
            L.append(f"| {dom} | {h['old_mean']:+.4f} → {h['new_mean']:+.4f} | "
                     f"{s['old_mean']:+.4f} → {s['new_mean']:+.4f} | {h['change']:+.4e} | "
                     f"{h['needs_investigation']} |")
        L.append("")
    L.append("## 2. 交叉消融（同进程；G 固定 A1）")
    L.append("")
    L.append("A= A1 conv + A1 SH，B=A1 conv + 8K SH，C=8K conv + A1 SH，D=8K conv + 8K SH；B4_8K 为原始前向；D 的几何始终来自 G/A1，D 的 C feature 由独立完整 C 模型 feature 回放核对。")
    L.append("")
    for dom in report["domains"]:
        ds = split_summaries.get("test", {}).get(dom)
        if not ds:
            continue
        L.append(f"### {dom}（test，{ds['n_scenes']} 场景）")
        L.append("")
        L.append("| 标签 | self | heldout | self_viewavg | heldout_viewavg |")
        L.append("|---|---:|---:|---:|---:|")
        for lab in PRIMARY_LABELS + ["B4_shared"]:
            if lab not in ds["metrics"]:
                continue
            m = ds["metrics"][lab]
            L.append(f"| {lab} | {m['self']['mean']:.4f} | {m['heldout']['mean']:.4f} | "
                     f"{m['self_viewavg']['mean']:.4f} | {m['heldout_viewavg']['mean']:.4f} |")
        L.append("")
        L.append("| 对比 | heldout | self | heldout_viewavg |")
        L.append("|---|---:|---:|---:|")
        for a, b in (("D", "B4_8K"), ("D", "B"), ("C", "A"), ("D", "C"), ("D", "A1")):
            L.append(f"| {a}−{b} | {_fmt_stats(_contrast_entry(ds, a, b, 'heldout'))} | "
                     f"{_fmt_stats(_contrast_entry(ds, a, b, 'self'))} | "
                     f"{_fmt_stats(_contrast_entry(ds, a, b, 'heldout_viewavg'))} |")
        inter = ds.get("interaction", {})
        L.append(f"| D−B−C+A 交互项 | "
                 f"{inter.get('heldout', {}).get('mean', float('nan')):+.4f} "
                 f"[{inter.get('heldout', {}).get('ci95', [float('nan'), float('nan')])[0]:+.4f},"
                 f"{inter.get('heldout', {}).get('ci95', [float('nan'), float('nan')])[1]:+.4f}] | "
                 f"{inter.get('self', {}).get('mean', float('nan')):+.4f} | "
                 f"{inter.get('heldout_viewavg', {}).get('mean', float('nan')):+.4f} |")
        L.append("")

    L.append("## 3. 覆盖分区误差（test，固定 A1 heldout alpha）")
    L.append("")
    for dom in report["domains"]:
        cd = coverage.get(dom, {})
        if not cd:
            continue
        L.append(f"### {dom}")
        L.append("")
        for pname in ("D − B4_8K", "D − A1", "D − B", "C − A", "D − C"):
            if pname not in cd:
                continue
            p = cd[pname]
            L.append(f"**{pname}**：full ΔMSE={p['full_delta_mse']:+.6g}，分区重构误差={p['reconstruction_abs_error']:.3g}")
            L.append("")
            L.append("| alpha 分区 | 像素占比 | MSE x | MSE y | ΔMSE | 加权贡献 |")
            L.append("|---|---:|---:|---:|---:|---:|")
            for b in p["bins"]:
                L.append(f"| {b['name']} | {b['pixel_fraction']:.4f} | {b['mse_x']:.6g} | "
                         f"{b['mse_y']:.6g} | {b['delta_mse']:+.6g} | {b['weighted_contribution']:+.6g} |")
            L.append("")

    L.append("## 4. 训练集拟合诊断与 test/dev/train 对照")
    L.append("")
    L.append("训练集从 `train.txt` 按 seed=777 各域取 8 个合格场景，10+10 独立窗口；训练场景的留出帧可能曾参与训练，只作拟合诊断，不与测试集混算。")
    L.append("")
    for metric in ("self", "heldout", "self_viewavg", "heldout_viewavg"):
        L.append(f"**D − B4_8K，`{metric}`**")
        L.append("")
        L.append("| split | " + " | ".join(report["domains"]) + " |")
        L.append("|---|" + "|".join(["---:"] * len(report["domains"])) + "|")
        for split in ("test", "dev", "train_fit"):
            cells = []
            for dom in report["domains"]:
                ds = split_summaries.get(split, {}).get(dom)
                cells.append(_fmt_stats(_contrast_entry(ds, "D", "B4_8K", metric)) if ds else "—")
            L.append(f"| {split} | " + " | ".join(cells) + " |")
        L.append("")

    if figure_manifest:
        L.append("## 5. 重点样例图")
        L.append("")
        for f in figure_manifest:
            L.append(f"- `{f['domain']}/{f['scene']}` frame {f['frame']}：crop={f['crop_xyxy']}，"
                     f"统一误差标尺 `[0,{f['unified_vmax']:.4g}]`，"
                     f"`{Path(f['crop_path']).name}` / `{Path(f['error_path']).name}`")
        L.append("")
    L.append("## 6. 结论与交付")
    L.append("")
    L.append(f"- 冻结/回放验收：**{'通过' if acc['all_zero'] else '失败'}**（{acc['n_tasks']} 任务，几何/hook/alpha/ED/feature/render 均逐项核对）。")
    L.append("- 权重控制：B4 非颜色参数与 A1 逐位一致；A1/B4 原生输出由共享路径回放；D 的 C feature 由独立完整 C 模型 feature 回放核对，几何始终由 G/A1 冻结检查。")
    if numeric and numeric.get("domains"):
        flags = [f"{dom}:{m}" for dom, nd in numeric["domains"].items()
                 for m, st in nd["d_minus_b4"].items() if st["needs_investigation"]]
        L.append(f"- 同进程重算数值控制需排查项：`{flags}`。" if flags else "- 同进程重算数值控制未触发需排查阈值。")
    L.append("- 原始 143/22 产物未改动；本目录为独立诊断输出。")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")

def _build_argparser():
    ap = argparse.ArgumentParser(description="E6-5-2 §4.5 免训练诊断实验")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--cfg", default="")
    ap.add_argument("--train-list", default="")
    ap.add_argument("--val-list", default="")
    ap.add_argument("--paired-b4", required=True)
    ap.add_argument("--ref-dir", required=True, help="E6-5-1 输出目录（A1/B4 旧 per_scene 参照）")
    ap.add_argument("--prev-eval-dir", default="", help="143 正式选档输出目录（8K 旧 per_scene 参照）")
    ap.add_argument("--b4-8k", default="", help="覆盖 B4 8K 权重路径")
    ap.add_argument("--e8", default="", help="覆盖 E8 50K 权重路径")
    ap.add_argument("--domains", default="dl3dv,hypersim")
    ap.add_argument("--in-res", type=int, default=768)
    ap.add_argument("--limit-dl", type=int, default=0)
    ap.add_argument("--limit-hs", type=int, default=0)
    ap.add_argument("--train-scenes-per-domain", type=int, default=8)
    ap.add_argument("--skip-dev", action="store_true")
    ap.add_argument("--skip-train-fit", action="store_true")
    ap.add_argument("--no-figures", dest="figures", action="store_false")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--cmd", default="")
    ap.set_defaults(figures=True)
    return ap


def main() -> int:
    args = _build_argparser().parse_args()
    for k in ("repo", "train_dir", "paired_b4", "ref_dir", "out"):
        setattr(args, k, str(Path(getattr(args, k)).resolve()))
    if not args.cfg:
        args.cfg = str(Path(args.train_dir) / "snapshot" / "config.yaml")
    if not args.train_list:
        args.train_list = str(Path(args.train_dir) / "snapshot" / "train.txt")
    if not args.val_list:
        args.val_list = str(Path(args.train_dir) / "snapshot" / "val.txt")
    args.cfg = str(Path(args.cfg).resolve())
    args.train_list = str(Path(args.train_list).resolve())
    args.val_list = str(Path(args.val_list).resolve())
    if args.prev_eval_dir:
        args.prev_eval_dir = str(Path(args.prev_eval_dir).resolve())
    if args.b4_8k:
        args.b4_8k = str(Path(args.b4_8k).resolve())
    if args.e8:
        args.e8 = str(Path(args.e8).resolve())

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    _require(domains, "--domains 为空")
    for d in domains:
        _require(d in ("dl3dv", "hypersim"), f"未知 domain: {d}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.pop("HISI_B200_ENTRY", None)
    os.environ.pop("ABC_ALLOW_UNEXPECTED", None)
    torch.backends.cudnn.deterministic = True
    dev = torch.device(args.device)
    log("🚀 E6-5-2 §4.5 免训练诊断")
    log(f"  out: {out}")
    log(f"  train_dir: {args.train_dir}")
    log(f"  ref_dir: {args.ref_dir}")

    paired_ctx = m140.load_paired_context(SimpleNamespace(
        paired_b4=str(args.paired_b4), paired_b3=""))
    b4 = paired_ctx["b4"]
    for k in ("A1", "B4_val", "E8_50K"):
        _require(k in b4 and Path(b4[k].get("path", "")).is_file(), f"paired-b4 缺 {k} 权重")
    a1_path = Path(b4["A1"]["path"]).resolve()
    b4_8k_path = Path(args.b4_8k) if args.b4_8k else Path(b4["B4_val"]["path"]).resolve()
    e8_path = Path(args.e8) if args.e8 else Path(b4["E8_50K"]["path"]).resolve()
    _require(b4_8k_path.is_file(), f"B4 8K 权重不存在: {b4_8k_path}")
    _require(e8_path.is_file(), f"E8 权重不存在: {e8_path}")

    # 复用 143 的正式训练产物校验（A1/配置/脚本散列），不改原输出。
    spec, _run_cfg, _reload = m143.verify_training_artifacts(
        Path(args.train_dir), a1_path, Path(args.cfg), Path(args.train_list), Path(args.val_list),
    )
    ckpt8_path = Path(args.train_dir) / "ckpt_0000000000008000.pt"
    _require(ckpt8_path.is_file(), f"缺 8K checkpoint: {ckpt8_path}")
    ckpt8 = torch.load(str(ckpt8_path), map_location="cpu", weights_only=False)
    _require(ckpt8.get("format") == "E6-5-2-C-EMA-v1", "8K checkpoint format 不符")
    _require(int(ckpt8.get("step", -1)) == 8000, "8K checkpoint step != 8000")
    _require(sorted((ckpt8.get("ema") or {}).keys()) == sorted(m141.EMA_KEYS), "8K EMA 键不完整")
    ema8 = ckpt8["ema"]

    # 任务窗口：test 固定 36；dev 取 val.txt 末尾 8；train_fit 各域 8。
    test_tasks = []
    for dom in domains:
        targs = SimpleNamespace(
            limit_dl=int(args.limit_dl) if dom == "dl3dv" else 0,
            limit_hs=int(args.limit_hs) if dom == "hypersim" else 0,
            in_res=int(args.in_res),
        )
        for t in m140.iter_tasks(dom, targs, paired_ctx):
            t["split"] = "test"
            test_tasks.append(t)
    dev_tasks = [] if args.skip_dev else _build_dev_tasks(Path(args.val_list), domains)
    if not args.skip_dev:
        _require(len(dev_tasks) > 0, "dev 任务为空：val_list 末尾 8 个场景未匹配到域")
    train_tasks = [] if args.skip_train_fit else _build_train_fit_tasks(
        Path(args.train_list), domains, int(args.train_scenes_per_domain))
    all_tasks = test_tasks + dev_tasks + train_tasks
    _require(all_tasks, "没有任务")

    windows = {"seed": 777, "test": [], "dev": [], "train_fit": []}
    for t in all_tasks:
        windows[t["split"]].append({
            "domain": t["domain"], "scene": t["scene"], "source": t["source"],
            "inputs": t["in_idx"], "targets": t["out_idx"], "self_idx": t["self_idx"],
            "in_res": t["in_res"], "tgt_res": t["tgt_res"],
            "n_frames": len(t["frames"]),
        })
    _write_json(out / "windows.json", windows)

    # 构建 A1、B4 8K、完整 C 模型 C_full（B4 非颜色=A1，再装 8K 卷积 + 8K SH 行；仅用于 feature 复核）。
    t0 = time.perf_counter()
    model_a1, cfg, info_a1 = m70.build_model(args.repo, args.cfg, str(a1_path),
                                             int(args.in_res), False, dev)
    model_b4, _, info_b4 = m70.build_model(args.repo, args.cfg, str(b4_8k_path),
                                           int(args.in_res), False, dev)
    model_c_full, _, info_c = m70.build_model(args.repo, args.cfg, str(b4_8k_path),
                                              int(args.in_res), False, dev)
    model_e8 = None
    if args.figures:
        model_e8, _, info_e8 = m70.build_model(args.repo, args.cfg, str(e8_path),
                                               int(args.in_res), False, dev)
    else:
        info_e8 = None
    for m in (model_a1, model_b4, model_c_full) + ((model_e8,) if model_e8 is not None else ()):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    log(f"✅ 模型构建完成 {time.perf_counter() - t0:.1f}s "
        f"missing A1/B4/C_full/E8={info_a1.get('missing')}/{info_b4.get('missing')}/"
        f"{info_c.get('missing')}/{info_e8.get('missing') if info_e8 else '-'}")

    branch_A = _new_branch(model_a1, dev)
    row_ids = branch_A.row_ids.detach().cpu()
    state_cmp = _state_compare_noncolor(model_a1, model_b4, row_ids)
    _require(state_cmp["noncolor_equal"], f"B4 非颜色参数与 A1 不一致: {state_cmp['noncolor_mismatches'][:3]}")
    _install_c_into_full_model(model_c_full, row_ids, ema8, dev)

    branches = {"A": branch_A}
    branches["B"] = _new_branch(model_a1, dev)
    _copy_rows(branches["B"], ema8["gaussian_decoder_color_rows"], dev)
    branches["C"] = _new_branch(model_a1, dev)
    _copy_conv(branches["C"], ema8, dev)
    branches["D"] = _new_branch(model_a1, dev)
    _copy_conv(branches["D"], ema8, dev)
    _copy_rows(branches["D"], ema8["gaussian_decoder_color_rows"], dev)
    branches["B4_shared"] = _new_branch(model_a1, dev)
    rows_b4 = model_b4.gaussian_decoder[1].weight.index_select(
        0, row_ids.to(model_b4.gaussian_decoder[1].weight.device))
    _copy_rows(branches["B4_shared"], rows_b4, dev)
    log("✅ A/B/C/D 分支与 B4_shared 就绪；B4 非颜色参数与 A1 逐位一致")

    # 逐任务执行并保存 per_scene；独立输出不碰原始结果。
    recs = {split: {dom: [] for dom in domains} for split in ("test", "dev", "train_fit")}
    figure_cases = []
    t_all = time.perf_counter()
    for ti, task in enumerate(all_tasks, 1):
        log(f"[{ti}/{len(all_tasks)}] {task['split']}/{task['domain']}/{task['scene']}")
        rec, figs = _eval_task(task, {
            "A1": model_a1, "B4_8K": model_b4, "C_full": model_c_full,
        }, branches, dev, cfg, args, model_e8=model_e8)
        recs[task["split"]][task["domain"]].append(rec)
        figure_cases.extend(figs)
        _write_json(out / "per_scene" / task["split"] / task["domain"] / f"{task['scene']}.json", rec)

    fig_manifest = _save_figures(out, figure_cases) if args.figures else []
    _write_json(out / "figures" / "manifest.json", fig_manifest)

    split_summaries = {}
    for split in ("test", "dev", "train_fit"):
        for dom in domains:
            rows = recs[split][dom]
            if rows:
                split_summaries.setdefault(split, {})[dom] = _split_summary(
                    dom, rows, LABELS, CONTRASTS)

    rows_test = {dom: recs["test"][dom] for dom in domains}
    coverage = _aggregate_coverage(rows_test, domains)
    _write_json(out / "coverage_partitions.json", {
        "format": "E6-5-2-coverage-partitions-v1", "bins": [b[0] for b in BINS],
        "domains": coverage,
    })
    numeric = {"performed": False}
    if args.prev_eval_dir and Path(args.prev_eval_dir).is_dir() and Path(args.ref_dir).is_dir():
        numeric = _numeric_control(domains, rows_test, Path(args.ref_dir), Path(args.prev_eval_dir))
        _write_json(out / "numeric_control.json", numeric)

    split_comparison = {}
    for dom in domains:
        split_comparison[dom] = {}
        for metric in ("self", "heldout", "self_viewavg", "heldout_viewavg"):
            entry = {}
            for split in ("test", "dev", "train_fit"):
                ds = split_summaries.get(split, {}).get(dom)
                entry[split] = _contrast_entry(ds, "D", "B4_8K", metric) if ds else None
            split_comparison[dom][metric] = entry

    all_records = [r for split in recs for dom in domains for r in recs[split][dom]]
    acceptance = _all_replay_acceptance(all_records)
    _require(acceptance["all_zero"], f"诊断冻结/回放验收失败: {acceptance}")

    weights = {}
    for lab, p in (("A1", a1_path), ("B4_8K", b4_8k_path),
                   ("C_8K", ckpt8_path), ("E8_50K", e8_path)):
        weights[lab] = {"path": str(p), "sha256": _sha256_file(p), "bytes": int(p.stat().st_size)}

    timing = {
        "format": "E6-5-2-diagnostics-timing-v1", "world": 1,
        "n_tasks": len(all_records), "wall_s": time.perf_counter() - t_all,
        "by_split": {
            split: {"n_tasks": sum(len(recs[split][d]) for d in domains)}
            for split in ("test", "dev", "train_fit")
        },
        "task_stats": {
            k: _mean_task_stats(all_records, k)
            for k in ("shared_forward_s", "raw_a1_b4_d_s", "feature_decode_5_s",
                      "render_8labels_16views_s", "total_task_s",
                      "peak_allocated_gib", "peak_reserved_gib")
        },
    }
    _write_json(out / "timing.json", timing)

    run_config = {
        "format": "E6-5-2-diagnostics-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": args.git_commit, "cmd": args.cmd,
        "repo": args.repo, "train_dir": args.train_dir, "cfg": args.cfg,
        "train_list": args.train_list, "val_list": args.val_list,
        "paired_b4": args.paired_b4, "ref_dir": args.ref_dir,
        "prev_eval_dir": args.prev_eval_dir, "domains": domains,
        "train_scenes_per_domain": int(args.train_scenes_per_domain),
        "weights": weights, "spec": spec,
        "script_sha256": {
            "141_train_dual_forward.py": _sha256_file(HERE / "141_train_dual_forward.py"),
            "143_eval_e6_5_2.py": _sha256_file(HERE / "143_eval_e6_5_2.py"),
            "151_e6_5_2_diagnostics.py": _sha256_file(HERE / "151_e6_5_2_diagnostics.py"),
        },
    }
    _write_json(out / "run_config.json", run_config)

    paired_out = {
        "format": "E6-5-2-diagnostics-paired-v1",
        "generated_at": run_config["generated_at"],
        "splits": {},
    }
    for split in ("test", "dev", "train_fit"):
        paired_out["splits"][split] = {}
        for dom in domains:
            rows = [
                {"scene": r["scene"], "source": r["source"],
                 "inputs": r["inputs"], "targets": r["targets"], "metrics": r["metrics"]}
                for r in recs[split][dom]
            ]
            paired_out["splits"][split][dom] = {"n_scenes": len(rows), "labels": LABELS, "rows": rows}
    _write_json(out / "paired.json", paired_out)

    report = {
        "format": "E6-5-2-diagnostics-report-v1",
        "generated_at": run_config["generated_at"],
        "git_commit": args.git_commit, "cmd": args.cmd, "out": str(out),
        "domains": domains, "weights": weights,
        "b4_vs_a1_noncolor": state_cmp,
        "acceptance": acceptance,
        "split_summaries": split_summaries,
        "split_comparison": split_comparison,
        "coverage": coverage,
        "numeric_control": numeric,
        "figure_manifest": fig_manifest,
        "timing": timing,
        "windows_count": {k: len(v) for k, v in windows.items() if k != "seed"},
    }
    _write_json(out / "summary.json", report)
    _write_summary_md(out / "summary.md", report, split_summaries, coverage, numeric, fig_manifest)
    log(f"🎉 E6_5_2_DIAG_DONE tasks={len(all_records)} wall={timing['wall_s']:.1f}s")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"❌ E6-5-2 诊断失败: {exc}", file=sys.stderr, flush=True)
        raise
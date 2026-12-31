#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A4 训练、单批次验证、独立重载验收与 200 步短测。

用法（由 dubai_h100/22_e6_2_a4.sh 调用）：
  torchrun --nproc_per_node=8 144_train_a4.py preflight
  torchrun --nproc_per_node=8 144_train_a4.py train
  torchrun --nproc_per_node=8 144_train_a4.py verify --step 200

严格门禁：五源清单缺一、DL3DV 进入训练、UE 掩码不全、WildRGB-D 不足三类别/无 val、
配置不是 E8 起点或 768²/p8/gpp16 的 r0 配置，直接失败；不会静默补源或缺源启动。
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import hashlib
import importlib
import importlib.util
import json
import math
import os
import pickle
import random
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn
from torch import distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler


HERE = Path(__file__).resolve().parent
A4_EXPECTED_TRAINABLE_REAL = 224_880_128
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from a6_step_sampler import InvalidCameraWindow, checked_camera_inverse


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a4 = _load_file("_a4_core", HERE / "143_a4_geometry_core.py")


def log(*args: Any) -> None:
    print(*args, flush=True)


def fail(msg: str) -> None:
    raise RuntimeError(f"❌ {msg}")


_GATHER_DEBUG_DONE = False


def _gather_obj(obj: Any) -> list[Any]:
    """等价 dist.all_gather_object，但显式校验各 rank 的载荷大小并打印首包。

    torch 2.8 的 all_gather_object 若 size allgather 拿到错位/损坏的值，会直接拿它
    resize_(>1EB) 报一条误导性的 CUDA OOM（pytorch#145965，里层什么也看不到）。
    这里自己做「size allgather → 校验 → 数据 allgather」，出问题能直接看到 8 个 rank
    的载荷字节数。
    """
    global _GATHER_DEBUG_DONE
    if not dist.is_initialized():
        return [obj]
    world = dist.get_world_size()
    if world == 1:
        return [obj]
    payload = pickle.dumps(obj, protocol=4)
    if dist.get_backend() == "nccl":
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    local = torch.tensor([len(payload)], dtype=torch.long, device=device)
    sizes = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world)]
    dist.all_gather(sizes, local)
    size_list = [int(t.item()) for t in sizes]
    if any(n <= 0 or n > (16 << 20) for n in size_list):
        raise RuntimeError(f"❌ _gather_obj 载荷大小异常（疑似 collective 错位）: {size_list}")
    max_n = max(size_list)
    send = torch.zeros(max_n, dtype=torch.uint8, device=device)
    send[: len(payload)].copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(device))
    recv = [torch.zeros(max_n, dtype=torch.uint8, device=device) for _ in range(world)]
    dist.all_gather(recv, send)
    out = []
    for i, n in enumerate(size_list):
        raw = recv[i][:n].detach().cpu().numpy().tobytes()
        out.append(pickle.loads(raw))
    if not _GATHER_DEBUG_DONE:
        _GATHER_DEBUG_DONE = True
        log(f"🔍 _gather_obj 首包 rank={dist.get_rank()} sizes={size_list}")
    return out


def _broadcast_obj(obj: Any, src: int = 0) -> Any:
    if not dist.is_initialized():
        return obj
    box = [obj if dist.get_rank() == src else None]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def _ensure_imports(repo: Path) -> None:
    os.chdir(str(repo))
    for p in (str(HERE), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _model_class(repo: Path):
    _ensure_imports(repo)
    kc = importlib.import_module("11_known_camera_two_expert")
    return kc._make_class(str(repo))


def load_config(cfg_path: Path, manifest: dict, repo: Path):
    from omegaconf import OmegaConf
    _ensure_imports(repo)
    cfg = OmegaConf.load(str(cfg_path))
    cfg.model.mvp_weights_path = ""
    cfg.data.depth_mode = "on"
    cfg.data.depth_erode_px = int(cfg.data.get("depth_erode_px", 1))
    # 训练入口自己计算四项几何损失，关闭官方 RGB/perceptual/V1/颜色路径。
    cfg.training.l2_loss_weight = 0.0
    cfg.training.perceptual_loss_weight = 0.0
    cfg.training.lpips_loss_weight = 0.0
    cfg.training.trans_loss_weight = 0.0
    cfg.training.rot_loss_weight = 0.0
    cfg.training.intrinsics_loss_weight = 0.0
    cfg.training.target_views = [2]
    cfg.training.batch_size_per_gpu = [1]
    cfg.training.num_views = [10]
    a4.validate_a4_config(cfg, strict=True)
    if manifest.get("format") != "E6-2-A4-manifest-v1":
        fail(f"manifest format 不支持: {manifest.get('format')}")
    if manifest.get("status") != "ok" or manifest.get("blockers"):
        fail(f"A4 manifest 未通过严格门禁: status={manifest.get('status')} blockers={manifest.get('blockers', [])[:3]}")
    if int(manifest.get("dl3dv_train_count", -1)) != 0:
        fail(f"A4 训练清单含 DL3DV: {manifest.get('dl3dv_train_count')}")
    for src in a4.SOURCES:
        ent = (manifest.get("sources") or {}).get(src)
        if not ent or not ent.get("train_list"):
            fail(f"五源清单缺源: {src}")
    return cfg


def load_e8_state(init_path: Path) -> dict[str, torch.Tensor]:
    ck = torch.load(str(init_path), map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(ck, dict) or "ema" not in ck:
        fail(f"E8 起点缺少 ema: {init_path}")
    state = ck["ema"]
    if "gaussian_decoder.1.weight" not in state:
        fail(f"E8 起点不是完整 E8 EMA state: {init_path}")
    return state


# ---------------------------------------------------------------------------
# 数据加载（五源统一契约，UE 脸区与两目标严格门禁）
# ---------------------------------------------------------------------------


class SampleRejected(RuntimeError):
    pass


def _resolve_path(base: Path, p: str) -> Path:
    q = Path(p)
    return (base / q).resolve() if not q.is_absolute() else q.resolve()


def _load_depth_npy(path: Path) -> np.ndarray:
    if not path.is_file():
        raise SampleRejected(f"缺深度 npy: {path}")
    a = np.load(path).astype(np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    if a.ndim != 2:
        raise SampleRejected(f"深度 npy 非 2D: {path} shape={a.shape}")
    return a


def _nearest_resize_cover_crop(arr: np.ndarray, orig_h: int, orig_w: int,
                               target_h: int, target_w: int, square_crop: bool) -> np.ndarray:
    from PIL import Image
    scale = max(target_h / float(orig_h), target_w / float(orig_w))
    sh, sw = round(orig_h * scale), round(orig_w * scale)
    if arr.dtype == bool:
        img = Image.fromarray((arr.astype(np.uint8) * 255), mode="L")
        rs = np.array(img.resize((sw, sh), Image.NEAREST)) > 127
    else:
        img = Image.fromarray(arr.astype(np.float32), mode="F")
        rs = np.array(img.resize((sw, sh), Image.NEAREST), dtype=np.float32)
    if square_crop:
        cs = min(target_h, target_w)
        sh0, sw0 = (sh - cs) // 2, (sw - cs) // 2
        rs = rs[sh0:sh0 + cs, sw0:sw0 + cs]
    return rs


def _far_side_erode(depth: torch.Tensor, valid: torch.Tensor, n_px: int = 1):
    """与 2Xplat dynamic_dataset 的 [exp448-depth-erosion2] 一致：只腐蚀远侧。"""
    if not bool(valid.any()):
        return valid
    d = torch.where(valid, depth, torch.zeros_like(depth))
    bx = valid[..., 1:] & valid[..., :-1]
    by = valid[..., 1:, :] & valid[..., :-1, :]
    tx = torch.clamp(0.02 * torch.minimum(d[..., 1:], d[..., :-1]), min=0.1)
    ty = torch.clamp(0.02 * torch.minimum(d[..., 1:, :], d[..., :-1, :]), min=0.1)
    ex = ((d[..., 1:] - d[..., :-1]).abs() > tx) & bx
    ey = ((d[..., 1:, :] - d[..., :-1, :]).abs() > ty) & by
    far_r = ex & (d[..., 1:] > d[..., :-1])
    far_l = ex & (d[..., :-1] > d[..., 1:])
    far_d = ey & (d[..., 1:, :] > d[..., :-1, :])
    far_u = ey & (d[..., :-1, :] > d[..., 1:, :])
    big = torch.zeros_like(valid)
    for s in range(1 + max(0, int(n_px))):
        if s == 0:
            big[..., 1:] |= far_r
            big[..., :-1] |= far_l
            big[..., 1:, :] |= far_d
            big[..., :-1, :] |= far_u
        else:
            big[..., 1 + s:] |= far_r[..., :far_r.shape[-1] - s]
            big[..., :-(1 + s)] |= far_l[..., s:]
            big[..., 1 + s:, :] |= far_d[:far_d.shape[-2] - s, :]
            big[..., :-(1 + s), :] |= far_u[s:, :]
    return valid & (~big)


def load_depth_to_grid(frame: dict, scene_dir: Path, target_h: int, target_w: int,
                       square_crop: bool, erode_px: int) -> tuple[torch.Tensor, torch.Tensor]:
    from PIL import Image
    rel = frame.get("depth_path", "") or ""
    if not rel:
        raise SampleRejected("帧缺 depth_path")
    path = _resolve_path(scene_dir, rel)
    arr = _load_depth_npy(path)
    ok = np.isfinite(arr) & (arr > 0)
    arr = np.where(ok, arr, 0.0).astype(np.float32)
    orig_h, orig_w = arr.shape
    scale = max(target_h / float(orig_h), target_w / float(orig_w))
    sh, sw = round(orig_h * scale), round(orig_w * scale)
    d = np.array(Image.fromarray(arr, mode="F").resize((sw, sh), Image.NEAREST), dtype=np.float32)
    v = np.array(Image.fromarray((ok.astype(np.uint8) * 255), mode="L").resize((sw, sh), Image.NEAREST)) > 127
    if square_crop:
        cs = min(target_h, target_w)
        sh0, sw0 = (sh - cs) // 2, (sw - cs) // 2
        d = d[sh0:sh0 + cs, sw0:sw0 + cs]
        v = v[sh0:sh0 + cs, sw0:sw0 + cs]
    dt = torch.from_numpy(np.ascontiguousarray(d)).float()
    vt = torch.from_numpy(np.ascontiguousarray(v)).bool()
    vt = _far_side_erode(dt, vt, erode_px)
    return dt, vt


def _mask_path_for(frame: dict, scene_dir: Path, scene_json: dict, frame_idx: int) -> Path | None:
    for key in ("face_mask_path", "face_inner_mask_path"):
        val = frame.get(key)
        if val:
            p = _resolve_path(scene_dir, str(val))
            if p.is_file():
                return p
    base = scene_dir
    dirs = []
    if scene_json.get("face_masks_dir"):
        dirs.append(_resolve_path(scene_dir, str(scene_json["face_masks_dir"])))
    dirs += [base / "face_masks", base / "face_masks" / "inner"]
    stems = [f"frame.{frame_idx:05d}", Path(str(frame.get("file_path", ""))).stem,
             f"{frame_idx:05d}", f"{frame_idx:06d}"]
    for d in dirs:
        for stem in stems:
            for ext in (".png", ".jpg", ".npy"):
                p = d / (stem + ext)
                if p.is_file():
                    return p
    return None


def _region_path_for(frame: dict, scene_dir: Path, scene_json: dict, frame_idx: int) -> Path | None:
    for key in ("face_regions_path", "regions_path"):
        val = frame.get(key)
        if val:
            p = _resolve_path(scene_dir, str(val))
            if p.is_file():
                return p
    stems = [f"frame.{frame_idx:05d}", Path(str(frame.get("file_path", ""))).stem, f"{frame_idx:05d}"]
    for d in (scene_dir / "face_masks" / "regions", scene_dir / "face_regions"):
        for stem in stems:
            for ext in (".npz", ".npy"):
                p = d / (stem + ext)
                if p.is_file():
                    return p
    return None


def _erode_bool_like(t: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        return t
    inv = (~t).float()[None, None]
    pad = F.pad(inv, (k, k, k, k), value=1.0)
    dil = F.max_pool2d(pad, kernel_size=2 * k + 1, stride=1)
    return (dil[0, 0] < 0.5)


def load_mask_to_grid(path: Path, orig_h: int, orig_w: int, target_h: int, target_w: int,
                      square_crop: bool, erode_px: int = 0) -> torch.Tensor:
    from PIL import Image
    ext = path.suffix.lower()
    if ext in (".npy", ".npz"):
        if ext == ".npz":
            z = np.load(path)
            key = next((k for k in ("face", "face_inner", "mask", "alpha") if k in z.files), None)
            if key is None:
                raise SampleRejected(f"区域 npz 缺 face/mask 键: {path}")
            arr = z[key]
        else:
            arr = np.load(path)
        arr = np.asarray(arr)
        if arr.ndim == 3:
            arr = arr[..., -1] if arr.shape[-1] in (3, 4) else arr[..., 0]
        m = arr > 0
    else:
        img = Image.open(path).convert("L")
        m = np.asarray(img) > 0
    m = _nearest_resize_cover_crop(m, orig_h, orig_w, target_h, target_w, square_crop)
    mt = torch.from_numpy(np.ascontiguousarray(m)).bool()
    return _erode_bool_like(mt, erode_px)


def load_region_masks(path: Path | None, orig_h: int, orig_w: int, target_h: int, target_w: int,
                      square_crop: bool) -> dict[str, torch.Tensor]:
    if path is None:
        return {}
    ext = path.suffix.lower()
    if ext == ".npz":
        z = np.load(path)
        src = {k: z[k] for k in z.files if k in ("face", "face_inner", "contour", "nose", "eyes", "mouth")}
    elif ext == ".npy":
        src = {"face": np.load(path)}
    else:
        return {}
    out = {}
    for k, arr in src.items():
        if arr.ndim == 3:
            arr = arr[..., 0]
        m = _nearest_resize_cover_crop(np.asarray(arr) > 0, orig_h, orig_w, target_h, target_w, square_crop)
        out[k] = torch.from_numpy(np.ascontiguousarray(m)).bool()
    return out


def _load_rgb_intr(frame: dict, scene_dir: Path, h: int, w: int, crop: bool):
    from src.utils.dataset_utils import _load_frame_image_and_intrinsics
    return _load_frame_image_and_intrinsics(frame, str(scene_dir), h, w, crop)


def _c2ws_from_frames(frames: list[dict]) -> torch.Tensor:
    from src.utils.dataset_utils import _w2c_stack_to_c2w
    return _w2c_stack_to_c2w(frames)


_UE_FACE_FRAMES_CACHE: dict[str, set[int]] | None = None
_UE_FACE_QC_DIR: Path | None = None


def configure_ue_qc(manifest: dict) -> None:
    """Training and evaluation both use a snapshot manifest but the original lists."""
    global _UE_FACE_QC_DIR, _UE_FACE_FRAMES_CACHE
    train_list = (manifest.get("sources", {}).get("ue") or {}).get("train_list")
    qc = None
    if train_list:
        path = Path(train_list)
        if not path.is_absolute():
            path = Path(manifest["_dir"]) / path
        qc = path.resolve().parent.parent / "ue_face_qc"
    if qc != _UE_FACE_QC_DIR:
        _UE_FACE_QC_DIR, _UE_FACE_FRAMES_CACHE = qc, None


def _ue_accepted_frames() -> dict[str, set[int]]:
    """UE 质检 CSV（frames_shard*of20.csv）→ {scene: {accepted frame_idx}}。

    一次读入后全局缓存（79k 行，比逐场景读 270 张 mask 便宜得多）。
    抽查 accepted=1 帧数 == face_masks 非空帧数（85/85）。
    """
    global _UE_FACE_FRAMES_CACHE
    if _UE_FACE_FRAMES_CACHE is not None:
        return _UE_FACE_FRAMES_CACHE
    out: dict[str, set[int]] = {}
    qc = _UE_FACE_QC_DIR
    if qc is None:
        mp = os.environ.get("A4_MANIFEST", "")
        qc = Path(mp).resolve().parent / "ue_face_qc" if mp else None
    if qc is not None and qc.is_dir():
        for f in sorted(qc.glob("frames_shard*of20.csv")):
            try:
                with open(f, newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        if str(row.get("accepted", "0")).strip() not in ("1", "1.0", "true", "True"):
                            continue
                        try:
                            out.setdefault(str(row["scene"]), set()).add(int(row["frame_idx"]))
                        except (KeyError, ValueError):
                            continue
            except OSError:
                continue
    _UE_FACE_FRAMES_CACHE = out
    return out


def _pick_window_indices_once(frames: list[dict], scene_json: dict, source: str,
                              num_inputs: int, num_targets: int, rng: np.random.Generator,
                              eval_mode: bool = False, face_frames: set[int] | None = None):
    n = len(frames)
    if n < max(num_inputs + (1 if num_targets else 0), 2):
        raise SampleRejected(f"帧数不足 {n}")
    mode = str(scene_json.get("frame_window_mode", "video")).lower()
    if mode == "random":
        candidates = list(range(n))
    else:
        max_d = min(75, n - 1)
        min_d = min(40, max_d)
        if max_d < num_inputs - 1 + (num_targets if num_targets else 0):
            # 短序列退到可容纳的连续窗，并明确记录。
            min_d = max_d = max(num_inputs - 1, min(max_d, num_inputs + max(1, num_targets) - 1))
        dist = int(rng.integers(min_d, max_d + 1)) if max_d > min_d else int(max_d)
        start = int(rng.integers(0, max(1, n - dist)))
        candidates = list(range(start, start + dist + 1))
    if len(candidates) < num_inputs:
        raise SampleRejected(f"候选帧不足 {len(candidates)} < {num_inputs}")
    sel = np.linspace(0, len(candidates) - 1, num_inputs, dtype=int)
    input_idx = [int(candidates[i]) for i in sel]
    if len(set(input_idx)) != num_inputs:
        raise SampleRejected("输入帧去重失败")
    if eval_mode:
        input_idx = sorted(input_idx)
    elif rng.random() < 0.5:
        input_idx = input_idx[::-1]
    if num_targets == 0:
        return input_idx, []
    remaining = [i for i in candidates if i not in set(input_idx)]
    lo, hi = min(input_idx), max(input_idx)
    between = [i for i in remaining if lo < i < hi]
    if len(between) < num_targets:
        between = remaining
    if len(between) < num_targets:
        raise SampleRejected(f"非输入目标不足 {len(between)} < {num_targets}")
    if source == "ue" and num_targets == 2:
        # UE 目标优先落在有可靠脸区（QC accepted）的帧上，再按位姿挑一近正面、一斜侧。
        pool = list(between)
        if face_frames:
            fpool = [i for i in between if i in face_frames]
            if len(fpool) >= 2:
                pool = fpool
        c2w = _c2ws_from_frames(frames)
        inp_fwd = c2w[input_idx, :3, 2].mean(dim=0)
        inp_fwd = F.normalize(inp_fwd, dim=0)
        cf = c2w[pool, :3, 2]
        score = (cf * inp_fwd[None, :]).sum(dim=1)
        near = pool[int(torch.argmax(score).item())]
        remaining2 = [i for i in pool if i != near]
        if not remaining2:
            raise SampleRejected("UE 无法找到两个独立目标")
        score2 = ((c2w[remaining2, :3, 2] * inp_fwd[None, :]).sum(dim=1))
        oblique = remaining2[int(torch.argmin(score2).item())]
        target_idx = [near, oblique]
    else:
        order = rng.choice(len(between), size=num_targets, replace=False)
        target_idx = sorted(int(between[i]) for i in order)
        if len(set(target_idx)) != num_targets:
            raise SampleRejected("目标帧重复")
    return input_idx, target_idx


def _pick_window_indices(frames: list[dict], scene_json: dict, source: str,
                         num_inputs: int, num_targets: int, rng: np.random.Generator,
                         eval_mode: bool = False, face_frames: set[int] | None = None):
    """UE：按 QC accepted 脸帧引导重抽，直到 ≥3 个输入 + 2 个目标都是 accepted 帧。

    实现文档 §“训练时优先脸可见的窗口，至少 3 个输入和 2 个目标有可靠脸区”。
    其它来源与原来一致（直接 _once）。
    """
    if source == "ue" and num_targets == 2 and face_frames:
        last = None
        for _ in range(64):
            try:
                in_idx, tg_idx = _pick_window_indices_once(
                    frames, scene_json, source, num_inputs, num_targets, rng,
                    eval_mode=eval_mode, face_frames=face_frames)
            except SampleRejected as exc:
                last = exc
                continue
            n_face_in = sum(1 for i in in_idx if i in face_frames)
            if n_face_in >= 3 and all(i in face_frames for i in tg_idx):
                return in_idx, tg_idx
            last = SampleRejected(f"UE 窗口脸区不足 in={n_face_in} tg={tg_idx}")
        if last is not None:
            raise last
    return _pick_window_indices_once(frames, scene_json, source, num_inputs, num_targets, rng,
                                     eval_mode=eval_mode, face_frames=face_frames)


def load_window_sample(scene_path: Path, source: str, cfg: Any, rng: np.random.Generator,
                       num_inputs: int = 10, num_targets: int | None = None,
                       load_target_images: bool = False, load_regions: bool = False,
                       eval_mode: bool = False, meta: dict | None = None,
                       index_override: tuple[list[int], list[int]] | None = None) -> dict[str, Any]:
    scene_path = Path(scene_path).resolve()
    if not scene_path.is_file():
        raise SampleRejected(f"scene json 不存在: {scene_path}")
    scene_dir = scene_path.parent
    sjson = json.loads(scene_path.read_text(encoding="utf-8"))
    frames = sjson.get("frames") or []
    if num_targets is None:
        num_targets = 2 if source in ("ue", "hypersim") else 0
    if index_override is not None:
        in_idx = [int(x) for x in index_override[0]]
        tg_idx = [int(x) for x in index_override[1]]
        if len(in_idx) != num_inputs or (num_targets and len(tg_idx) != num_targets):
            raise SampleRejected(f"index_override 数量不符: in={len(in_idx)} tg={len(tg_idx)}")
        if len(set(in_idx)) != len(in_idx) or len(set(tg_idx)) != len(tg_idx):
            raise SampleRejected("index_override 含重复帧")
        if set(in_idx) & set(tg_idx):
            raise SampleRejected("index_override 的输入与目标有交集")
        if any(x < 0 or x >= len(frames) for x in in_idx + tg_idx):
            raise SampleRejected("index_override 越界")
    else:
        face_frames = None
        if source == "ue" and num_targets:
            face_frames = _ue_accepted_frames().get(str(sjson.get("scene_name") or scene_dir.name))
        in_idx, tg_idx = _pick_window_indices(frames, sjson, source, num_inputs, num_targets, rng,
                                              eval_mode=eval_mode, face_frames=face_frames)
    th, tw = int(cfg.data.resize_h), int(cfg.data.resize_w)
    crop = bool(cfg.data.get("square_crop", True))
    erode_px = int(cfg.data.get("depth_erode_px", 1))
    imgs, intrs, c2ws = [], [], []
    for i in in_idx:
        im, intr = _load_rgb_intr(frames[i], scene_dir, th, tw, crop)
        imgs.append(im)
        intrs.append(torch.from_numpy(intr).float())
    inp_img = torch.stack(imgs, 0)
    inp_intr = torch.stack(intrs, 0)
    inp_c2w = _c2ws_from_frames([frames[i] for i in in_idx])
    if num_targets:
        t_imgs, t_intrs, t_c2ws = [], [], []
        for i in tg_idx:
            if load_target_images:
                im, intr = _load_rgb_intr(frames[i], scene_dir, th, tw, crop)
                t_imgs.append(im)
            else:
                # 仅取内参，避免无谓读取 RGB。
                from src.utils.dataset_utils import _resize_to_cover, _center_square_crop
                from PIL import Image
                p = _resolve_path(scene_dir, frames[i]["file_path"])
                image = Image.open(p)
                _, ow, oh, sw, sh = _resize_to_cover(image, th, tw)
                raw = np.array([frames[i]["fx"], frames[i]["fy"], frames[i]["cx"], frames[i]["cy"]], dtype=np.float32)
                intr = raw * np.array([sw / ow, sh / oh, sw / ow, sh / oh], dtype=np.float32)
                if crop:
                    cs = min(th, tw)
                    intr = intr.copy()
                    intr[2] -= (sw - cs) // 2
                    intr[3] -= (sh - cs) // 2
                t_intrs.append(torch.from_numpy(intr).float())
            if load_target_images:
                t_intrs.append(torch.from_numpy(intr).float())
        if load_target_images:
            tgt_img = torch.stack(t_imgs, 0)
        else:
            tgt_img = None
        tgt_intr = torch.stack(t_intrs, 0)
        tgt_c2w = _c2ws_from_frames([frames[i] for i in tg_idx])
    else:
        tgt_img = None
        tgt_intr = inp_intr[:2].clone()
        tgt_c2w = inp_c2w[:2].clone()
        tg_idx = []
    from src.utils.dataset_utils import _build_avg_camera_frame
    avg = _build_avg_camera_frame(inp_c2w)
    try:
        w2a = checked_camera_inverse(avg, in_idx)
    except InvalidCameraWindow as exc:
        raise SampleRejected(str(exc)) from exc
    inp_n = torch.matmul(w2a.unsqueeze(0), inp_c2w)
    tgt_n = torch.matmul(w2a.unsqueeze(0), tgt_c2w).clone()
    scale_f = 1.0 / max(1e-12, float(cfg.data.get("scene_scale", 1.0)) * float(inp_n[:, :3, 3].abs().max()))
    inp_n[:, :3, 3] *= scale_f
    tgt_n[:, :3, 3] *= scale_f

    inp_depth, inp_valid, inp_face = [], [], []
    for j, i in enumerate(in_idx):
        if source == "dl3dv" or not frames[i].get("depth_path"):
            d, v = torch.zeros(th, tw), torch.zeros(th, tw, dtype=torch.bool)
        else:
            d, v = load_depth_to_grid(frames[i], scene_dir, th, tw, crop, erode_px)
            if not bool(v.any()):
                raise SampleRejected(f"输入帧无有效深度 frame={i} path={scene_path.name}")
        inp_depth.append(d)
        inp_valid.append(v)
        if source == "ue":
            mp = _mask_path_for(frames[i], scene_dir, sjson, i)
            if mp is None:
                raise SampleRejected(f"UE 缺 face mask frame={i} scene={scene_dir.name}")
            m = load_mask_to_grid(mp, int(frames[i]["w"]), int(frames[i]["h"]), th, tw, crop, erode_px=2)
            inp_face.append(m)
        else:
            inp_face.append(torch.zeros_like(v))
    inp_depth_t = torch.stack(inp_depth, 0) * scale_f
    inp_valid_t = torch.stack(inp_valid, 0)
    inp_face_t = torch.stack(inp_face, 0)
    if source == "ue":
        face_views = int(((inp_face_t & inp_valid_t).flatten(1).any(dim=1)).sum().item())
        if face_views < 3:
            raise SampleRejected(f"UE 输入可靠脸区视角 {face_views}/10 < 3")
    tgt_depth_t = torch.zeros(num_targets if num_targets else 2, th, tw)
    tgt_valid_t = torch.zeros_like(tgt_depth_t, dtype=torch.bool)
    tgt_face_t = torch.zeros_like(tgt_depth_t, dtype=torch.bool)
    regions: list[dict[str, torch.Tensor]] = []
    if num_targets:
        for t, i in enumerate(tg_idx):
            if source == "dl3dv" or not frames[i].get("depth_path"):
                d, v = torch.zeros(th, tw), torch.zeros(th, tw, dtype=torch.bool)
            else:
                d, v = load_depth_to_grid(frames[i], scene_dir, th, tw, crop, erode_px)
                if not bool(v.any()):
                    raise SampleRejected(f"目标帧无有效深度 frame={i}")
            tgt_depth_t[t] = d * scale_f
            tgt_valid_t[t] = v
            if source == "ue":
                mp = _mask_path_for(frames[i], scene_dir, sjson, i)
                if mp is None:
                    raise SampleRejected(f"UE 缺目标 face mask frame={i}")
                m = load_mask_to_grid(mp, int(frames[i]["w"]), int(frames[i]["h"]), th, tw, crop, erode_px=2)
                tgt_face_t[t] = m
                if not bool((m & v).any()):
                    raise SampleRejected(f"UE 目标脸区无可靠 GT frame={i}")
            if load_regions:
                rp = _region_path_for(frames[i], scene_dir, sjson, i)
                regions.append(load_region_masks(rp, int(frames[i]["w"]), int(frames[i]["h"]), th, tw, crop))
    name = str(sjson.get("scene_name") or scene_dir.name)
    identity = None
    if meta:
        identity = meta.get("identity")
    if identity is None:
        identity = sjson.get("identity") or sjson.get("character") or sjson.get("role") or name
    out = {
        "source": source,
        "scene_path": str(scene_path),
        "scene_name": name,
        "identity": str(identity),
        "input_indices": torch.tensor(in_idx, dtype=torch.long),
        "target_indices": torch.tensor(tg_idx, dtype=torch.long),
        "input_image": inp_img,
        "input_fxfycxcy": inp_intr,
        "input_c2w": inp_n,
        "input_depth": inp_depth_t,
        "input_depth_valid": inp_valid_t,
        "input_face_mask": inp_face_t,
        "input_depth_scale_f": float(scale_f),
        "target_fxfycxcy": tgt_intr,
        "target_c2w": tgt_n,
        "target_depth": tgt_depth_t,
        "target_depth_valid": tgt_valid_t,
        "target_face_mask": tgt_face_t,
        "has_targets": bool(num_targets > 0),
        "raw_erode_px": erode_px,
        "face_mask_erode_px": 2 if source == "ue" else 0,
    }
    if tgt_img is not None:
        out["target_image"] = tgt_img
    if load_regions:
        out["target_regions"] = regions
    return out


def collate_a4(sample: dict[str, Any]) -> dict[str, Any]:
    """Batch=1：给所有 tensor 加 batch 维，字符串/列表保留为 1 元素列表。"""
    out = {}
    for k, v in sample.items():
        if torch.is_tensor(v):
            out[k] = v.unsqueeze(0)
        elif isinstance(v, (bool, int, float)):
            out[k] = torch.tensor([v])
        elif isinstance(v, (list, tuple, dict, str)) or v is None:
            out[k] = [v]
        else:
            out[k] = [v]
    return out


class A4WindowDataset:
    def __init__(self, manifest: dict, cfg: Any, repo: Path, max_attempts: int = 24):
        _ensure_imports(repo)
        self.manifest = manifest
        self.cfg = cfg
        self.repo = repo
        configure_ue_qc(manifest)
        self.max_attempts = int(max_attempts)
        self.scene_paths: dict[str, list[Path]] = {}
        self.scene_meta: dict[str, dict] = {}
        for src in a4.SOURCES:
            ent = manifest["sources"][src]
            lp = Path(ent["train_list"])
            if not lp.is_absolute():
                lp = (Path(manifest["_dir"]) / lp).resolve()
            rows = a4.read_list(lp)
            if not rows:
                fail(f"{src} 训练清单为空: {lp}")
            self.scene_paths[src] = rows
            for p in rows:
                self.scene_meta[str(p)] = (manifest.get("scene_meta") or {}).get(str(p), {})
        # UE 身份组：用于按身份均匀抽样，避免长视频/高频别名主导。
        # 抽窗还要求 >=3 输入 + 2 目标都有可靠脸区（至少 5 个互异脸区帧）；不足 5 帧的场景
        # 保留在清单，但不参与随机抽窗，避免 24 次重采样后把整次训练拖死。
        self.ue_excluded: list[dict] = []
        self.ue_groups: list[list[int]] = []
        if self.scene_paths.get("ue"):
            groups: dict[str, list[int]] = {}
            for i, p in enumerate(self.scene_paths["ue"]):
                ident = str((manifest.get("scene_meta") or {}).get(str(p), {}).get("identity")
                            or p.parent.name)
                n_face = self._face_frame_count(p)
                if n_face < 5:
                    self.ue_excluded.append({"scene": str(p), "n_accepted": n_face})
                    continue
                groups.setdefault(ident, []).append(i)
            if not groups:
                fail("UE 没有任何场景达到 >=5 个可靠脸区帧")
            self.ue_groups = [groups[k] for k in sorted(groups)]
            if self.ue_excluded:
                log(f"⚠️ A4 UE 抽窗排除 {len(self.ue_excluded)} 个 face_annotation n_accepted<5 的场景（保留清单）")

    @staticmethod
    def _face_frame_count(scene_path: Path) -> int:
        fp = scene_path.parent / "face_annotation.json"
        try:
            return int(json.loads(fp.read_text(encoding="utf-8")).get("n_accepted", 0))
        except Exception:
            return 0

    def sample_indices(self, source: str) -> list[int]:
        if source == "ue" and self.ue_groups:
            return [i for g in self.ue_groups for i in g]
        return list(range(len(self.scene_paths[source])))

    def group_indices(self, source: str) -> list[list[int]]:
        if source == "ue" and self.ue_groups:
            return self.ue_groups
        return [[i] for i in range(len(self.scene_paths[source]))]

    def descriptor_for(self, step: int, rank: int, world: int, seed: int = a4.TRAIN_SEED) -> dict:
        global_idx = (int(step) - 1) * int(world) + int(rank)
        block = global_idx // 16
        pos = global_idx % 16
        rng_block = random.Random(seed + block * 1000003)
        slots = list(a4.SOURCE_SLOTS_16)
        rng_block.shuffle(slots)
        source = slots[pos]
        rng = np.random.default_rng(seed + global_idx * 10007 + a4.SOURCES.index(source) * 97)
        groups = self.group_indices(source)
        grp = groups[int(rng.integers(0, len(groups)))]
        scene_idx = int(grp[int(rng.integers(0, len(grp)))])
        sample_seed = int(rng.integers(0, 2 ** 31 - 1))
        return {"step": int(step), "rank": int(rank), "global_idx": int(global_idx),
                "source": source, "scene_idx": scene_idx, "sample_seed": sample_seed}

    def fixed_descriptor(self, source: str, seed: int = a4.TRAIN_SEED + 1000) -> dict:
        rng = np.random.default_rng(seed + a4.SOURCES.index(source) * 37)
        groups = self.group_indices(source)
        grp = groups[int(rng.integers(0, len(groups)))]
        scene_idx = int(grp[int(rng.integers(0, len(grp)))])
        return {"step": 0, "rank": -1, "global_idx": -1, "source": source,
                "scene_idx": scene_idx, "sample_seed": int(rng.integers(0, 2 ** 31 - 1))}

    def load_descriptor(self, desc: dict, load_target_images: bool = False,
                        load_regions: bool = False, eval_mode: bool = False) -> dict:
        src = desc["source"]
        num_targets = 2 if src in ("ue", "hypersim") else 0
        base_seed = int(desc["sample_seed"])
        valid = self.sample_indices(src)
        if not valid:
            fail(f"{src} 没有可抽窗场景")
        scene_idx = int(desc["scene_idx"])
        if scene_idx not in valid:
            rng0 = np.random.default_rng(base_seed + 12345)
            scene_idx = int(valid[int(rng0.integers(0, len(valid)))])
        tried: set[int] = set()
        last = ""
        max_scene_tries = min(8, len(valid))
        total_attempts = 0
        for scene_try in range(max_scene_tries):
            if scene_idx in tried:
                rng_pick = np.random.default_rng(base_seed + 7919 * (scene_try + 1))
                for _ in range(len(valid)):
                    cand = int(valid[int(rng_pick.integers(0, len(valid)))])
                    if cand not in tried:
                        scene_idx = cand
                        break
                else:
                    break
            tried.add(scene_idx)
            path = self.scene_paths[src][scene_idx]
            meta = self.scene_meta.get(str(path), {})
            for attempt in range(self.max_attempts):
                total_attempts += 1
                # 种子只依赖 (base_seed, scene_idx, attempt)：scene_idx 回写进 descriptor 后
                # 重载必须能复现同一窗口（若带 scene_try，重载从 0 起会抽到同场景另一个窗口）。
                rng = np.random.default_rng(base_seed + 104729 * int(scene_idx) + attempt * 1000003)
                try:
                    s = load_window_sample(path, src, self.cfg, rng, num_inputs=10,
                                           num_targets=num_targets, load_target_images=load_target_images,
                                           load_regions=load_regions, eval_mode=eval_mode, meta=meta)
                    s["sample_seed"] = base_seed
                    s["attempts"] = int(total_attempts)
                    s["scene_idx"] = int(scene_idx)
                    s["scene_resamples"] = int(scene_try)
                    s["global_idx"] = int(desc.get("global_idx", -1))
                    return s
                except SampleRejected as exc:
                    last = str(exc)
                    continue
            rng_pick = np.random.default_rng(base_seed + 7919 * (scene_try + 1))
            next_idx = scene_idx
            for _ in range(len(valid)):
                cand = int(valid[int(rng_pick.integers(0, len(valid)))])
                if cand not in tried:
                    next_idx = cand
                    break
            scene_idx = next_idx
        fail(f"{src} 连续 {max_scene_tries} 个场景 / {total_attempts} 次窗口均无有效监督: {last}")

    def __getitem__(self, desc: dict):
        # Spawned workers have a fresh module cache.
        if desc["source"] == "ue" and _UE_FACE_QC_DIR is None:
            configure_ue_qc(self.manifest)
        return self.load_descriptor(desc, load_target_images=False, load_regions=False, eval_mode=False)

    def __len__(self) -> int:
        return sum(len(v) for v in self.scene_paths.values())


class A4StepSampler(Sampler):
    def __init__(self, dataset: A4WindowDataset, world: int, rank: int,
                 start_step: int, stop_steps: int):
        self.dataset = dataset
        self.world = int(world)
        self.rank = int(rank)
        self.start_step = int(start_step)
        self.stop_steps = int(stop_steps)

    def __len__(self) -> int:
        return max(0, self.stop_steps - self.start_step)

    def __iter__(self):
        for step in range(self.start_step + 1, self.stop_steps + 1):
            yield self.dataset.descriptor_for(step, self.rank, self.world)


def _make_loader(dataset: A4WindowDataset, cfg, world: int, rank: int,
                 start_step: int, stop_steps: int, workers: int | None = None):
    sampler = A4StepSampler(dataset, world, rank, start_step, stop_steps)
    if workers is None:
        workers = int(cfg.training.get("num_workers", 0))
    return DataLoader(dataset, sampler=sampler, batch_size=None, collate_fn=collate_a4,
                      num_workers=workers, pin_memory=True)


# ---------------------------------------------------------------------------
# 训练步公共部分
# ---------------------------------------------------------------------------


def load_manifest(path: Path) -> dict:
    path = Path(path).resolve()
    m = json.loads(path.read_text(encoding="utf-8"))
    m["_path"] = str(path)
    m["_dir"] = str(path.parent)
    m["_sha256"] = a4.sha256_file(path)
    # 统一把 sources 的清单路径转成绝对路径；保留原字段。
    for src, ent in (m.get("sources") or {}).items():
        for key in ("train_list", "val_list", "dev_list", "test_list"):
            val = ent.get(key)
            if val:
                p = Path(val)
                ent[key] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    configure_ue_qc(m)
    return m


def _source_lists(m: dict, src: str) -> list[Path]:
    lp = m["sources"][src].get("train_list")
    if not lp:
        fail(f"源 {src} 无 train_list")
    rows = a4.read_list(lp)
    if not rows:
        fail(f"源 {src} 清单为空: {lp}")
    return rows


def _group_params(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    names = a4.trainable_named_params(model)
    groups = {"s3_adapters": [], "stage3": [], "dpt": [], "decoder_ln": [], "geom_rows": []}
    for n, p in names.items():
        if a4._is_geom_param_name(n):
            groups["geom_rows"].append(p)
        elif n.startswith(("merge_block2.", "resize_block2.")):
            groups["s3_adapters"].append(p)
        elif n.startswith("stage3."):
            groups["stage3"].append(p)
        elif n.startswith("dpt_head."):
            groups["dpt"].append(p)
        elif n.startswith("gaussian_decoder.0."):
            groups["decoder_ln"].append(p)
    return groups


def _grad_norms_by_group(model: nn.Module) -> dict[str, float]:
    return {k: a4.safe_grad_norm(v) for k, v in _group_params(model).items()}


def _geom_subrow_grad_norms(model: nn.Module) -> dict[str, float]:
    gp = next((p for n, p in model.named_parameters() if p.requires_grad and a4._is_geom_param_name(n)), None)
    g = None if gp is None else gp.grad
    if g is None:
        return {k: 0.0 for k in ("depth", "offset", "scale", "rotation", "opacity")}
    # 176 行 = 16 gaussian × 11 rows：0 depth, 1:3 offset, 3:6 scale, 6:10 rot, 10 opacity
    blocks = {"depth": [0], "offset": [1, 2], "scale": [3, 4, 5],
              "rotation": [6, 7, 8, 9], "opacity": [10]}
    out = {}
    g2 = g.reshape(a4.GAUSSIANS_PER_PATCH, 11, -1).float()
    for k, ids in blocks.items():
        out[k] = float(g2[:, ids].pow(2).sum().sqrt())
    return out


def _sync_grads(model: nn.Module, world: int) -> None:
    params = list(a4.trainable_named_params(model).values())
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    if dist.is_initialized():
        for p in params:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(float(world))
        dist.barrier()


def _param_hash_map(model: nn.Module) -> dict[str, str]:
    return {n: a4.tensor_sha256(p) or "" for n, p in a4.trainable_named_params(model).items()}


def _all_param_hash(model: nn.Module) -> str:
    return a4.state_sha256({n: p.detach() for n, p in a4.trainable_named_params(model).items()})


def _update_stats(before: dict[str, torch.Tensor], model: nn.Module) -> dict[str, Any]:
    cur = a4.trainable_named_params(model)
    groups = {"s3_adapters": [], "stage3": [], "dpt": [], "decoder_ln": [], "geom_rows": []}
    for n, p in cur.items():
        if a4._is_geom_param_name(n):
            groups["geom_rows"].append((n, p))
        elif n.startswith(("merge_block2.", "resize_block2.")):
            groups["s3_adapters"].append((n, p))
        elif n.startswith("stage3."):
            groups["stage3"].append((n, p))
        elif n.startswith("dpt_head."):
            groups["dpt"].append((n, p))
        elif n.startswith("gaussian_decoder.0."):
            groups["decoder_ln"].append((n, p))
    out = {}
    for gname, items in groups.items():
        sq, mx = 0.0, 0.0
        for n, p in items:
            d = (p.detach().float() - before[n].float())
            sq += float(d.pow(2).sum())
            mx = max(mx, float(d.abs().max()) if d.numel() else 0.0)
        out[gname] = {"l2": math.sqrt(sq), "max_abs": mx}
    return out


def _set_lrs(opt: torch.optim.Optimizer, lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = float(lr)


def _amp_enabled(cfg) -> bool:
    return bool(cfg.training.get("use_amp", True)) and str(cfg.training.get("amp_dtype", "bf16")).lower() in ("bf16", "fp16")


def _forward_sample(model, batch: dict, amp: bool, return_features: bool = False):
    inp = {"image": batch["input_image"], "fxfycxcy": batch["input_fxfycxcy"], "c2w": batch["input_c2w"]}
    tgt = {"fxfycxcy": batch["target_fxfycxcy"], "c2w": batch["target_c2w"]}
    return a4.a4_forward(model, inp, tgt, amp=amp, return_features=return_features, train_modes=True)


def _collate_one(sample: dict) -> dict:
    return collate_a4(sample)


def fixed_sample_for_rank(dataset: A4WindowDataset, rank: int, load_target_images: bool = False) -> tuple[str, dict, dict]:
    src = a4.SOURCES[rank % len(a4.SOURCES)]
    desc = dataset.fixed_descriptor(src, seed=a4.TRAIN_SEED + 1000 + a4.SOURCES.index(src) * 37)
    sample = dataset.load_descriptor(desc, load_target_images=load_target_images, load_regions=False, eval_mode=True)
    desc = dict(desc)
    desc["scene_idx"] = int(sample.get("scene_idx", desc["scene_idx"]))
    return src, desc, sample


def input_tensor_hash(batch: dict) -> str:
    h = hashlib.sha256()
    for k in ("input_image", "input_fxfycxcy", "input_c2w"):
        t = batch[k]
        if t.ndim == 4 and t.shape[0] == 1:
            t = t[0]
        h.update((a4.tensor_sha256(t) or "").encode("ascii"))
    return h.hexdigest()


def full_reference_render(model, g, batch):
    h, w = int(model.height), int(model.width)
    if "target_image" in batch and batch["target_image"] is not None:
        tgt = batch["target_image"]
    else:
        tgt = None
    r = model._render_target_views(g, batch["target_c2w"], batch["target_fxfycxcy"], w, h)
    return r.detach().cpu()


def calibration_from_rows(rows: list[dict]) -> dict[str, Any]:
    def med(key: str):
        vals = [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key])) and float(r[key]) > 0]
        return float(np.median(vals)) if vals else None
    ref = med("input_norm")
    if ref is None:
        fail("preflight 输入距离梯度参考为空")
    out = {"rows": rows, "reference_input_grad_median": ref, "coefficients": {}}
    for key, rkey, ratio in (("target_depth", "depth_norm", a4.DEPTH_TARGET_RATIO),
                             ("target_coverage", "coverage_norm", a4.COVERAGE_TARGET_RATIO),
                             ("face_front", "front_norm", a4.FACE_FRONT_TARGET_RATIO)):
        m = med(rkey)
        out[f"{key}_grad_median"] = m
        if m is None:
            fail(f"preflight 无法标定 {key}: 无有效正梯度窗口")
        out["coefficients"][key] = float(ratio * ref / m)
    out["coefficients"]["input_distance"] = a4.INPUT_DIST_WEIGHT
    out["ratios"] = {"target_depth": a4.DEPTH_TARGET_RATIO,
                     "target_coverage": a4.COVERAGE_TARGET_RATIO,
                     "face_front": a4.FACE_FRONT_TARGET_RATIO}
    return out


def _spec_fingerprint(init_path: Path, cfg_path: Path, manifest_path: Path,
                      calibration: dict | None, schedule_steps: int, stop_steps: int,
                      world: int, init_sha: str | None = None) -> dict:
    h = {}
    for name in ("a6_step_sampler.py", "143_a4_geometry_core.py", "144_train_a4.py", "145_eval_a4.py",
                 "146_prepare_a4_data.py", "11_known_camera_two_expert.py",
                 "12_register_known_camera_model.py"):
        p = HERE / name
        if p.is_file():
            h[name] = a4.sha256_file(p)
    h["config"] = a4.sha256_file(cfg_path)
    h["manifest"] = a4.sha256_file(manifest_path)
    if calibration is not None:
        cp = calibration.get("_path")
        h["calibration"] = (a4.sha256_file(cp) if cp and Path(cp).is_file()
                            else hashlib.sha256(json.dumps(calibration, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest())
    if init_sha is None:
        init_sha = a4.sha256_file(init_path)
    return {
        "format": "E6-2-A4-v1",
        "init": str(init_path), "init_sha256": init_sha,
        "config": str(cfg_path), "manifest": str(manifest_path),
        "hashes": h,
        "world": int(world), "schedule_steps": int(schedule_steps),
        "stop_steps": int(stop_steps), "warmup_steps": a4.WARMUP_STEPS_DEFAULT,
        "lr_peak": a4.LR_PEAK_DEFAULT, "weight_decay": a4.WEIGHT_DECAY_DEFAULT,
        "betas": list(a4.BETAS_DEFAULT), "ema_decay": a4.EMA_DECAY_DEFAULT,
        "seed": a4.TRAIN_SEED,
        "source_slots_16": list(a4.SOURCE_SLOTS_16),
        "train_sources": list(a4.SOURCES),
        "dl3dv_train_count": 0,
    }


def _write_run_config(out: Path, spec: dict, manifest: dict, cfg, device, world: int):
    try:
        import gsplat
        gv = getattr(gsplat, "__version__", "?")
    except Exception:
        gv = "?"
    a4.write_json(out / "run_config.json", {
        "format": "E6-2-A4-v1",
        "spec": spec,
        "manifest_path": manifest.get("_path"),
        "manifest_sha256": manifest.get("_sha256"),
        "trainable": None,
        "source_weights": a4.SOURCE_WEIGHTS,
        "source_slots_16": list(a4.SOURCE_SLOTS_16),
        "runtime": {"world": int(world), "torch": torch.__version__, "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    "gsplat": gv, "git_commit": os.environ.get("A4_GIT_COMMIT", ""),
                    "argv": sys.argv},
    })


def _pair_grad_norms(g: Any, terms: dict, params: list[torch.nn.Parameter]) -> dict[str, Any]:
    """记录三项新损失对 DPT 参数与几何字段的梯度范数（不写优化器）。"""
    raw = terms["raw"]
    out: dict[str, Any] = {}
    for key in ("target_depth", "target_coverage", "face_front"):
        if key == "face_front" and int(terms["stats"].get("n_front_pix", 0)) <= 0:
            out[key] = None
            continue
        if key in ("target_depth", "target_coverage") and not bool(terms["stats"].get("has_targets", False)):
            out[key] = None
            continue
        out[key] = {"dpt": a4.grad_norm_autograd(raw[key], params)}
    combined = None
    for key in ("target_depth", "target_coverage", "face_front"):
        combined = raw[key] if combined is None else combined + raw[key]
    fields = [g.xyz, g.scale, g.rotation, g.opacity]
    if combined is not None and combined.requires_grad:
        gg = torch.autograd.grad(combined, fields, retain_graph=True, allow_unused=True)
        out["combined_geometry_fields"] = {
            name: (0.0 if grad is None else float(grad.detach().float().pow(2).sum().sqrt()))
            for name, grad in zip(("xyz", "scale", "rotation", "opacity"), gg)
        }
    return out


def geometry_pipeline_gradient_selftest(device: torch.device) -> dict[str, Any]:
    """§3.3：用非各向同性高斯验证深度/覆盖/F 可微链路，记录四类几何字段梯度。"""
    from types import SimpleNamespace
    N = 3
    xyz0 = torch.tensor([[0.0, 0.0, 2.0], [0.06, -0.04, 2.2], [-0.08, 0.06, 2.4]],
                        device=device, dtype=torch.float32)
    scale0 = torch.tensor([[-2.9, -3.7, -3.3], [-2.8, -3.6, -3.2], [-2.7, -3.5, -3.1]],
                          device=device, dtype=torch.float32)
    q = torch.tensor([0.9, 0.1, 0.2, 0.3], device=device, dtype=torch.float32)
    q = q / q.norm()
    rot0 = q.view(1, 4).repeat(N, 1)
    opa0 = torch.full((N, 1, 1), -0.5, device=device, dtype=torch.float32)
    g = SimpleNamespace(
        xyz=xyz0[None].clone().requires_grad_(True),
        scale=scale0[None].clone().requires_grad_(True),
        rotation=rot0[None].clone().requires_grad_(True),
        opacity=opa0[None].clone().requires_grad_(True),
    )
    c2w = torch.eye(4, device=device)[None]
    intr = torch.tensor([[48.0, 48.0, 32.0, 32.0]], device=device)[None]
    ed, al, metas = a4.rasterize_depth_or_z(g, c2w, intr, 64, 64, 0.01, 100.0, 0, "ray", True)
    gt = torch.full((64, 64), 2.35, device=device)
    tau = torch.full((64, 64), 0.01, device=device)
    loss_depth = F.smooth_l1_loss((ed[0] - gt) / 500.0, torch.zeros_like(gt), beta=0.001)
    loss_cov = torch.relu(0.9 - al[0]).mean()
    gd = (g.xyz[0] - c2w[0, :3, 3][None, :]).norm(dim=-1)
    f_map, _a, _by = a4.visible_front_from_meta(
        metas[0], N, gd, gt, tau, (64, 64), soft=True, return_by_gauss=False,
    )
    loss_f = f_map.mean()
    terms = {"target_depth": loss_depth, "target_coverage": loss_cov, "face_front": loss_f}
    fields = {"xyz": g.xyz, "scale": g.scale, "rotation": g.rotation, "opacity": g.opacity}
    out: dict[str, Any] = {"ed_finite": bool(torch.isfinite(ed).all()),
                           "alpha_finite": bool(torch.isfinite(al).all()), "terms": {}}
    for tname, loss in terms.items():
        norm = a4.grad_norm_autograd(loss, [p for p in fields.values()])
        out["terms"][tname] = {"loss": float(loss.detach()), "field_grad_norm": norm}
    combined = loss_depth + loss_cov + loss_f
    grads = torch.autograd.grad(combined, list(fields.values()), allow_unused=True)
    out["combined_field_grad_norms"] = {
        k: (0.0 if g_ is None else float(g_.detach().float().pow(2).sum().sqrt()))
        for k, g_ in zip(fields, grads)
    }
    return out


def range_open(s: torch.Tensor) -> bool:
    return bool(torch.isfinite(s).all())


def _reference_tokens_from_model(model: nn.Module, batch: dict) -> dict[str, torch.Tensor]:
    inp = {"image": batch["input_image"], "fxfycxcy": batch["input_fxfycxcy"], "c2w": batch["input_c2w"]}
    tgt = {"fxfycxcy": batch["target_fxfycxcy"], "c2w": batch["target_c2w"]}
    with torch.no_grad():
        return a4.reference_forward_tokens(model, inp, tgt)


def preflight_all(model, ref_a4, dataset: A4WindowDataset, cfg, base_state: dict,
                  manifest: dict, manifest_path: Path, cfg_path: Path, init_path: Path,
                  device: torch.device, rank: int, world: int, out: Path) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    src, desc, sample_raw = fixed_sample_for_rank(dataset, rank, load_target_images=(rank == 0))
    batch = collate_a4(sample_raw)
    in_hash = input_tensor_hash(batch)
    # 后续 forward/损失/标定均针对 GPU 模型；先把 CPU batch 搬到当前 rank 设备。
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    initial_buffers = a4.snapshot_buffers(model)
    frozen0 = a4.verify_frozen_state(model, base_state, initial_buffers)
    if not frozen0["ok"]:
        fail(f"preflight 初始冻结验收失败: {frozen0['mismatches'][:2]}")
    neg = a4.detect_frozen_perturbation(model, base_state, initial_buffers)
    if not (neg.get("frozen_param_detected") and neg.get("sh_row_detected")):
        fail(f"冻结反例未被检出: {neg}")
    # 初始可训练参数必须从 E8 EMA 原样初始化（导出 == E8 state）。
    init_t = a4.make_trainable_ema(model)
    exp = a4.export_full_state(base_state, model, ema=init_t)
    if a4.state_sha256(exp) != a4.state_sha256(base_state):
        fail("preflight 初始可训练参数导出与 E8 EMA 不一致")
    # A4 拆分前向 vs 同模型官方 predict_gaussians，逐位一致。
    with torch.no_grad():
        g_a4, _cams, _ = a4.a4_forward(model, {
            "image": batch["input_image"], "fxfycxcy": batch["input_fxfycxcy"], "c2w": batch["input_c2w"]},
            {"fxfycxcy": batch["target_fxfycxcy"], "c2w": batch["target_c2w"]},
            amp=False, train_modes=False)
        g_official = a4.original_full_forward(model, {
            "image": batch["input_image"], "fxfycxcy": batch["input_fxfycxcy"], "c2w": batch["input_c2w"]},
            {"fxfycxcy": batch["target_fxfycxcy"], "c2w": batch["target_c2w"]})
    for k in ("xyz", "feature", "scale", "rotation", "opacity"):
        a4.require_exact(getattr(g_a4, k), getattr(g_official, k), f"preflight live-vs-official {k}")
    # 独立 A4 架构参考模型（从同一 E8 state，相同参数布局）逐位对拍 token 与高斯。
    t_live = _reference_tokens_from_model(model, batch)
    t_ref = _reference_tokens_from_model(ref_a4, batch)
    for k in t_live:
        a4.require_exact(t_live[k], t_ref[k], f"preflight token {k}")
    with torch.no_grad():
        g_ref, _c, _ = a4.a4_forward(ref_a4, {
            "image": batch["input_image"], "fxfycxcy": batch["input_fxfycxcy"], "c2w": batch["input_c2w"]},
            {"fxfycxcy": batch["target_fxfycxcy"], "c2w": batch["target_c2w"]},
            amp=False, train_modes=False)
    for k in ("xyz", "feature", "scale", "rotation", "opacity"):
        a4.require_exact(getattr(g_a4, k), getattr(g_ref, k), f"preflight ref {k}")
    reference_render = None
    if rank == 0:
        reference_render = a4.tensor_sha256(full_reference_render(model, g_a4, batch))
    # 保存每源参考 token（rank 0..4 对应五源，rank 5..7 复用 rank%5 的固定样本）。
    k_idx = rank % len(a4.SOURCES)
    ref_file = out / f"reference_rank_{k_idx}.pt"
    if rank < len(a4.SOURCES):
        payload = {
            "format": "E6-2-A4-ref-v1", "source": src, "descriptor": desc,
            "input_hash": in_hash, "tokens": {k: v.detach().cpu() for k, v in t_ref.items()},
        }
        if rank == 0:
            payload["gaussians"] = {k: getattr(g_ref, k).detach().cpu() for k in ("xyz", "feature", "scale", "rotation", "opacity")}
            if reference_render is not None:
                payload["render_sha256"] = reference_render
        a4.atomic_save(payload, ref_file)
    if rank == 0:
        a4.atomic_save({"format": "E6-2-A4-common-v1", "initial_buffers": initial_buffers,
                        "base_state_sha256": a4.state_sha256(base_state),
                        "manifest_sha256": manifest.get("_sha256"),
                        "trainable": a4.collect_trainable_manifest(model),
                        "frozen0": frozen0, "negative_controls": neg}, out / "reference_common.pt")
    dist.barrier()
    # 释放参考模型，避免标定/反向阶段同时占两份模型显存。
    del ref_a4
    del g_ref, g_a4, g_official
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # 标定：仅 rank 0..4 用各自固定样本；汇总中位数到 rank0。
    cal_row = None
    if rank < len(a4.SOURCES):
        # 固定样本的 batch 张量必须已带 B=1。
        cal_row = a4.calibrate_loss_coefficients(
            model, [batch], dpt_params=[p for p in model.dpt_head.parameters() if p.requires_grad],
        )["rows"][0]
        cal_row["source"] = src
    # rank 0..4 刚跑完标定（5..7 直接到这里），先对齐一次再进对象 allgather。
    if dist.is_initialized():
        dist.barrier()
    rows_all = _gather_obj(cal_row)
    flat_rows = [r for r in rows_all if r is not None]
    calibration = calibration_from_rows(flat_rows) if rank == 0 else None
    calibration = _broadcast_obj(calibration, 0)
    if rank == 0:
        a4.write_json(out / "calibration.json", calibration)
    dist.barrier()
    # 满权重固定批次反向（不 step）与几何字段梯度检查。
    model.zero_grad(set_to_none=True)
    a4.set_a4_train_modes(model, True)
    g, cams, _ = _forward_sample(model, batch, amp=False)
    terms_full = a4.geometry_loss_terms(model, g, cams, batch, coefficients=calibration["coefficients"], step=2000)
    all_params = list(a4.trainable_named_params(model).values())
    diag = _pair_grad_norms(g, terms_full, [p for p in model.dpt_head.parameters() if p.requires_grad]) if rank < 2 else None
    # 总损失反向，先记录本地组梯度，再跨卡平均；G/B/W 无目标也必须参加 allreduce。
    terms_full["total"].backward()
    local_norms = _grad_norms_by_group(model)
    local_sub = _geom_subrow_grad_norms(model)
    local_hashes = _all_param_hash(model)
    _sync_grads(model, world)
    synced_norms = _grad_norms_by_group(model)
    synced_sub = _geom_subrow_grad_norms(model)
    # 所有可训练组都应有信号；新增项组合应对位置/尺度/旋转/透明度均有梯度。
    if any(v <= 0 or not math.isfinite(v) for v in synced_norms.values()):
        fail(f"preflight 训练组梯度异常: {synced_norms}")
    log("🔍 preflight 全权重梯度: " + " ".join(f"{k}={v:.3e}" for k, v in synced_norms.items()))
    if rank < 2:
        fields_diag = (diag or {}).get("combined_geometry_fields", {})
        for k in ("xyz", "scale", "rotation", "opacity"):
            if fields_diag.get(k, 0.0) <= 0.0:
                fail(f"preflight 新增几何项对 {k} 无梯度: {fields_diag}")
    model.zero_grad(set_to_none=True)
    # 单独做一次 1-step 更新验证：同步后权重一致、后段确实变化、冻结不变；不写正式 resume。
    opt = a4.make_optimizer(model)
    ema = a4.make_trainable_ema(model)
    before = {n: p.detach().clone() for n, p in a4.trainable_named_params(model).items()}
    g, cams, _ = _forward_sample(model, batch, amp=False)
    terms_step = a4.geometry_loss_terms(model, g, cams, batch, coefficients=calibration["coefficients"], step=1)
    # step-1 warmup lr=5e-9 时 AdamW 单步更新（≈lr）会被 fp32 舍入吃掉：decoder_ln 是
    # LayerNorm 权重 1.0（ULP 1.19e-7），5e-9 不足 0.05 ULP。诊断步用 peak lr（不写 resume）。
    lr = a4.LR_PEAK_DEFAULT
    _set_lrs(opt, lr)
    terms_step["total"].backward()
    _sync_grads(model, world)
    clip = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True))
    opt.step()
    a4.update_ema(ema, model, a4.EMA_DECAY_DEFAULT)
    upd = _update_stats(before, model)
    log("🔍 preflight 1-step 更新: " + " ".join(f"{k}={v['l2']:.2e}" for k, v in upd.items()))
    if any(v["l2"] <= 0 or not math.isfinite(v["l2"]) for v in upd.values()):
        fail(f"preflight 后段更新量异常: {upd}")
    post_frozen = a4.verify_frozen_state(model, base_state, initial_buffers)
    if not post_frozen["ok"]:
        fail(f"preflight 更新后冻结破坏: {post_frozen['mismatches'][:2]}")
    hashes = _gather_obj(_all_param_hash(model))
    if world > 1 and any(h != hashes[0] for h in hashes):
        fail(f"preflight 多卡更新后权重不一致: {hashes}")
    hashes_ema = _gather_obj(a4.state_sha256({k: v.cpu() for k, v in ema.items()}))
    if world > 1 and any(h != hashes_ema[0] for h in hashes_ema):
        fail("preflight 多卡 EMA 权重不一致")
    result = {
        "rank": rank, "source": src, "scene": sample_raw["scene_name"], "input_hash": in_hash,
        "frozen_initial": frozen0, "negative_controls": neg,
        "step0_geometry_max_abs_vs_ref": {k: 0.0 for k in ("xyz", "feature", "scale", "rotation", "opacity")},
        "token_max_abs_vs_ref": {k: 0.0 for k in t_live},
        "calibration_source_row": cal_row,
        "full_weight_backward": {
            "loss": float(terms_full["total"].detach()),
            "synced_group_grad_norms": synced_norms,
            "geom_subrow_grad_norms": synced_sub,
            "local_group_grad_norms": local_norms,
            "term_gradient_diag": diag,
        },
        "calibration": calibration,
        "preflight_step1": {
            "lr": lr, "clip_norm": clip, "update": upd,
            "synced_group_grad_norms": _grad_norms_by_group(model),
            "post_frozen_ok": post_frozen["ok"],
            "all_param_hash": hashes[0] if world > 1 else _all_param_hash(model),
            "ema_hash": hashes_ema[0] if world > 1 else a4.state_sha256({k: v.cpu() for k, v in ema.items()}),
        },
    }
    return result


# ---------------------------------------------------------------------------
# 质量基线（固定验证窗；画质是几何训练副产物，不参与 A4 loss）
# ---------------------------------------------------------------------------


def load_quality_batch(manifest: dict, cfg, repo: Path, device: torch.device):
    _ensure_imports(repo)
    for src in ("hypersim", "ue"):
        ent = manifest["sources"].get(src, {})
        lp = ent.get("val_list") or ent.get("dev_list") or ent.get("test_list")
        if not lp:
            continue
        rows = a4.read_list(lp)
        if not rows:
            continue
        rng = np.random.default_rng(a4.TRAIN_SEED + 4242)
        try:
            s = load_window_sample(rows[0], src, cfg, rng, num_inputs=10, num_targets=10,
                                   load_target_images=True, load_regions=False, eval_mode=True)
            b = collate_a4(s)
            for k, v in list(b.items()):
                if torch.is_tensor(v):
                    b[k] = v.to(device)
            return b, src
        except Exception as exc:
            log(f"⚠️ quality 场景不可用 {src}/{rows[0]}: {type(exc).__name__}: {exc}")
    return None, None


def _psnr_group(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = (pred.clamp(0.0, 1.0) - gt.clamp(0.0, 1.0)).square().mean()
    return float(-10.0 * torch.log10(mse.clamp_min(torch.tensor(1e-12, device=mse.device))))


def _psnr_viewavg(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = (pred.clamp(0.0, 1.0) - gt.clamp(0.0, 1.0)).square().mean(dim=(-3, -2, -1))
    return float((-10.0 * mse.clamp_min(1e-12).log10()).mean())


@torch.no_grad()
def quality_eval(model, qbatch: dict, step: int, out: Path, save_png: bool = False) -> dict:
    a4.set_a4_train_modes(model, False)
    inp = {"image": qbatch["input_image"], "fxfycxcy": qbatch["input_fxfycxcy"], "c2w": qbatch["input_c2w"]}
    tgt = {"fxfycxcy": qbatch["target_fxfycxcy"], "c2w": qbatch["target_c2w"]}
    g, _cams, _ = a4.a4_forward(model, inp, tgt, amp=False, train_modes=False)
    h, w = int(model.height), int(model.width)
    r_in = model._render_target_views(g, qbatch["input_c2w"], qbatch["input_fxfycxcy"], w, h)
    r_out = model._render_target_views(g, qbatch["target_c2w"], qbatch["target_fxfycxcy"], w, h)
    rec = {
        "step": int(step),
        "self_psnr": _psnr_viewavg(r_in, qbatch["input_image"]),
        "heldout_psnr": _psnr_viewavg(r_out, qbatch["target_image"]),
        "self_psnr_group": _psnr_group(r_in, qbatch["input_image"]),
        "heldout_psnr_group": _psnr_group(r_out, qbatch["target_image"]),
        "self_mse": float((r_in.clamp(0, 1) - qbatch["input_image"]).square().mean()),
        "heldout_mse": float((r_out.clamp(0, 1) - qbatch["target_image"]).square().mean()),
        "n_input": int(qbatch["input_image"].shape[1]),
        "n_target": int(qbatch["target_image"].shape[1]),
    }
    if save_png:
        try:
            from PIL import Image
            gt = qbatch["target_image"][0, 0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            pr = r_out[0, 0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            er = np.clip(np.abs(pr - gt) * 5.0, 0.0, 1.0)
            canvas = np.concatenate([gt, pr, er], axis=1)
            p = out / "figures" / f"quality_step_{step:05d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.round(canvas * 255.0).astype(np.uint8)).save(p)
            rec["figure"] = str(p)
        except Exception as exc:
            rec["figure_error"] = f"{type(exc).__name__}: {exc}"
    return rec


# ---------------------------------------------------------------------------
# Checkpoint / resume / 训练步
# ---------------------------------------------------------------------------


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    return obj


def save_checkpoint(out: Path, step: int, base_state: dict, model, ema: dict,
                    optimizer, spec: dict, trainable: dict, calibration: dict,
                    frozen_report: dict, source_summary: dict, save_resume_flag: bool = True) -> None:
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    ema_full = a4.export_full_state(base_state, model, ema=ema)
    cur_full = a4.export_full_state(base_state, model, ema=None)
    ck = {
        "format": "E6-2-A4-v1", "step": int(step), "fwdbwd_pass_step": int(step),
        "param_update_step": int(step), "ema": ema_full, "model": cur_full,
        "trainable": trainable, "spec": spec,
        "calibration": {k: v for k, v in calibration.items() if k != "rows"},
        "frozen": frozen_report, "source_summary": source_summary,
    }
    a4.atomic_save(ck, out / f"ckpt_{step:016d}.pt")
    if save_resume_flag:
        payload = {
            "format": "E6-2-A4-resume-v1", "step": int(step), "spec": spec,
            "current": {k: v.detach().cpu() for k, v in a4.trainable_named_params(model).items()},
            "ema": a4.ema_to_cpu(ema), "opt": _to_cpu(optimizer.state_dict()),
            "rng": {"torch": torch.get_rng_state().cpu(), "numpy": np.random.get_state(),
                    "python": random.getstate()},
        }
        if torch.cuda.is_available():
            payload["rng"]["cuda"] = torch.cuda.get_rng_state().cpu()
        a4.atomic_save(payload, out / "resume.pt")
    log(f"✅ checkpoint step={step} -> {out / f'ckpt_{step:016d}.pt'}")


def load_resume(out: Path, model, ema: dict, optimizer, spec: dict,
                device: torch.device) -> tuple[int, dict]:
    path = out / "resume.pt"
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    if state.get("format") != "E6-2-A4-resume-v1" or state.get("spec") != spec:
        fail("resume.pt format/spec 不一致，拒绝续跑")
    a4.load_trainable_state(model, state["current"], device)
    with torch.no_grad():
        for k in ema:
            ema[k].copy_(state["ema"][k].to(device))
    # AdamW puts moments with their parameters, but keeps non-capturable
    # step counters on CPU. Let PyTorch restore its own per-field placement.
    optimizer.load_state_dict(state["opt"])
    rng = state.get("rng") or {}
    try:
        if "torch" in rng:
            torch.set_rng_state(rng["torch"].cpu())
        if "numpy" in rng:
            np.random.set_state(rng["numpy"])
        if "python" in rng:
            random.setstate(rng["python"])
        if "cuda" in rng and torch.cuda.is_available():
            torch.cuda.set_rng_state(rng["cuda"].cpu())
    except Exception as exc:
        log(f"⚠️ resume RNG 恢复跳过: {exc}")
    return int(state["step"]), state


def source_counts_tensor(batch: dict, device: torch.device) -> torch.Tensor:
    src = batch["source"][0] if isinstance(batch.get("source"), (list, tuple)) else batch.get("source")
    out = torch.zeros(len(a4.SOURCES), dtype=torch.float32, device=device)
    if str(src) in a4.SOURCES:
        out[a4.SOURCES.index(str(src))] = 1.0
    return out


def train_one_step(model, opt, ema: dict, batch: dict, step: int, schedule_steps: int,
                   calibration: dict, cfg, world: int, capture_update: bool = False,
                   *, probe_grads=None, backward_only=False) -> dict:
    t0 = time.monotonic()
    factor = a4.lr_factor(step, schedule_steps)
    lr = a4.LR_PEAK_DEFAULT * factor
    if not backward_only:
        _set_lrs(opt, lr)
    opt.zero_grad(set_to_none=True)
    before = {n: p.detach().clone() for n, p in a4.trainable_named_params(model).items()} if capture_update else None
    amp = _amp_enabled(cfg)
    g, cams, _ = _forward_sample(model, batch, amp=amp)
    terms = a4.geometry_loss_terms(model, g, cams, batch, coefficients=calibration["coefficients"], step=step)
    at = batch.get("attempts")
    if torch.is_tensor(at):
        terms["stats"]["attempts"] = int(at.reshape(-1)[0].item())
    elif isinstance(at, (list, tuple)):
        terms["stats"]["attempts"] = int(at[0])
    loss = terms["total"]
    if not torch.isfinite(loss):
        fail(f"step={step} loss 非有限: {float(loss.detach())}")
    loss.backward()
    local_norms = _grad_norms_by_group(model)
    _sync_grads(model, world)
    synced_norms = _grad_norms_by_group(model)
    synced_sub = _geom_subrow_grad_norms(model)
    params = list(a4.trainable_named_params(model).values())
    clip = float(torch.nn.utils.clip_grad_norm_(params, float(cfg.training.get("grad_clip_norm", 1.0)),
                                                error_if_nonfinite=True))
    if probe_grads is not None:
        # Post-allreduce, post-clip: exactly what AdamW receives.
        probe_grads.update({k: p.grad.detach().to("cpu", copy=True)
                            for k, p in a4.trainable_named_params(model).items()})
    if not backward_only:
        opt.step()
        a4.update_ema(ema, model, a4.EMA_DECAY_DEFAULT)
    upd = _update_stats(before, model) if before is not None else None
    opt.zero_grad(set_to_none=True)
    dt = time.monotonic() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    peak_res = torch.cuda.max_memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    return {
        "step": int(step), "lr": float(lr), "factor": float(factor), "loss": float(loss.detach()),
        "raw": {k: float(v.detach()) for k, v in terms["raw"].items()},
        "stats": terms["stats"], "local_group_grad_norms": local_norms,
        "synced_group_grad_norms": synced_norms, "geom_subrow_grad_norms": synced_sub,
        "clip_norm": clip, "update": upd, "step_s": float(dt),
        "peak_allocated_gib": float(peak_alloc), "peak_reserved_gib": float(peak_res),
        "source_counts": source_counts_tensor(batch, next(model.parameters()).device).detach().cpu().tolist(),
    }


def _opt_state_hash(opt: torch.optim.Optimizer) -> str:
    flat = {}
    for gi, g in enumerate(opt.param_groups):
        for pi, p in enumerate(g["params"]):
            st = opt.state.get(p, {})
            for k, v in st.items():
                if torch.is_tensor(v):
                    flat[f"g{gi}.p{pi}.{k}"] = v.detach().cpu()
                else:
                    flat[f"g{gi}.p{pi}.{k}"] = torch.tensor(float(v))
    return a4.state_sha256(flat)


def _continuation_start(model, opt, ema, batch):
    steps = [s["step"] for s in opt.state.values()]
    return {
        "parameters": _all_param_hash(model), "ema": a4.state_sha256(ema),
        "adam": _opt_state_hash(opt), "lrs": [float(g["lr"]) for g in opt.param_groups],
        "step_count": len(steps), "steps": sorted({int(x) for x in steps}),
        "step_devices": sorted({x.device.type for x in steps}),
        "batch": a4.state_sha256({k: v for k, v in batch.items() if torch.is_tensor(v)}),
    }


def _seed_probe(step, rank):
    seed = step * 1000 + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def _grad_difference(ref, actual):
    if ref.keys() != actual.keys():
        fail("续跑梯度参数集合不同")
    worst, max_abs, err2, ref2, changed = None, 0.0, 0.0, 0.0, 0
    for k, r in ref.items():
        if actual[k].shape != r.shape or actual[k].dtype != r.dtype:
            fail(f"续跑梯度形状或 dtype 变化 {k}")
        delta = (actual[k] - r).float()
        peak = float(delta.abs().max())
        if not math.isfinite(peak):
            fail(f"续跑梯度差非有限 {k}")
        if peak > max_abs:
            worst, max_abs = k, peak
        changed += int(torch.count_nonzero(delta))
        err2 += float(delta.square().sum(dtype=torch.float64))
        ref2 += float(r.float().square().sum(dtype=torch.float64))
    return dict(max_abs=max_abs, worst=worst, changed=changed,
                relative_l2=math.sqrt(err2 / max(ref2, 1e-30)))


def _replay_adam(model, opt, ema, gradients, lr):
    """Diagnostic only: isolate AdamW and EMA from the independent backward."""
    named = a4.trainable_named_params(model)
    if named.keys() != gradients.keys():
        fail("AdamW 对照梯度键不匹配")
    _set_lrs(opt, lr)
    for k, p in named.items():
        p.grad = gradients[k].to(p.device, copy=True)
    opt.step()
    a4.update_ema(ema, model, a4.EMA_DECAY_DEFAULT)
    opt.zero_grad(set_to_none=True)
    return {"param": _all_param_hash(model), "ema": a4.state_sha256(ema), "adam": _opt_state_hash(opt)}


def _gather_check_summary(model, base_state, common, dataset, ref_payload, fixed_batch, rank, world,
                          step: int, device: torch.device) -> dict:
    fr = a4.verify_frozen_state(model, base_state, common["initial_buffers"])
    if not fr["ok"]:
        fail(f"step={step} 冻结验收失败: {fr['mismatches'][:3]}")
    # 固定源的 S1/S2 token 严格对拍。
    fb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in fixed_batch.items()}
    live_t = _reference_tokens_from_model(model, fb)
    max_tok = 0.0
    for k, want in ref_payload["tokens"].items():
        if tuple(live_t[k].shape) != tuple(want.shape):
            fail(f"step={step} token {k} 形状变化")
        d = a4._max_abs(live_t[k], want)
        max_tok = max(max_tok, float(d if d is not None else float("inf")))
    if max_tok != 0.0:
        fail(f"step={step} S1/S2 token 非零差 max_abs={max_tok}")
    return {
        "step": step, "rank": rank, "source": ref_payload["source"],
        "input_hash": ref_payload["input_hash"],
        "frozen_ok": True, "frozen_param_count": fr["frozen_param_count"],
        "buffer_count": fr["buffer_count"], "nonpersistent_buffer_names": fr["nonpersistent_buffer_names"],
        "sh_row_count": fr["sh_row_count"], "sh_max_abs": fr["sh_max_abs"],
        "token_max_abs": max_tok,
    }


def _collect_global_step_stats(stats: dict, device: torch.device, world: int) -> dict:
    st = stats["stats"]
    vals = torch.tensor([
        stats["loss"], stats["raw"]["input_distance"], stats["raw"]["target_depth"],
        stats["raw"]["target_coverage"], stats["raw"]["face_front"],
        st.get("n_input_valid", 0), st.get("n_input_face", 0),
        st.get("n_target_valid", 0), st.get("n_target_face", 0), st.get("n_front_pix", 0),
        st.get("attempts", 1), stats["step_s"],
    ], dtype=torch.float32, device=device)
    if dist.is_initialized():
        dist.all_reduce(vals, op=dist.ReduceOp.SUM)
    vals = vals.cpu().tolist()
    out = dict(stats)
    out["global_mean"] = {
        "loss": vals[0] / world,
        "input_distance": vals[1] / world,
        "target_depth": vals[2] / world,
        "target_coverage": vals[3] / world,
        "face_front": vals[4] / world,
        "n_input_valid": vals[5],
        "n_input_face": vals[6],
        "n_target_valid": vals[7],
        "n_target_face": vals[8],
        "n_front_pix": vals[9],
        "mean_attempts": vals[10] / world,
        "mean_step_s": vals[11] / world,
        "max_step_s": float(stats["step_s"]),
    }
    return out


def run_train_loop(model, dataset: A4WindowDataset, cfg, manifest: dict, manifest_path: Path,
                   cfg_path: Path, init_path: Path, base_state: dict, out: Path,
                   device: torch.device, rank: int, world: int, schedule_steps: int,
                   stop_steps: int, calibration: dict, spec: dict, trainable: dict,
                   repo: Path, workers: int | None = None) -> None:
    common = torch.load(str(out / "reference_common.pt"), map_location="cpu", weights_only=False)
    k_idx = rank % len(a4.SOURCES)
    ref_payload = torch.load(str(out / f"reference_rank_{k_idx}.pt"), map_location="cpu", weights_only=False)
    fixed_desc = ref_payload["descriptor"]
    fixed_sample = dataset.load_descriptor(fixed_desc, load_target_images=False, eval_mode=True)
    fixed_batch = collate_a4(fixed_sample)
    if input_tensor_hash(fixed_batch) != ref_payload["input_hash"]:
        fail(f"固定参考输入散列不一致 source={ref_payload['source']}")
    fr0 = _gather_check_summary(model, base_state, common, dataset, ref_payload, fixed_batch, rank, world, 0, device)
    # step0 全量几何/feature/渲染复现（有 gaussians 参考的 rank 0 source）。
    if "gaussians" in ref_payload:
        fb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in fixed_batch.items()}
        with torch.no_grad():
            g0, _c, _ = _forward_sample(model, fb, amp=False)
        for k, want in ref_payload["gaussians"].items():
            a4.require_exact(getattr(g0, k).detach().cpu(), want, f"step0 reference gaussians.{k}")
        if "render_sha256" in ref_payload:
            with torch.no_grad():
                rr = full_reference_render(model, g0, fb)
            if a4.tensor_sha256(rr) != ref_payload["render_sha256"]:
                fail("step0 固定验证渲染散列不一致")
        fr0["gaussians_max_abs"] = 0.0
        fr0["render_sha256_equal"] = True
    all_fr0 = _gather_obj(fr0)
    if rank == 0:
        a4.append_jsonl(out / "frozen_checks.jsonl", {"step": 0, "all_ranks_ok": True,
                                                       "ranks": all_fr0, "sh_max_abs": 0.0,
                                                       "token_max_abs": 0.0})
    opt = a4.make_optimizer(model)
    ema = a4.make_trainable_ema(model)
    step = 0
    if (out / "resume.pt").is_file():
        step, _rs = load_resume(out, model, ema, opt, spec, device)
        if rank == 0:
            log(f"♻️ A4 resume step={step}")
        resumed_summary = _gather_check_summary(model, base_state, common, dataset, ref_payload,
                                                fixed_batch, rank, world, step, device)
        all_resumed = _gather_obj(resumed_summary)
        if rank == 0:
            a4.append_jsonl(out / "frozen_checks.jsonl", {
                "step": step, "resume_check": True,
                "all_ranks_ok": all(x["frozen_ok"] and x["token_max_abs"] == 0 for x in all_resumed),
                "ranks": all_resumed, "sh_max_abs": 0.0, "token_max_abs": 0.0,
            })
    # 保存 step0 的 EMA/raw checkpoint（已存在则跳过）
    ck0 = out / "ckpt_0000000000000000.pt"
    if rank == 0 and not ck0.is_file():
        fr = a4.verify_frozen_state(model, base_state, common["initial_buffers"])
        save_checkpoint(out, 0, base_state, model, ema, opt, spec, trainable, calibration,
                        fr, {"counts": {s: 0 for s in a4.SOURCES}}, save_resume_flag=False)
    dist.barrier()
    if step == 0:
        # 初始步 resume 也写一份，方便短测 0→1 恢复对拍。
        if rank == 0:
            a4.atomic_save({"format": "E6-2-A4-resume-v1", "step": 0, "spec": spec,
                            "current": {k: v.detach().cpu() for k, v in a4.trainable_named_params(model).items()},
                            "ema": a4.ema_to_cpu(ema), "opt": _to_cpu(opt.state_dict())}, out / "resume.pt")
        dist.barrier()
    # 固定 quality 窗只由 rank0 加载；不参与 loss。
    qbatch = None
    if rank == 0:
        qbatch, qsrc = load_quality_batch(manifest, cfg, repo, device)
        if qbatch is not None:
            a4.write_json(out / "quality_source.json", {"source": qsrc})
    # 固定检查时点与保存时点。
    if stop_steps == 200:
        check_steps = {1, 100, 200}
        quality_steps = {1, 100, 200}
        ckpt_steps = {200}
        resume_steps = {1, 100, 200}
    else:
        ckpt_steps = {s for s in range(2000, stop_steps + 1, 2000)} | {5000, stop_steps}
        check_steps = {1} | ckpt_steps
        quality_steps = {1, 2000, 5000, 6000, 8000, 10000, 20000, 40000, 60000} & (ckpt_steps | {1})
        resume_steps = {1} | ckpt_steps
    # step0 质量记录（rank0）。
    if rank == 0 and qbatch is not None and step == 0:
        q = quality_eval(model, qbatch, 0, out, save_png=True)
        a4.append_jsonl(out / "quality.jsonl", q)
        log(f"🖼️ A4 quality step=0 self={q['self_psnr']:.3f} heldout={q['heldout_psnr']:.3f}")
    dist.barrier()
    if step < stop_steps:
        loader = _make_loader(dataset, cfg, world, rank, step, stop_steps, workers=workers)
        # 记录本 rank 的所有日志到单独文件，rank0 汇总到 train_log.jsonl。
        started = time.monotonic()
        step_times = []
        source_totals = {s: 0 for s in a4.SOURCES}
        for batch in loader:
            step += 1
            capture = step in check_steps or step in resume_steps or step in ckpt_steps
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            t0 = time.monotonic()
            st = train_one_step(model, opt, ema, batch, step, schedule_steps, calibration, cfg, world,
                                capture_update=capture)
            global_st = _collect_global_step_stats(st, device, world)
            global_st["s"] = int(step)
            if step > 1:
                step_times.append(time.monotonic() - t0)
            src = str(global_st["stats"].get("source", ""))
            src_vec = source_counts_tensor(batch, device)
            if dist.is_initialized():
                dist.all_reduce(src_vec, op=dist.ReduceOp.SUM)
            counts = [int(x) for x in src_vec.cpu().tolist()]
            if rank == 0:
                for i, name in enumerate(a4.SOURCES):
                    source_totals[name] += counts[i]
                a4.append_jsonl(out / "train_log.jsonl", {
                    "step": step, "lr": st["lr"], "loss": global_st["global_mean"]["loss"],
                    "raw": {k: global_st["global_mean"][k] for k in ("input_distance", "target_depth", "target_coverage", "face_front")},
                    "source_counts": {name: counts[i] for i, name in enumerate(a4.SOURCES)},
                    "mean_step_s": global_st["global_mean"]["mean_step_s"],
                    "group_grad_norms": st["synced_group_grad_norms"],
                    "geom_subrow_grad_norms": st["geom_subrow_grad_norms"],
                    "update": st.get("update"),
                    "peak_allocated_gib": st["peak_allocated_gib"], "peak_reserved_gib": st["peak_reserved_gib"],
                })
                if step % 20 == 0 or step in check_steps or step == 1:
                    gm = global_st["global_mean"]
                    log(f"step={step}/{stop_steps} loss={gm['loss']:.5f} in={gm['input_distance']:.4g} "
                        f"dep={gm['target_depth']:.4g} cov={gm['target_coverage']:.4g} "
                        f"F={gm['face_front']:.4g} lr={st['lr']:.3g} s/step={gm['mean_step_s']:.3f}")
            # 每个固定检查点：共同冻结检查 + 固定源 token 逐位对拍。
            if step in check_steps:
                summary = _gather_check_summary(model, base_state, common, dataset, ref_payload,
                                                fixed_batch, rank, world, step, device)
                all_summary = _gather_obj(summary)
                if rank == 0:
                    a4.append_jsonl(out / "frozen_checks.jsonl", {
                        "step": step, "all_ranks_ok": all(x["frozen_ok"] and x["token_max_abs"] == 0 for x in all_summary),
                        "ranks": all_summary, "sh_max_abs": 0.0, "token_max_abs": 0.0,
                    })
                # 权重一致性（步 1 / 100 / 200 及每 2000 步）。
                if step in (1, 100, 200) or step % 2000 == 0:
                    hh = _gather_obj(_all_param_hash(model))
                    if any(h != hh[0] for h in hh):
                        fail(f"step={step} 多卡权重不一致")
                    if rank == 0:
                        a4.append_jsonl(out / "sync_checks.jsonl", {
                            "step": step, "param_hash": hh[0], "all_equal": True,
                            "group_grad_norms": st["synced_group_grad_norms"],
                            "update": st.get("update"),
                        })
                # 质量副产（仅 rank0；不参与训练选择）。
                if rank == 0 and qbatch is not None and step in quality_steps:
                    q = quality_eval(model, qbatch, step, out, save_png=(step in (1, 100, 200, 2000, 5000, 40000, 60000)))
                    a4.append_jsonl(out / "quality.jsonl", q)
                    log(f"🖼️ A4 quality step={step} self={q['self_psnr']:.3f} heldout={q['heldout_psnr']:.3f}")
                # 恢复训练后立即重新验证一次（resume 时 step 已在前面做过一次 step0 检查，后续保存点检查在下方）。
                dist.barrier()
            # 保存 checkpoint / resume（只在指定步；rank0 写）。
            if step in ckpt_steps or step == stop_steps:
                fr = a4.verify_frozen_state(model, base_state, common["initial_buffers"])
                if not fr["ok"]:
                    fail(f"step={step} 保存前冻结验收失败")
                src_summary = {"counts": dict(source_totals) if rank == 0 else {},
                               "steps": step}
                save_checkpoint(out, step, base_state, model, ema, opt, spec, trainable,
                                calibration, fr, src_summary, save_resume_flag=True)
                dist.barrier()
            elif step in resume_steps:
                if rank == 0:
                    payload = {
                        "format": "E6-2-A4-resume-v1", "step": int(step), "spec": spec,
                        "current": {k: v.detach().cpu() for k, v in a4.trainable_named_params(model).items()},
                        "ema": a4.ema_to_cpu(ema), "opt": _to_cpu(opt.state_dict()),
                        "rng": {"torch": torch.get_rng_state().cpu(), "numpy": np.random.get_state(),
                                "python": random.getstate()},
                    }
                    if torch.cuda.is_available():
                        payload["rng"]["cuda"] = torch.cuda.get_rng_state().cpu()
                    a4.atomic_save(payload, out / "resume.pt")
                dist.barrier()
            if step == stop_steps:
                break
        # timing 与五源计数汇总（rank0）。
        if rank == 0:
            elapsed = time.monotonic() - started
            mean_s = float(np.mean(step_times)) if step_times else float("nan")
            timing = {
                "format": "E6-2-A4-timing-v1", "steps_done": int(step - 0),
                "elapsed_s": elapsed, "mean_step_s_after_step1": mean_s,
                "steps_per_s": (1.0 / mean_s) if mean_s and math.isfinite(mean_s) else None,
                "estimated_60k_hours_from_mean": (60000 * mean_s / 3600.0) if mean_s and math.isfinite(mean_s) else None,
                "peak_allocated_gib": float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0,
                "peak_reserved_gib": float(torch.cuda.max_memory_reserved() / (1024 ** 3)) if torch.cuda.is_available() else 0.0,
                "source_counts": dict(source_totals),
                "source_ratios": {s: source_totals[s] / max(1, sum(source_totals.values())) for s in a4.SOURCES},
            }
            a4.write_json(out / "timing.json", timing)
            a4.write_json(out / "source_summary.json", {"counts": source_totals, "total": sum(source_totals.values())})
    if step < stop_steps:
        fail(f"训练循环提前结束: step={step} < stop={stop_steps}")
    dist.barrier()
    # 短测 200 之后的独立恢复对拍：先确保 step200 的 resume 已保存，再做一次 step201 probe（不覆盖 ckpt/resume）。
    if stop_steps == 200 and step == 200 and not (out / "continuation_expectation.json").is_file():
        # 所有 rank 都必须用同一批 descriptors；按 world 列出。
        descs = [dataset.descriptor_for(201, r, world) for r in range(world)]
        local_desc = descs[rank]
        probe_sample = dataset.load_descriptor(local_desc, load_target_images=False, eval_mode=False)
        probe_batch = collate_a4(probe_sample)
        probe_batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in probe_batch.items()}
        starts = _gather_obj(_continuation_start(model, opt, ema, probe_batch))
        grads = {} if rank == 0 else None
        _seed_probe(201, rank)
        probe = train_one_step(model, opt, ema, probe_batch, 201, schedule_steps, calibration, cfg, world,
                               capture_update=True, probe_grads=grads)
        losses = _gather_obj({"loss": probe["loss"], "raw": probe["raw"]})
        hashes = _gather_obj(_all_param_hash(model))
        ema_hashes = _gather_obj(a4.state_sha256({k: v.detach().cpu() for k, v in ema.items()}))
        opt_hash = _opt_state_hash(opt)
        if rank == 0:
            a4.atomic_save(grads, out / "continuation_gradients.pt")
            a4.write_json(out / "continuation_expectation.json", {
                "format": "E6-2-A4-continuation-v1", "from_step": 200, "to_step": 201,
                "starts": starts, "losses": losses, "gradient_hash": a4.state_sha256(grads),
                "world": world, "descriptors": descs, "lr": probe["lr"],
                "param_hash": hashes[0] if hashes else _all_param_hash(model),
                "param_hashes_ranks": hashes, "ema_hash_ranks": ema_hashes,
                "opt_state_hash": opt_hash, "group_grad_norms": probe["synced_group_grad_norms"],
                "update": probe.get("update"), "after_step": 201,
            })
        dist.barrier()
        if rank == 0:
            log("✅ 短测完成：200→201 固定批次恢复期望已保存（未覆盖 step200 权重）")


# ---------------------------------------------------------------------------
# 独立重载 / 200→201 恢复验收
# ---------------------------------------------------------------------------


def _exported_state_check(state: dict[str, torch.Tensor], base_state: dict[str, torch.Tensor],
                          trainable: dict, label: str) -> dict[str, Any]:
    if set(state) != set(base_state):
        fail(f"{label} 完整 state 键集合与 E8 不一致")
    special = set()
    for n in trainable.get("trainable_names", []):
        if a4._is_geom_param_name(n):
            continue
        special.add(n)
    bad = []
    for k, v in base_state.items():
        if k == "gaussian_decoder.1.weight" or k in special:
            continue
        got = state[k]
        if tuple(got.shape) != tuple(v.shape) or got.dtype != v.dtype or not torch.equal(got.cpu(), v.cpu()):
            bad.append({"key": k, "max_abs": a4._max_abs(got.cpu(), v.cpu())})
    w = state["gaussian_decoder.1.weight"].float()
    wb = base_state["gaussian_decoder.1.weight"].float()
    ids = a4.sh_row_ids(w.shape[0], device="cpu")
    sh_diff = a4._max_abs(w.index_select(0, ids), wb.index_select(0, ids)) or 0.0
    if sh_diff != 0.0:
        bad.append({"key": "gaussian_decoder.1.weight[SH rows]", "max_abs": sh_diff})
    geom_ids = a4.geom_row_ids(w.shape[0], device="cpu")
    geom_diff = a4._max_abs(w.index_select(0, geom_ids), wb.index_select(0, geom_ids)) or 0.0
    return {"ok": len(bad) == 0, "mismatch": bad[:10], "sh_max_abs": sh_diff,
            "geom_max_abs_vs_e8": geom_diff}


def _load_state_strict_original(Model, cfg, state: dict, device: torch.device) -> dict:
    m = Model(cfg)
    info = a4.load_state_compatible(m, state, "A4 checkpoint state")
    m.to(device)
    m.eval()
    return {"missing": list(info["missing"]), "unexpected": list(info["unexpected"]),
            "n_keys": len(state), "device": str(device)}


def verify_cmd(repo: Path, init_path: Path, cfg_path: Path, manifest_path: Path,
               out: Path, step: int, schedule_steps: int, stop_steps: int,
               calibration: dict, spec: dict, device: torch.device, rank: int, world: int) -> dict:
    manifest = load_manifest(manifest_path)
    cfg = load_config(cfg_path, manifest, repo)
    dataset = A4WindowDataset(manifest, cfg, repo)
    base_state = load_e8_state(init_path)
    ckpath = out / f"ckpt_{step:016d}.pt"
    if not ckpath.is_file():
        fail(f"缺 checkpoint: {ckpath}")
    ck = torch.load(str(ckpath), map_location="cpu", weights_only=False)
    if ck.get("format") != "E6-2-A4-v1" or int(ck.get("step", -1)) != int(step):
        fail(f"checkpoint format/step 不支持: {ck.get('format')} step={ck.get('step')}")
    if ck.get("spec") != spec:
        fail("checkpoint spec 与当前 init/config/manifest/calibration 不一致")
    Model = _model_class(repo)
    report: dict[str, Any] = {"format": "E6-2-A4-reload-v1", "step": int(step), "rank": int(rank), "world": int(world)}
    # 1) 原模型 strict 加载：EMA 与 raw 都独立测试。
    report["external_load"] = {
        "ema": _load_state_strict_original(Model, cfg, ck["ema"], device),
        "raw": _load_state_strict_original(Model, cfg, ck["model"], device),
    }
    # 2) 冻结参数/非持久 buffer/SH 行核验（对 base_state 与 preflight common）。
    common = torch.load(str(out / "reference_common.pt"), map_location="cpu", weights_only=False)
    if ck.get("trainable") != common.get("trainable"):
        fail("checkpoint trainable 清单与 preflight 不一致")
    report["ema_export"] = _exported_state_check(ck["ema"], base_state, ck["trainable"], "ema")
    report["raw_export"] = _exported_state_check(ck["model"], base_state, ck["trainable"], "raw")
    if not report["ema_export"]["ok"] or not report["raw_export"]["ok"]:
        fail(f"checkpoint 冻结/ SH 验收失败: {report['ema_export']} {report['raw_export']}")
    if int(ck["trainable"].get("total", -1)) != A4_EXPECTED_TRAINABLE_REAL:
        fail(f"checkpoint trainable.total={ck['trainable'].get('total')} != {A4_EXPECTED_TRAINABLE_REAL}")
    # 3) 新进程/新对象加载 EMA/raw 为 A4 模型，核 S1/S2 tokens 与 E8 参考逐位一致。
    k_idx = rank % len(a4.SOURCES)
    ref_payload = torch.load(str(out / f"reference_rank_{k_idx}.pt"), map_location="cpu", weights_only=False)
    fixed_desc = ref_payload["descriptor"]
    fixed_sample = dataset.load_descriptor(fixed_desc, load_target_images=False, eval_mode=True)
    fixed_batch = collate_a4(fixed_sample)
    if input_tensor_hash(fixed_batch) != ref_payload["input_hash"]:
        fail("verify 固定参考输入散列不一致")
    fb_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in fixed_batch.items()}
    for label, state in (("ema", ck["ema"]), ("raw", ck["model"])):
        m, _rows = a4.build_model_from_export(Model, cfg, state, base_state, device)
        fr = a4.verify_frozen_state(m, base_state, common["initial_buffers"])
        if not fr["ok"]:
            fail(f"verify {label} 冻结失败: {fr['mismatches'][:2]}")
        with torch.no_grad():
            toks = _reference_tokens_from_model(m, fb_dev)
        mx = 0.0
        for k, want in ref_payload["tokens"].items():
            mx = max(mx, float(a4._max_abs(toks[k], want) or 0.0))
        if mx != 0.0:
            fail(f"verify {label} S1/S2 token 非零差 {mx}")
        report[f"{label}_a4_frozen"] = fr
        report[f"{label}_tokens_max_abs"] = mx
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # raw 与 EMA 的几何差异（step>0 必须非零；step0 必须为 0）。
    wm = ck["model"]["gaussian_decoder.1.weight"].float()
    we = ck["ema"]["gaussian_decoder.1.weight"].float()
    gm = a4.geom_row_ids(wm.shape[0], device="cpu")
    geom_ema_raw = a4._max_abs(wm.index_select(0, gm), we.index_select(0, gm)) or 0.0
    if step > 0 and geom_ema_raw <= 0:
        fail("step>0 的 raw 与 EMA 几何权重完全相同，未发生有效更新")
    if step == 0 and geom_ema_raw != 0:
        fail("step0 raw 与 EMA 几何权重不同")
    report["raw_vs_ema_geom_max_abs"] = geom_ema_raw
    # 4) resume 恢复与 200→201（若 expectation 存在）。
    rp = out / "resume.pt"
    if rp.is_file():
        live, _ = a4.build_model_from_state(Model, cfg, base_state, device)
        ema = a4.make_trainable_ema(live)
        opt = a4.make_optimizer(live)
        restored_step, rs = load_resume(out, live, ema, opt, spec, device)
        if restored_step != step:
            fail("resume.pt step 与 verify 目标不一致")
        del rs
        for key, weights in (("model", None), ("ema", ema)):
            full = a4.export_full_state(base_state, live, ema=weights)
            if a4.state_sha256(full) != a4.state_sha256(ck[key]):
                fail(f"resume 与 ckpt {key} 不一致")
            del full
        report["resume_loaded"] = True
        exp_path = out / "continuation_expectation.json"
        if exp_path.is_file() and step < schedule_steps:
            exp = json.loads(exp_path.read_text(encoding="utf-8"))
            if int(exp.get("from_step", -1)) != step or int(exp.get("to_step", -1)) != step + 1:
                fail("continuation_expectation step 不匹配")
            if exp["world"] != world or len(exp["descriptors"]) != world:
                fail("continuation_expectation 卡数不匹配")
            desc = exp["descriptors"][rank]
            ps = dataset.load_descriptor(desc, load_target_images=False, eval_mode=False)
            pb = collate_a4(ps)
            pb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in pb.items()}
            to_step = int(exp["to_step"])
            starts = _gather_obj(_continuation_start(live, opt, ema, pb))
            diagnostic = {"online_start": exp["starts"], "restored_start": starts,
                          "online_losses": exp["losses"], "step": to_step}
            diag_path = out / "continuation_diagnostics.json"
            if rank == 0:
                a4.write_json(diag_path, diagnostic)
            if dist.is_initialized():
                dist.barrier()
            if starts != exp["starts"] or any(
                    s["steps"] != [step] or s["step_count"] != len(ema) for s in starts):
                fail("续跑更新前状态或输入不一致，见 continuation_diagnostics.json")
            # Independent repeat on the same weights. It never advances AdamW or EMA.
            repeat_grads, actual_grads = ({}, {}) if rank == 0 else (None, None)
            _seed_probe(to_step, rank)
            repeat = train_one_step(live, opt, ema, pb, to_step, schedule_steps, calibration, cfg, world,
                                    probe_grads=repeat_grads, backward_only=True)
            _seed_probe(to_step, rank)
            pr = train_one_step(live, opt, ema, pb, to_step, schedule_steps, calibration, cfg, world,
                                capture_update=True, probe_grads=actual_grads)
            diagnostic["repeat_losses"] = _gather_obj({"loss": repeat["loss"], "raw": repeat["raw"]})
            diagnostic["restored_losses"] = _gather_obj({"loss": pr["loss"], "raw": pr["raw"]})
            ph = _all_param_hash(live)
            eh = a4.state_sha256({k: v.detach().cpu() for k, v in ema.items()})
            oh = _opt_state_hash(opt)
            ph_all = _gather_obj(ph)
            eh_all = _gather_obj(eh)
            oh_all = _gather_obj(oh)
            mismatch = (ph_all != exp["param_hashes_ranks"] or eh_all != exp["ema_hash_ranks"]
                        or any(h != exp["param_hash"] for h in ph_all)
                        or any(h != exp["opt_state_hash"] for h in oh_all) or pr["lr"] != exp["lr"])
            fr = a4.verify_frozen_state(live, base_state, common["initial_buffers"])
            if rank == 0:
                online = torch.load(out / "continuation_gradients.pt", weights_only=True, map_location="cpu")
                if a4.state_sha256(online) != exp["gradient_hash"]:
                    fail("续跑参照梯度文件散列不匹配")
                diagnostic.update(online_vs_restored=_grad_difference(online, actual_grads),
                                  online_vs_repeat=_grad_difference(online, repeat_grads),
                                  repeat_vs_restored=_grad_difference(repeat_grads, actual_grads),
                                  params=ph_all, ema=eh_all, adam=oh_all, frozen=fr)
                a4.write_json(diag_path, diagnostic)
                if mismatch:
                    # Preserve the failed verdict. Only use the reloaded object
                    # for this final control, never for a passing report or save.
                    load_resume(out, live, ema, opt, spec, device)
                    replay = _replay_adam(live, opt, ema, online, exp["lr"])
                    diagnostic["fixed_gradient_replay"] = replay
                    diagnostic["fixed_gradient_matches_online"] = replay == {
                        "param": exp["param_hash"], "ema": exp["ema_hash_ranks"][0], "adam": exp["opt_state_hash"]}
                    a4.write_json(diag_path, diagnostic)
                del online, repeat_grads, actual_grads
            if dist.is_initialized():
                dist.barrier()
            if not fr["ok"] or fr["frozen_param_sha256"] != report["raw_a4_frozen"]["frozen_param_sha256"]:
                fail(f"续跑后冻结验收失败: {fr['mismatches'][:2]}")
            if any(h != ph_all[0] for h in ph_all) or any(h != eh_all[0] for h in eh_all):
                fail("续跑后多卡权重/EMA 不一致")
            if mismatch:
                fail(f"200→201 续跑不一致: param={ph} exp={exp['param_hash']} ema={eh} exp={exp['ema_hash_ranks'][rank]} "
                     f"opt={oh} exp={exp['opt_state_hash']} lr={pr['lr']} exp={exp['lr']}")
            report["continuation_200_to_201"] = {
                "ok": True, "from_step": step, "to_step": to_step, "lr": pr["lr"],
                "param_hash": ph, "ema_hash": eh, "opt_state_hash": oh,
                "frozen_param_sha256": fr["frozen_param_sha256"],
                "group_grad_norms": pr["synced_group_grad_norms"], "update": pr.get("update"),
            }
        else:
            report["continuation_200_to_201"] = {"ok": None, "reason": "no expectation or step==schedule"}
    else:
        report["resume_loaded"] = False
    if step == stop_steps == 200 and not report.get("continuation_200_to_201", {}).get("ok"):
        fail("短测必须完成 resume.pt 的 200→201 对拍")
    if dist.is_initialized():
        dist.barrier()
    # rank0 写 report；所有 rank 必须完成同一检查。
    if rank == 0:
        a4.write_json(out / "reload_report.json", report)
        lines = [
            "# E6-2-A4 独立重载/恢复验收", "",
            f"- 步数：{step}；world={world}",
            f"- EMA/raw 原模型 strict 加载：✅（{report['external_load']['ema']['n_keys']} / {report['external_load']['raw']['n_keys']} keys）",
            f"- 冻结参数/非持久 buffer/SH 行：✅（ema SH max={report['ema_export']['sh_max_abs']}，raw SH max={report['raw_export']['sh_max_abs']}）",
            f"- S1/S2 token 逐位差：ema={report['ema_tokens_max_abs']}，raw={report['raw_tokens_max_abs']}",
            f"- raw/EMA 几何差：{report['raw_vs_ema_geom_max_abs']:.6g}",
            f"- resume：{report.get('resume_loaded')}",
        ]
        if "continuation_200_to_201" in report:
            e = report["continuation_200_to_201"]
            lines.append(f"- 200→201 续跑对拍：{e}")
        (out / "reload_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        log(f"✅ 独立重载验收通过 step={step} report={out / 'reload_report.json'}")
    return report


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _init_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            device = torch.device("cuda", local)
            # 预检里标定（含 face_front 反传）比较重，默认 600 s watchdog 太紧。
            dist.init_process_group("nccl", device_id=device,
                                    timeout=datetime.timedelta(seconds=1800))
        else:
            device = torch.device("cpu")
            if "MASTER_ADDR" not in os.environ:
                os.environ["MASTER_ADDR"] = "127.0.0.1"
                os.environ["MASTER_PORT"] = str(29500 + int(os.environ.get("RANK", 0)))
            dist.init_process_group("gloo")
        return rank, world, local, device
    return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A4 preflight/train/verify")
    ap.add_argument("mode", choices=("preflight", "train", "verify"))
    ap.add_argument("--step", type=int, default=None)
    a = ap.parse_args()
    rank, world, local, device = _init_dist()
    if device.type == "cuda":
        torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(a4.TRAIN_SEED + rank)
    np.random.seed(a4.TRAIN_SEED + rank)
    random.seed(a4.TRAIN_SEED + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed(a4.TRAIN_SEED + rank)

    required = ("A4_REPO", "A4_INIT", "A4_CONFIG", "A4_MANIFEST", "A4_OUT")
    vals = {}
    for k in required:
        v = os.getenv(k)
        if not v:
            raise SystemExit(f"❌ 缺环境变量 {k}")
        vals[k] = Path(v).expanduser().resolve()
    repo, init_path, cfg_path, manifest_path, out = (vals["A4_REPO"], vals["A4_INIT"], vals["A4_CONFIG"],
                                                    vals["A4_MANIFEST"], vals["A4_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    schedule_steps = int(os.getenv("A4_SCHEDULE_STEPS", str(a4.SCHEDULE_STEPS_DEFAULT)))
    stop_steps = int(os.getenv("A4_STOP_STEPS", "200" if a.mode == "train" else str(schedule_steps)))
    if a.mode == "train":
        if stop_steps == 200 and schedule_steps != a4.SCHEDULE_STEPS_DEFAULT:
            fail(f"200 步短测必须用正式 60K 调度，收到 schedule={schedule_steps}")
        if stop_steps not in (200, schedule_steps):
            fail(f"只允许 stop=200（60K 调度短测）或 stop=schedule（正式）；收到 {stop_steps}/{schedule_steps}")
    init_sha = os.getenv("A4_INIT_SHA256") or None
    if init_sha is None and rank == 0:
        init_sha = a4.sha256_file(init_path)
    init_sha = _broadcast_obj(init_sha, 0)
    manifest = load_manifest(manifest_path)
    cfg = load_config(cfg_path, manifest, repo)
    Model = _model_class(repo)
    base_state = load_e8_state(init_path)
    if a.mode == "preflight":
        model, _rows = a4.build_model_from_state(Model, cfg, base_state, device)
        ref_a4, _ = a4.build_model_from_state(Model, cfg, base_state, device)
        dataset = A4WindowDataset(manifest, cfg, repo)
        res = preflight_all(model, ref_a4, dataset, cfg, base_state, manifest, manifest_path,
                            cfg_path, init_path, device, rank, world, out)
        # 玩具非各向同性可微链路（每卡跑一次，记录到各 rank）。
        try:
            toy = geometry_pipeline_gradient_selftest(device)
            if not toy.get("ed_finite") or not toy.get("alpha_finite"):
                fail("几何管线玩具测试输出非有限")
            for k, v in (toy.get("combined_field_grad_norms") or {}).items():
                if v <= 0:
                    fail(f"几何管线玩具测试 {k} 梯度为 0")
        except Exception as exc:
            fail(f"几何管线玩具测试失败: {type(exc).__name__}: {exc}")
        res["toy_geometry_pipeline"] = toy
        all_res = _gather_obj(res)
        if rank == 0:
            manifest_ok = {src: len(_source_lists(manifest, src)) for src in a4.SOURCES}
            tr = a4.collect_trainable_manifest(model)
            if int(tr["total"]) != A4_EXPECTED_TRAINABLE_REAL:
                fail(f"实际可训练参数 {tr['total']} != 预期 {A4_EXPECTED_TRAINABLE_REAL}")
            a4.write_json(out / "preflight.json", {
                "format": "E6-2-A4-preflight-v1", "status": "ok",
                "world": world, "sources": manifest_ok,
                "ue_excluded_scenes": len(dataset.ue_excluded),
                "trainable": tr, "calibration": res.get("calibration"),
                "init_sha256": init_sha, "results": all_res,
                "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"},
            })
            a4.write_json(out / "run_config.json", {
                "format": "E6-2-A4-v1", "init": str(init_path), "init_sha256": init_sha,
                "config": str(cfg_path), "manifest": str(manifest_path),
                "trainable": tr, "sources": a4.SOURCE_WEIGHTS,
                "ue_excluded_scenes": len(dataset.ue_excluded),
                "schedule": {"schedule_steps": schedule_steps, "stop_steps": stop_steps,
                             "warmup": a4.WARMUP_STEPS_DEFAULT, "lr_peak": a4.LR_PEAK_DEFAULT,
                             "weight_decay": a4.WEIGHT_DECAY_DEFAULT, "ema_decay": a4.EMA_DECAY_DEFAULT},
            })
            log("✅ A4 preflight 全部通过：五源固定窗口 / step0 E8 对拍 / 冻结反例 / 标定 / 满权重反向 / 多卡同步")
        dist.barrier()
        return 0
    # train/verify 均需已锁定 calibration。
    cal_env = os.getenv("A4_CALIBRATION", "")
    cal_path = Path(cal_env).resolve() if cal_env else (out / "calibration.json").resolve()
    if not cal_path.is_file():
        fail(f"缺 A4 标定文件 {cal_path}（短测须先跑 preflight，正式须显式传 A4_CALIBRATION）")
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    calibration["_path"] = str(cal_path)
    calibration["_sha256"] = a4.sha256_file(cal_path)
    if not (out / "reference_common.pt").is_file():
        fail("缺 preflight reference_common.pt；不能跳过单批次预检直接训练")
    spec = _spec_fingerprint(init_path, cfg_path, manifest_path, calibration,
                             schedule_steps, stop_steps, world, init_sha)
    if a.mode == "verify":
        vstep = int(a.step if a.step is not None else os.getenv("A4_VERIFY_STEP", str(stop_steps)))
        verify_cmd(repo, init_path, cfg_path, manifest_path, out, vstep, schedule_steps, stop_steps,
                   calibration, spec, device, rank, world)
        dist.barrier()
        return 0
    model, _rows = a4.build_model_from_state(Model, cfg, base_state, device)
    trainable = a4.collect_trainable_manifest(model)
    if int(trainable["total"]) != A4_EXPECTED_TRAINABLE_REAL:
        fail(f"实际可训练参数 {trainable['total']} != 预期 {A4_EXPECTED_TRAINABLE_REAL}")
    dataset = A4WindowDataset(manifest, cfg, repo)
    workers = int(os.getenv("A4_WORKERS", str(cfg.training.get("num_workers", 0))))
    run_train_loop(model, dataset, cfg, manifest, manifest_path, cfg_path, init_path,
                   base_state, out, device, rank, world, schedule_steps, stop_steps,
                   calibration, spec, trainable, repo=repo, workers=workers)
    dist.barrier()
    if rank == 0:
        log(f"🎉 E6_2_A4_DONE mode=train step={stop_steps}")
    return 0


if __name__ == "__main__":
    try:
        rc = int(main() or 0)
    except Exception:
        # 失败 rank 不能走 destroy_process_group：别的 rank 可能还卡在 NCCL collective，
        # destroy 会跟着阻塞，torchrun 看不到退出，整作业白等到 watchdog 超时。
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass
    sys.exit(rc)

"""Shared A6 frame, mask and deterministic retry contract."""
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from a6_step_sampler import SOURCE_NAMES, choose_context_novel_indices, stable_seed

REGIONS = ("face", "body", "hand", "wall", "floor", "opaque")


class MaskError(ValueError):
    """Annotation corruption must not trigger scene substitution."""


def align(arr, size):
    h, w = size
    if arr.shape == size:
        return arr
    oh, ow = arr.shape
    scale = max(h / oh, w / ow)
    sh, sw = round(oh * scale), round(ow * scale)
    resized = np.asarray(Image.fromarray(arr).resize((sw, sh), Image.NEAREST))
    y, x = (sh - h) // 2, (sw - w) // 2
    return resized[y:y+h, x:x+w]


def mask_file(path, size, erode):
    try:
        if path.suffix == ".npz":
            with np.load(path) as data:
                if not data.files:
                    raise ValueError("empty npz")
                key = ("face_inner" if "face_inner" in data.files
                       else ("mask" if "mask" in data.files else data.files[0]))
                arr = data[key]
        elif path.suffix == ".npy":
            arr = np.load(path, allow_pickle=False)
        else:
            with Image.open(path) as im:
                arr = np.asarray(im.convert("L"))
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError(f"invalid mask {arr.shape}")
        mask = align((arr > 0).astype(np.uint8), size)
        if erode:
            from PIL.ImageFilter import MinFilter
            padded = Image.fromarray(np.pad(mask, erode))
            mask = np.asarray(padded.filter(MinFilter(2*erode+1)))[erode:-erode, erode:-erode]
        return mask
    except Exception as exc:
        raise MaskError(f"{path}: {exc}") from exc


def annotations(scene, obj, src, index):
    """Explicit trusted interior masks take priority. Never use a face box."""
    root = Path(scene).parent
    frame = obj["frames"][index]
    raw_regions = frame.get("opaque_regions") or {}
    if not isinstance(raw_regions, dict):
        raise MaskError(f"opaque_regions must be a mapping: {type(raw_regions).__name__}")
    explicit = dict(raw_regions)
    for field, key in (("opaque_mask_path", "opaque"), ("face_inner_mask_path", "face")):
        if frame.get(field) and (key != "face" or src == "ue"):
            if key in explicit and explicit[key] != frame[field]:
                raise MaskError(f"conflicting explicit {key} annotations")
            explicit[key] = frame[field]
    if explicit:
        if not set(explicit) <= set(REGIONS):
            raise MaskError(f"unknown opaque_regions {explicit}")
        paths = {k: root / v for k, v in explicit.items()}
        for path in paths.values():
            if not path.is_file():
                raise MaskError(f"missing explicit mask {path}")
        return paths
    stem = Path(frame["file_path"]).stem
    def names(f):
        name = Path(f["file_path"]).stem
        ids = {name}
        number = re.fullmatch(r"(?:frame[._-]?)?(\d+)", name)
        fid = f.get("frame_id", number[1] if number else None)
        if fid is not None and str(fid).isdecimal():
            ids.update((f"frame.{int(fid):05d}", f"{int(fid):05d}"))
        return ids

    stems = names(frame)
    found = {}
    dirs = []
    if src == "ue":
        # 146b writes <scene>/face_masks/<stem>.png (face_inner) + regions/<stem>.npz.
        dirs.extend([("face", root / "face_masks/inner"), ("face", root / "face_masks")])
    dirs.append(("opaque", root / obj.get("opaque_masks_dir", "opaque_masks")))
    dirs.append(("opaque", root / "opaque_masks/regions"))
    configured = obj.get("opaque_masks_dir")
    for key, folder in dirs:
        if not folder.is_dir():
            if key == "opaque" and configured and folder == root / configured:
                raise MaskError(f"missing {folder}")
            continue
        for name in stems:
            matches = [folder / (name + ext) for ext in (".png", ".npy", ".npz")
                       if (folder / (name + ext)).is_file()]
            if len(matches) > 1:
                raise MaskError(f"ambiguous masks {matches}")
            if matches:
                if key in found and found[key] != matches[0]:
                    raise MaskError(f"multiple {key} files for {stem}")
                if any(i != index and name in names(f) for i,f in enumerate(obj["frames"])):
                    raise MaskError(f"ambiguous frame ID {name}")
                found[key] = matches[0]
    return found


def masks(scene, obj, src, index, size, erode=2):
    bits = np.zeros(size, np.uint8)
    if src == "dl3dv":
        return torch.from_numpy(bits), 0
    present = 0
    for key, path in annotations(scene, obj, src, index).items():
        flag = 1 << REGIONS.index(key)
        present |= flag
        bits |= mask_file(path, size, erode) * flag
    exclude = obj["frames"][index].get("coverage_exclude_path")
    if exclude:
        reject = mask_file(Path(scene).parent / exclude, size, 0).astype(bool)
        bits[reject] = 0
        bits[reject] |= 128
    return torch.from_numpy(bits), present


def scan_pose_stats(frames):
    """Check converted ScanNet++ metric W2C before any window normalization."""
    w = np.asarray([f["w2c"] for f in frames], dtype=np.float64)
    if (len(w) < 2 or w.shape[1:] not in ((3, 4), (4, 4)) or not np.isfinite(w).all()
            or (w.shape[1] == 4 and not np.allclose(w[:, 3], [0, 0, 0, 1], atol=1e-6))):
        raise ValueError("invalid ScanNet++ pose array")
    rot = w[:, :3, :3]
    if (np.max(np.abs(rot.transpose(0, 2, 1) @ rot - np.eye(3))) > 1e-4
            or np.max(np.abs(np.linalg.det(rot)-1)) > 1e-4):
        raise ValueError("non-rigid ScanNet++ pose")
    centers = np.linalg.solve(rot, -w[:, :3, 3:4])[..., 0]
    delta = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    return dict(max_m=float(delta.max()), median_m=float(np.median(delta)),
                jump_index=int(delta.argmax()), review_required=bool(delta.max() > 10))


def select(scene, obj, src, candidates, seed, scan_span=(20, 40), exclusions=None):
    frames = obj["frames"]
    rejected = (exclusions or {}).get(os.path.abspath(str(scene)), {})
    if rejected and (src not in ("hypersim", "wildrgbd", "gobjaverse") or not isinstance(rejected, dict)
                     or any(reason != "empty_depth" or not i.isdecimal() or str(int(i)) != i
                            or int(i) >= len(frames) for i, reason in rejected.items())):
        raise ValueError(f"invalid excluded_frames for {scene}: {rejected}")

    def usable(i):
        return str(i) not in rejected and (src == "dl3dv" or frames[i].get("depth_path"))

    rng = np.random.default_rng(seed)
    mode = str(obj.get("frame_window_mode", "video")).lower()
    if src == "scannetpp":
        low, high = map(int, scan_span)
        high = min(high, len(frames) - 1)
        span = int(rng.integers(low, high + 1))
        start = int(rng.integers(len(frames) - span))
        candidates = range(start, start + span + 1)
        good = [i for i in candidates if frames[i].get("depth_path")]
        c, n = choose_context_novel_indices(good, 10, 5, "uniform", rng)
        if c[-1] - c[0] < low:
            raise ValueError("ScanNet++ depth span too short")
    elif mode == "random":
        # Unordered scenes (e.g. BlendedMVS): camera order is meaningless, so a
        # uniform linspace over the full pool would always pick the same 10
        # context frames. Draw 10 context + 5 novel frames by seeded sampling
        # without replacement from the full pool (P1-E).
        good = [i for i in range(len(frames)) if usable(i)]
        if len(good) < 15:
            raise ValueError(f"unordered scene candidates {len(good)} < 15")
        perm = rng.permutation(len(good))
        c = sorted(int(good[perm[k]]) for k in range(10))
        n = sorted(int(good[perm[k]]) for k in range(10, 15))
    elif mode == "video":
        good = [i for i in candidates if usable(i)]
        if rejected and src in ("wildrgbd", "gobjaverse") and len(good) < 15:
            # Keep the original timeline. A sparse sequence may have just one
            # feasible window. Never compact across gaps longer than 75 frames.
            pool = [i for i in range(len(frames)) if usable(i)]
            starts = [l for l, r in zip(pool, pool[14:]) if r-l <= 75]
            if not starts:
                raise ValueError(f"no valid 10+5 window in {scene}")
            start = int(rng.choice(starts))
            good = [i for i in pool if start <= i <= start+75]
        c, n = choose_context_novel_indices(good, 10, 5, "uniform", rng)
    else:
        raise ValueError(f"unknown frame_window_mode {mode}")
    if len(set(c)) != 10 or len(set(n)) != 5 or (set(c) & set(n)):
        raise ValueError(f"bad C/N selection: C={c} N={n}")
    paths = [str((Path(scene).parent / frames[i]["file_path"]).resolve(strict=True)) for i in c + n]
    if len(set(paths)) != 15:
        raise ValueError(f"duplicate RGB paths {paths}")
    return c, n, paths


def load_targets(ds, obj, path, src, indices, size, scale, depth, valid):
    if len(indices) != 15:
        raise ValueError(f"load_targets 需要 10+5=15 帧，收到 {len(indices)}")
    frames = obj["frames"]
    d, v = ds._load_depth_stack([frames[i] for i in indices[10:]], str(Path(path).parent), *size)
    d, v = torch.cat([depth, d]) * scale, torch.cat([valid, v])
    if src == "dl3dv":
        d.zero_()
        v.zero_()
        bits = torch.zeros((15, *size), dtype=torch.uint8)
        flags = (0,)*15
    else:
        v = v.bool() & torch.isfinite(d) & (d > 0) & (d < 0.95 * float(ds.config.model.gaussians.max_dist))
        if not v.flatten(1).any(1).all():
            raise ValueError("missing usable depth in selected 10+5")
        layers, flags = zip(*(masks(path, obj, src, i, size, ds.config.data.a6_opaque_erode_px)
                              for i in indices))
        bits = torch.stack(layers)
    return dict(input_depth=d[:10], input_depth_valid=v[:10].bool(), target_depth=d,
                target_depth_valid=v.bool(), input_opaque_mask=(bits[:10] & 63).bool(),
                novel_opaque_mask=(bits[10:] & 63).bool(), region_bits=bits,
                region_present=torch.tensor(flags), source_id=torch.tensor(SOURCE_NAMES.index(src)))


def fetch(ds, item, attempts=6):
    if getattr(getattr(ds, "config", None), "a7", None):
        attempts = min(2, attempts)  # A7 may retry a window, never substitute a scene.
    origin, bucket, seed = item
    original = ds.data_path[origin]
    meta = ds.a6_scene_meta[os.path.abspath(str(original))]
    state = np.random.get_state()
    errors = []
    try:
        for attempt in range(attempts):
            derived = stable_seed(seed, attempt) % 2**32 if attempt else seed % 2**32
            idx = origin
            if attempt >= 2:
                pool = ds.a6_retry[tuple(sorted(meta.items()))]
                offset = (stable_seed(seed, "retry") + attempt - 2) % len(pool)
                idx = pool[offset]
                if idx == origin:
                    idx = pool[(offset+1) % len(pool)]
            ds._a6_sample_seed = derived
            np.random.seed(derived)
            try:
                batch = ds._getitem_fn((idx, bucket))
            except MaskError:
                raise
            except (ValueError, OSError, AssertionError, np.linalg.LinAlgError, torch.linalg.LinAlgError) as exc:
                # Opposite input cameras can cancel the mean forward axis.
                # Only retry a singular inverse, never other torch failures or A7.
                if isinstance(exc, torch.linalg.LinAlgError):
                    if (getattr(getattr(ds, "config", None), "a7", None)
                            or not str(exc).startswith("linalg.inv:") or "singular" not in str(exc)):
                        raise
                errors.append(dict(attempt=attempt+1, path=ds.data_path[idx],
                                   reason=f"{type(exc).__name__}: {exc}"))
                print(f"A6 reject {meta} origin={original} {errors[-1]}", flush=True)
                continue
            batch.update(sample_seed=torch.tensor(derived), scene_path=ds.data_path[idx],
                         planned_path=original, retries=json.dumps(errors))
            return batch
        raise RuntimeError(f"A6 exhausted {meta} {original}: {errors}")
    finally:
        np.random.set_state(state)

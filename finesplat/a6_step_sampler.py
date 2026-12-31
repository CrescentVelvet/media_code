#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 deterministic dynamic sampler.

The sampler is stateless with respect to training progress: every scene and
sample seed is a pure function of ``(seed, global_step, slot, manifest)``.
That makes DDP sharding, fixed-window calibration, checkpoint resume and
multi-process runs reproducible without saving sampler RNG state.

One 20-step cycle has an exact integer count for global batch 8.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


class InvalidCameraWindow(ValueError):
    """Only this window is unusable. The caller owns the retry policy."""


def checked_camera_inverse(avg, indices):
    """A4/A6/A7: check the input-only average pose before scene normalization."""
    import torch

    # Opposite views can cancel the mean forward axis. A valid orthonormal
    # frame has |det|=1. Keep the original inverse for all valid windows.
    det = float(torch.linalg.det(avg[:3, :3]))
    if not math.isfinite(det) or abs(det) < 0.5:
        raise InvalidCameraWindow(f"singular average camera det={det:.4g} frames={list(indices)}")
    try:
        inverse = torch.inverse(avg)
    except torch.linalg.LinAlgError as exc:
        if "singular" not in str(exc).lower():
            raise
        raise InvalidCameraWindow(f"singular average camera frames={list(indices)}") from exc
    if not bool(torch.isfinite(inverse).all()):
        raise InvalidCameraWindow(f"non-finite average camera inverse frames={list(indices)}")
    return inverse


SOURCE_NAMES = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv")
DEFAULT_WEIGHTS = {
    "hypersim": 0.15,
    "ue": 0.20,
    "gobjaverse": 0.10,
    "blendedmvs": 0.05,
    "wildrgbd": 0.05,
    "scannetpp": 0.10,
    "dl3dv": 0.35,
}
_CYCLE_STEPS = 20
_MASK64 = (1 << 64) - 1


def stable_seed(*parts: Any) -> int:
    """Return a process-independent uint64 seed (FNV-1a over stringified parts)."""
    h = 1469598103934665603
    for part in parts:
        for b in (str(part) + "\0").encode("utf-8"):
            h ^= b
            h = (h * 1099511628211) & _MASK64
    return int(h)


def _permutation(n: int, *seed_parts: Any) -> np.ndarray:
    return np.random.default_rng(stable_seed(*seed_parts)).permutation(int(n))


def _apportion_cycle_counts(weights: dict[str, float], total_slots: int) -> dict[str, int]:
    """Largest-remainder apportionment of one 20-step cycle."""
    names = list(SOURCE_NAMES)
    raw = {name: float(weights.get(name, 0.0)) * total_slots for name in names}
    base = {name: int(math.floor(raw[name])) for name in names}
    rem = int(total_slots - sum(base.values()))
    order = sorted(names, key=lambda n: (-(raw[n] - base[n]), names.index(n)))
    for name in order[:rem]:
        base[name] += 1
    return base


def choose_context_novel_indices(
    candidate_indices: Iterable[int],
    num_context: int,
    num_novel: int,
    input_select_type: str,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """Select unique context views plus novel views, preferring in-between frames.

    The context order is kept sorted (the original camera order used by the
    input encoder). Novel frames are sampled without replacement from frames
    strictly between the first and last context view first; only if fewer
    than ``num_novel`` exist there do we use remaining outside frames. No
    duplicate padding is ever performed.
    """
    cand = sorted({int(x) for x in candidate_indices})
    if num_context <= 0 or num_novel <= 0:
        raise ValueError(f"Context/novel 数量必须为正: {num_context}/{num_novel}")
    if len(cand) < num_context + num_novel:
        raise ValueError(
            f"候选帧不足: {len(cand)} < {num_context}+{num_novel}，禁止重复补齐"
        )
    if input_select_type == "uniform":
        pos = np.linspace(0, len(cand) - 1, num_context, dtype=int)
        context = [cand[int(i)] for i in pos]
    elif input_select_type == "random":
        pos = rng.choice(len(cand), size=num_context, replace=False)
        context = [cand[int(i)] for i in pos]
    else:
        raise NotImplementedError(f"A6 仅支持 uniform/random context 选择，收到 {input_select_type}")
    context = sorted(context)
    if len(set(context)) != num_context:
        raise ValueError(f"context 出现重复帧: {context}")
    cset = set(context)
    pool = [i for i in cand if i not in cset]
    inside = [i for i in pool if context[0] < i < context[-1]]
    outside = [i for i in pool if i < context[0] or i > context[-1]]
    if len(inside) >= num_novel:
        chosen = rng.choice(np.asarray(inside, dtype=np.int64), size=num_novel, replace=False).tolist()
    else:
        chosen = list(inside)
        need = num_novel - len(chosen)
        if len(outside) < need:
            raise ValueError(
                f"剩余帧不足: inside={len(inside)} outside={len(outside)} need={need}"
            )
        chosen += rng.choice(np.asarray(outside, dtype=np.int64), size=need, replace=False).tolist()
    novel = sorted(int(x) for x in chosen)
    if len(set(novel)) != num_novel or (cset & set(novel)):
        raise ValueError(f"context/novel 交集非空或重复: C={context} N={novel}")
    return context, novel


class A6StepSampler:
    """Step-indexed batch sampler for the seven-source A6 training recipe.

    ``dataset`` must be a ``DynamicInputDataset`` with ``data_path``. The A6
    manifest produced by ``157_prepare_a6_data.py`` supplies the full source
    scene lists and WildRGB-D category groups.
    """

    def __init__(
        self,
        dataset: Any,
        config: Any,
        world_size: int = 1,
        rank: int = 0,
        seed: int | None = None,
        start_step: int | None = None,
        stop_steps: int | None = None,
    ) -> None:
        self.dataset = dataset
        self.world_size = max(1, int(world_size))
        self.rank = int(rank)
        if not (0 <= self.rank < self.world_size):
            raise ValueError(f"rank={self.rank} 越界 world_size={self.world_size}")
        self.seed = int(seed if seed is not None else getattr(config.data, "seed", 777))
        bs = getattr(config.training, "batch_size_per_gpu", [1])
        if isinstance(bs, (list, tuple)) or (hasattr(bs, "__getitem__") and not isinstance(bs, (str, bytes))):
            bs = bs[0]
        self.batch_size_per_gpu = max(1, int(bs))
        self.global_batch = self.world_size * self.batch_size_per_gpu
        self.train_steps = int(getattr(config.training, "train_steps", 20000))
        _stop = getattr(config.training, "stop_steps", None)
        self.stop_steps = int(stop_steps if stop_steps is not None else (_stop if _stop is not None else self.train_steps))
        self.start_step = int(start_step or 0)
        self.epoch: int | None = None

        manifest_path = getattr(config.data, "a6_manifest", "")
        if not manifest_path:
            raise ValueError("A6 sampler 缺 data.a6_manifest；禁止回退到固定清单采样")
        manifest_path = os.path.abspath(str(manifest_path))
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"A6 manifest 不存在: {manifest_path}")
        self.manifest_path = manifest_path
        self.manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if self.manifest.get("format") != "E6-2-A6-manifest-v2":
            raise ValueError(f"A6 manifest format 不符: {self.manifest.get('format')!r}")
        if self.manifest.get("status") != "ok":
            raise ValueError(f"A6 manifest 未通过门禁: {self.manifest.get('blockers', [])[:5]}")
        self.weights = self.manifest.get("target_weights")
        if self.weights != DEFAULT_WEIGHTS:
            raise ValueError(f"A6 七源配比不符 {self.weights}")

        dataset_paths = [os.path.normpath(os.path.abspath(str(p))) for p in dataset.data_path]
        self._path_to_index = {p: i for i, p in enumerate(dataset_paths)}
        if len(self._path_to_index) != len(dataset_paths):
            raise ValueError("训练 scene 清单存在重复路径")
        src_lists = self.manifest.get("source_scene_lists") or {}
        self.source_indices: dict[str, list[int]] = {}
        for src in SOURCE_NAMES:
            rows = src_lists.get(src) or []
            if not rows:
                raise ValueError(f"A6 manifest 缺源场景池: {src}")
            idxs = []
            for p in rows:
                key = os.path.normpath(os.path.abspath(str(p)))
                if key not in self._path_to_index:
                    raise ValueError(f"manifest 场景不在 data_path: {p}")
                idxs.append(self._path_to_index[key])
            idxs_sorted = sorted(set(idxs))
            if len(idxs_sorted) != len(idxs):
                raise ValueError(f"{src} 场景池含重复: {len(idxs)} -> {len(idxs_sorted)}")
            self.source_indices[src] = idxs_sorted

        wild_cats = self.manifest.get("wildrgbd_categories") or {}
        if self.manifest.get("wild46"):
            if not (self.manifest.get("experiment") == "E6-2-A7" and getattr(config, "a7", None)
                    and self.manifest["wild46"]["version"] == 1 and len(wild_cats) == 46
                    and set(wild_cats) == set(self.manifest["wild46"]["categories"])):
                raise ValueError("A7 Wild46 分组或实验身份错误")
        elif set(wild_cats) != {"cake", "cellphone", "razor"}:
            raise ValueError("A6 manifest 缺 WildRGB-D 类别分组")
        self.wild_categories: dict[str, list[int]] = {}
        wild_seen: set[int] = set()
        for cat in sorted(wild_cats):
            rows = wild_cats[cat] or []
            idxs = []
            for p in rows:
                key = os.path.normpath(os.path.abspath(str(p)))
                if key not in self._path_to_index:
                    raise ValueError(f"WildRGB-D 类别 {cat} 场景不在 data_path: {p}")
                idxs.append(self._path_to_index[key])
            idxs_sorted = sorted(set(idxs))
            if not idxs_sorted:
                raise ValueError(f"WildRGB-D 类别 {cat} 为空")
            if len(idxs_sorted) != len(idxs):
                raise ValueError(f"WildRGB-D 类别 {cat} 场景重复")
            if wild_seen.intersection(idxs_sorted):
                raise ValueError(f"WildRGB-D 类别分组重叠: {cat}")
            wild_seen.update(idxs_sorted)
            self.wild_categories[cat] = idxs_sorted
        if wild_seen != set(self.source_indices["wildrgbd"]):
            raise ValueError(
                f"WildRGB-D 类别池与总池不一致: cats={len(wild_seen)} total={len(self.source_indices['wildrgbd'])}"
            )
        self.wild_cat_names = sorted(self.wild_categories)
        flat = [i for pool in self.source_indices.values() for i in pool]
        if sorted(flat) != list(range(len(dataset_paths))):
            raise ValueError("A6 sources must partition data_path exactly")

        self._cycle_cache: dict[int, list[list[str]]] = {}
        self._perm_cache: dict[tuple[str, int], np.ndarray] = {}

    # -- contract used by the training loop ---------------------------------
    def set_epoch(self, epoch: int) -> None:
        # Step-indexed sampler does not depend on epoch; retained for API parity.
        self.epoch = int(epoch)

    def set_start_step(self, step: int) -> None:
        self.start_step = max(0, int(step))

    def __len__(self) -> int:
        return max(0, self.stop_steps - self.start_step)

    def state_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "start_step": self.start_step, "stop_steps": self.stop_steps,
                "world_size": self.world_size, "rank": self.rank}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if any(state[k] != getattr(self, k) for k in ("seed", "world_size", "rank")):
            raise ValueError("A6 incompatible sampler state")
        self.start_step = int(state.get("start_step", self.start_step))

    # -- deterministic helpers ---------------------------------------------
    def _cycle_schedule(self, cycle: int) -> list[list[str]]:
        if cycle not in self._cycle_cache:
            counts = _apportion_cycle_counts(self.weights, _CYCLE_STEPS * self.global_batch)
            bag: list[str] = []
            for name in SOURCE_NAMES:
                bag.extend([name] * counts[name])
            perm = _permutation(len(bag), "a6-source-cycle", self.seed, cycle)
            bag = [bag[int(i)] for i in perm]
            self._cycle_cache[cycle] = [bag[g * self.global_batch:(g + 1) * self.global_batch]
                                        for g in range(_CYCLE_STEPS)]
        return self._cycle_cache[cycle]

    def _scene_from_cycle(self, tag: str, pool: list[int], ordinal: int) -> int:
        n = len(pool)
        block, pos = divmod(int(ordinal), n)
        key = (tag, block)
        if key not in self._perm_cache:
            self._perm_cache[key] = _permutation(n, "a6-pool-cycle", self.seed, tag, block)
        return int(pool[int(self._perm_cache[key][pos])])

    def _wild_scene(self, wild_ordinal: int, cat_counters: dict[str, int]) -> int:
        ncat = len(self.wild_cat_names)
        round_idx, cat_pos = divmod(int(wild_ordinal), ncat)
        order = _permutation(ncat, "a6-wild-cat-cycle", self.seed, round_idx)
        cat = self.wild_cat_names[int(order[cat_pos])]
        ordinal = cat_counters.get(cat, 0)
        cat_counters[cat] = ordinal + 1
        return self._scene_from_cycle(f"wildrgbd:{cat}", self.wild_categories[cat], ordinal)

    def _sample_for_global_slot(self, step: int, slot: int, source: str,
                               counters: dict[str, int], cat_counters: dict[str, int],
                               wild_counter: list[int]) -> tuple[int, int]:
        counters[source] = counters.get(source, 0) + 1
        if source == "wildrgbd":
            scene_idx = self._wild_scene(wild_counter[0], cat_counters)
            wild_counter[0] += 1
        else:
            ordinal = counters[source] - 1
            scene_idx = self._scene_from_cycle(source, self.source_indices[source], ordinal)
        sample_seed = stable_seed("a6-sample", self.seed, step, slot, source) % 2**32
        return scene_idx, sample_seed

    def iter_records(self, start_step: int | None = None, stop_steps: int | None = None) -> Iterator[dict[str, Any]]:
        """Yield one global-slot record at a time (helpful for tests/audits)."""
        start = self.start_step if start_step is None else int(start_step)
        stop = self.stop_steps if stop_steps is None else int(stop_steps)
        counters: dict[str, int] = {}
        cat_counters: dict[str, int] = {}
        wild_counter = [0]
        for step in range(0, stop):
            row = self._cycle_schedule(step // _CYCLE_STEPS)[step % _CYCLE_STEPS]
            for slot, source in enumerate(row):
                scene_idx, sample_seed = self._sample_for_global_slot(
                    step, slot, source, counters, cat_counters, wild_counter)
                if step < start:
                    continue
                yield {
                    "global_step": step,
                    "slot": slot,
                    "rank": slot % self.world_size,
                    "local_slot": slot // self.world_size,
                    "source": source,
                    "scene_idx": scene_idx,
                    "sample_seed": sample_seed,
                }

    def __iter__(self) -> Iterator[list[tuple[int, int, int]]]:
        batch = []
        for rec in self.iter_records():
            if rec["rank"] == self.rank:
                batch.append((rec["scene_idx"], 0, rec["sample_seed"]))
                if len(batch) == self.batch_size_per_gpu:
                    yield batch
                    batch = []


def fixed_windows(sampler):
    """One globally ordered calibration set independent of world size."""
    windows = []
    for src, count in zip(SOURCE_NAMES, (4, 6, 4, 4, 3, 6, 5)):
        for i in range(count):
            cat = None
            if src == "wildrgbd":
                # Retain one historical anchor. Don't select the first three
                # alphabetical categories after adding 43 new categories.
                cat = (("cake", "keyboard", "stuffed_toy")[i] if len(sampler.wild_cat_names) == 46
                       else sampler.wild_cat_names[i])
            pool = sampler.wild_categories[cat] if cat else sampler.source_indices[src]
            tag = cat or src
            idx = sampler._scene_from_cycle(tag, pool, 0 if cat else i)
            seed = stable_seed("fixed", sampler.seed, tag, i) % 2**32
            windows.append((src, (idx, 0, seed)))
    if len(sampler.wild_cat_names)==46 and sampler.manifest["windows32"]:
        if windows != [(w["source"], tuple(w["planned"])) for w in sampler.manifest["windows32"]]:
            raise ValueError("A7 fixed windows differ from audited plan")
    return windows

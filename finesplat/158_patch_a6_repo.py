#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 isolated 2Xplat snapshot patch.

Only the copied runtime repo is modified.  The patch is idempotent and leaves
all non-A6 code paths unchanged.  Markers:
  [exp448-a6-sample-seed] [exp448-a6-cn-select]
  [exp448-a6-target-depth] [exp448-a6-opaque]
  [exp448-a6-step-hook] [exp448-a6-resume-sampler]
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

MARK_A6 = "[exp448-a6-target-depth]"
MARK_SEED = "[exp448-a6-sample-seed]"
MARK_STEP = "[exp448-a6-step-hook]"
MARK_RESUME = "[exp448-a6-resume-sampler]"


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"❌ A6 patch {label}: 期望唯一锚点，实际 {n} 次")
    return text.replace(old, new, 1)


def _copy_sampler(repo: Path, sampler_src: Path) -> None:
    if not sampler_src.is_file():
        raise SystemExit(f"❌ 缺 A6 sampler 源: {sampler_src}")
    dst = repo / "src" / "datasets" / "a6_step_sampler.py"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sampler_src, dst)


def _patch_base_dataset(path: Path) -> None:
    s = path.read_text(encoding="utf-8")
    if MARK_SEED not in s:
        old = '''    def _getitem_fn(self, idx):
        """Dispatch a sampler-produced index tuple to _get_views.

        Args:
            idx: A tuple of (sample_idx, dict_idx) where dict_idx selects
                the resolution/view-count bucket.

        Returns:
            The result of _get_views for the resolved parameters.
        """
        idx, dict_idx = idx
        resolution = self._resolutions[dict_idx]
        input_view = self._input_views[dict_idx]
        target_view = self._target_views[dict_idx]
        return self._get_views(idx, resolution, input_view, target_view)
'''
        new = '''    def _getitem_fn(self, idx):
        # [exp448-a6-sample-seed] Optional third tuple item seeds the per-sample
        # window choice so DDP/resume reproduces the exact same training window.
        sample_seed = None
        if len(idx) >= 3:
            idx, dict_idx, sample_seed = idx[0], idx[1], int(idx[2])
        else:
            idx, dict_idx = idx
        resolution = self._resolutions[dict_idx]
        input_view = self._input_views[dict_idx]
        target_view = self._target_views[dict_idx]
        if sample_seed is not None:
            self._a6_sample_seed = sample_seed
            state = np.random.get_state()
            np.random.seed(sample_seed)
            try:
                return self._get_views(idx, resolution, input_view, target_view)
            finally:
                np.random.set_state(state)
        return self._get_views(idx, resolution, input_view, target_view)
'''
        s = _replace_once(s, old, new, "base_dataset._getitem_fn")
    if "[exp448-a6-retry-log]" not in s:
        old2 = '''            except Exception:
                if isinstance(idx, tuple):
'''
        new2 = '''            except Exception as _a6_exc:  # [exp448-a6-retry-log]
                if getattr(self, "a6_mode", False):
                    print(f"⚠️ [A6 data] reject idx={idx}: {type(_a6_exc).__name__}: {_a6_exc}", flush=True)
                if isinstance(idx, tuple):
'''
        s = _replace_once(s, old2, new2, "base_dataset.retry_log")
    path.write_text(s, encoding="utf-8", newline="\n")


def _patch_datasets_init(path: Path) -> None:
    s = path.read_text(encoding="utf-8")
    if "[exp448-a6-sampler]" in s:
        return
    old = '''    dataset = DynamicInputDataset(config)
    batch_sampler = dataset.make_sampler(
        batch_size_per_gpu=config.training.batch_size_per_gpu,
        shuffle=shuffle,
        world_size=world_size,
        rank=rank,
        drop_last=drop_last,
    )
'''
    new = '''    dataset = DynamicInputDataset(config)
    if str(config.data.get("a6_mode", "")).lower() in ("1", "true", "on"):
        # [exp448-a6-sampler] Step-indexed six-source sampler; do not use the
        # official random sampler for A6, because WildRGB-D is a dynamic pool.
        from src.datasets.a6_step_sampler import A6StepSampler
        batch_sampler = A6StepSampler(dataset, config, world_size=world_size, rank=rank)
    else:
        batch_sampler = dataset.make_sampler(
            batch_size_per_gpu=config.training.batch_size_per_gpu,
            shuffle=shuffle,
            world_size=world_size,
            rank=rank,
            drop_last=drop_last,
        )
'''
    s = _replace_once(s, old, new, "datasets.get_train_data_loader")
    path.write_text(s, encoding="utf-8", newline="\n")


def _patch_dynamic_dataset(path: Path) -> None:
    s = path.read_text(encoding="utf-8")
    if "[exp448-a6-init]" not in s:
        old = '''        self.data_path = self._load_scene_paths(config.data.data_path)
        self._scene_len()
'''
        new = '''        self.data_path = self._load_scene_paths(config.data.data_path)
        self._scene_len()
        # [exp448-a6-init] Load the full-pool A6 manifest once per worker.
        self.a6_mode = str(config.data.get("a6_mode", "")).lower() in ("1", "true", "on")
        self.a6_context_views = int(config.data.get("a6_context_views", 10))
        self.a6_novel_views = int(config.data.get("a6_novel_views", 5))
        self.a6_scene_meta = {}
        self._a6_manifest = {}
        if self.a6_mode:
            mp = str(config.data.get("a6_manifest", "") or "")
            if not mp or not os.path.isfile(mp):
                raise FileNotFoundError(f"A6 manifest 不存在: {mp!r}")
            self._a6_manifest = json.loads(open(mp, encoding="utf-8").read())
            if self._a6_manifest.get("format") != "E6-2-A6-manifest-v1":
                raise ValueError(f"A6 manifest format 不符: {self._a6_manifest.get('format')!r}")
            source_names = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "dl3dv")
            for src, rows in (self._a6_manifest.get("source_scene_lists") or {}).items():
                for p in rows:
                    self.a6_scene_meta[os.path.normpath(os.path.abspath(p))] = {"source": src}
            for cat, rows in (self._a6_manifest.get("wildrgbd_categories") or {}).items():
                for p in rows:
                    key = os.path.normpath(os.path.abspath(p))
                    self.a6_scene_meta.setdefault(key, {})["category"] = cat
            if not self.a6_scene_meta:
                raise ValueError("A6 manifest source_scene_lists 为空")
'''
        s = _replace_once(s, old, new, "dynamic_dataset.init")
    if "[exp448-a6-opaque-loader]" not in s:
        old2 = '''    def process_frames(
'''
        helper = '''    def _a6_load_mask_file(self, path: str, orig_h: int, orig_w: int,
                            target_h: int, target_w: int, erode_px: int) -> torch.Tensor:
        # [exp448-a6-opaque-loader] Align optional masks exactly like RGB/depth.
        ext = os.path.splitext(path)[1].lower()
        if ext in (".npy", ".npz"):
            z = np.load(path, allow_pickle=False)
            arr = z[z.files[0]] if ext == ".npz" else z
        else:
            arr = np.asarray(Image.open(path).convert("L"))
        arr = np.asarray(arr)
        if arr.ndim == 3:
            arr = arr[..., 0]
        m = arr > 0
        scale = max(target_h / max(orig_h, 1), target_w / max(orig_w, 1))
        sh, sw = round(orig_h * scale), round(orig_w * scale)
        m = np.asarray(Image.fromarray((m.astype(np.uint8) * 255)).resize((sw, sh), Image.NEAREST)) > 127
        if self.config.data.square_crop:
            ch, cw = min(target_h, target_w), min(target_h, target_w)
            y0, x0 = (sh - ch) // 2, (sw - cw) // 2
            m = m[y0:y0 + ch, x0:x0 + cw]
        mt = torch.from_numpy(np.ascontiguousarray(m)).bool()
        if erode_px > 0:
            inv = (~mt).float()[None, None]
            dil = torch.nn.functional.max_pool2d(torch.nn.functional.pad(inv, (erode_px,) * 4, value=1.0),
                                                 kernel_size=2 * erode_px + 1, stride=1)
            mt = dil[0, 0] < 0.5
        return mt

    def _load_a6_opaque_mask_stack(self, frames, scene_path, source_name,
                                   scene_obj, target_h, target_w) -> torch.Tensor:
        scene_dir = os.path.dirname(scene_path)
        masks = []
        erode_px = int(self.config.data.get("a6_opaque_erode_px", 2))
        for fi, frame in enumerate(frames):
            cands = []
            keys = ("opaque_mask_path", "face_inner_mask_path", "face_mask_path") if source_name == "ue" else ("opaque_mask_path",)
            explicit = False
            for key in keys:
                if frame.get(key):
                    explicit = True
                    raw = str(frame[key]).replace("\\\\", "/")
                    p = raw if os.path.isabs(raw) else os.path.join(scene_dir, raw)
                    if os.path.isfile(p):
                        cands.append(p)
            if not cands:
                stems = [f"frame.{fi:05d}", Path(str(frame.get("file_path", ""))).stem, f"{fi:05d}"]
                dirs = []
                if source_name == "ue":
                    dirs += [os.path.join(scene_dir, "face_masks", "inner"), os.path.join(scene_dir, "face_masks")]
                if scene_obj.get("opaque_masks_dir"):
                    raw_d = str(scene_obj["opaque_masks_dir"])
                    dirs.append(raw_d if os.path.isabs(raw_d) else os.path.join(scene_dir, raw_d))
                dirs.append(os.path.join(scene_dir, "opaque_masks"))
                for d in dirs:
                    for stem in stems:
                        for ext in (".png", ".npy", ".npz"):
                            p = os.path.join(d, stem + ext)
                            if os.path.isfile(p):
                                cands.append(p)
                                break
                        if cands:
                            break
                    if cands:
                        break
            if not cands:
                if explicit:
                    raise FileNotFoundError(f"A6 显式 opaque mask 路径不存在: frame {fi} in {scene_path}")
                masks.append(torch.zeros(target_h, target_w, dtype=torch.bool))
                continue
            masks.append(self._a6_load_mask_file(
                cands[0], int(frame.get("h", target_h)), int(frame.get("w", target_w)),
                target_h, target_w, erode_px))
        return torch.stack(masks, dim=0) if masks else torch.zeros((0, target_h, target_w), dtype=torch.bool)

    def process_frames(
'''
        s = _replace_once(s, old2, helper, "dynamic_dataset.mask_loader")
    if MARK_A6 not in s:
        old3 = '''        candidate_indices = _pick_frame_window(len(frames), min_dist, max_dist)

        target_frame_idx = sorted(_select_target_frames(
            candidate_indices, target_select_type, num_views_to_target, uniform_every,
        ))

        if not target_has_input:
            candidate_indices = [x for x in candidate_indices if x not in target_frame_idx]

        input_frame_idx = sorted(_select_input_frames(
            candidate_indices, input_select_type, num_views_to_input,
        ))
        input_frame_idx = _apply_input_ordering(
            input_frame_idx,
            reverse=np.random.rand() < self.config.data.get("reverse_input_prob", 0.0),
            shuffle=np.random.rand() < self.config.data.get("shuffle_input_prob", 0.0),
        )
'''
        new3 = '''        candidate_indices = _pick_frame_window(len(frames), min_dist, max_dist)
        novel_frame_idx = None
        if getattr(self, "a6_mode", False):
            # [exp448-a6-cn-select] Explicit 10 context + 5 novel; never pad duplicates.
            from src.datasets.a6_step_sampler import choose_context_novel_indices
            if num_views_to_input != self.a6_context_views or num_views_to_target != self.a6_context_views + self.a6_novel_views:
                raise ValueError(
                    f"A6 视角桶不符: input={num_views_to_input} target={num_views_to_target} "
                    f"expected={self.a6_context_views}+{self.a6_novel_views}")
            _seed = int(getattr(self, "_a6_sample_seed", 0))
            input_frame_idx, novel_frame_idx = choose_context_novel_indices(
                candidate_indices, self.a6_context_views, self.a6_novel_views,
                input_select_type, np.random.default_rng(_seed))
            target_frame_idx = list(input_frame_idx) + list(novel_frame_idx)
        else:
            target_frame_idx = sorted(_select_target_frames(
                candidate_indices, target_select_type, num_views_to_target, uniform_every,
            ))
            if not target_has_input:
                candidate_indices = [x for x in candidate_indices if x not in target_frame_idx]
            input_frame_idx = sorted(_select_input_frames(
                candidate_indices, input_select_type, num_views_to_input,
            ))
            input_frame_idx = _apply_input_ordering(
                input_frame_idx,
                reverse=np.random.rand() < self.config.data.get("reverse_input_prob", 0.0),
                shuffle=np.random.rand() < self.config.data.get("shuffle_input_prob", 0.0),
            )
'''
        s = _replace_once(s, old3, new3, "dynamic_dataset.cn_select")
        old4 = '''        scene_name = data_json['scene_name']
        frames = data_json['frames']
        image_base_dir = scene_path.rsplit('/', 1)[0]
'''
        new4 = '''        scene_name = data_json['scene_name']
        frames = data_json['frames']
        image_base_dir = scene_path.rsplit('/', 1)[0]
        # [exp448-a6-target-depth] Source metadata is authoritative from manifest.
        _a6_source = ""
        _a6_source_id = -1
        if getattr(self, "a6_mode", False):
            _meta = self.a6_scene_meta.get(os.path.normpath(os.path.abspath(scene_path)), {})
            _a6_source = str(_meta.get("source", ""))
            _names = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "dl3dv")
            if _a6_source not in _names:
                raise ValueError(f"A6 场景未登记 source: {scene_path} meta={_meta}")
            _a6_source_id = _names.index(_a6_source)
'''
        s = _replace_once(s, old4, new4, "dynamic_dataset.source_meta")
        old5 = '''            _depth_extra = {
                "input_depth": input_depth_m * _sf,
                "input_depth_valid": input_depth_valid,
                "input_depth_scale_f": torch.full((input_depth_m.shape[0],), float(_sf)),
            }
'''
        new5 = '''            _depth_extra = {
                "input_depth": input_depth_m * _sf,
                "input_depth_valid": input_depth_valid,
                "input_depth_scale_f": torch.full((input_depth_m.shape[0],), float(_sf)),
            }
            if getattr(self, "a6_mode", False):
                target_depth_m, target_depth_valid = self._load_depth_stack(
                    [frames[i] for i in target_frame_idx], image_base_dir, target_h, target_w)
                _depth_extra.update({
                    # [exp448-a6-target-depth] Target is C(10) then N(5), same normalization.
                    "target_depth": target_depth_m * _sf,
                    "target_depth_valid": target_depth_valid,
                    "input_opaque_mask": self._load_a6_opaque_mask_stack(
                        [frames[i] for i in input_frame_idx], scene_path, _a6_source, data_json, target_h, target_w),
                    "novel_opaque_mask": self._load_a6_opaque_mask_stack(
                        [frames[i] for i in novel_frame_idx], scene_path, _a6_source, data_json, target_h, target_w),
                    "source_id": torch.tensor(int(_a6_source_id), dtype=torch.long),
                })
'''
        s = _replace_once(s, old5, new5, "dynamic_dataset.target_depth")
    path.write_text(s, encoding="utf-8", newline="\n")


def _patch_train(path: Path) -> None:
    s = path.read_text(encoding="utf-8")
    if MARK_RESUME not in s:
        old = '''    for epoch in range(1_000_000):
        set_epoch(data_loader, epoch)
'''
        new = '''    # [exp448-a6-resume-sampler] Stateless step sampler resumes at checkpoint step.
    for _a6_obj in (getattr(data_loader, "batch_sampler", None), getattr(data_loader, "sampler", None)):
        if _a6_obj is not None and hasattr(_a6_obj, "set_start_step"):
            _a6_obj.set_start_step(int(start_step))
    for epoch in range(1_000_000):
        set_epoch(data_loader, epoch)
'''
        s = _replace_once(s, old, new, "train.resume_sampler")
    if MARK_A6 not in s:
        old2 = '''    for _k in ("input_depth", "input_depth_valid", "input_depth_scale_f"):
        if _k in tensors:
            input_dict[_k[len("input_"):]] = tensors[_k]
    return input_dict, target_dict
'''
        new2 = '''    for _k in ("input_depth", "input_depth_valid", "input_depth_scale_f", "input_opaque_mask"):
        if _k in tensors:
            input_dict[_k[len("input_"):]] = tensors[_k]
    # [exp448-a6-target-depth] A5 wrapper reads target_dict['depth'/'depth_valid'].
    for _k in ("target_depth", "target_depth_valid", "novel_opaque_mask"):
        if _k in tensors:
            if _k.startswith("target_"):
                target_dict[_k[len("target_"):]] = tensors[_k]
            else:
                target_dict[_k] = tensors[_k]
    if "source_id" in tensors:
        input_dict["source_id"] = tensors["source_id"]
        target_dict["source_id"] = tensors["source_id"]
    return input_dict, target_dict
'''
        s = _replace_once(s, old2, new2, "train.build_input_target_dicts")
    if MARK_STEP not in s:
        old3 = '''            input_dict, target_dict = build_input_target_dicts(batch_data, ddp_info.device)
            model_output = forward_step(model, input_dict, target_dict, amp_context)
'''
        new3 = '''            input_dict, target_dict = build_input_target_dicts(batch_data, ddp_info.device)
            # [exp448-a6-step-hook] A6 Chamfer ramp / deterministic background step.
            _a6_model = getattr(model, "module", model)
            if hasattr(_a6_model, "set_training_step"):
                _a6_model.set_training_step(cur_step + 1)
            model_output = forward_step(model, input_dict, target_dict, amp_context)
'''
        s = _replace_once(s, old3, new3, "train.step_hook")
    path.write_text(s, encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sampler-src", default="")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sampler_src = Path(a.sampler_src).resolve() if a.sampler_src else Path(__file__).resolve().with_name("a6_step_sampler.py")
    for rel in ("src/model/model.py", "src/datasets/dynamic_dataset.py", "src/datasets/base_dataset.py",
                "src/datasets/__init__.py", "src/commands/train.py"):
        if not (repo / rel).is_file():
            raise SystemExit(f"❌ A6 patch: 缺 {repo / rel}")
    _copy_sampler(repo, sampler_src)
    _patch_base_dataset(repo / "src/datasets/base_dataset.py")
    _patch_datasets_init(repo / "src/datasets/__init__.py")
    _patch_dynamic_dataset(repo / "src/datasets/dynamic_dataset.py")
    _patch_train(repo / "src/commands/train.py")
    for rel, mark in (("src/datasets/base_dataset.py", MARK_SEED),
                      ("src/datasets/__init__.py", "[exp448-a6-sampler]"),
                      ("src/datasets/dynamic_dataset.py", MARK_A6),
                      ("src/commands/train.py", MARK_A6)):
        if mark not in (repo / rel).read_text(encoding="utf-8"):
            raise SystemExit(f"❌ A6 patch 后缺标记 {mark}: {rel}")
    print(f"✅ [A6] 隔离仓补丁完成: {repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
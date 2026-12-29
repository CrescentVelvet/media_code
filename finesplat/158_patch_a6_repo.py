#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Patch only an isolated E6-2-A6 2Xplat copy (seven-source 10+5 joint refinement).

The patch is idempotent per file (marker '# [a6-seven-v2]'), compiles every
candidate before writing, and refuses to touch a repo that is not an explicit
.a6-isolated copy without symlinks. Unknown upstream layouts fail loudly.
"""
from __future__ import annotations

import argparse
import re
import shutil
import textwrap
from pathlib import Path

MARK = "# [a6-seven-v2]"
WINDOW_STOP = "        target_images, target_intr, target_c2ws = self.process_frames("
WINDOW_PICK_RE = re.compile(
    r"^        candidate_indices = _pick_frame_window\([^\n]*\)\n", re.M)


def replace(text: str, old: str, new: str, label: str = "") -> str:
    n = text.count(old)
    if n != 1:
        raise ValueError(f"unsupported upstream anchor {label or old!r} count={n}")
    return text.replace(old, new)


def branch(text: str, start: str, stop: str, replacement: str) -> str:
    if text.count(start) != 1 or text.count(stop) != 1:
        raise ValueError(f"unknown upstream block {start[:60]!r} .. {stop[:60]!r}")
    old = text[text.index(start):text.index(stop)]
    return replace(text, old, replacement + textwrap.indent(old, "    "))


def dynamic(s: str) -> str:
    anchor = "        self._scene_len()"
    s = replace(s, anchor, anchor + '''
        self.a6_mode = config.data.get("a6_mode") == "on"
        if self.a6_mode:
            import os as _a6_os
            from a6_step_sampler import SOURCE_NAMES
            with open(config.data.a6_manifest, encoding="utf8") as fp:
                manifest = json.load(fp)
            self.a6_scene_meta = {}
            for src, paths in manifest["source_scene_lists"].items():
                if src not in SOURCE_NAMES:
                    raise ValueError(f"A6 manifest unknown source {src}")
                for path in paths:
                    self.a6_scene_meta[_a6_os.path.abspath(str(path))] = {"source": src}
            for cat, paths in manifest["wildrgbd_categories"].items():
                for path in paths:
                    key = _a6_os.path.abspath(str(path))
                    if key not in self.a6_scene_meta:
                        raise ValueError(f"A6 WildRGB-D path not in source pool: {path}")
                    self.a6_scene_meta[key]["category"] = cat
            self.a6_retry = {}
            for i, path in enumerate(self.data_path):
                meta = self.a6_scene_meta[_a6_os.path.abspath(str(path))]
                key = tuple(sorted(meta.items()))
                self.a6_retry.setdefault(key, []).append(i)''', "dataset.init")

    found = list(WINDOW_PICK_RE.finditer(s))
    if len(found) != 1:
        raise ValueError(f"unknown upstream window anchor: matches={len(found)}")
    pick = found[0].group(0)
    s = branch(s, pick, WINDOW_STOP, '''        if self.a6_mode:
            from a6_data import select
            if str(self.config.data.get("depth_mode", "off")).lower() != "on":
                raise ValueError("A6 requires data.depth_mode=on")
            if (num_views_to_input, num_views_to_target, input_select_type) != (10, 15, "uniform"):
                raise ValueError("A6 requires C10 T15 uniform")
            candidate_indices = _pick_frame_window(len(frames), min_dist, max_dist)
            src = self.a6_scene_meta[os.path.abspath(str(scene_path))]["source"]
            input_frame_idx, novel, paths = select(
                scene_path, data_json, src, candidate_indices,
                getattr(self, "_a6_sample_seed", 0),
                self.config.data.a6_scannetpp_span)
            target_frame_idx = input_frame_idx + novel
        else:
''')

    key = '"input_depth_scale_f": torch.full((input_depth_m.shape[0],), float(_sf)),'
    if s.count(key) != 1:
        raise ValueError("unknown upstream depth dict")
    i = s.index(key)
    close = s.index("\n            }", i)
    end = close + len("\n            }")
    addition = '''
            if self.a6_mode:
                from a6_data import load_targets
                _depth_extra.update(load_targets(
                    self, data_json, scene_path, src, target_frame_idx,
                    (target_h, target_w), _sf, input_depth_m, input_depth_valid))
                _depth_extra["frame_paths"] = paths'''
    return s[:end] + addition + s[end:]


def train(s: str) -> str:
    s = replace(s, "    return input_dict, target_dict", '''    for _k in ("target_depth", "target_depth_valid"):
        if _k in tensors:
            target_dict[_k[len("target_"):]] = tensors[_k]
    for _k in ("sample_seed", "region_bits", "region_present", "source_id"):
        if _k in tensors:
            input_dict[_k] = tensors[_k]
    if "source_id" in tensors:
        input_dict["opaque_mask"] = tensors["input_opaque_mask"]
        target_dict.update(depth=tensors["target_depth"], depth_valid=tensors["target_depth_valid"],
                           novel_opaque_mask=tensors["novel_opaque_mask"], source_id=tensors["source_id"])
    return input_dict, target_dict''', "build_input_target_dicts")

    s = replace(s, "    ddp_info = init_distributed(seed=777)",
                "    ddp_info = init_distributed(seed=777)\n"
                "    from a6_runtime import configure\n"
                "    configure(config, ddp_info.get('world_size'), ddp_info.get('global_rank'))",
                "init_distributed")
    s = replace(s, "    load_msg = model.load_ckpt(config.model.mvp_weights_path)",
                "    load_msg = model.load_ckpt(config.model.mvp_weights_path)\n"
                "    if load_msg is None:\n"
                "        raise RuntimeError(f'A6 起点 EMA 加载失败: {config.model.mvp_weights_path}')",
                "load_ckpt")

    s = replace(s, "    for epoch in range(1_000_000):", '''    from a6_runtime import log_batch, should_save
    data_loader.batch_sampler.set_start_step(start_step)
    for epoch in range(1_000_000):
        if cur_step >= total_forward_steps:
            return''', "training_loop")
    s = replace(s, "            model_output = forward_step(model, input_dict, target_dict, amp_context)",
                "            model.module.set_training_step(cur_step + 1)\n"
                "            model_output = forward_step(model, input_dict, target_dict, amp_context)",
                "step_hook")
    s = replace(s, "if cur_step % training_cfg.checkpoint_every == 0 or cur_step == total_forward_steps:",
                "if should_save(cur_step, training_cfg.checkpoint_every, total_forward_steps):",
                "save_condition")
    s = replace(s, "            cur_step += 1", '''            cur_step += 1
            log_batch(training_cfg, batch_data, model.module, cur_step, step_start_time)''',
                "cur_step")
    s = replace(s, "    start_step = cur_step", '''    from a6_runtime import validate_restart
    validate_restart(config, model.module, ema, optimizer, lr_scheduler, cur_step, cur_param_step)
    start_step = cur_step''', "start_step")
    s = replace(s, '                    print_rank0(f"NaN or Inf loss',
                '                    raise RuntimeError(f"NaN or Inf loss', "nan_guard")
    return s


def training_utils(s: str) -> str:
    s = replace(s, "    torch.save(checkpoint, ckpt_path)", '''    from a6_runtime import stamp
    checkpoint["a6"] = stamp(cur_step)
    torch.save(checkpoint, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)''', "save_checkpoint")
    s = s.replace("load_state_dict(checkpoint['model'], strict=False)",
                  "load_state_dict(checkpoint['model'], strict=True)")
    s = replace(s, "        checkpoint = torch.load(ckpt_path, map_location=\"cpu\")",
                "        checkpoint = torch.load(ckpt_path, map_location=\"cpu\")\n"
                "        _a6_core = model.module if isinstance(model, DDP) else model\n"
                "        _a6_core._a6_resume = {\"meta\": checkpoint.get(\"a6\"), "
                "\"path\": ckpt_path, \"ema_restored\": False}",
                "auto_resume.load")
    s = replace(s, "            ema_restored = True",
                "            ema_restored = True\n"
                "            _a6_core._a6_resume[\"ema_restored\"] = True",
                "auto_resume.ema")
    s = replace(s, "        return optimizer, lr_scheduler, forward_pass_step, param_update_step, False",
                "        _a6_core = model.module if isinstance(model, DDP) else model\n"
                "        _a6_core._a6_resume = {\"meta\": None, \"path\": None, \"ema_restored\": False}\n"
                "        return optimizer, lr_scheduler, forward_pass_step, param_update_step, False",
                "auto_resume.empty")
    return s


def patch(repo: Path) -> None:
    root = repo / "src"
    if (not (repo / ".a6-isolated").is_file() or root.is_symlink()
            or any(p.is_symlink() for p in root.rglob("*"))):
        raise ValueError("requires a private .a6-isolated copy without source symlinks")
    outputs = {}
    for rel in ("datasets/dynamic_dataset.py", "datasets/base_dataset.py",
                "datasets/__init__.py", "commands/train.py", "utils/training_utils.py"):
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        s = path.read_text(encoding="utf8")
        if MARK in s:
            continue
        if rel.endswith("dynamic_dataset.py"):
            s = dynamic(s)
        elif rel.endswith("base_dataset.py"):
            anchor = "    def __getitem__(self, idx):"
            s = replace(s, anchor, anchor + '''
        if getattr(self, "a6_mode", False):
            from a6_data import fetch
            return fetch(self, idx)''', "base_dataset.__getitem__")
        elif rel.endswith("__init__.py"):
            s = branch(s, "    batch_sampler = dataset.make_sampler(", "    return torch.utils.data.DataLoader(",
                       '''    if dataset.a6_mode:
        from a6_step_sampler import A6StepSampler
        batch_sampler = A6StepSampler(dataset, config, world_size=world_size, rank=rank)
    else:
''')
        elif rel.endswith("training_utils.py"):
            s = training_utils(s)
        else:
            s = train(s)
        compile(s, str(path), "exec")
        outputs[path] = s.rstrip() + "\n" + MARK + "\n"
    for path, s in outputs.items():
        path.write_text(s, encoding="utf8", newline="\n")
    for name in ("a6_data.py", "a6_step_sampler.py", "a6_runtime.py"):
        shutil.copyfile(Path(__file__).with_name(name), repo / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    patch(parser.parse_args().repo.resolve())

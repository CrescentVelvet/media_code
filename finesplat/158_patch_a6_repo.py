#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Isolate and patch an E6-2-A6 2Xplat copy (seven-source 10+5 joint refinement).

Two subcommands:
  --prepare-copy SRC DST   create a fresh private copy of SRC/src at DST, verify
                           it (complete, content-identical, no symlinks, not
                           hard-linked, DST outside SRC) and ONLY THEN write the
                           .a6-isolated marker. Refuses to mark an existing dir.
  --repo REPO              patch the marked isolated copy (idempotent).

The patch is idempotent per file (marker '# [a6-seven-v2]'), compiles every
candidate before writing, and supports both the local 2Xplat layout and the
H100 2Xplat_e8 layout (train.py sha256 92373446... with its own distributed
non-finite guard; frame_window_mode=random in dynamic_dataset.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import textwrap
import time
from pathlib import Path

MARK = "# [a6-seven-v2]"
MARKER_NAME = ".a6-isolated"
MARKER_MAGIC = "E6-2-A6-isolated-v1"
VGG_REL = "pretrained_weights/imagenet-vgg-verydeep-19.mat"
VGG_SHA256 = "abdb57167f82a2a1fbab1e1c16ad9373411883f262a1a37ee5db2e6fb0044695"
VGG_BYTES = 534904783
WINDOW_STOP = "        target_images, target_intr, target_c2ws = self.process_frames("
WINDOW_PICK_RE = re.compile(
    r"^        candidate_indices = _pick_frame_window\([^\n]*\)\n", re.M)
PATCH_FILES = ("datasets/dynamic_dataset.py", "datasets/base_dataset.py",
               "datasets/__init__.py", "commands/train.py", "utils/training_utils.py")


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


def tree_digest(root: Path) -> str:
    """Content hash of a directory tree (relative path + file content)."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"symlink in tree: {p}")
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _vgg_info(path: Path) -> tuple[str, int]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺感知损失权重: {path}")
    size = path.stat().st_size
    if size != VGG_BYTES:
        raise ValueError(f"VGG 权重大小不符: {path} size={size}, expected={VGG_BYTES}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest().lower()
    if sha != VGG_SHA256:
        raise ValueError(f"VGG 权重 SHA256 不符: {path} got={sha}")
    return sha, size


def prepare_isolated_copy(src: Path, dst: Path, require_vgg: bool = False,
                           vgg_source: Path | None = None) -> dict:
    """Create DST as a verified private copy of SRC/src and write the marker last."""
    src = Path(src).resolve(strict=True)
    if not (src / "src" / "model" / "model.py").is_file():
        raise FileNotFoundError(f"source is not a 2Xplat repo: {src}")
    if not src.is_dir():
        raise NotADirectoryError(src)
    dst = Path(os.path.abspath(str(dst)))
    if dst.exists():
        raise ValueError(f"refuse to mark an existing directory: {dst}")
    src_str, dst_str = str(src), str(dst)
    if dst_str == src_str or dst_str.startswith(src_str + os.sep) or src_str.startswith(dst_str + os.sep):
        raise ValueError(f"destination must be outside the source repo: {dst}")
    src_root = src / "src"
    if any(p.is_symlink() for p in src_root.rglob("*")):
        raise ValueError(f"source repo contains symlinks: {src_root}")
    src_hash = tree_digest(src_root)
    created = False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.mkdir()
        created = True
        shutil.copytree(src_root, dst / "src", symlinks=True)
        copy_root = dst / "src"
        if any(p.is_symlink() for p in copy_root.rglob("*")):
            raise ValueError("copied tree contains symlinks")
        for rel in ("model/model.py", "commands/train.py", "utils/training_utils.py",
                    "datasets/dynamic_dataset.py", "datasets/__init__.py",
                    "datasets/base_dataset.py"):
            b = copy_root / rel
            if not b.is_file():
                raise FileNotFoundError(f"copy incomplete, missing {rel}")
            if os.path.samefile(src_root / rel, b):
                raise ValueError(f"copy is hard-linked to source: {rel}")
        dst_hash = tree_digest(copy_root)
        if dst_hash != src_hash:
            raise ValueError("copied content hash mismatch")
        src_vgg = src / VGG_REL
        vgg_path = None
        if os.path.lexists(src_vgg):
            if src_vgg.is_symlink() or not src_vgg.is_file():
                raise ValueError(f"源仓 VGG 路径不是普通文件: {src_vgg}")
            vgg_path = src_vgg
        else:
            for candidate in (vgg_source, os.environ.get("A6_VGG_SOURCE")):
                if candidate and Path(candidate).is_file():
                    vgg_path = Path(candidate)
                    break
        vgg_sha = None
        vgg_bytes = 0
        if vgg_path is not None:
            vgg_sha, vgg_bytes = _vgg_info(vgg_path)
            dst_vgg = dst / VGG_REL
            dst_vgg.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(vgg_path, dst_vgg)
            got_sha, got_bytes = _vgg_info(dst_vgg)
            if got_sha != vgg_sha or got_bytes != vgg_bytes:
                raise ValueError("VGG 复制后哈希/大小不一致")
            if os.path.samefile(vgg_path, dst_vgg):
                raise ValueError("VGG 不能与源仓硬链接")
        elif require_vgg:
            raise FileNotFoundError(
                f"隔离运行仓缺 {VGG_REL}；请先在源仓准备或设置 A6_VGG_SOURCE")
        marker = {"magic": MARKER_MAGIC, "source": src_str, "source_hash": src_hash,
                  "copy_hash": dst_hash, "vgg_sha256": vgg_sha, "vgg_bytes": int(vgg_bytes),
                  "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (dst / MARKER_NAME).write_text(json.dumps(marker, sort_keys=True) + "\n", encoding="utf-8")
        return marker
    except BaseException:
        if created and dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        raise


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
            self.a6_excluded_frames = manifest.get("excluded_frames", {})
            allowed = {p for src in ("hypersim", "wildrgbd", "gobjaverse")
                       for p in manifest["source_scene_lists"].get(src, [])}
            if not set(self.a6_excluded_frames).issubset(allowed):
                raise ValueError("A6 excluded_frames contains unknown or ineligible scene")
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
                self.config.data.a6_scannetpp_span, self.a6_excluded_frames)
            target_frame_idx = input_frame_idx + novel
        else:
''')

    s = replace(s, "            _t = torch.matmul(torch.inverse(_avg).unsqueeze(0), input_c2ws)[:, :3, 3]",
                '''            if self.a6_mode:
                from a6_step_sampler import checked_camera_inverse
                _w2a = checked_camera_inverse(_avg, input_frame_idx)
            else:
                _w2a = torch.inverse(_avg)
            _t = torch.matmul(_w2a.unsqueeze(0), input_c2ws)[:, :3, 3]''', "dataset.average_camera")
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


def _harden_training_loop(s: str) -> str:
    """P0-B: global non-finite decision must precede ALL state updates.

    This consumes the original ``cur_step += 1`` line and moves it (plus the
    A6 per-sample log) after the all-reduced finite check, so a bad step does
    not advance the forward counter or write a misleading log row on any rank.
    """
    marker = "            cur_step += 1\n\n            grad_norm = 0.0\n            if is_last_accum_step:\n"
    tf_marker = "                update_ema(ema, model.module)\n"
    if marker not in s:
        raise ValueError("unknown training loop update block in train.py")
    start = s.index(marker)
    end = s.index(tf_marker, start) + len(tf_marker)
    new_block = """            grad_norm = 0.0
            if is_last_accum_step:
                loss = model_output.loss_metrics.loss
                loss_is_finite = bool(torch.isfinite(loss).all().item()) if torch.is_tensor(loss) else bool(math.isfinite(float(loss)))
                grad_norm = float("nan")
                grad_is_finite = False
                if loss_is_finite:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(
                        optim_params, max_norm=training_cfg.grad_clip_norm).item())
                    grad_is_finite = bool(math.isfinite(grad_norm))
                bad_local = 0 if (loss_is_finite and grad_is_finite) else 1
                bad_t = torch.tensor([bad_local], device=ddp_info.device, dtype=torch.int32)
                if dist.is_available() and dist.is_initialized():
                    dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)
                bad_any = int(bad_t.item()) > 0
                if bad_any:
                    optimizer.zero_grad(set_to_none=True)
                    print_rank0("")
                    print_rank0("=" * 72)
                    print_rank0(f"[exp448-nan] training stopped at forward_step={cur_step + 1}: non-finite loss/grad")
                    print_rank0(f"   loss_is_finite={loss_is_finite} grad_norm={grad_norm} bad_local={bad_local} bad_any={bad_any}")
                    print_rank0("=" * 72)
                    raise RuntimeError(
                        f"[exp448-nan] non-finite loss/grad at forward_step={cur_step + 1}, terminating on all ranks")
                optimizer.step()
                cur_param_step += 1
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()
                update_ema(ema, model.module)
            cur_step += 1
            log_batch(training_cfg, batch_data, model.module, cur_step, step_start_time)
"""
    return s[:start] + new_block + s[end:]


def _nan_guard(s: str) -> str:
    """Old layout: replace the skip-optimizer print with a hard failure.

    H100 2Xplat_e8 (train.py sha256 92373446...) already has a distributed
    non-finite loss/grad guard that all-reduces across ranks and raises
    RuntimeError without stepping scheduler/EMA or saving. Keep it verbatim.
    """
    old = '                    print_rank0(f"NaN or Inf loss'
    if s.count(old) == 1:
        return s.replace(old, '                    raise RuntimeError(f"NaN or Inf loss')
    h100_markers = ("[exp448-nan]", "non-finite loss/grad", "bad_any", "dist.all_reduce(bad_t")
    if all(m in s for m in h100_markers):
        return s
    raise ValueError("unknown non-finite loss/grad guard layout in train.py")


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
                "    configure(config, ddp_info.get('world_size'), ddp_info.get('global_rank'), "
                "repo_dir=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))",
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
    s = replace(s, "    start_step = cur_step", '''    from a6_runtime import validate_restart
    validate_restart(config, model.module, ema, optimizer, lr_scheduler, cur_step, cur_param_step)
    start_step = cur_step''', "start_step")
    s = _harden_training_loop(s)
    s = _nan_guard(s)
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
    if not (repo / MARKER_NAME).is_file():
        raise ValueError("requires a private .a6-isolated copy without source symlinks")
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("requires a private .a6-isolated copy without source symlinks")
    try:
        marker = json.loads((repo / MARKER_NAME).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid {MARKER_NAME} marker: {exc}") from exc
    if marker.get("magic") != MARKER_MAGIC:
        raise ValueError(f"unknown isolation marker magic: {marker.get('magic')!r}")
    if marker.get("vgg_sha256"):
        got_sha, _ = _vgg_info(repo / VGG_REL)
        if got_sha != str(marker["vgg_sha256"]).lower():
            raise ValueError("isolated repo VGG SHA256 changed since prepare")
    states = []
    for rel in PATCH_FILES:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        states.append(MARK in path.read_text(encoding="utf8"))
    if any(states) and not all(states):
        raise ValueError("partially patched repo (mixed markers); refusing to continue")
    if not any(states):
        if marker.get("copy_hash") != tree_digest(root):
            raise ValueError("isolated copy content changed since it was prepared "
                             "(copy_hash mismatch); create a fresh copy")
    outputs = {}
    for rel, already in zip(PATCH_FILES, states):
        if already:
            continue
        path = root / rel
        s = path.read_text(encoding="utf8")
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, help="patch this marked isolated repo")
    parser.add_argument("--prepare-copy", nargs=2, metavar=("SRC", "DST"), type=Path,
                        help="create a verified isolated copy (writes .a6-isolated last)")
    parser.add_argument("--require-vgg", action="store_true",
                        help="require and copy verified VGG19 weights into the isolated repo")
    parser.add_argument("--vgg-source", type=Path, default=None,
                        help="verified VGG19 .mat source when the source repo has none")
    a = parser.parse_args()
    if a.prepare_copy:
        if a.repo:
            raise SystemExit("❌ --prepare-copy 与 --repo 不能同时使用")
        marker = prepare_isolated_copy(a.prepare_copy[0], a.prepare_copy[1],
                                       require_vgg=a.require_vgg, vgg_source=a.vgg_source)
        print(f"✅ isolated copy ready: {a.prepare_copy[1]} source_hash={marker['source_hash'][:12]}")
        return 0
    if not a.repo:
        raise SystemExit("❌ 必须给 --repo 或 --prepare-copy SRC DST")
    patch(a.repo.resolve())
    print(f"✅ patched isolated repo: {a.repo.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

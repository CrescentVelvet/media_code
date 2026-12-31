#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A6 runtime hooks injected into an isolated 2Xplat training snapshot.

The patched train.py / training_utils.py call these functions:

* configure        - bind the OmegaConf config + DDP topology once at startup;
* stamp            - content fingerprint written into every A6 checkpoint;
* should_save      - save at every checkpoint_every plus 5K / 15K / total;
* log_batch        - per-sample JSONL row (all ranks, one file per rank);
* validate_restart - fail-closed warm-start reset / resume consistency check;
* region_metrics   - canonical per-region trusted-surface statistics.

Fingerprint policy (second-round review P0-F): paths are traceability only;
the identity of a run is the content hash of the start EMA, manifest, training
list, locked calibration file, recipe hyper-parameters and the code snapshot.
Two independent output directories with identical contents therefore resume
each other. The only legacy transition is the pinned 4104 recovery below.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

FORMAT = "E6-2-A6-ckpt-v2"
BG_VERSION = "a6-bg-v1"
SAMPLER_VERSION = "a6-sampler-v2"
CODE_VERSION = "a6-seven-v2"
EXTRA_SAVE_STEPS = (5000, 15000)
SOURCE_NAMES = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv")
REGIONS = ("face", "body", "hand", "wall", "floor", "opaque")
VGG_REL = "pretrained_weights/imagenet-vgg-verydeep-19.mat"
VGG_SHA256 = "abdb57167f82a2a1fbab1e1c16ad9373411883f262a1a37ee5db2e6fb0044695"
VGG_BYTES = 534904783

# Files whose content defines the A6 code snapshot (all present in $SNAP).
CODE_FILES = (
    "a6_data.py", "a6_step_sampler.py", "a6_runtime.py",
    "156_register_a6_model.py", "157_prepare_a6_data.py", "158_patch_a6_repo.py",
    "159_check_a6.py", "160_eval_a6.py", "161_calibrate_a6.py", "162_prepare_a6_hs_masks.py",
    "13_exp448_train.py", "13b_build_run_yaml.py",
    "147_register_a5_model.py", "143_a4_geometry_core.py", "144_train_a4.py",
    "145_eval_a4.py", "11_known_camera_two_expert.py", "12_register_known_camera_model.py",
)

_CTX: dict[str, Any] = {"config": None, "world_size": 1, "rank": 0, "code_dir": None, "repo_dir": None}
_HASH_CACHE: dict[Any, str] = {}
_MISSING = object()

# Numerical hyper-parameters that define a run. Path-valued keys are
# deliberately NOT in this list (they are bound via content hashes instead).
FP_KEYS = (
    "training.train_steps", "training.lr", "training.warmup", "training.scheduler_type",
    "training.batch_size_per_gpu", "training.grad_accum_steps", "training.grad_clip_norm",
    "training.weight_decay", "training.beta1", "training.beta2",
    "training.use_amp", "training.amp_dtype",
    "training.l2_loss_weight", "training.lpips_loss_weight", "training.perceptual_loss_weight",
    "training.trans_loss_weight", "training.rot_loss_weight", "training.intrinsics_loss_weight",
    "training.a6_context_weight", "training.a6_novel_weight", "training.a6_perceptual_weight",
    "training.a6_input_distance_weight", "training.a6_target_depth_weight",
    "training.a6_coverage_weight", "training.a6_chamfer_weight",
    "training.a6_coverage_goal_opaque", "training.a6_coverage_goal_regular",
    "training.a6_depth_alpha_min", "training.a6_depth_smooth_beta",
    "training.a6_chamfer_start_step", "training.a6_chamfer_ramp_end",
    "training.a6_chamfer_grid_side", "training.a6_chamfer_max_normalized",
    "training.a6_dl_soft_min", "training.a6_dl_soft_scale",
    "training.a6_random_bg_prob", "training.a6_random_bg_seed",
    "training.num_views", "training.target_views",
    "training.a6_visibility_tau_abs_m", "training.a6_visibility_tau_rel",
    "training.a6_visibility_tau_abs_m_by_source", "training.a6_visibility_tau_rel_by_source",
    "training.a6_visibility_multi", "training.a6_visibility_single",
    "training.a6_visibility_occluded", "training.a6_visibility_unknown",
    "data.seed", "data.a6_mode", "data.a6_scannetpp_span",
    "data.a6_context_views", "data.a6_novel_views", "data.a6_opaque_erode_px",
    "data.window_min_dist", "data.window_max_dist",
    "data.input_frame_select_type", "data.target_frame_select_type", "data.target_has_input",
    "data.resize_h", "data.resize_w", "data.depth_mode", "data.depth_erode_px",
    "data.square_crop", "data.scene_scale",
    "model.patch_size", "model.gaussians_per_patch", "model.gaussians.sh_degree",
    "model.gaussians.near_plane", "model.gaussians.far_plane",
    "model.gaussians.scale_bias", "model.gaussians.opacity_bias", "model.gaussians.max_dist",
)

_FP_COMPARE = ("format", "sampler", "bg", "code", "manifest_sha256", "init_ckpt_sha256",
               "calibration_sha256", "data_list_sha256", "recipe_sha256", "code_sha256",
               "run_repo_sha256", "vgg_sha256")


def _get(obj: Any, dotted: str, default: Any = None) -> Any:
    cur = obj
    for part in dotted.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(part, default)
        elif hasattr(cur, "get") and not isinstance(cur, (list, tuple)):
            try:
                cur = cur.get(part, default)
            except Exception:
                cur = getattr(cur, part, default)
        else:
            cur = getattr(cur, part, default)
        if cur is default:
            return default
    return cur


def _plain(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "items"):
        try:
            return {str(k): _plain(x) for k, x in v.items()}
        except Exception:
            pass
    if hasattr(v, "__iter__"):
        try:
            return [_plain(x) for x in v]
        except Exception:
            pass
    return str(v)


def _sha256(path: Any) -> str:
    if not path:
        return ""
    p = os.path.abspath(str(path))
    if os.path.isdir(p):
        return ""
    if not os.path.isfile(p):
        raise FileNotFoundError(f"A6 指纹文件不存在: {p}")
    st = os.stat(p)
    # Include inode/mtime/size so replacing a file (especially VGG) during
    # one process cannot reuse a stale content hash.
    key = (p, int(st.st_size), int(getattr(st, "st_mtime_ns", 0)),
           int(getattr(st, "st_ino", 0)))
    if key in _HASH_CACHE:
        return _HASH_CACHE[key]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


def _run_tree_digest(root: Any) -> str:
    """Hash training-relevant source files, ignoring caches and volatile outputs."""
    base = Path(root) / "src"
    if not (base / "model" / "model.py").is_file():
        raise FileNotFoundError(f"运行仓缺少 src/model/model.py: {base}")
    h = hashlib.sha256()
    for path in sorted(base.rglob("*")):
        if any(part == "__pycache__" for part in path.parts) or path.suffix in (".pyc", ".pyo"):
            continue
        if path.is_symlink():
            raise ValueError(f"运行仓训练源码含 symlink: {path}")
        if not path.is_file():
            continue
        rel = path.relative_to(base).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def run_repo_hash(run_repo: Any) -> str:
    if not run_repo:
        raise FileNotFoundError("fingerprint 需要实际运行仓路径")
    return _run_tree_digest(run_repo)


def vgg_sha256(run_repo: Any) -> str:
    """Validate the isolated run repo's VGG19 resource and return its SHA256."""
    if not run_repo:
        raise FileNotFoundError("VGG 校验需要实际运行仓路径")
    path = Path(run_repo) / VGG_REL
    if path.is_symlink():
        raise ValueError(f"隔离运行仓 VGG 不能是 symlink: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"隔离运行仓缺感知损失权重: {path}")
    size = path.stat().st_size
    if size != VGG_BYTES:
        raise ValueError(f"VGG 权重大小不符: {path} size={size}, expected={VGG_BYTES}")
    got = _sha256(path).lower()
    if got != VGG_SHA256:
        raise ValueError(f"VGG 权重 SHA256 不符: {path} got={got} expected={VGG_SHA256}")
    return got


def validate_vgg(run_repo: Any) -> str:
    return vgg_sha256(run_repo)


# Fields that are intentionally different between a 5K stop and a 20K resume
# (or between two content-idempotent output/repo directories).  Content files
# (manifest/data/init/calibration/code/VGG) are bound separately by hashes.
_CONFIG_EXCLUDE_EXACT = {
    "training.stop_steps", "training.reset_training_state", "training.resume_ckpt",
    "training.checkpoint_dir", "training.checkpoint_every", "training.a6_log_dir",
    "training.a6_code_dir", "training.a6_calibration_file", "training.a6_init_ckpt",
    "training.a6_log_every", "training.print_every", "training.wandb_log_every",
    "training.num_workers", "training.prefetch_factor", "training.pin_memory",
    "training.persistent_workers", "training.api_key_path",
    "model.mvp_weights_path", "data.a6_manifest", "data.data_path",
    "data.a4_manifest", "data.a2_list", "data.wild_raw_root", "data.scan_root",
}


def _config_key_excluded(path: str) -> bool:
    low = path.lower()
    if low in _CONFIG_EXCLUDE_EXACT:
        return True
    leaf = low.rsplit(".", 1)[-1]
    if leaf.startswith("wandb_") or leaf.startswith("log_") or leaf.startswith("print_"):
        return True
    if leaf.endswith(("_path", "_dir", "_root", "_file", "_list")):
        return True
    if leaf in ("stop_steps", "reset_training_state", "checkpoint_every",
                "a6_manifest", "a4_manifest", "mvp_weights_path", "init_ckpt"):
        return True
    return False


def _flatten_effective(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for k in sorted(value):
            _flatten_effective(f"{prefix}.{k}" if prefix else str(k), value[k], out)
        return
    if isinstance(value, (list, tuple)):
        # Preserve order: ordered lists such as target_views are semantic.
        out[prefix] = _plain(value)
        return
    out[prefix] = _plain(value)


def effective_config(config: Any) -> dict[str, Any]:
    """Canonical effective config for recovery/calibration fingerprints (P0-F).

    Starts from the complete resolved config and removes only documented
    path/output/stage-stop fields.  This catches semantic switches such as
    ``model.gaussians.scale_max``, ``data.align_to_pixel`` and
    ``data.shuffle_input_prob`` that are easy to miss in a hand-picked allowlist.
    """
    raw = _plain(config)
    if not isinstance(raw, dict):
        raw = {"_root": raw}
    flat: dict[str, Any] = {}
    _flatten_effective("", raw, flat)
    return {k: v for k, v in sorted(flat.items()) if not _config_key_excluded(k)}


def config_fingerprint(config: Any) -> dict[str, Any]:
    """Path-free canonical recipe fingerprint over the effective config."""
    values = effective_config(config)
    blob = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {"sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(), "values": values}


def code_hash(code_dir: Any) -> str:
    """Content hash of the A6 code snapshot files (all must be present)."""
    root = os.path.abspath(str(code_dir))
    h = hashlib.sha256()
    missing = []
    for name in CODE_FILES:
        p = os.path.join(root, name)
        if not os.path.isfile(p):
            missing.append(name)
            continue
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(open(p, "rb").read()).digest())
    if missing:
        raise FileNotFoundError(f"A6 代码快照缺文件 ({root}): {missing}")
    return h.hexdigest()


# One immutable calibration/4K lineage. These are the original artifact hashes,
# not values inferred from the caller's checkpoint. Never rewrite either file.
ORIGINAL_CODE = "75b304a467983af58d4ee00cf8cc3d6aac5ff56d8ead09b22b709d9d2f0123e4"
ORIGINAL_CALIB = "17f8f7a41f8f2f137c70dc0c6f54a21c694019f70ead6eaf00bf962999929a15"
ORIGINAL_4K = "6fdd8cec50d97a7de906cf436be23b90ca1a266480056e8938b12e3a9a0ba741"
ORIGINAL_TREE = "e87f38466f8c0ee23605dfca3f14d15b4fc923809f891e2babc5fa6535450eb0"
RECOVERY_TREE = "7f6704a300835b0940f82e6324861863810d817317777f8219069464c9739abc"


def recovery_tree(root, *, original=False):
    """Hash all frozen Python files, including auxiliary files outside CODE_FILES."""
    h = hashlib.sha256()
    for path in sorted(Path(root).glob("*.py")):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"invalid recovery member {path}")
        data = path.read_bytes()
        if not original and path.name == "a6_runtime.py":
            # Omit only the digest literal itself to break self-reference.
            line = f'RECOVERY_TREE = "{RECOVERY_TREE}"'.encode()
            if data.count(line) != 1:
                raise ValueError("unexpected recovery digest declaration")
            data = data.replace(line, b'RECOVERY_TREE = ""')
        h.update(f"{hashlib.sha256(data).hexdigest()}  {path.name}\n".encode())
    return h.hexdigest()


def check_recovery_code(code_dir, repo, old_code, calib_sha):
    if old_code != ORIGINAL_CODE or calib_sha != ORIGINAL_CALIB:
        raise ValueError("unexpected source code or calibration for 4104 recovery")
    if recovery_tree(code_dir) != RECOVERY_TREE:
        raise ValueError("unrecognized 4104 recovery snapshot")
    # These three files are imported from the run repo root, outside src/.
    for name in ("a6_data.py", "a6_runtime.py", "a6_step_sampler.py"):
        actual = Path(repo) / name
        if actual.is_symlink() or actual.read_bytes() != (Path(code_dir) / name).read_bytes():
            raise ValueError(f"4104 runtime copy mismatch: {name}")


def check_recovery_checkpoint(saved, current, path, step, param_step, epoch, config):
    """Accept exactly one code delta. All other fingerprint fields compare normally."""
    if (step, param_step, epoch, _CTX["world_size"]) != (4000, 4000, 4000, 8):
        raise ValueError("4104 recovery requires 4K optimizer/scheduler and eight ranks")
    if (_get(config, "training.stop_steps"), _get(config, "training.train_steps")) != (5000, 20000):
        raise ValueError("4104 recovery requires a 5K stop on the 20K schedule")
    if _sha256(path) != ORIGINAL_4K:
        raise ValueError("4104 recovery checkpoint SHA256 mismatch")
    root = current["paths"]["code_dir"]
    check_recovery_code(root, current["paths"]["run_repo"],
                        saved.get("code_sha256"), current["calibration_sha256"])
    if current["code_sha256"] != code_hash(root):
        raise ValueError("4104 recovery code changed")
    expected = dict(saved, code_sha256=current["code_sha256"])
    diffs = _diff_fp(expected, current)
    if diffs:
        raise ValueError("4104 recovery fingerprint mismatch: " + "; ".join(diffs))


def _code_dir(config: Any = None, code_dir: Any = None) -> str:
    if code_dir:
        return os.path.abspath(str(code_dir))
    if config is not None:
        d = _get(config, "training.a6_code_dir", "") or ""
        if d:
            return os.path.abspath(str(d))
    return os.path.dirname(os.path.abspath(__file__))


def fingerprint(config: Any, code_dir: Any = None, repo_dir: Any = None) -> dict[str, Any]:
    cf = config_fingerprint(config)
    manifest = _get(config, "data.a6_manifest", "") or ""
    init = _get(config, "training.a6_init_ckpt", "") or _get(config, "model.mvp_weights_path", "") or ""
    calib = _get(config, "training.a6_calibration_file", "") or ""
    data_list = _get(config, "data.data_path", "") or ""
    cdir = _code_dir(config, code_dir)
    rdir = os.path.abspath(str(repo_dir)) if repo_dir else ""
    rp_hash = run_repo_hash(rdir) if rdir else ""
    vg_hash = vgg_sha256(rdir) if rdir else ""
    return {
        "format": FORMAT,
        "sampler": SAMPLER_VERSION,
        "bg": BG_VERSION,
        "code": CODE_VERSION,
        "manifest_sha256": _sha256(manifest),
        "init_ckpt_sha256": _sha256(init),
        "calibration_sha256": _sha256(calib),
        "data_list_sha256": _sha256(data_list),
        "recipe_sha256": cf["sha256"],
        "code_sha256": code_hash(cdir),
        "run_repo_sha256": rp_hash,
        "vgg_sha256": vg_hash,
        "config_values": cf["values"],
        # Traceability only - never compared across output directories.
        "paths": {"manifest": str(manifest), "init_ckpt": str(init), "calibration": str(calib),
                  "data_list": str(data_list), "code_dir": cdir,
                  "run_repo": rdir, "vgg": (os.path.join(rdir, VGG_REL) if rdir else "")},
    }


def configure(config: Any, world_size: int | None = None, rank: int | None = None,
              code_dir: Any = None, repo_dir: Any = None) -> dict[str, Any]:
    """Bind the run config and DDP topology; call once per process before training."""
    if world_size is None:
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    if rank is None:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    rdir = os.path.abspath(str(repo_dir)) if repo_dir else None
    _CTX.update(config=config, world_size=int(world_size), rank=int(rank),
                code_dir=code_dir, repo_dir=rdir)
    _HASH_CACHE.clear()
    return fingerprint(config, code_dir, rdir)


def stamp(step: int) -> dict[str, Any]:
    cfg = _CTX.get("config")
    if cfg is None:
        raise RuntimeError("a6_runtime.configure() 尚未调用：禁止写无指纹的 A6 checkpoint")
    return {
        "format": FORMAT,
        "step": int(step),
        "world_size": int(_CTX["world_size"]),
        "fingerprint": fingerprint(cfg, _CTX.get("code_dir"), _CTX.get("repo_dir")),
    }


def should_save(step: int, checkpoint_every: int, total_steps: int,
                extra_steps: tuple[int, ...] = EXTRA_SAVE_STEPS) -> bool:
    """Every N steps, the explicit 5K/15K gates, and the stop step."""
    step, total = int(step), int(total_steps)
    every = max(1, int(checkpoint_every))
    return step == total or step % every == 0 or step in set(int(x) for x in extra_steps)


# ---------------------------------------------------------------------------
# Canonical per-region statistics (shared by 156 loss stats and log_batch)
# ---------------------------------------------------------------------------

def _as_bvt(x: Any, name: str) -> torch.Tensor | None:
    """Normalise (B,V,1,H,W) / (B,V,H,W) to (B,V,H,W) and assert rank."""
    if x is None:
        return None
    if not torch.is_tensor(x):
        raise TypeError(f"{name} 应为张量，收到 {type(x).__name__}")
    t = x
    if t.ndim == 5:
        if t.shape[2] != 1:
            raise ValueError(f"{name} 5D 形状应为 (B,V,1,H,W)，收到 {tuple(t.shape)}")
        t = t[:, :, 0]
    if t.ndim != 4:
        raise ValueError(f"{name} 应为 (B,V,H,W)（或 5D 单通道），收到 {tuple(t.shape)}")
    return t


def region_metrics(region_bits: Any, region_present: Any,
                   alpha_c: Any, alpha_n: Any,
                   input_valid: Any, target_valid: Any,
                   context_views: int) -> dict[str, dict[str, Any]]:
    """Per-region trusted-surface statistics (after erosion, valid-depth gated).

    Shapes:  region_bits (B,15,H,W) uint8; region_present (B,15);
             alpha_c (B,C,H,W); alpha_n (B,N,H,W);
             input_valid (B,C,1,H,W) or (B,C,H,W);
             target_valid (B,C+N,1,H,W) or (B,C+N,H,W).
    All per-view tensors are explicitly reduced to (B,V,H,W) before any
    element-wise product so (V,1,H,W) x (V,H,W) can never broadcast across V.
    """
    out = {name: {"annotated_views": 0, "nonempty_views": 0, "c_nonempty_views": 0,
                  "n_nonempty_views": 0, "pixels": 0, "alpha_lt_098": 0,
                  "alpha_lt_098_frac": None} for name in REGIONS}
    if region_bits is None:
        return out
    c = int(context_views)
    rb = region_bits.detach()
    if rb.ndim == 3:
        rb = rb.unsqueeze(0)
    if rb.ndim != 4:
        raise ValueError(f"region_bits 应为 (B,15,H,W)，收到 {tuple(rb.shape)}")
    rb = rb.to(torch.uint8)
    B, V, H, W = (int(x) for x in rb.shape)
    rp = region_present.detach() if region_present is not None else None
    if rp is not None:
        if rp.ndim == 1:
            rp = rp.unsqueeze(0)
        if tuple(rp.shape) != (B, V):
            raise ValueError(f"region_present 形状应为 {(B, V)}，收到 {tuple(rp.shape)}")
    ac = _as_bvt(alpha_c, "alpha_c")
    an = _as_bvt(alpha_n, "alpha_n")
    cv = _as_bvt(input_valid, "input_valid")
    tv = _as_bvt(target_valid, "target_valid")
    if ac is not None and tuple(ac.shape) != (B, c, H, W):
        raise ValueError(f"alpha_c 形状应为 {(B, c, H, W)}，收到 {tuple(ac.shape)}")
    if an is not None and tuple(an.shape) != (B, V - c, H, W):
        raise ValueError(f"alpha_n 形状应为 {(B, V - c, H, W)}，收到 {tuple(an.shape)}")
    if cv is not None and tuple(cv.shape) != (B, c, H, W):
        raise ValueError(f"input_valid 形状应为 {(B, c, H, W)}，收到 {tuple(cv.shape)}")
    if tv is not None and tuple(tv.shape) != (B, V, H, W):
        raise ValueError(f"target_valid 形状应为 {(B, V, H, W)}，收到 {tuple(tv.shape)}")
    cvm = cv.bool() if cv is not None else torch.ones((B, c, H, W), dtype=torch.bool, device=rb.device)
    nvm = (tv[:, c:c + (V - c)].bool() if tv is not None
           else torch.ones((B, V - c, H, W), dtype=torch.bool, device=rb.device))
    acf = ac.float() if ac is not None else None
    anf = an.float() if an is not None else None
    for k, name in enumerate(REGIONS):
        bit = 1 << k
        rec = out[name]
        low = total = 0
        for bi in range(B):
            mask = (rb[bi] & bit) != 0                     # (V,H,W)
            annot = ((rp[bi] & bit) != 0) if rp is not None else mask.flatten(1).any(1)
            nonempty = mask.flatten(1).any(1)              # (V,)
            rec["annotated_views"] += int(annot.sum().item())
            rec["nonempty_views"] += int((annot & nonempty).sum().item())
            rec["c_nonempty_views"] += int((annot[:c] & nonempty[:c]).sum().item())
            rec["n_nonempty_views"] += int((annot[c:] & nonempty[c:]).sum().item())
            mc = mask[:c] & cvm[bi]                        # (C,H,W)
            mn = mask[c:] & nvm[bi]                        # (N,H,W)
            pc, pn = int(mc.sum().item()), int(mn.sum().item())
            rec["pixels"] += pc + pn
            if acf is not None and anf is not None:
                assert tuple(acf[bi].shape) == tuple(mc.shape), (tuple(acf[bi].shape), tuple(mc.shape))
                assert tuple(anf[bi].shape) == tuple(mn.shape), (tuple(anf[bi].shape), tuple(mn.shape))
                low += int(((acf[bi] < 0.98) & mc).sum().item())
                low += int(((anf[bi] < 0.98) & mn).sum().item())
                total += pc + pn
        rec["alpha_lt_098"] = low
        rec["alpha_lt_098_frac"] = (float(low) / float(total)) if total else None
    return out


# ---------------------------------------------------------------------------
# Per-sample JSONL log (all ranks, one file per rank)
# ---------------------------------------------------------------------------

def _current_rank() -> int:
    if torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return int(_CTX.get("rank", 0))


def _log_dir() -> str:
    cfg = _CTX.get("config")
    directory = _get(cfg, "training.a6_log_dir", "") if cfg is not None else ""
    if not directory:
        ckpt = _get(cfg, "training.checkpoint_dir", "") if cfg is not None else ""
        directory = os.path.dirname(os.path.abspath(ckpt)) if ckpt else os.getcwd()
    os.makedirs(directory, exist_ok=True)
    return str(directory)


def _at(value: Any, i: int) -> Any:
    if isinstance(value, torch.Tensor):
        v = value.detach().cpu()
        if v.ndim == 0:
            return v.item()
        if v.shape[0] > i:
            return v[i].reshape(-1).tolist() if v.ndim > 1 else v[i].item()
        return None
    if isinstance(value, (list, tuple)):
        return value[i] if i < len(value) else None
    return value


def _to_jsonable(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        if v.numel() == 1:
            return float(v.detach().float().item())
        return v.detach().cpu().tolist()
    if isinstance(v, dict):
        return {str(k): _to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    try:
        return float(v)
    except Exception:
        return str(v)


def log_batch(training_cfg: Any, batch_data: dict, model: Any, cur_step: int,
              step_start_time: float | None = None, log_every: int = 1) -> None:
    """Append one row per local sample to <run_dir>/a6_samples_rank{rank}.jsonl.

    The model's canonical region statistics were computed on the model device
    and are reused for the normal B=1 case.  The recomputation fallback moves
    every participating tensor (including CPU DataLoader masks) to the alpha
    device before calling ``region_metrics``; never mix CPU masks with CUDA
    alpha tensors.
    """
    try:
        step = int(cur_step)
        if log_every > 1 and step % int(log_every) != 0:
            return
        rank = _current_rank()
        raw_stats = getattr(model, "_a6_last_stats", {}) or {}
        stats = _to_jsonable(raw_stats)
        tensors = {k: v for k, v in batch_data.items() if isinstance(v, torch.Tensor)}
        bs = int(tensors["source_id"].reshape(-1).shape[0]) if "source_id" in tensors else 1
        c = int(_get(_CTX.get("config"), "data.a6_context_views", 10))
        rb = batch_data.get("region_bits")
        rp = batch_data.get("region_present")
        ac = getattr(model, "_a6_alpha_c", None)
        an = getattr(model, "_a6_alpha_n", None)
        model_regions = raw_stats.get("regions") if isinstance(raw_stats, dict) else None
        path = os.path.join(_log_dir(), f"a6_samples_rank{rank}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            for b in range(bs):
                sid = _at(batch_data.get("source_id"), b)
                source = (SOURCE_NAMES[int(sid)] if isinstance(sid, (int, float))
                          and int(sid) < len(SOURCE_NAMES) else str(sid))
                retries_raw = _at(batch_data.get("retries"), b)
                retries = retries_raw
                if isinstance(retries_raw, str):
                    try:
                        retries = json.loads(retries_raw)
                    except Exception:
                        retries = retries_raw
                rec = {
                    "step": step, "rank": rank, "source": source,
                    "scene": _at(batch_data.get("scene_path"), b),
                    "planned": _at(batch_data.get("planned_path"), b),
                    "sample_seed": _at(batch_data.get("sample_seed"), b),
                    "retry_count": len(retries) if isinstance(retries, (list, tuple)) else 0,
                    "retries": retries,
                    "stats": stats,
                    "elapsed_s": (time.time() - float(step_start_time)) if step_start_time else None,
                }
                for key in ("input_indices", "target_indices"):
                    t = batch_data.get(key)
                    if isinstance(t, torch.Tensor) and t.ndim >= 2:
                        rec[key] = t.detach()[b].reshape(-1).cpu().tolist()
                try:
                    if isinstance(model_regions, dict) and bs == 1:
                        rec["regions"] = _to_jsonable(model_regions)
                        rec["regions_source"] = "model_stats"
                    elif isinstance(rb, torch.Tensor) and rb.shape[0] > b:
                        def _slice(x):
                            return (x[b:b + 1] if isinstance(x, torch.Tensor) else None)
                        # Prefer the model alpha device; all masks are moved there.
                        if isinstance(ac, torch.Tensor):
                            dev = ac.device
                        elif isinstance(an, torch.Tensor):
                            dev = an.device
                        else:
                            dev = rb.device
                        def _to_dev(x):
                            t = _slice(x)
                            return t.to(dev) if t is not None else None
                        rec["regions"] = region_metrics(
                            _to_dev(rb), _to_dev(rp), _to_dev(ac), _to_dev(an),
                            _to_dev(batch_data.get("input_depth_valid")),
                            _to_dev(batch_data.get("target_depth_valid")), c)
                        rec["regions_source"] = "recomputed"
                except Exception as exc:
                    rec["regions_error"] = f"{type(exc).__name__}: {exc}"
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:  # logging must never kill a multi-GPU run
        print(f"⚠️ [A6] log_batch 失败（不影响训练）: {type(exc).__name__}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Restart validation (fail closed)
# ---------------------------------------------------------------------------

def _diff_fp(saved: dict, cur: dict) -> list[str]:
    diffs: list[str] = []
    for key in _FP_COMPARE:
        if saved.get(key) != cur.get(key):
            diffs.append(f"{key}: {saved.get(key)!r} != {cur.get(key)!r}")
    if saved.get("recipe_sha256") != cur.get("recipe_sha256"):
        sv = saved.get("config_values") or {}
        cv = cur.get("config_values") or {}
        for k in sorted(set(sv) | set(cv)):
            if sv.get(k) != cv.get(k):
                diffs.append(f"config.{k}: {sv.get(k)!r} != {cv.get(k)!r}")
    return diffs


def _same_state(a: torch.nn.Module, b: torch.nn.Module) -> str | None:
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    if set(pa) != set(pb):
        return f"keys differ ({len(pa)} vs {len(pb)})"
    for k in pa:
        if pa[k].shape != pb[k].shape:
            return f"shape mismatch at {k}: {tuple(pa[k].shape)} vs {tuple(pb[k].shape)}"
        if not torch.equal(pa[k].detach(), pb[k].detach()):
            return f"values differ at {k}"
    return None


def validate_restart(config: Any, model: Any, ema: Any, optimizer: Any, lr_scheduler: Any,
                     cur_step: int, param_step: int) -> dict[str, Any]:
    """Verify either a clean 0-step warm start or an exact checkpoint resume."""
    info = getattr(model, "_a6_resume", None)
    if not isinstance(info, dict):
        raise RuntimeError("A6 auto_resume_job 未记录 checkpoint 元数据（158 补丁未生效？）")
    reset = bool(_get(config, "training.reset_training_state", False))
    cur_step, param_step = int(cur_step), int(param_step)
    report: dict[str, Any] = {
        "reset_training_state": reset, "step": cur_step, "param_step": param_step,
        "checkpoint": info.get("path"),
    }
    if reset:
        problems: list[str] = []
        if cur_step != 0 or param_step != 0:
            problems.append(f"step/param_step={cur_step}/{param_step} != 0/0")
        if len(optimizer.state) != 0:
            problems.append(f"optimizer 已有 {len(optimizer.state)} 组状态（应重新初始化为空）")
        last_epoch = int(getattr(lr_scheduler, "last_epoch", 0))
        if last_epoch not in (0, -1):
            problems.append(f"lr_scheduler.last_epoch={last_epoch} != 0")
        init = (_get(config, "training.a6_init_ckpt", "") or _get(config, "model.mvp_weights_path", ""))
        if not init or not os.path.isfile(str(init)):
            problems.append(f"起点 EMA 文件不存在: {init!r}")
        diff = _same_state(model, ema) if model is not None and ema is not None else "missing ema"
        if diff is not None:
            problems.append(f"新 EMA 未等于模型: {diff}")
        if problems:
            raise RuntimeError("A6 0 步重置校验失败: " + "; ".join(problems))
        report["init_ckpt"] = str(init)
    else:
        meta = info.get("meta")
        if not isinstance(meta, dict) or meta.get("format") != FORMAT:
            raise RuntimeError(
                f"A6 resume 但 checkpoint 无 {FORMAT} 指纹（{info.get('path')}）；拒绝把旧格式当断点续训")
        if not info.get("ema_restored"):
            raise RuntimeError("A6 resume 未从 checkpoint 恢复 EMA")
        if cur_step <= 0:
            raise RuntimeError(f"A6 resume 的 cur_step={cur_step} 必须 > 0")
        if len(optimizer.state) == 0:
            raise RuntimeError("A6 resume 的 optimizer 状态为空")
        cur_fp = fingerprint(config, _CTX.get("code_dir"), _CTX.get("repo_dir"))
        saved = meta.get("fingerprint") or {}
        diffs = _diff_fp(saved, cur_fp)
        if (diffs and saved.get("code_sha256") == ORIGINAL_CODE
                and cur_fp["code_sha256"] != ORIGINAL_CODE
                and cur_fp["calibration_sha256"] == ORIGINAL_CALIB):
            check_recovery_checkpoint(saved, cur_fp, info.get("path"), cur_step, param_step,
                                      getattr(lr_scheduler, "last_epoch", None), config)
            report["recovery_4104"] = {"from": ORIGINAL_CODE, "to": cur_fp["code_sha256"],
                                       "original_4k": ORIGINAL_4K}
        elif diffs:
            raise RuntimeError("A6 resume 指纹不一致（快照/配方/标定/起点必须一致）:\n  " + "\n  ".join(diffs[:20]))
        if int(meta.get("step", -1)) != cur_step:
            raise RuntimeError(f"A6 resume 元数据 step={meta.get('step')} != 当前 {cur_step}")
        if int(meta.get("world_size", -1)) != int(_CTX["world_size"]):
            raise RuntimeError(
                f"A6 resume world_size={meta.get('world_size')} != {_CTX['world_size']}")
        train_steps = int(_get(config, "training.train_steps", 0) or 0)
        if train_steps and cur_step > train_steps * max(1, int(_get(config, "training.grad_accum_steps", 1) or 1)):
            raise RuntimeError(f"A6 resume step {cur_step} 超过 cosine horizon {train_steps}")
    model._a6_restart_report = report
    print(f"✅ [A6] restart 校验通过: {json.dumps(report, ensure_ascii=False)}", flush=True)
    return report

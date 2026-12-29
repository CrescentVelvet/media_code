#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A6 runtime hooks injected into an isolated 2Xplat training snapshot.

The patched ``train.py`` / ``training_utils.py`` call these functions:

* ``configure``       - bind the OmegaConf config and DDP rank once at startup;
* ``stamp``           - fingerprint written into every A6 checkpoint;
* ``should_save``     - save at every ``checkpoint_every`` plus 5K / 15K / total;
* ``log_batch``       - per-sample JSONL row (all ranks, one file per rank);
* ``validate_restart``- fail-closed warm-start reset / resume consistency check.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

import torch

FORMAT = "E6-2-A6-ckpt-v2"
BG_VERSION = "a6-bg-v1"
SAMPLER_VERSION = "a6-sampler-v2"
CODE_VERSION = "a6-seven-v2"
EXTRA_SAVE_STEPS = (5000, 15000)
SOURCE_NAMES = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "scannetpp", "dl3dv")
REGIONS = ("face", "body", "hand", "wall", "floor", "opaque")

_CTX: dict[str, Any] = {"config": None, "world_size": 1, "rank": 0}
_HASH_CACHE: dict[str, str] = {}
_MISSING = object()

# Everything that changes the numerical meaning of a run. Deliberately excludes
# stop_steps / resume_ckpt / reset_training_state / log paths so the 5K->20K
# resume of one 20K cosine cycle keeps the same fingerprint.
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
    "training.a6_visibility_tau_abs_m", "training.a6_visibility_tau_rel",
    "training.a6_visibility_multi", "training.a6_visibility_single",
    "training.a6_visibility_occluded", "training.a6_visibility_unknown",
    "training.a6_dl_soft_min", "training.a6_dl_soft_scale",
    "training.a6_random_bg_prob", "training.a6_random_bg_seed",
    "training.a6_init_ckpt", "training.a6_calibration_file",
    "data.seed", "data.a6_mode", "data.a6_manifest", "data.a6_scannetpp_span",
    "data.a6_context_views", "data.a6_novel_views", "data.a6_opaque_erode_px",
    "data.window_min_dist", "data.window_max_dist",
    "data.input_frame_select_type", "data.target_frame_select_type", "data.target_has_input",
    "data.resize_h", "data.resize_w", "data.depth_mode", "data.depth_erode_px",
    "data.square_crop", "data.scene_scale",
    "model.patch_size", "model.gaussians_per_patch", "model.gaussians.sh_degree",
    "model.gaussians.near_plane", "model.gaussians.far_plane",
    "model.gaussians.scale_bias", "model.gaussians.opacity_bias", "model.gaussians.max_dist",
)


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
    if p in _HASH_CACHE:
        return _HASH_CACHE[p]
    if not os.path.isfile(p):
        raise FileNotFoundError(f"A6 指纹文件不存在: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    _HASH_CACHE[p] = h.hexdigest()
    return _HASH_CACHE[p]


def config_fingerprint(config: Any) -> dict[str, Any]:
    values = {k: _plain(_get(config, k, None)) for k in FP_KEYS}
    blob = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {"sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(), "values": values}


def fingerprint(config: Any) -> dict[str, Any]:
    cf = config_fingerprint(config)
    manifest = _get(config, "data.a6_manifest", "") or ""
    init = _get(config, "training.a6_init_ckpt", "") or _get(config, "model.mvp_weights_path", "") or ""
    calib = _get(config, "training.a6_calibration_file", "") or ""
    return {
        "format": FORMAT,
        "sampler": SAMPLER_VERSION,
        "bg": BG_VERSION,
        "code": CODE_VERSION,
        "manifest_sha256": _sha256(manifest),
        "init_ckpt_sha256": _sha256(init),
        "calibration_sha256": _sha256(calib),
        "config_sha256": cf["sha256"],
        "config_values": cf["values"],
    }


def configure(config: Any, world_size: int | None = None, rank: int | None = None) -> dict[str, Any]:
    """Bind the run config and DDP topology; call once per process before training."""
    if world_size is None:
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    if rank is None:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    _CTX.update(config=config, world_size=int(world_size), rank=int(rank))
    _HASH_CACHE.clear()
    return fingerprint(config)


def stamp(step: int) -> dict[str, Any]:
    cfg = _CTX.get("config")
    if cfg is None:
        raise RuntimeError("a6_runtime.configure() 尚未调用：禁止写无指纹的 A6 checkpoint")
    return {
        "format": FORMAT,
        "step": int(step),
        "world_size": int(_CTX["world_size"]),
        "fingerprint": fingerprint(cfg),
    }


def should_save(step: int, checkpoint_every: int, total_steps: int,
                extra_steps: tuple[int, ...] = EXTRA_SAVE_STEPS) -> bool:
    """Every N steps, the explicit 5K/15K gates, and the stop step."""
    step, total = int(step), int(total_steps)
    every = max(1, int(checkpoint_every))
    return step == total or step % every == 0 or step in set(int(x) for x in extra_steps)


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
            return v.reshape(-1)[i].item() if v.ndim == 1 else v[i]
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


def _region_summary(region_bits: Any, region_present: Any, b: int,
                    alpha_c: torch.Tensor | None, alpha_n: torch.Tensor | None,
                    c_valid: torch.Tensor | None, n_valid: torch.Tensor | None,
                    c: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(region_bits, torch.Tensor):
        return out
    rb = region_bits.detach()[b].cpu()  # (15,H,W) uint8
    rp = region_present.detach()[b].cpu() if isinstance(region_present, torch.Tensor) else None
    ac = alpha_c.detach()[b].cpu() if alpha_c is not None else None
    an = alpha_n.detach()[b].cpu() if alpha_n is not None else None
    cv = c_valid.detach()[b].cpu() if c_valid is not None else None
    nv = n_valid.detach()[b].cpu() if n_valid is not None else None
    for k, name in enumerate(REGIONS):
        bit = 1 << k
        mask = (rb & bit) != 0
        annot = ((rp & bit) != 0) if rp is not None else mask.flatten(1).any(1)
        nonempty = mask.flatten(1).any(1)
        mc = mask[:c] & (cv[:c] if cv is not None else torch.ones_like(mask[:c]))
        mn = mask[c:] & (nv[c:] if nv is not None else torch.ones_like(mask[c:]))
        pixels = int(mc.sum().item()) + int(mn.sum().item())
        low_pix = 0
        base_pix = 0
        if ac is not None and an is not None and ac.shape[0] == c and an.shape[0] == mask.shape[0] - c:
            low_pix += int(((ac < 0.98) & mc).sum().item())
            low_pix += int(((an < 0.98) & mn).sum().item())
            base_pix += pixels
        out[name] = {
            "annotated_views": int(annot.sum().item()),
            "nonempty_views": int((annot & nonempty).sum().item()),
            "c_nonempty_views": int((annot[:c] & nonempty[:c]).sum().item()),
            "n_nonempty_views": int((annot[c:] & nonempty[c:]).sum().item()),
            "pixels": pixels,
            "alpha_lt_098_frac": (float(low_pix) / base_pix) if base_pix else None,
        }
    return out


def log_batch(training_cfg: Any, batch_data: dict, model: Any, cur_step: int,
              step_start_time: float | None = None, log_every: int = 1) -> None:
    """Append one row per local sample to ``<run_dir>/a6_samples_rank{rank}.jsonl``."""
    try:
        step = int(cur_step)
        if log_every > 1 and step % int(log_every) != 0:
            return
        rank = _current_rank()
        stats = _to_jsonable(getattr(model, "_a6_last_stats", {}) or {})
        tensors = {k: v for k, v in batch_data.items() if isinstance(v, torch.Tensor)}
        if "source_id" in tensors:
            bs = int(tensors["source_id"].reshape(-1).shape[0])
        else:
            bs = 1
        path = os.path.join(_log_dir(), f"a6_samples_rank{rank}.jsonl")
        c = int(_get(_CTX.get("config"), "data.a6_context_views", 10))
        with open(path, "a", encoding="utf-8") as f:
            for b in range(bs):
                sid = _at(batch_data.get("source_id"), b)
                source = SOURCE_NAMES[int(sid)] if isinstance(sid, (int, float)) and int(sid) < len(SOURCE_NAMES) else str(sid)
                retries_raw = _at(batch_data.get("retries"), b)
                retries = retries_raw
                if isinstance(retries_raw, str):
                    try:
                        retries = json.loads(retries_raw)
                    except Exception:
                        retries = retries_raw
                rec = {
                    "step": step,
                    "rank": rank,
                    "source": source,
                    "scene": _at(batch_data.get("scene_path"), b),
                    "planned": _at(batch_data.get("planned_path"), b),
                    "sample_seed": _at(batch_data.get("sample_seed"), b),
                    "retry_count": len(retries) if isinstance(retries, (list, tuple)) else 0,
                    "retries": retries,
                    "stats": stats,
                    "elapsed_s": (time.time() - float(step_start_time)) if step_start_time else None,
                }
                in_idx = batch_data.get("input_indices")
                if isinstance(in_idx, torch.Tensor) and in_idx.ndim >= 2:
                    rec["input_indices"] = in_idx.detach()[b].reshape(-1).cpu().tolist()
                tgt_idx = batch_data.get("target_indices")
                if isinstance(tgt_idx, torch.Tensor) and tgt_idx.ndim >= 2:
                    rec["target_indices"] = tgt_idx.detach()[b].reshape(-1).cpu().tolist()
                ac = getattr(model, "_a6_alpha_c", None)
                an = getattr(model, "_a6_alpha_n", None)
                rec["regions"] = _region_summary(
                    batch_data.get("region_bits"), batch_data.get("region_present"), b,
                    ac, an,
                    batch_data.get("input_depth_valid"), batch_data.get("target_depth_valid"), c)
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:  # logging must never kill a multi-GPU run
        print(f"⚠️ [A6] log_batch 失败（不影响训练）: {type(exc).__name__}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Restart validation (fail closed)
# ---------------------------------------------------------------------------

def _diff_fp(saved: dict, cur: dict) -> list[str]:
    diffs: list[str] = []
    for key in ("format", "sampler", "bg", "code", "manifest_sha256", "init_ckpt_sha256",
                "calibration_sha256", "config_sha256"):
        if saved.get(key) != cur.get(key):
            diffs.append(f"{key}: {saved.get(key)!r} != {cur.get(key)!r}")
    if saved.get("config_sha256") != cur.get("config_sha256"):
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
        cur_fp = fingerprint(config)
        diffs = _diff_fp(meta.get("fingerprint") or {}, cur_fp)
        if diffs:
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
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""143_eval_e6_5_2.py — E6-5-2 正式 36 场景选档与配对评测。

流程：
  1. 读取正式训练目录 validation.jsonl，在 step 0（A1）与已导出的 EMA
     checkpoint 中按固定 8 个开发场景的逐视角留出 PSNR 均值自动选档；
     平分取更早 step。未导出的 validation step 只记录，不参与选档。
  2. 检查正式 12K 训练产物（run_config / reload_report / 权重与脚本散列）。
  3. 只评测选中档与末档（12K），复用 B4 paired.json 的固定窗口：
     DL3DV 24 场景、Hypersim 12 场景；各 10 输入 / 10 留出，768²。
  4. 双路径推理：共享冻结前段到 refinenet1 输出；G 侧几何/不透明度完全来自
     A1；C 侧独立 output_conv1 + 192 行 SH；渲染前合并场并逐项核对。
  5. 使用 E6-5-1 的 per_scene 结果作为 A1 / E8_50K / A1_E8 / B4_8K /
     B4_12K 参照，严格核对窗口、来源与 B4 paired.json 历史指标。
  6. 输出 selection.json、paired.json、summary.json、summary.md、
     acceptance/geometry_freeze.{json,md}、per_scene/、timing.json。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CKPT_RE = re.compile(r"^ckpt_(\d{16})\.pt$")
REF_FILES = {
    "A1": "main__A1_A1.json",
    "E8_50K": "main__E8_E8.json",
    "A1_E8": "main__A1_E8.json",
    "B4_8K": "main__ref_B4_8K.json",
    "B4_12K": "main__ref_B4_12K.json",
}
HIST_KEY_FOR_REF = {
    "A1": "A1",
    "E8_50K": "E8",
    "B4_8K": "B4_8K",
    "B4_12K": "B4_12K",
}


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
m141 = _load_file("_e652_141", HERE / "141_train_dual_forward.py")
m140 = _load_file("_e652_140", HERE / "140_eval_dual_forward.py")


def log(*args):
    print(*args, flush=True)


def _fail(msg: str):
    raise RuntimeError(f"❌ {msg}")


def _require(cond: bool, msg: str):
    if not cond:
        _fail(msg)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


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


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"❌ {path}:{lineno} JSON 解析失败: {exc}") from exc
    return rows


def _ckpt_steps(train_dir: Path) -> dict[int, Path]:
    out = {}
    for p in sorted(Path(train_dir).glob("ckpt_*.pt")):
        m = CKPT_RE.match(p.name)
        if not m:
            continue
        step = int(m.group(1))
        if step in out:
            _fail(f"checkpoint step 重复: {step} -> {out[step]} / {p}")
        out[step] = p
    return out


def step_label(step: int) -> str:
    step = int(step)
    if step == 0:
        return "E6_5_2_0"
    if step % 1000 == 0:
        return f"E6_5_2_{step // 1000}K"
    return f"E6_5_2_step{step}"


def _finite_max(vals, label: str):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    if not all(math.isfinite(v) for v in vals):
        _fail(f"{label} 含非有限值")
    return float(max(vals))


def _scene_max(scenes: list[dict], key: str):
    return _finite_max([s.get(key) for s in scenes], f"validation.{key}")


def select_checkpoint(validation_rows: list[dict], ckpt_steps: dict[int, Path] | set[int],
                      train_dir: Path | None = None,
                      expected_stop_steps: int | None = None) -> dict:
    """开发集自动选档；metric=validation means.heldout（逐视角留出 PSNR 均值）。"""
    by_step = {}
    for row in validation_rows:
        if "step" not in row:
            _fail("validation 行缺 step")
        step = int(row["step"])
        if step in by_step:
            _fail(f"validation step 重复: {step}")
        if not isinstance(row.get("means"), dict):
            _fail(f"validation step={step} 缺 means")
        by_step[step] = row

    if isinstance(ckpt_steps, dict):
        ckpt_map = {int(k): Path(v) for k, v in ckpt_steps.items()}
    else:
        _require(train_dir is not None, "ckpt 仅给 step 时必须提供 train_dir")
        ckpt_map = {int(k): Path(train_dir) / f"ckpt_{int(k):016d}.pt" for k in ckpt_steps}
    for step, p in ckpt_map.items():
        if not p.is_file():
            _fail(f"ckpt step={step} 文件不存在: {p}")
    if 0 not in by_step:
        _fail("validation.jsonl 缺 step=0（A1 基线）")
    if not ckpt_map:
        _fail("训练目录没有 ckpt_*.pt 导出文件")

    all_steps = sorted(set(by_step) | set(ckpt_map))
    candidates = []
    for step in all_steps:
        if step not in by_step:
            _fail(f"checkpoint step={step} 在 validation.jsonl 中没有记录")
        row = by_step[step]
        means = row["means"]
        scenes = row.get("scenes") or []
        if "heldout" not in means:
            _fail(f"validation step={step} 缺 means.heldout")
        score = float(means["heldout"])
        if not math.isfinite(score):
            _fail(f"validation step={step} heldout 非有限: {score}")
        eligible = (step == 0) or (step in ckpt_map)
        rec = {
            "step": step,
            "label": step_label(step),
            "eligible_for_selection": bool(eligible),
            "exported_checkpoint": step in ckpt_map,
            "checkpoint": str(ckpt_map[step]) if step in ckpt_map else None,
            "validation_heldout_viewavg": score,
            "validation_heldout_mse_psnr": (
                None if means.get("heldout_mse_psnr") is None else float(means["heldout_mse_psnr"])
            ),
            "validation_self_viewavg": (
                None if means.get("self") is None else float(means["self"])
            ),
            "validation_self_mse_psnr": (
                None if means.get("self_mse_psnr") is None else float(means["self_mse_psnr"])
            ),
            "validation_feature_max_abs_vs_a1": (
                None if means.get("feature_max_abs_vs_a1") is None
                else float(means["feature_max_abs_vs_a1"])
            ),
            "validation_render_heldout_max_abs_vs_a1": (
                None if means.get("render_heldout_max_abs_vs_a1") is None
                else float(means["render_heldout_max_abs_vs_a1"])
            ),
            "validation_geometry_max_abs": _scene_max(scenes, "geometry_max_abs"),
            "validation_opacity_precompute_max_abs": _scene_max(scenes, "opacity_precompute_max_abs"),
            "validation_hook_target_max_geom_abs": _scene_max(scenes, "hook_target_max_geom_abs"),
            "validation_hook_self_max_geom_abs": _scene_max(scenes, "hook_self_max_geom_abs"),
            "validation_alpha_rgb_target_max_abs": _scene_max(scenes, "alpha_rgb_target_max_abs"),
            "validation_ed_max_abs": _scene_max(scenes, "ed_max_abs"),
            "validation_ed_alpha_max_abs": _scene_max(scenes, "ed_alpha_max_abs"),
            "rank": None,
        }
        if eligible:
            for k in (
                "validation_geometry_max_abs",
                "validation_opacity_precompute_max_abs",
                "validation_hook_target_max_geom_abs",
                "validation_hook_self_max_geom_abs",
                "validation_alpha_rgb_target_max_abs",
                "validation_ed_max_abs",
                "validation_ed_alpha_max_abs",
            ):
                v = rec[k]
                if v is not None and v != 0.0:
                    _fail(f"validation step={step} {k}={v} 非零；不允许进入选档")
        candidates.append(rec)

    eligible = [c for c in candidates if c["eligible_for_selection"]]
    ranked = sorted(eligible, key=lambda c: (-c["validation_heldout_viewavg"], c["step"]))
    for i, c in enumerate(ranked, 1):
        c["rank"] = i
    selected = ranked[0]
    last_step = max(ckpt_map)
    last = next(c for c in candidates if c["step"] == last_step)
    if expected_stop_steps is not None:
        _require(last_step == int(expected_stop_steps),
                 f"末档 step={last_step} 与训练 stop_steps={expected_stop_steps} 不一致")

    for tag, c in (("selected", selected), ("last", last)):
        if c["step"] == 0:
            f = c.get("validation_feature_max_abs_vs_a1") or 0.0
            r = c.get("validation_render_heldout_max_abs_vs_a1") or 0.0
            _require(f == 0.0 and r == 0.0, f"{tag} step=0 未复现 A1: feature={f}, render={r}")
        else:
            f = c.get("validation_feature_max_abs_vs_a1")
            r = c.get("validation_render_heldout_max_abs_vs_a1")
            _require(f is not None and f > 0.0, f"{tag} step={c['step']} 颜色侧 feature 未变化")
            _require(r is not None and r > 0.0, f"{tag} step={c['step']} 渲染未随颜色变化")

    return {
        "format": "E6-5-2-selection-v1",
        "selection_metric": "validation.jsonl means.heldout（固定 8 开发场景，逐视角留出 PSNR 均值）",
        "selection_rule": "step 0（A1）与已导出 ckpt 可入选；score 高者优先；平分取更早 step；未导出档只记录",
        "expected_stop_steps": expected_stop_steps,
        "candidates": candidates,
        "ranked_steps": [c["step"] for c in ranked],
        "selected": selected,
        "last": last,
    }


def verify_training_artifacts(train_dir: Path, a1_path: Path, cfg_path: Path,
                              train_list: Path, val_list: Path) -> tuple[dict, dict, dict]:
    """核对正式 12K 训练产物与运行配置，返回 spec/run_config/reload_report。"""
    run_cfg_path = Path(train_dir) / "run_config.json"
    reload_path = Path(train_dir) / "reload_report.json"
    _require(run_cfg_path.is_file(), f"缺 {run_cfg_path}")
    _require(reload_path.is_file(), f"缺 {reload_path}")
    run_cfg = _read_json(run_cfg_path)
    reload_report = _read_json(reload_path)
    spec = run_cfg.get("spec")
    _require(isinstance(spec, dict), "run_config.json 缺 spec")
    _require(int(spec.get("schedule_steps", -1)) == 12000,
             f"正式评测要求 schedule_steps=12000，实得 {spec.get('schedule_steps')}")
    _require(int(spec.get("stop_steps", -1)) == 12000,
             f"正式评测要求 stop_steps=12000，实得 {spec.get('stop_steps')}")
    _require(int(spec.get("world", -1)) == 8, "训练 world 不是 8")
    _require(abs(float(spec.get("lr_conv", -1)) - 5e-6) < 1e-15, "lr_conv 不是 5e-6")
    _require(abs(float(spec.get("lr_rgb", -1)) - 1e-4) < 1e-12, "lr_rgb 不是 1e-4")
    _require(abs(float(spec.get("ema_decay", -1)) - 0.99) < 1e-12, "ema_decay 不是 0.99")

    tm = run_cfg.get("trainable") or {}
    _require(int(tm.get("total", -1)) == 9_634_816,
             f"run_config 可训练参数={tm.get('total')} != 9,634,816")
    _require(int(tm.get("conv_params", -1)) == 9_438_208, "run_config conv_params 不符")
    _require(int(tm.get("color_row_params", -1)) == 196_608, "run_config color_row_params 不符")
    _require(bool((tm.get("storage_isolation") or {}).get("distinct")), "run_config 存储隔离未通过")

    _require(bool(reload_report.get("pass")), "reload_report.pass 不为 true")
    _require(int(reload_report.get("verify_step", -1)) == 12000, "reload_report.verify_step != 12000")
    rr = reload_report.get("reload") or {}
    _require(bool(rr.get("ok")), "reload_report.reload.ok 不为 true")
    _require(int(rr.get("world", -1)) == 8, "reload_report.world != 8")
    for k in ("max_metric_abs_diff", "geometry_max_abs", "hook_max_abs",
              "alpha_max_abs", "ed_max_abs", "ed_alpha_max_abs"):
        v = rr.get(k)
        _require(v is not None and float(v) == 0.0, f"reload_report.{k}={v} 非零")
    fd = reload_report.get("full_dual_trained_rank0") or {}
    for k, v in (fd.get("geometry_max_abs") or {}).items():
        _require(float(v) == 0.0, f"full_dual_trained_rank0.geometry_max_abs.{k}={v}")
    for k in ("feature_full_vs_shared_max_abs", "render_full_vs_shared_max_abs"):
        _require(float(fd.get(k, float("nan"))) == 0.0, f"full_dual_trained_rank0.{k} 非零")

    a1_path = Path(a1_path).resolve()
    cfg_path = Path(cfg_path).resolve()
    train_list = Path(train_list).resolve()
    val_list = Path(val_list).resolve()
    _require(str(a1_path) == str(Path(spec.get("init", "")).resolve()),
             f"A1 路径与训练 spec 不一致: {a1_path} vs {spec.get('init')}")
    _require(_sha256_file(a1_path) == spec.get("init_sha256"), "A1 权重 sha256 与训练 spec 不一致")
    h = spec.get("hashes") or {}
    for label, p in (("config", cfg_path), ("train_list", train_list), ("val_list", val_list)):
        _require(p.is_file(), f"缺 {label}: {p}")
        _require(_sha256_file(p) == h.get(label), f"{label} sha256 与训练 spec 不一致: {p}")
    for name, want in h.items():
        if not name.endswith(".py"):
            continue
        p = HERE / name
        _require(p.is_file(), f"评测 snapshot 缺训练脚本 {name}")
        _require(_sha256_file(p) == want, f"训练脚本散列不一致: {name}")

    ckpt_path = Path(train_dir) / "ckpt_0000000000012000.pt"
    _require(ckpt_path.is_file(), f"缺末档 checkpoint: {ckpt_path}")
    _require(_sha256_file(ckpt_path) == reload_report.get("checkpoint_sha256"),
             "末档 checkpoint sha256 与 reload_report 不一致")
    return spec, run_cfg, reload_report

def _check_window_record(rec: dict, row: dict, dom: str, label: str):
    _require(rec.get("domain") == dom, f"{dom}/{row['scene']} {label} domain 不符")
    _require(rec.get("scene") == row["scene"], f"{dom}/{row['scene']} {label} scene 不符")
    _require(rec.get("task") == "main", f"{dom}/{row['scene']} {label} task != main")
    _require(rec.get("source_json") == row["source"], f"{dom}/{row['scene']} {label} source 不符")
    _require(list(rec.get("inputs") or []) == list(row["inputs"]),
             f"{dom}/{row['scene']} {label} inputs 不符")
    _require(list(rec.get("targets") or []) == list(row["targets"]),
             f"{dom}/{row['scene']} {label} targets 不符")
    _require(int(rec.get("in_res", -1)) == 768, f"{dom}/{row['scene']} {label} in_res != 768")
    _require(int(rec.get("tgt_res", -1)) == 768, f"{dom}/{row['scene']} {label} tgt_res != 768")
    _require(isinstance(rec.get("metrics"), dict), f"{dom}/{row['scene']} {label} 缺 metrics")


def load_reference_data(ref_dir: Path, paired_ctx: dict):
    """加载 E6-5-1 per_scene 参照，核对固定窗口、历史 paired 指标与 A1 场散列。"""
    ref_dir = Path(ref_dir)
    freeze_path = ref_dir / "acceptance" / "geometry_freeze.json"
    _require(freeze_path.is_file(), f"缺 E6-5-1 验收文件: {freeze_path}")
    freeze = _read_json(freeze_path)
    fs = freeze.get("summary") or {}
    _require(int(fs.get("n_failed", -1)) == 0, "E6-5-1 geometry_freeze n_failed != 0")
    for k in ("max_geom_max_abs", "max_feature_max_abs", "max_hook_max_abs",
              "max_alpha_self_max_abs", "max_ed_max_abs", "max_ed_alpha_max_abs"):
        _require(float(fs.get(k, float("nan"))) == 0.0, f"E6-5-1 geometry_freeze.{k} 非零")

    a1_baselines = {}
    for b in freeze.get("baselines") or []:
        if b.get("source") == "A1" and b.get("task") == "main":
            a1_baselines[(b["domain"], b["scene"])] = b

    refs = {}
    crosscheck = {"performed": True, "items": [], "violations": []}
    windows = paired_ctx["windows"]
    hist = paired_ctx.get("hist") or {}
    for dom in ("dl3dv", "hypersim"):
        _require(dom in windows, f"paired-b4 缺 {dom} 窗口")
        for row in windows[dom]:
            scene = row["scene"]
            key = (dom, scene)
            _require(key in a1_baselines, f"E6-5-1 geometry_freeze 缺 A1 基线 {dom}/{scene}")
            refs[key] = {}
            for label, fname in REF_FILES.items():
                p = ref_dir / "per_scene" / dom / scene / fname
                _require(p.is_file(), f"缺 E6-5-1 参照文件: {p}")
                rec = _read_json(p)
                _check_window_record(rec, row, dom, label)
                refs[key][label] = rec["metrics"]

            for label, hkey in HIST_KEY_FOR_REF.items():
                hmap = (hist.get((dom, hkey)) or {}).get(scene)
                if not hmap:
                    _fail(f"paired-b4 历史缺 {dom}/{scene}/{label}")
                for mk in m140.HIST_METRICS[dom]:
                    if mk not in hmap:
                        continue
                    om = float(refs[key][label][mk])
                    hm = float(hmap[mk])
                    diff = abs(om - hm)
                    tol = 1e-3 if mk in ("self", "heldout") else 1e-5
                    item = {
                        "domain": dom, "scene": scene, "label": label,
                        "metric": mk, "ours": om, "paired_b4": hm, "abs_diff": diff,
                    }
                    crosscheck["items"].append(item)
                    if diff > tol:
                        crosscheck["violations"].append(item)
    if crosscheck["violations"]:
        _fail(f"E6-5-1 参照与 B4 paired.json 有 {len(crosscheck['violations'])} 项超差")
    crosscheck["n_items"] = len(crosscheck["items"])
    crosscheck["max_abs_diff_psnr"] = max(
        (it["abs_diff"] for it in crosscheck["items"] if it["metric"] in ("self", "heldout")),
        default=0.0,
    )
    crosscheck["max_abs_diff_geom"] = max(
        (it["abs_diff"] for it in crosscheck["items"] if it["metric"] not in ("self", "heldout")),
        default=0.0,
    )
    return refs, a1_baselines, crosscheck, fs


def _check_g_matches_raw_a1(g_snap, raw_snap, label: str) -> dict:
    """同一进程内，共享前段 G 必须逐位复现原始 full_model_field(A1)。"""
    for k in m140.ALL_FIELDS:
        m140._require_equal(getattr(g_snap, k), getattr(raw_snap, k),
                            f"{label} shared-prefix G.{k} vs same-process raw A1")
        _require(g_snap.sha256.get(k) == raw_snap.sha256.get(k),
                 f"{label} G.{k} sha256 与同进程原始 A1 不一致")
    _require(g_snap.opacity_precompute_sha256 == raw_snap.opacity_precompute_sha256,
             f"{label} G.opacity_precompute sha256 与同进程原始 A1 不一致")
    return {
        "source": "same-process full_model_field(A1) raw baseline",
        "geometry_and_feature_hashes_equal": True,
        "field_sha256": dict(g_snap.sha256),
        "raw_a1_field_sha256": dict(raw_snap.sha256),
        "opacity_precompute_sha256": g_snap.opacity_precompute_sha256,
        "note": "跨不同 H100 节点的 E6-5-1 存档哈希不用于硬判；E6-5-1 仅复用窗口与指标参照。",
    }


def _make_c_snapshot(g_snap, feature: torch.Tensor):
    return SimpleNamespace(
        xyz=g_snap.xyz,
        feature=feature.detach().clone(),
        scale=g_snap.scale,
        rotation=g_snap.rotation,
        opacity=g_snap.opacity,
        opacity_precompute=g_snap.opacity_precompute,
    )


def _zero_geom_check(g_snap, merged, label: str):
    out = {}
    for k in m140.GEOM_FIELDS:
        m140._require_equal(getattr(merged, k), getattr(g_snap, k),
                            f"{label} merged.{k} vs G 独立基线")
        d = m140._max_abs(getattr(merged, k), getattr(g_snap, k))
        _require(d is not None and float(d) == 0.0, f"{label} merged.{k} max_abs={d}")
        out[k] = 0.0
    if merged.opacity_precompute is None and g_snap.opacity_precompute is None:
        out["opacity_precompute"] = None
    else:
        m140._require_equal(merged.opacity_precompute, g_snap.opacity_precompute,
                            f"{label} merged.opacity_precompute vs G 独立基线")
        out["opacity_precompute"] = 0.0
    return out


def _delta_stats(base_state: dict, state: dict) -> dict:
    out = {}
    for k in m141.EMA_KEYS:
        a = base_state[k].detach().float()
        b = state[k].detach().float()
        if tuple(a.shape) != tuple(b.shape):
            _fail(f"参数 {k} 形状不一致: {tuple(a.shape)} vs {tuple(b.shape)}")
        if not bool(torch.isfinite(b).all()):
            _fail(f"参数 {k} 含非有限值")
        d = b - a
        out[k] = {
            "max_abs": float(d.abs().max()) if d.numel() else 0.0,
            "l2": float(d.square().sum().sqrt()) if d.numel() else 0.0,
            "changed": not bool(torch.equal(a, b)),
            "sha256": m141.tensor_sha256(b),
        }
    return out


def _verify_ckpt_payload(ckpt: dict, step: int, spec: dict, branch,
                         init_manifest: dict, trainable_total: int, label: str):
    _require(isinstance(ckpt, dict), f"{label} checkpoint 不是 dict")
    _require(ckpt.get("format") == "E6-5-2-C-EMA-v1",
             f"{label} checkpoint format={ckpt.get('format')}")
    _require(int(ckpt.get("step", -1)) == int(step),
             f"{label} checkpoint step={ckpt.get('step')} != {step}")
    _require(ckpt.get("spec") == spec, f"{label} checkpoint spec 与训练 run_config 不一致")
    _require(int(ckpt.get("trainable", {}).get("total", -1)) == trainable_total,
             f"{label} checkpoint 可训练参数不符")
    _require(sorted((ckpt.get("ema") or {}).keys()) == sorted(m141.EMA_KEYS),
             f"{label} checkpoint EMA 键不完整")
    rids = ckpt.get("row_ids")
    _require(isinstance(rids, list) and len(rids) == 192,
             f"{label} checkpoint row_ids 长度异常")
    _require([int(x) for x in rids] == [int(x) for x in branch.row_ids.detach().cpu().tolist()],
             f"{label} checkpoint row_ids 与 ColorBranch 不一致")
    if ckpt.get("trainable", {}).get("params"):
        got = [(p["name"], list(p["shape"]), int(p["numel"])) for p in ckpt["trainable"]["params"]]
        want = [(p["name"], list(p["shape"]), int(p["numel"])) for p in init_manifest["params"]]
        _require(got == want, f"{label} checkpoint trainable manifest 不一致")
    shapes = {
        "output_conv1.weight": tuple(branch.output_conv1.weight.shape),
        "output_conv1.bias": tuple(branch.output_conv1.bias.shape),
        "gaussian_decoder_color_rows": tuple(branch.rgb.shape),
    }
    for k, t in ckpt["ema"].items():
        _require(torch.is_tensor(t), f"{label} ema.{k} 不是张量")
        _require(tuple(t.shape) == shapes[k], f"{label} ema.{k} shape 不符")
        _require(bool(torch.isfinite(t).all()), f"{label} ema.{k} 含非有限值")


def _boot_ci(d: np.ndarray) -> list[float]:
    ci = np.percentile(np.random.default_rng(777).choice(d, (2000, len(d))).mean(1), [2.5, 97.5])
    return [float(ci[0]), float(ci[1])]


def _contrast_stats(xa: np.ndarray, xb: np.ndarray, key: str) -> dict:
    d = xa - xb
    direction = m140._metric_dir(key)
    if direction is None:
        wins = losses = ties = None
    elif direction:
        wins, losses, ties = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
    else:
        wins, losses, ties = int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())
    return {
        "mean_delta": float(d.mean()),
        "ci95": _boot_ci(d),
        "wins": wins, "losses": losses, "ties": ties, "n": int(len(d)),
    }


def _ordered_metric_keys(domain: str, rows: list[dict], labels: list[str]) -> tuple[list[str], dict]:
    all_keys = []
    for row in rows:
        for label in labels:
            for k in row["metrics"][label]:
                if k not in all_keys:
                    all_keys.append(k)
    preferred = list(m140.TASK_METRIC_ORDER.get((domain, "main"), []))
    ordered = [k for k in preferred if k in all_keys] + [k for k in all_keys if k not in preferred]
    kept, dropped = [], {}
    for k in ordered:
        vals = []
        for row in rows:
            for label in labels:
                v = row["metrics"][label].get(k)
                vals.append(np.nan if v is None else float(v))
        a = np.asarray(vals, dtype=np.float64)
        if np.isfinite(a).all():
            kept.append(k)
        else:
            dropped[k] = int((~np.isfinite(a)).sum())
    return kept, dropped


def _make_contrasts(selected_label: str, last_label: str) -> list[tuple[str, str, str]]:
    out = [
        (selected_label, "B4_8K", "选中档 − B4 8K"),
        (selected_label, "A1", "选中档 − A1"),
        (selected_label, "E8_50K", "选中档 − E8 50K"),
        (selected_label, "A1_E8", "选中档 − A1/E8 直接组合"),
        (last_label, "B4_12K", "末档 − B4 12K"),
    ]
    if last_label != selected_label:
        out.append((last_label, selected_label, "末档 − 选中档"))
    return out


def build_domain_summary(domain: str, rows: list[dict], labels: list[str],
                         contrasts: list[tuple[str, str, str]]) -> dict:
    keys, dropped = _ordered_metric_keys(domain, rows, labels)
    arr = {
        label: {k: np.array([float(r["metrics"][label][k]) for r in rows], dtype=np.float64)
                for k in keys}
        for label in labels
    }
    metrics = {}
    for label in labels:
        metrics[label] = {
            k: {
                "mean": float(arr[label][k].mean()),
                "min": float(arr[label][k].min()),
                "max": float(arr[label][k].max()),
                "n": int(len(rows)),
            }
            for k in keys
        }
    contrast_out = {}
    for a, b, desc in contrasts:
        _require(a in arr and b in arr, f"contrast 标签不存在: {a} / {b}")
        contrast_out[f"{a} - {b}"] = {
            "a": a, "b": b, "desc": desc,
            "metrics": {k: _contrast_stats(arr[a][k], arr[b][k], k) for k in keys},
        }
    return {
        "domain": domain,
        "n_scenes": len(rows),
        "labels": labels,
        "metrics": metrics,
        "contrasts": contrast_out,
        "metrics_dropped_nonfinite": dropped,
    }

def _fmt_delta(st: dict) -> str:
    ci = st["ci95"]
    w = "" if st.get("wins") is None else f" {st['wins']}/{st['n']}"
    return f"{st['mean_delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]{w}"


def _fmt_mean(summary_dom: dict, label: str, metric: str, nd: int = 4) -> str:
    m = summary_dom["metrics"].get(label, {}).get(metric)
    return "—" if m is None else f"{m['mean']:.{nd}f}"


def _write_summary_md(path: Path, report: dict):
    L = []
    sel = report["selection"]
    s_sel = sel["selected"]
    s_last = sel["last"]
    acc = report["acceptance"]
    L.append("# E6-5-2 正式评测选档（H100 · DL3DV 24 + Hypersim 12）")
    L.append("")
    L.append(f"> 生成：{report['generated_at']} ｜ 代码版本：`{report.get('git_commit', '')}` ｜ "
             f"训练目录：`{report['train_dir']}`")
    L.append("")
    L.append("## 1. 开发集选档")
    L.append("")
    L.append(f"- 选中档：**step {s_sel['step']}**（`{s_sel['label']}`），"
             f"开发集留出逐视角均值 **{s_sel['validation_heldout_viewavg']:.5f} dB**；"
             f"末档：**step {s_last['step']}**（`{s_last['label']}`）。")
    L.append("- 选档口径：固定 8 个开发场景，`validation.jsonl` 的 `means.heldout`"
             "（逐视角 holdout PSNR 均值）；step 0（A1）与已导出 ckpt 可入选，"
             "平分取更早 step；未导出 validation step 不参与选档。")
    L.append("")
    L.append("| step | 可入选 | 已导出 ckpt | 留出逐视角均值 | 留出整组 MSE→PSNR | rank |")
    L.append("|---:|:---:|:---:|---:|---:|---:|")
    for c in sel["candidates"]:
        mark = "✅" if c["eligible_for_selection"] else "—"
        exp_mark = "✅" if c["exported_checkpoint"] else "—"
        rank = "—" if c["rank"] is None else str(c["rank"])
        mse = "—" if c["validation_heldout_mse_psnr"] is None else f"{c['validation_heldout_mse_psnr']:.5f}"
        L.append(f"| {c['step']} | {mark} | {exp_mark} | {c['validation_heldout_viewavg']:.5f} | {mse} | {rank} |")
    L.append("")
    L.append("## 2. 冻结与正式验收")
    L.append("")
    L.append(f"- 逐场景逐档检查：**{acc['n_checks']}** 组，失败 **{acc['n_failed']}** 组。")
    L.append(f"- 合并场几何字段 max_abs 全局最大：**{acc['max_geometry_max_abs']:.3g}**；"
             f"渲染器 hook 几何 max_abs：**{acc['max_hook_geom_max_abs']:.3g}**。")
    L.append(f"- 渲染 alpha / 期望深度 ED / ED alpha max_abs 全局最大："
             f"**{acc['max_alpha_max_abs']:.3g} / {acc['max_ed_max_abs']:.3g} / "
             f"{acc['max_ed_alpha_max_abs']:.3g}**。")
    L.append(f"- G 共享前段场与**同进程**原始 A1 `full_model_field` 逐字段散列："
             f"**{acc['a1_hash_match_checks']}** 组，全部一致：**{acc['a1_hash_all_equal']}**。")
    L.append("  - E6-5-1 存档来自不同 H100 节点，其场哈希不用于硬判；本轮只复用其固定窗口和 per_scene 指标参照。")
    L.append(f"- 训练侧 validation（选中档/末档）`opacity_precompute_max_abs` 最大："
             f"**{acc['validation_opacity_precompute_max_abs']:.3g}**；"
             f"训练侧 hook/ED 逐项亦为 0，见 `selection.json`。")
    L.append(f"- 颜色反向验证：选中档 feature max_abs vs A1 = "
             f"**{acc['selected_feature_max_abs_vs_a1']:.6g}**；"
             f"渲染 heldout/self max_abs vs A1 = "
             f"**{acc['selected_render_heldout_max_abs_vs_a1']:.6g} / "
             f"{acc['selected_render_self_max_abs_vs_a1']:.6g}**。")
    L.append("")
    L.append("## 3. 参照数据对拍")
    L.append("")
    rc = report["reference_crosscheck"]
    L.append(f"- E6-5-1 的 A1 / E8_50K / B4_8K / B4_12K 与 B4 `paired.json` "
             f"历史指标核对 **{rc['n_items']}** 项，越界 **{len(rc['violations'])}** 项；"
             f"PSNR 最大差 **{rc['max_abs_diff_psnr']:.3e} dB**，"
             f"几何最大差 **{rc['max_abs_diff_geom']:.3e}**。")
    L.append("- 36 场景的 source / inputs / targets / 分辨率和 E6-5-1 per_scene 一一严格对齐。")
    L.append("")
    for di, dom in enumerate(report["domains"], 1):
        ds = report["summary"]["domains"][dom]
        L.append(f"## 4.{di} {dom}（{ds['n_scenes']} 场景）")
        L.append("")
        labels = ds["labels"]
        L.append("### 绝对指标（场景等权均值）")
        L.append("")
        L.append("| 标签 | self | heldout | self_viewavg | heldout_viewavg |")
        L.append("|---|---:|---:|---:|---:|")
        for lab in labels:
            L.append(f"| {lab} | {_fmt_mean(ds, lab, 'self')} | {_fmt_mean(ds, lab, 'heldout')} | "
                     f"{_fmt_mean(ds, lab, 'self_viewavg')} | {_fmt_mean(ds, lab, 'heldout_viewavg')} |")
        L.append("")
        if dom == "dl3dv":
            gm = [k for k in ("cons_absrel", "cons_p90", "cons_n", "opacity_mean")
                  if k in ds["metrics"][labels[0]]]
        else:
            gm = [k for k in ("in_mae_m", "tgt_mae_m", "tgt_delta1", "tgt_cov", "tgt_floater")
                  if k in ds["metrics"][labels[0]]]
        L.append("### 几何指标")
        L.append("")
        L.append("| 标签 | " + " | ".join(gm) + " |")
        L.append("|---|" + "|".join(["---:"] * len(gm)) + "|")
        for lab in labels:
            L.append("| " + lab + " | " + " | ".join(_fmt_mean(ds, lab, k) for k in gm) + " |")
        L.append("")
        L.append("### 关键配对差（A−B；2,000 次 bootstrap，seed 777；胜场=按指标方向 A 优于 B）")
        L.append("")
        use_keys = ["heldout", "heldout_viewavg", "self"]
        use_keys += ["cons_absrel"] if dom == "dl3dv" else ["tgt_mae_m", "tgt_cov", "tgt_floater"]
        use_keys = [k for k in use_keys if k in ds["metrics"][labels[0]]]
        L.append("| 对比 | " + " | ".join(use_keys) + " |")
        L.append("|---|" + "|".join(["---:"] * len(use_keys)) + "|")
        for cname, cd in ds["contrasts"].items():
            cells = [_fmt_delta(cd["metrics"][k]) if k in cd["metrics"] else "—" for k in use_keys]
            L.append(f"| {cname} | " + " | ".join(cells) + " |")
        L.append("")

    L.append("## 5. 筛选标准复核（H100 36 场景；不含海思 34 例）")
    L.append("")
    sc = report["screening"]
    L.append(f"- 几何全部通过：**{sc['geometry_freeze_pass']}**。")
    L.append(f"- 选中档相对 B4_8K：DL3DV `heldout` = **{sc['dl3dv_heldout_vs_b4_8k']['mean_delta']:+.4f} dB** "
             f"[{sc['dl3dv_heldout_vs_b4_8k']['ci95'][0]:+.4f}, "
             f"{sc['dl3dv_heldout_vs_b4_8k']['ci95'][1]:+.4f}]；"
             f"DL3DV `self` = **{sc['dl3dv_self_vs_b4_8k']['mean_delta']:+.4f} dB**；"
             f"Hypersim `heldout` = **{sc['hypersim_heldout_vs_b4_8k']['mean_delta']:+.4f} dB**。")
    L.append(f"- 按文档的 0.10 dB 建议门槛：DL3DV heldout 至少 +0.10 且区间下界 > 0 "
             f"= **{sc['dl3dv_heldout_gate']}**；DL3DV self 与 Hypersim heldout 下降均不超过 0.10 dB "
             f"= **{sc['other_two_no_drop_gt_010']}**。")
    L.append("- 注意：文档中的最终筛选条件还包含海思 34 例；本轮未包含海思，"
             "因此以上仅作 H100 36 场景筛选，不替海思补测下最终产品结论。")
    L.append("")
    L.append("## 6. 产物")
    L.append("")
    L.append("- `selection.json`：开发集自动选档与候选表。")
    L.append("- `paired.json`：36 场景逐场景指标与配对差值（可审计）。")
    L.append("- `summary.json` / `summary.md`：汇总、置信区间、胜场与筛选门槛。")
    L.append("- `per_scene/<domain>/<scene>/main__E6_5_2_*.json`：候选逐场景结果与验收明细。")
    L.append("- `acceptance/geometry_freeze.json` / `.md`：冻结验收汇总。")
    L.append("- `timing.json`：共享前向、C 解码、渲染耗时与峰值显存。")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def _percentile_stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "max": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "max": float(a.max()),
    }


def _eval_scene_candidates(task: dict, model, cfg, branches: dict[int, tuple[object, dict]],
                           device: torch.device,
                           w: int, h: int, degree: int, near: float, far: float,
                           out_dir: Path):
    """单场景：共享前段一次，G 基线一次，随后对选中/末档各解码并渲染。"""
    dom = task["domain"]
    scene = task["scene"]
    label0 = f"{dom}/{scene}/main"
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
        m140._require_equal(sinp[k], inp[k], f"{label0} self_ctx.inp.{k} 与主输入一致")
    del sinp

    timing = {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    meta = m141.shared_prefix_and_g_field(model, inp, tgt)
    torch.cuda.synchronize()
    timing["shared_forward_s"] = time.perf_counter() - t0
    timing["shared_forward_peak_gib"] = torch.cuda.max_memory_allocated() / float(2 ** 30)

    g_field = meta["g_field"]
    g_snap = m140.snapshot_field(g_field)
    # 独立基准必须在本进程、本卡、本输入上再走一次原始 A1 前向；跨节点存档
    # 哈希不用于硬判（不同 H100 节点可因规约顺序产生极小的 float 位差）。
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _raw_cameras, raw_field = m141.full_model_field(model, inp, tgt, amp=False)
    torch.cuda.synchronize()
    timing["raw_a1_forward_s"] = time.perf_counter() - t0
    raw_snap = m140.snapshot_field(raw_field)
    g_base_info = _check_g_matches_raw_a1(g_snap, raw_snap, label0)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    rg_p, _hg_p, ag_p = m140.render_field(
        model, raw_snap, tgt["c2w"], tgt["fxfycxcy"], w, h,
        expect_field=raw_snap, capture_alpha=True, label=f"{label0} A1 heldout",
    )
    torch.cuda.synchronize()
    timing["a1_render_heldout_s"] = time.perf_counter() - t0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    rg_s, _hg_s, ag_s = m140.render_field(
        model, raw_snap, self_tgt["c2w"], self_tgt["fxfycxcy"], w, h,
        expect_field=raw_snap, capture_alpha=True, label=f"{label0} A1 self",
    )
    torch.cuda.synchronize()
    timing["a1_render_self_s"] = time.perf_counter() - t0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ed_g, eda_g = m140._ed_of(model, raw_snap, tgt["c2w"], tgt["fxfycxcy"],
                               w, h, degree, near, far)
    torch.cuda.synchronize()
    timing["a1_ed_s"] = time.perf_counter() - t0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if dom == "dl3dv":
        geom = m140.compute_geom_dl(task, model, inp, tgt, g_field, degree, near, far)
    elif dom == "hypersim":
        geom = m140.compute_geom_hs(task, model, inp, tgt, scale, g_field, cfg, device,
                                     degree, near, far)
    else:
        _fail(f"未知 domain: {dom}")
    torch.cuda.synchronize()
    timing["geom_metrics_s"] = time.perf_counter() - t0

    records = []
    for step, (branch, ckpt_info) in branches.items():
        label = step_label(step)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            feature = branch.decode_feature_from_shared(
                meta["shared"], model.dpt_head, model.gaussian_decoder[0],
                h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
            )
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - t0

        c_snap = _make_c_snapshot(g_snap, feature)
        merged = m141.merge_with_color(g_field, feature)
        merge_rep = _zero_geom_check(g_snap, merged, f"{label0} {label}")
        m140._require_equal(merged.feature, c_snap.feature,
                            f"{label0} {label} merged.feature vs C 独立副本")
        feature_max_vs_g = float(m140._max_abs(c_snap.feature, g_snap.feature))
        feature_mean_vs_g = float((c_snap.feature.float() - g_snap.feature.float()).abs().mean())

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rp, hook_p, alpha_p = m140.render_field(
            model, merged, tgt["c2w"], tgt["fxfycxcy"], w, h,
            expect_field=c_snap, capture_alpha=True, label=f"{label0} {label} heldout",
        )
        torch.cuda.synchronize()
        render_p_s = time.perf_counter() - t0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rs, hook_s, alpha_s = m140.render_field(
            model, merged, self_tgt["c2w"], self_tgt["fxfycxcy"], w, h,
            expect_field=c_snap, capture_alpha=True, label=f"{label0} {label} self",
        )
        torch.cuda.synchronize()
        render_s_s = time.perf_counter() - t0

        alpha_cmp_p = m140._alpha_compare(ag_p, alpha_p, f"{label0} {label} heldout alpha")
        alpha_cmp_s = m140._alpha_compare(ag_s, alpha_s, f"{label0} {label} self alpha")

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ed_c, eda_c = m140._ed_of(model, merged, tgt["c2w"], tgt["fxfycxcy"],
                                   w, h, degree, near, far)
        torch.cuda.synchronize()
        ed_s = time.perf_counter() - t0
        ed_max = float(m140._max_abs(ed_c, ed_g))
        eda_max = float(m140._max_abs(eda_c, eda_g))
        _require(math.isfinite(ed_max) and ed_max == 0.0,
                 f"{label0} {label} 期望深度 ED vs A1 max_abs={ed_max}")
        _require(math.isfinite(eda_max) and eda_max == 0.0,
                 f"{label0} {label} 深度 alpha vs A1 max_abs={eda_max}")

        render_p_vs_a1 = float(m140._max_abs(rp, rg_p))
        render_s_vs_a1 = float(m140._max_abs(rs, rg_s))
        _require(math.isfinite(render_p_vs_a1) and math.isfinite(render_s_vs_a1),
                 f"{label0} {label} 渲染差非有限")
        if step == 0:
            _require(feature_max_vs_g == 0.0 and render_p_vs_a1 == 0.0 and render_s_vs_a1 == 0.0,
                     f"{label0} {label} step=0 未复现 A1")
        else:
            _require(feature_max_vs_g > 0.0,
                     f"{label0} {label} 颜色 feature 与 A1 逐位相同（颜色侧未生效）")
            _require(max(render_p_vs_a1, render_s_vs_a1) > 0.0,
                     f"{label0} {label} 渲染与 A1 逐位相同（颜色侧未生效）")

        for k in m140.ALL_FIELDS:
            m140._require_equal(getattr(g_field, k), getattr(g_snap, k),
                                f"{label0} {label} G_integrity_after.{k}")
        for k in m140.GEOM_FIELDS:
            m140._require_equal(getattr(merged, k), getattr(g_snap, k),
                                f"{label0} {label} merged_integrity_after.{k}")

        p_grp = m140.psnr_mse(rp[0], gt_img)
        p_va, p_va_list = m140.psnr_viewavg(rp[0], gt_img)
        s_grp = m140.psnr_mse(rs[0], self_gt)
        s_va, s_va_list = m140.psnr_viewavg(rs[0], self_gt)
        metrics = m140._assemble_metrics(dom, "main", p_grp, p_va, s_grp, s_va, geom)
        for k, v in metrics.items():
            if isinstance(v, float) and not math.isfinite(v):
                _fail(f"{label0} {label} 指标 {k} 非有限: {v}")
            if v is None:
                _fail(f"{label0} {label} 指标 {k} 为 None")

        rec = {
            "format": "E6-5-2-formal-eval-v1",
            "domain": dom, "scene": scene, "task": "main",
            "label": label, "step": int(step),
            "checkpoint": ckpt_info.get("checkpoint"),
            "checkpoint_sha256": ckpt_info.get("checkpoint_sha256"),
            "source_json": task["source"],
            "inputs": list(task["in_idx"]), "targets": list(task["out_idx"]),
            "self_idx": list(self_idx),
            "in_res": int(task["in_res"]), "tgt_res": int(task["tgt_res"]),
            "metrics": metrics,
            "psnr_primary_per_view": [float(x) for x in p_va_list],
            "psnr_self_per_view": [float(x) for x in s_va_list],
            "acceptance": {
                "merge": {
                    "n_gaussians": int(merged.xyz.shape[1]),
                    "geom_max_abs_vs_G_baseline": merge_rep,
                    "feature_max_abs_vs_C_baseline": 0.0,
                    "feature_max_abs_vs_G_baseline": feature_max_vs_g,
                    "feature_mean_abs_vs_G_baseline": feature_mean_vs_g,
                    "bitwise_geom_vs_G_baseline": True,
                    "bitwise_feature_vs_C_baseline": True,
                },
                "g_vs_a1_baseline": g_base_info,
                "hook_primary": m140._hook_digest(hook_p),
                "hook_self": m140._hook_digest(hook_s),
                "alpha_primary_vs_a1": alpha_cmp_p,
                "alpha_self_vs_a1": alpha_cmp_s,
                "ed_primary_vs_a1": {
                    "performed": True,
                    "ray_ed_max_abs_vs_A1_baseline": ed_max,
                    "ray_alpha_max_abs_vs_A1_baseline": eda_max,
                    "ray_ed_bitwise_equal": bool(torch.equal(ed_c, ed_g)),
                    "ray_alpha_bitwise_equal": bool(torch.equal(eda_c, eda_g)),
                },
                "color_change": {
                    "feature_max_abs_vs_a1": feature_max_vs_g,
                    "feature_mean_abs_vs_a1": feature_mean_vs_g,
                    "render_heldout_max_abs_vs_a1": render_p_vs_a1,
                    "render_self_max_abs_vs_a1": render_s_vs_a1,
                    "color_changed": bool(
                        feature_max_vs_g > 0.0 and max(render_p_vs_a1, render_s_vs_a1) > 0.0
                    ),
                },
                "field_integrity_after": {"g_unchanged": True, "merged_geometry_unchanged": True},
            },
            "timing": {
                "feature_decode_s": decode_s,
                "render_heldout_s": render_p_s,
                "render_self_s": render_s_s,
                "ed_s": ed_s,
            },
        }
        _write_json(Path(out_dir) / "per_scene" / dom / scene / f"main__{label}.json", rec)
        records.append({
            "scene": scene, "source": task["source"],
            "inputs": list(task["in_idx"]), "targets": list(task["out_idx"]),
            "metrics": metrics, "label": label, "step": int(step),
            "checkpoint": ckpt_info.get("checkpoint"), "record": rec,
        })

    timing["scene_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / float(2 ** 30)
    timing["scene_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / float(2 ** 30)
    del meta, g_field, g_snap, raw_snap, rg_p, rg_s, ed_g, eda_g, gt_img, self_gt, inp, tgt, self_tgt
    torch.cuda.empty_cache()
    return records, timing

def _build_argparser():
    ap = argparse.ArgumentParser(description="E6-5-2 正式选档与 36 场景配对评测")
    ap.add_argument("--repo", required=True, help="2Xplat 仓根")
    ap.add_argument("--train-dir", required=True, help="正式 E6-5-2 输出目录")
    ap.add_argument("--cfg", default="", help="配置快照（默认 train_dir/snapshot/config.yaml）")
    ap.add_argument("--train-list", default="", help="训练清单快照")
    ap.add_argument("--val-list", default="", help="验证清单快照")
    ap.add_argument("--paired-b4", required=True, help="B4 paired.json")
    ap.add_argument("--ref-dir", required=True, help="E6-5-1 输出目录（per_scene 参照）")
    ap.add_argument("--domains", default="dl3dv,hypersim")
    ap.add_argument("--in-res", type=int, default=768)
    ap.add_argument("--limit-dl", type=int, default=0, help="仅调试冒烟；0=全量")
    ap.add_argument("--limit-hs", type=int, default=0, help="仅调试冒烟；0=全量")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--cmd", default="")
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

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    _require(domains, "--domains 为空")
    for d in domains:
        _require(d in ("dl3dv", "hypersim"), f"未知 domain: {d}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.pop("HISI_B200_ENTRY", None)
    os.environ.pop("ABC_ALLOW_UNEXPECTED", None)
    # 与 140 号 E6-5-1 基线保持同一数值环境（仅 deterministic；不改 TF32 默认值）。
    torch.backends.cudnn.deterministic = True
    dev = torch.device(args.device)

    log("🚀 E6-5-2 正式选档与 36 场景配对评测")
    log(f"  train_dir: {args.train_dir}")
    log(f"  ref_dir  : {args.ref_dir}")
    log(f"  paired   : {args.paired_b4}")
    log(f"  out      : {args.out}")
    log(f"  domains  : {','.join(domains)}")

    paired_ctx = m140.load_paired_context(SimpleNamespace(
        paired_b4=args.paired_b4, paired_b3=""))
    windows = paired_ctx["windows"]
    if args.limit_dl == 0 and "dl3dv" in domains:
        _require(len(windows.get("dl3dv", [])) == 24, "DL3DV 固定窗口数 != 24")
    if args.limit_hs == 0 and "hypersim" in domains:
        _require(len(windows.get("hypersim", [])) == 12, "Hypersim 固定窗口数 != 12")
    b4 = paired_ctx["b4"]
    for k in ("A1", "E8_50K", "B4_val", "B4_last"):
        _require(k in b4, f"paired-b4 缺 {k}")
        _require(Path(b4[k].get("path", "")).is_file(), f"paired-b4[{k}] 权重不存在")
    a1_path = Path(b4["A1"]["path"]).resolve()

    spec, run_cfg, reload_report = verify_training_artifacts(
        Path(args.train_dir), a1_path, Path(args.cfg),
        Path(args.train_list), Path(args.val_list),
    )
    log("✅ 正式 12K 训练产物与配置/权重/脚本散列核对通过")

    validation_rows = _read_jsonl(Path(args.train_dir) / "validation.jsonl")
    ckpt_map = _ckpt_steps(Path(args.train_dir))
    selection = select_checkpoint(
        validation_rows, ckpt_map, Path(args.train_dir),
        expected_stop_steps=int(spec["stop_steps"]),
    )
    selection["train_dir"] = args.train_dir
    selection["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json(out / "selection.json", selection)
    sel_step = int(selection["selected"]["step"])
    last_step = int(selection["last"]["step"])
    sel_label = step_label(sel_step)
    last_label = step_label(last_step)
    log(f"🎯 自动选档: selected={sel_step} ({sel_label}), last={last_step} ({last_label})")
    log(f"   selected dev heldout_viewavg={selection['selected']['validation_heldout_viewavg']:.5f} dB")

    refs, _a1_archive_baselines, ref_crosscheck, e651_summary = load_reference_data(
        Path(args.ref_dir), paired_ctx,
    )
    log(f"✅ E6-5-1 参照窗口/历史对拍通过: {ref_crosscheck['n_items']} 项，"
        f"最大差 {ref_crosscheck['max_abs_diff_psnr']:.3e} dB / "
        f"{ref_crosscheck['max_abs_diff_geom']:.3e}")

    t0 = time.perf_counter()
    model, model_cfg, load_info = m140.m70.build_model(
        args.repo, args.cfg, str(a1_path), int(args.in_res), False, dev,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _require(int(load_info.get("missing", -1)) == 0,
             f"A1 inference 模型加载 missing={load_info.get('missing')}")
    log(f"✅ A1 G 模型就绪 build={time.perf_counter() - t0:.1f}s "
        f"missing={load_info.get('missing')} unexpected={load_info.get('unexpected')}")

    init_branch = m141.ColorBranch(model).to(dev)
    init_branch.train(False)
    init_manifest = m141.trainable_manifest(init_branch, model)
    _require(int(init_manifest["total"]) == 9_634_816,
             "ColorBranch 可训练参数不是 9,634,816")
    init_state = m141.branch_state_cpu(init_branch)
    del init_branch
    torch.cuda.empty_cache()

    unique_steps = [sel_step] + ([last_step] if last_step != sel_step else [])
    branches = {}
    ckpt_info = {}
    for step in unique_steps:
        branch = m141.ColorBranch(model).to(dev)
        branch.train(False)
        m141.trainable_manifest(branch, model)
        if step == 0:
            ckpt_path = None
            ckpt_sha = None
            m141.load_ema_into_branch(branch, init_state, dev)
        else:
            ckpt_path = ckpt_map[step]
            payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            _verify_ckpt_payload(payload, step, spec, branch, init_manifest,
                                 9_634_816, f"step={step}")
            ckpt_sha = _sha256_file(ckpt_path)
            m141.load_ema_into_branch(branch, payload["ema"], dev)
        branch.eval()
        branch.requires_grad_(False)
        cur_state = m141.branch_state_cpu(branch)
        delta = _delta_stats(init_state, cur_state)
        info = {
            "step": step, "label": step_label(step),
            "checkpoint": str(ckpt_path) if ckpt_path is not None else None,
            "checkpoint_sha256": ckpt_sha,
            "parameter_delta_vs_a1": delta,
            "state_sha256": m141.state_sha256(cur_state),
        }
        branches[step] = (branch, info)
        ckpt_info[step] = info
        log(f"  ✅ C branch step={step} checkpoint={ckpt_path} "
            f"param_delta_l2={sum(v['l2'] ** 2 for v in delta.values()) ** 0.5:.6g}")

    all_metrics = {d: [] for d in domains}
    timing_rows = []
    acceptance_checks = []
    candidate_timing_lists = {
        k: [] for k in ("feature_decode_s", "render_heldout_s", "render_self_s", "ed_s")
    }
    global_peak_alloc = 0.0
    global_peak_reserved = 0.0
    for dom in domains:
        iter_args = SimpleNamespace(
            limit_dl=int(args.limit_dl) if dom == "dl3dv" else 0,
            limit_hs=int(args.limit_hs) if dom == "hypersim" else 0,
            in_res=int(args.in_res),
        )
        tasks = list(m140.iter_tasks(dom, iter_args, paired_ctx))
        _require(tasks, f"{dom} 没有可评测任务")
        log(f"\n── {dom}: {len(tasks)} 场景 ──")
        for ti, task in enumerate(tasks, 1):
            scene = task["scene"]
            log(f"[{dom} {ti}/{len(tasks)}] {scene}")
            recs, tinfo = _eval_scene_candidates(
                task, model, model_cfg, branches, dev,
                int(task["tgt_res"]), int(task["tgt_res"]),
                int(model.opacity_degree), float(model.near_plane), float(model.far_plane),
                out,
            )
            max_g = max_hook = max_alpha = max_ed = max_eda = 0.0
            a1_hash_ok = True
            for rr in recs:
                rec = rr["record"]
                a = rec["acceptance"]
                for tk in candidate_timing_lists:
                    tv = (rec.get("timing") or {}).get(tk)
                    if tv is not None:
                        candidate_timing_lists[tk].append(float(tv))
                for v in a["merge"]["geom_max_abs_vs_G_baseline"].values():
                    if v is not None:
                        max_g = max(max_g, float(v))
                for hk in ("hook_primary", "hook_self"):
                    for v in a[hk]["max_abs"].values():
                        max_hook = max(max_hook, float(v))
                max_alpha = max(
                    max_alpha,
                    float(a["alpha_primary_vs_a1"]["alpha_max_abs_vs_baseline"]),
                    float(a["alpha_self_vs_a1"]["alpha_max_abs_vs_baseline"]),
                )
                max_ed = max(max_ed, float(a["ed_primary_vs_a1"]["ray_ed_max_abs_vs_A1_baseline"]))
                max_eda = max(max_eda, float(a["ed_primary_vs_a1"]["ray_alpha_max_abs_vs_A1_baseline"]))
                a1_hash_ok = a1_hash_ok and bool(
                    a["g_vs_a1_baseline"]["geometry_and_feature_hashes_equal"]
                )
                hook_geom = max(
                    max(float(v) for k, v in a[hk]["max_abs"].items()
                        if k in ("xyz", "rotation", "scale", "opacity"))
                    for hk in ("hook_primary", "hook_self")
                )
                acceptance_checks.append({
                    "domain": dom, "scene": scene, "label": rec["label"], "step": rec["step"],
                    "geom_max_abs_vs_G": max(
                        (0.0 if v is None else float(v))
                        for v in a["merge"]["geom_max_abs_vs_G_baseline"].values()
                    ),
                    "hook_geom_max_abs": hook_geom,
                    "alpha_max_abs_vs_A1": max(
                        float(a["alpha_primary_vs_a1"]["alpha_max_abs_vs_baseline"]),
                        float(a["alpha_self_vs_a1"]["alpha_max_abs_vs_baseline"]),
                    ),
                    "ed_max_abs_vs_A1": float(a["ed_primary_vs_a1"]["ray_ed_max_abs_vs_A1_baseline"]),
                    "ed_alpha_max_abs_vs_A1": float(
                        a["ed_primary_vs_a1"]["ray_alpha_max_abs_vs_A1_baseline"]
                    ),
                    "a1_hash_equal": bool(
                        a["g_vs_a1_baseline"]["geometry_and_feature_hashes_equal"]
                    ),
                    "color_changed": bool(a["color_change"]["color_changed"]),
                })
                all_metrics[dom].append({
                    "scene": scene, "source": task["source"],
                    "inputs": list(task["in_idx"]), "targets": list(task["out_idx"]),
                    "label": rec["label"], "metrics": rec["metrics"],
                    "checkpoint": rec["checkpoint"], "step": rec["step"],
                })
            _require(
                max_g == 0.0 and max_hook == 0.0 and max_alpha == 0.0
                and max_ed == 0.0 and max_eda == 0.0,
                f"{dom}/{scene} 冻结验收非零: geom={max_g} hook={max_hook} "
                f"alpha={max_alpha} ed={max_ed}/{max_eda}",
            )
            _require(a1_hash_ok, f"{dom}/{scene} G 与同进程原始 A1 基线不一致")
            tinfo.update({
                "domain": dom, "scene": scene,
                "geom_max_abs": max_g, "hook_max_abs": max_hook,
                "alpha_max_abs": max_alpha, "ed_max_abs": max_ed,
                "ed_alpha_max_abs": max_eda,
            })
            timing_rows.append(tinfo)
            global_peak_alloc = max(global_peak_alloc, float(tinfo["scene_peak_allocated_gib"]))
            global_peak_reserved = max(global_peak_reserved, float(tinfo["scene_peak_reserved_gib"]))
            log(f"  ✅ {len(recs)} 候选通过：geom/hook/alpha/ED 全 0；"
                f"peak={tinfo['scene_peak_allocated_gib']:.2f} GiB")

    labels = [sel_label] + ([last_label] if last_label != sel_label else []) + [
        "B4_8K", "B4_12K", "A1", "E8_50K", "A1_E8",
    ]
    labels = list(dict.fromkeys(labels))
    contrasts = _make_contrasts(sel_label, last_label)

    domain_rows = {}
    for dom in domains:
        limit = int(args.limit_dl) if dom == "dl3dv" else int(args.limit_hs)
        windows_dom = windows[dom][: limit] if limit else windows[dom]
        by_scene = {}
        for rec in all_metrics[dom]:
            by_scene.setdefault(rec["scene"], {})[rec["label"]] = rec
        rows = []
        for win in windows_dom:
            scene = win["scene"]
            if scene not in by_scene:
                continue
            mdict = {}
            for lab in labels:
                if lab in by_scene[scene]:
                    rec = by_scene[scene][lab]
                    _require(
                        rec["inputs"] == win["inputs"] and rec["targets"] == win["targets"],
                        f"{dom}/{scene} {lab} 窗口与 paired-b4 不一致",
                    )
                    mdict[lab] = dict(rec["metrics"])
                else:
                    _require((dom, scene) in refs and lab in refs[(dom, scene)],
                             f"{dom}/{scene} 缺参照标签 {lab}")
                    mdict[lab] = dict(refs[(dom, scene)][lab])
            rows.append({
                "scene": scene, "source": win["source"],
                "inputs": list(win["inputs"]), "targets": list(win["targets"]),
                "metrics": mdict,
            })
        _require(rows, f"{dom} 汇总无配对行")
        domain_rows[dom] = rows

    summary_domains = {}
    paired_domains = {}
    for dom in domains:
        rows = domain_rows[dom]
        ds = build_domain_summary(dom, rows, labels, contrasts)
        summary_domains[dom] = ds
        paired_rows = [{
            "scene": row["scene"], "source": row["source"],
            "inputs": row["inputs"], "targets": row["targets"],
            "metrics": row["metrics"],
        } for row in rows]
        cpaired = {}
        for a, b, desc in contrasts:
            cname = f"{a} - {b}"
            cpaired[cname] = {
                "a": a, "b": b, "desc": desc,
                "per_scene_delta": {
                    k: [float(row["metrics"][a][k] - row["metrics"][b][k]) for row in rows]
                    for k in ds["metrics"][a]
                },
            }
        paired_domains[dom] = {
            "n_scenes": len(rows), "labels": labels,
            "rows": paired_rows, "contrasts": cpaired,
            "metrics_dropped_nonfinite": ds["metrics_dropped_nonfinite"],
        }

    n_checks = len(acceptance_checks)
    n_fail = sum(
        0 if (c["geom_max_abs_vs_G"] == 0.0 and c["hook_geom_max_abs"] == 0.0
              and c["alpha_max_abs_vs_A1"] == 0.0 and c["ed_max_abs_vs_A1"] == 0.0
              and c["ed_alpha_max_abs_vs_A1"] == 0.0 and c["a1_hash_equal"])
        else 1
        for c in acceptance_checks
    )
    max_geom = max((c["geom_max_abs_vs_G"] for c in acceptance_checks), default=0.0)
    max_hook = max((c["hook_geom_max_abs"] for c in acceptance_checks), default=0.0)
    max_alpha = max((c["alpha_max_abs_vs_A1"] for c in acceptance_checks), default=0.0)
    max_ed = max((c["ed_max_abs_vs_A1"] for c in acceptance_checks), default=0.0)
    max_eda = max((c["ed_alpha_max_abs_vs_A1"] for c in acceptance_checks), default=0.0)
    _require(n_fail == 0, f"正式冻结验收失败 {n_fail} 组")
    _require(max_geom == 0.0 and max_hook == 0.0 and max_alpha == 0.0
             and max_ed == 0.0 and max_eda == 0.0, "正式冻结验收存在非零最大差")

    val_by_step = {int(r["step"]): r for r in validation_rows}
    val_check = {}
    for tag, step in (("selected", sel_step), ("last", last_step)):
        row = val_by_step[step]
        scenes = row.get("scenes") or []
        val_check[tag] = {
            "step": step,
            "geometry_max_abs": _scene_max(scenes, "geometry_max_abs"),
            "opacity_precompute_max_abs": _scene_max(scenes, "opacity_precompute_max_abs"),
            "hook_target_max_geom_abs": _scene_max(scenes, "hook_target_max_geom_abs"),
            "hook_self_max_geom_abs": _scene_max(scenes, "hook_self_max_geom_abs"),
            "alpha_rgb_target_max_abs": _scene_max(scenes, "alpha_rgb_target_max_abs"),
            "ed_max_abs": _scene_max(scenes, "ed_max_abs"),
            "ed_alpha_max_abs": _scene_max(scenes, "ed_alpha_max_abs"),
        }
        for k, v in val_check[tag].items():
            if isinstance(v, float):
                _require(v == 0.0, f"validation {tag} {k}={v} 非零")
    val_op_max = max(
        (v or 0.0 for tag in val_check.values() for k, v in tag.items()
         if k == "opacity_precompute_max_abs"),
        default=0.0,
    )

    sel_feature, sel_render_p, sel_render_s = [], [], []
    for dom in domains:
        for row in paired_domains[dom]["rows"]:
            p = out / "per_scene" / dom / row["scene"] / f"main__{sel_label}.json"
            rr = _read_json(p)
            cc = rr["acceptance"]["color_change"]
            sel_feature.append(float(cc["feature_max_abs_vs_a1"]))
            sel_render_p.append(float(cc["render_heldout_max_abs_vs_a1"]))
            sel_render_s.append(float(cc["render_self_max_abs_vs_a1"]))

    acc_summary = {
        "n_checks": int(n_checks),
        "n_failed": int(n_fail),
        "max_geometry_max_abs": float(max_geom),
        "max_hook_geom_max_abs": float(max_hook),
        "max_alpha_max_abs": float(max_alpha),
        "max_ed_max_abs": float(max_ed),
        "max_ed_alpha_max_abs": float(max_eda),
        "a1_hash_match_checks": int(sum(1 for c in acceptance_checks if c["a1_hash_equal"])),
        "a1_hash_all_equal": bool(all(c["a1_hash_equal"] for c in acceptance_checks)),
        "validation_opacity_precompute_max_abs": float(val_op_max),
        "validation_by_step": val_check,
        "selected_feature_max_abs_vs_a1": float(max(sel_feature) if sel_feature else 0.0),
        "selected_render_heldout_max_abs_vs_a1": float(max(sel_render_p) if sel_render_p else 0.0),
        "selected_render_self_max_abs_vs_a1": float(max(sel_render_s) if sel_render_s else 0.0),
    }

    dl = summary_domains.get("dl3dv")
    hs = summary_domains.get("hypersim")
    if dl is not None and hs is not None:
        key_b4 = f"{sel_label} - B4_8K"
        _require(key_b4 in dl["contrasts"] and key_b4 in hs["contrasts"], f"缺对比 {key_b4}")
        dl_h = dl["contrasts"][key_b4]["metrics"]["heldout"]
        dl_s = dl["contrasts"][key_b4]["metrics"]["self"]
        hs_h = hs["contrasts"][key_b4]["metrics"]["heldout"]
        dl_gate = bool(dl_h["mean_delta"] >= 0.10 and dl_h["ci95"][0] > 0.0)
        other_ok = bool(dl_s["mean_delta"] >= -0.10 and hs_h["mean_delta"] >= -0.10)
        screening = {
            "domain_scope": domains,
            "hisilicon_34_included": False,
            "geometry_freeze_pass": bool(acc_summary["n_failed"] == 0),
            "dl3dv_heldout_vs_b4_8k": dl_h,
            "dl3dv_self_vs_b4_8k": dl_s,
            "hypersim_heldout_vs_b4_8k": hs_h,
            "dl3dv_heldout_gate": dl_gate,
            "other_two_no_drop_gt_010": other_ok,
            "h100_36_scene_gate_pass": bool(dl_gate and other_ok),
            "note": "最终文档筛选还要求海思 34 例；本报告未包含海思，不替海思补测下结论。",
        }
    else:
        screening = {
            "domain_scope": domains,
            "hisilicon_34_included": False,
            "geometry_freeze_pass": True,
            "note": "冒烟子集未运行完整 DL3DV+Hypersim，不计算完整筛选门槛。",
        }

    timing_summary = {
        "format": "E6-5-2-formal-timing-v1",
        "world": 1,
        "n_scene_rows": len(timing_rows),
        "global_peak_allocated_gib": float(global_peak_alloc),
        "global_peak_reserved_gib": float(global_peak_reserved),
        "aggregate": {
            k: _percentile_stats([float(r[k]) for r in timing_rows if r.get(k) is not None])
            for k in (
                "shared_forward_s", "raw_a1_forward_s", "a1_render_heldout_s",
                "a1_render_self_s", "a1_ed_s", "geom_metrics_s",
                "scene_peak_allocated_gib", "scene_peak_reserved_gib",
            )
        },
        "candidate_aggregate": {
            k: _percentile_stats(vals) for k, vals in candidate_timing_lists.items()
        },
        "rows": timing_rows,
    }

    generated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report = {
        "format": "E6-5-2-formal-report-v1",
        "generated_at": generated_at,
        "git_commit": args.git_commit,
        "cmd": args.cmd,
        "train_dir": args.train_dir,
        "ref_dir": args.ref_dir,
        "paired_b4": args.paired_b4,
        "cfg": args.cfg,
        "domains": domains,
        "selection": selection,
        "training_spec": spec,
        "training_run_config_summary": {
            "trainable": run_cfg.get("trainable"),
            "schedule": run_cfg.get("schedule"),
            "reload": reload_report.get("reload"),
            "checkpoint_12000_sha256": reload_report.get("checkpoint_sha256"),
        },
        "candidate_checkpoints": ckpt_info,
        "acceptance": acc_summary,
        "reference_crosscheck": ref_crosscheck,
        "e6_5_1_acceptance": e651_summary,
        "summary": {"domains": summary_domains},
        "screening": screening,
    }

    _write_json(out / "paired.json", {
        "format": "E6-5-2-formal-paired-v1",
        "generated_at": generated_at,
        "selection": {"selected": selection["selected"], "last": selection["last"]},
        "labels": labels,
        "domains": paired_domains,
    })
    _write_json(out / "summary.json", report)
    _write_json(out / "timing.json", timing_summary)
    _write_json(out / "acceptance" / "geometry_freeze.json", {
        "experiment": "E6-5-2",
        "generated_at": generated_at,
        "policy": {
            "geometry_source": "E6-2-A1 60K EMA frozen via shared refinenet1 prefix",
            "color_source": "independent output_conv1 + 192 SH rows (EMA checkpoint)",
            "checks": "merged geometry 5 fields vs independent G snapshot; rasterization hook fields; "
                      "alpha; expected depth ED; shared-prefix G vs same-process raw A1 full_model_field; "
                      "validation opacity_precompute",
            "tolerance": "all geometry/alpha/ED max_abs must be exactly 0",
        },
        "summary": acc_summary,
        "checks": acceptance_checks,
    })
    md_acc = [
        "# E6-5-2 正式几何冻结验收\n\n",
        f"生成：{generated_at}\n\n",
        f"- 场景×候选检查：{n_checks} 组，失败：{n_fail} 组。\n",
        f"- 合并场几何 max_abs：{max_geom:.3g}；渲染器 hook 几何 max_abs：{max_hook:.3g}。\n",
        f"- alpha / ED / ED alpha max_abs：{max_alpha:.3g} / {max_ed:.3g} / {max_eda:.3g}。\n",
        f"- G vs 同进程原始 A1 基线哈希：{sum(1 for c in acceptance_checks if c['a1_hash_equal'])}/{n_checks} 一致。\n",
        f"- 训练 validation `opacity_precompute_max_abs`：{val_op_max:.3g}。\n\n",
        "| 域 | 场景 | 档 | geom | hook | alpha | ED | ED alpha | G hash | color changed |\n",
        "|---|---|---|---:|---:|---:|---:|---:|:---:|:---:|\n",
    ]
    for c in acceptance_checks:
        md_acc.append(
            f"| {c['domain']} | {c['scene']} | {c['label']} | {c['geom_max_abs_vs_G']:.3g} | "
            f"{c['hook_geom_max_abs']:.3g} | {c['alpha_max_abs_vs_A1']:.3g} | "
            f"{c['ed_max_abs_vs_A1']:.3g} | {c['ed_alpha_max_abs_vs_A1']:.3g} | "
            f"{'✓' if c['a1_hash_equal'] else 'FAIL'} | {'✓' if c['color_changed'] else '—'} |\n"
        )
    (out / "acceptance" / "geometry_freeze.md").write_text(
        "".join(md_acc), encoding="utf-8", newline="\n"
    )
    _write_summary_md(out / "summary.md", report)
    log("🎉 E6_5_2_EVAL_DONE")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"❌ E6-5-2 正式评测失败: {exc}", file=sys.stderr, flush=True)
        raise
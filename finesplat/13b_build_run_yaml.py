#!/usr/bin/env python3
"""13b_build_run_yaml.py — 从机器无关的实验 yaml 生成一次运行的 yaml，并跑 01g 断言。

把 yellow_hisi_b200/15_formal_85k.sh 里内嵌的 yaml 生成逻辑抽成通用脚本（机器无关），
供 canada_h100/61–63 号（E8，蓝区 H100）使用；黄区 14/15 号保持原样不动。

做的事（与 15 号 heredoc 同语义）：
  1. 覆写运行期键：data_path / mvp_weights_path / checkpoint_dir / api_key_path /
     class_name / stop_steps / checkpoint_every / batch_size_per_gpu
  2. 可选覆写：lr / warmup / target_frame_select_type / perceptual_loss_weight
  3. 启动语义：--resume 0 → resume_ckpt="" + reset_training_state=true，且 checkpoint_dir
     必须为空（官方 `resume_ckpt or checkpoint_dir` 会 fallback 误加载旧模型）；
     --resume 1 → resume_ckpt=checkpoint_dir + reset_training_state=false，且目录里必须有 .pt
  4. 可选硬断言：--expect-opacity-bias / --expect-scale-bias（E8 用它锁住 +4.0 / -5.5137）
  5. 调 01g_check_exp448_2xplat_config.py，按 yaml 里的 res / gpp 自动传 --expect-res / --expect-gpp

用法：
  python 13b_build_run_yaml.py --src <实验 yaml> --dst <运行 yaml> \
      --data-list <清单> --init-ckpt <E3 C80K> --ckpt-dir <ckpt 目录> \
      --api-keys <api_keys.yaml> --stop-steps 120000 --ckpt-every 2000 --batch 1
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def _setk(txt: str, key: str, val) -> str:
    """覆写唯一键（`key:` 行整行替换）。恰好 1 处，否则源配置结构变了，直接失败。"""
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*$", lambda m: m.group(1) + str(val), txt)
    if n != 1:
        raise SystemExit(f"❌ 键 {key} 期望出现 1 次，实际 {n} 次 —— 源配置结构变了？")
    return new


def _getk(txt: str, key: str) -> str:
    m = re.search(rf"(?m)^\s*{key}:\s*(.+?)\s*(?:#.*)?$", txt)
    if not m:
        raise SystemExit(f"❌ yaml 里找不到键 {key}")
    return m.group(1).strip().strip('"').strip("'")


def _sha256_file(path: str) -> str:
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _load_a6_runtime(code_dir: str):
    import importlib.util
    path = os.path.join(code_dir, "a6_runtime.py")
    if not os.path.isfile(path):
        raise SystemExit(f"❌ 缺 a6_runtime.py: {path}")
    spec = importlib.util.spec_from_file_location("_a6_rt_13b", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_code_module(name: str, code_dir: str, filename: str):
    import importlib.util
    path = os.path.join(code_dir, filename)
    if not os.path.isfile(path):
        raise SystemExit(f"❌ 代码快照缺 {filename}: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(p))))


def _json_close(a, b, *, tol: float = 1e-8, path: str = "$") -> bool:
    import math
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(_json_close(a[k], b[k], tol=tol, path=f"{path}.{k}") for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_close(x, y, tol=tol, path=f"{path}[{i}]")
                                        for i, (x, y) in enumerate(zip(a, b)))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(float(a)) and math.isfinite(float(b))):
            return False
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))
    return a == b


def _expected_calibration_retry_path(planned: str, pool: list[str], pseed: int,
                                         attempt_no: int, stable_seed_fn) -> str:
    """Replay a6_data.fetch(): attempt 1/2 stay on origin; >=3 rotate same-source pool."""
    planned_n = _norm_path(planned)
    if int(attempt_no) <= 2:
        return planned_n
    if not pool:
        raise ValueError("empty retry pool")
    off = (int(stable_seed_fn(int(pseed), "retry")) + int(attempt_no) - 3) % len(pool)
    cand = pool[off]
    if cand == planned_n:
        cand = pool[(off + 1) % len(pool)]
    return cand


def _replay_calibration_indices(scene_path: str, src: str, sample_seed: int,
                                cfg, data_mod, manifest=None) -> tuple[list[int], list[int]]:
    """Replay the exact C10/N5 indices using the snapshot's a6_data.select."""
    import json
    import numpy as np
    with open(scene_path, encoding="utf-8") as fp:
        obj = json.load(fp)
    frames = obj.get("frames") or []
    if not isinstance(frames, list) or not frames:
        raise ValueError("scene frames empty")
    n = len(frames)
    mode = str(obj.get("frame_window_mode", "video")).lower()
    if src == "scannetpp":
        candidates = []
    elif mode == "random":
        candidates = list(range(n))
    else:
        min_d = int(cfg.data.get("window_min_dist", 40) or 40)
        max_d = int(cfg.data.get("window_max_dist", 75) or 75)
        min_d = min(min_d, n - 1)
        max_d = min(max_d, n - 1)
        if min_d > max_d:
            raise ValueError(f"window bounds invalid for n={n}: {min_d}..{max_d}")
        # DynamicInputDataset._getitem uses global np.random after fetch() seeds it.
        np.random.seed(int(sample_seed))
        fd = int(np.random.randint(min_d, max_d + 1))
        start = int(np.random.randint(0, max(1, n - fd)))
        candidates = list(range(start, start + fd + 1))
    c, nv, _paths = data_mod.select(
        scene_path, obj, src, candidates, int(sample_seed),
        cfg.data.get("a6_scannetpp_span", (20, 40)), (manifest or {}).get("excluded_frames", {}))
    return [int(x) for x in c], [int(x) for x in nv]


def _validate_calibration_plan(obj: dict, manifest_path: str, data_list: str,
                               cfg, code_dir: str) -> dict:
    """Independently rebuild and semantically verify the 32-window calibration (P1-C)."""
    import json
    import math
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    if not data_list or not os.path.isfile(data_list):
        raise SystemExit("❌ 校验标定需要 --data-list 指向实际有序训练清单")
    rows_text = [x.strip() for x in open(data_list, encoding="utf-8").read().splitlines() if x.strip()]
    if not rows_text:
        raise SystemExit("❌ 训练清单为空")
    norm_rows = [_norm_path(x) for x in rows_text]
    if len(set(norm_rows)) != len(norm_rows):
        raise SystemExit("❌ 训练清单含重复场景，拒绝作为标定有序清单")
    try:
        manifest_obj = json.loads(open(manifest_path, encoding="utf-8").read())
    except Exception as exc:
        raise SystemExit(f"❌ manifest 不能解析: {exc}")
    pools = manifest_obj.get("source_scene_lists") or {}
    sampler_mod = _load_code_module("_a613b_sampler", code_dir, "a6_step_sampler.py")
    data_mod = _load_code_module("_a613b_data", code_dir, "a6_data.py")
    seed = int(cfg.data.get("seed", 777))
    ds = SimpleNamespace(data_path=rows_text)
    scfg = OmegaConf.create({
        "data": {"seed": seed, "a6_manifest": os.path.abspath(manifest_path)},
        "training": {"batch_size_per_gpu": [1],
                     "train_steps": int(cfg.training.get("train_steps", 20000)),
                     "stop_steps": int(cfg.training.get("stop_steps", 20000))},
    })
    try:
        sampler = sampler_mod.A6StepSampler(ds, scfg, world_size=1, rank=0)
        plan = sampler_mod.fixed_windows(sampler)
    except Exception as exc:
        raise SystemExit(f"❌ 独立重建固定标定计划失败: {type(exc).__name__}: {exc}")
    if len(plan) != 32:
        raise SystemExit(f"❌ 独立重建固定计划为 {len(plan)} 窗，应为 32")
    windows = obj.get("windows") or []
    if len(windows) != 32:
        raise SystemExit("❌ 标定 windows 不是 32 条")
    pools_norm = {src: {_norm_path(x) for x in vals} for src, vals in pools.items()}
    wild_cats = manifest_obj.get("wildrgbd_categories") or {}
    wild_path_cat = {}
    for cat, vals in wild_cats.items():
        for x in vals:
            wild_path_cat.setdefault(_norm_path(x), []).append(str(cat))
    path_src: dict[str, str] = {}
    for src, vals in pools_norm.items():
        for nr in vals:
            if nr in path_src and path_src[nr] != src:
                raise SystemExit(f"❌ manifest 场景跨源重复: {nr} ({path_src[nr]} / {src})")
            path_src[nr] = src
    row_sources: list[str] = []
    retry_pools: dict[tuple[str, str | None], list[str]] = {}
    for raw, nr in zip(rows_text, norm_rows):
        src0 = path_src.get(nr)
        if src0 is None:
            raise SystemExit(f"❌ 训练清单场景不在 manifest 源池: {raw}")
        if src0 == "wildrgbd":
            cc0 = wild_path_cat.get(nr, [])
            if len(cc0) != 1:
                raise SystemExit(f"❌ 训练清单 Wild 类别归属不唯一/缺失: {raw} -> {cc0}")
            cat0: str | None = cc0[0]
        else:
            cat0 = None
        row_sources.append(src0)
        retry_pools.setdefault((src0, cat0), []).append(nr)

    for wi, ((src, (idx, _bucket, pseed)), rec) in enumerate(zip(plan, windows)):
        if not isinstance(rec, dict):
            raise SystemExit(f"❌ 标定窗口 {wi} 不是对象")
        if rec.get("index") != wi:
            raise SystemExit(f"❌ 标定窗口 {wi} index={rec.get('index')!r} 不匹配")
        if rec.get("source") != src:
            raise SystemExit(f"❌ 标定窗口 {wi} source={rec.get('source')}，重建计划={src}")
        try:
            planned = _norm_path(rows_text[int(idx)])
        except Exception as exc:
            raise SystemExit(f"❌ 标定窗口 {wi} 计划索引 {idx} 越界: {exc}")
        if _norm_path(rec.get("planned_scene", "")) != planned:
            raise SystemExit(f"❌ 标定窗口 {wi} planned_scene 与重建计划不符")
        try:
            rec_pseed = int(rec.get("planned_seed"))
        except Exception:
            raise SystemExit(f"❌ 标定窗口 {wi} planned_seed 非整数: {rec.get('planned_seed')!r}")
        if rec_pseed != int(pseed):
            raise SystemExit(f"❌ 标定窗口 {wi} planned_seed={rec_pseed} != 重建 {pseed}")
        actual = _norm_path(rec.get("actual_scene", ""))
        if actual not in pools_norm.get(src, set()):
            raise SystemExit(f"❌ 标定窗口 {wi} actual_scene 不在同源池: {rec.get('actual_scene')}")
        if src == "wildrgbd":
            cats = wild_path_cat.get(actual, [])
            if len(cats) != 1:
                raise SystemExit(f"❌ 标定窗口 {wi} Wild 场景类别归属不唯一/缺失: {rec.get('actual_scene')} -> {cats}")
            if rec.get("category") is None or str(rec.get("category")) != str(cats[0]):
                raise SystemExit(f"❌ 标定窗口 {wi} Wild 类别不符: {rec.get('category')!r} != {cats[0]!r}")
            win_cat: str | None = str(cats[0])
        else:
            if rec.get("category") is not None:
                raise SystemExit(f"❌ 标定窗口 {wi} 非 Wild 不应有 category: {rec.get('category')!r}")
            win_cat = None
        retries = rec.get("retries")
        if not isinstance(retries, list):
            raise SystemExit(f"❌ 标定窗口 {wi} retries 不是列表")
        pool = retry_pools.get((src, win_cat)) or []
        for k, rr in enumerate(retries, 1):
            if not isinstance(rr, dict):
                raise SystemExit(f"❌ 标定窗口 {wi} 重试记录 {k} 不是对象")
            try:
                attempt = int(rr.get("attempt"))
            except Exception:
                raise SystemExit(f"❌ 标定窗口 {wi} 重试记录 {k} attempt 非整数")
            if attempt != k:
                raise SystemExit(f"❌ 标定窗口 {wi} 重试 attempt={attempt} 应为 {k}")
            rp = _norm_path(rr.get("path", ""))
            if rp not in pools_norm.get(src, set()):
                raise SystemExit(f"❌ 标定窗口 {wi} 重试记录 {k} 不在同源池")
            try:
                expected_rp = _expected_calibration_retry_path(
                    planned, pool, rec_pseed, k, sampler_mod.stable_seed)
            except Exception as exc:
                raise SystemExit(f"❌ 标定窗口 {wi} 重试链重放失败: {exc}")
            if rp != expected_rp:
                raise SystemExit(
                    f"❌ 标定窗口 {wi} 重试链第 {k} 次路径不符: {rr.get('path')} != {expected_rp}")
            if not str(rr.get("reason") or "").strip():
                raise SystemExit(f"❌ 标定窗口 {wi} 重试记录 {k} 缺失败原因")
        try:
            actual_expected = _expected_calibration_retry_path(
                planned, pool, rec_pseed, len(retries) + 1, sampler_mod.stable_seed)
        except Exception as exc:
            raise SystemExit(f"❌ 标定窗口 {wi} 最终重试路径重放失败: {exc}")
        if actual != actual_expected:
            raise SystemExit(
                f"❌ 标定窗口 {wi} 实际场景与重试链不符: {rec.get('actual_scene')} != {actual_expected}")
        expected_actual_seed = (int(pseed) % 2**32 if not retries
                                else int(sampler_mod.stable_seed(int(pseed), len(retries)) % 2**32))
        if int(rec.get("sample_seed", -1)) != expected_actual_seed:
            raise SystemExit(f"❌ 标定窗口 {wi} sample_seed={rec.get('sample_seed')} != 重试链 {expected_actual_seed}")
        ins = rec.get("input_indices")
        tgs = rec.get("target_indices")
        if not isinstance(ins, list) or not isinstance(tgs, list):
            raise SystemExit(f"❌ 标定窗口 {wi} input/target_indices 非列表")
        if (len(ins) != 10 or len(tgs) != 15 or len(set(ins)) != 10 or len(set(tgs)) != 15
                or list(tgs[:10]) != list(ins) or set(ins) & set(tgs[10:])):
            raise SystemExit(f"❌ 标定窗口 {wi} C10/N5 帧号不合法")
        try:
            obj_scene = json.loads(open(rec.get("actual_scene"), encoding="utf-8").read())
        except Exception as exc:
            raise SystemExit(f"❌ 标定窗口 {wi} actual_scene 不可读: {exc}")
        frames = obj_scene.get("frames")
        if isinstance(frames, list) and frames:
            if max(tgs) >= len(frames) or min(tgs) < 0:
                raise SystemExit(f"❌ 标定窗口 {wi} 帧号越界 max={max(tgs)} frames={len(frames)}")
        try:
            rc, rn = _replay_calibration_indices(rec["actual_scene"], src,
                                                 int(rec["sample_seed"]), cfg, data_mod, manifest_obj)
        except Exception as exc:
            raise SystemExit(f"❌ 标定窗口 {wi} 真实帧重放失败: {type(exc).__name__}: {exc}")
        if rc != list(ins) or (list(rc) + list(rn)) != list(tgs):
            raise SystemExit(
                f"❌ 标定窗口 {wi} C10/N5 与实际重放不符: replay={rc + rn} record={tgs}")
    rows = obj.get("rows") or []
    if len(rows) != 32:
        raise SystemExit(f"❌ 标定梯度行数 {len(rows)} != 32")
    groups = ("dpt_head", "gaussian_head")
    rgb_terms = ("rgb", "rgb_c", "rgb_n", "mse_c", "mse_n", "perceptual_c", "perceptual_n")
    geom_terms = ("input_distance", "target_depth", "target_coverage", "chamfer",
                  "chamfer_p_to_gt", "chamfer_gt_to_p")
    row_keys_required = ("planned_scene", "planned_seed", "sample_seed", "retries",
                         "geometry_applicable", "category", "input_indices", "target_indices")
    for wi, (rec, row) in enumerate(zip(windows, rows)):
        if not isinstance(row, dict):
            raise SystemExit(f"❌ 标定梯度行 {wi} 不是对象")
        missing_keys = [k for k in row_keys_required if k not in row]
        if missing_keys:
            raise SystemExit(f"❌ 标定梯度行 {wi} 缺字段: {missing_keys}")
        if int(row.get("window", -1)) != wi or row.get("source") != rec.get("source"):
            raise SystemExit(f"❌ 标定梯度行 {wi} 与窗口记录不对应")
        if _norm_path(row.get("scene", "")) != _norm_path(rec.get("actual_scene", "")):
            raise SystemExit(f"❌ 标定梯度行 {wi} 场景与窗口不一致")
        if _norm_path(row.get("planned_scene", "")) != _norm_path(rec.get("planned_scene", "")):
            raise SystemExit(f"❌ 标定梯度行 {wi} 计划场景与窗口不一致")
        if int(row.get("planned_seed", -1)) != int(rec.get("planned_seed", -2)):
            raise SystemExit(f"❌ 标定梯度行 {wi} 计划种子与窗口不一致")
        if int(row.get("sample_seed", -1)) != int(rec.get("sample_seed", -2)):
            raise SystemExit(f"❌ 标定梯度行 {wi} 种子与窗口不一致")
        if int(row.get("retries", -1)) != len(rec.get("retries") or []):
            raise SystemExit(f"❌ 标定梯度行 {wi} 重试次数与窗口不一致")
        if not isinstance(row.get("geometry_applicable"), bool) or                 bool(row["geometry_applicable"]) != (rec.get("source") != "dl3dv"):
            raise SystemExit(f"❌ 标定梯度行 {wi} geometry_applicable 与源不符")
        if list(row.get("input_indices") or []) != list(rec.get("input_indices") or []):
            raise SystemExit(f"❌ 标定梯度行 {wi} 输入帧与窗口不一致")
        if list(row.get("target_indices") or []) != list(rec.get("target_indices") or []):
            raise SystemExit(f"❌ 标定梯度行 {wi} 目标帧与窗口不一致")
        if row.get("category") != rec.get("category"):
            raise SystemExit(f"❌ 标定梯度行 {wi} 类别与窗口不一致")
        gn = row.get("grad_norm") or {}
        if not isinstance(gn.get("dpt_head"), dict) or not isinstance(gn.get("gaussian_head"), dict):
            raise SystemExit(f"❌ 标定梯度行 {wi} 缺双参数组")
        applicable = rgb_terms + (geom_terms if rec.get("source") != "dl3dv" else ())
        for g in groups:
            for term in applicable:
                if term not in gn[g] or gn[g][term] is None:
                    raise SystemExit(f"❌ 标定梯度行 {wi} 缺适用项 {g}.{term}")
                try:
                    v = float(gn[g][term])
                except Exception:
                    raise SystemExit(f"❌ 标定梯度行 {wi} {g}.{term} 非数值")
                if not (math.isfinite(v) and v >= 0.0):
                    raise SystemExit(f"❌ 标定梯度行 {wi} {g}.{term}={v} 非有限/为负")
            if rec.get("source") == "dl3dv":
                for term in geom_terms:
                    if gn[g].get(term) is not None:
                        raise SystemExit(f"❌ DL3DV 梯度行 {wi} 不应有几何项 {g}.{term}")
        stats = row.get("stats")
        if not isinstance(stats, dict):
            raise SystemExit(f"❌ 标定梯度行 {wi} 缺 stats")
        bg = stats.get("bg")
        cov = stats.get("coverage")
        if not isinstance(bg, dict) or not isinstance(cov, dict):
            raise SystemExit(f"❌ 标定梯度行 {wi} 缺 bg/coverage 统计")
        for k in ("eligible_views", "enabled_views"):
            if k not in bg or not isinstance(bg.get(k), (int, float)) or not math.isfinite(float(bg[k])) or float(bg[k]) < 0:
                raise SystemExit(f"❌ 标定梯度行 {wi} stats.bg.{k} 非法")
        for k in ("c_pixels", "n_pixels", "c_needed_pixels", "n_needed_pixels"):
            if k not in cov or not isinstance(cov.get(k), (int, float)) or not math.isfinite(float(cov[k])) or float(cov[k]) < 0:
                raise SystemExit(f"❌ 标定梯度行 {wi} stats.coverage.{k} 非法")
        for k in ("n_input_valid", "n_target_valid", "chamfer_gt_points", "chamfer_pred_points", "chamfer_views"):
            v = stats.get(k)
            if k not in stats or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0:
                raise SystemExit(f"❌ 标定梯度行 {wi} stats.{k} 非法")
    cal = _load_code_module("_a613b_cal_verify", code_dir, "161_calibrate_a6.py")
    agg = cal._aggregate(rows, list(cal.SOURCES))
    w_in = float(obj.get("input_weight", -1))
    if not (math.isfinite(w_in) and w_in > 0):
        raise SystemExit(f"❌ 标定 input_weight={obj.get('input_weight')!r} 非有限正数")
    by_group, suggested = cal._gradient_weights(agg["overall"], w_in, cal.RATIOS)
    warnings = cal.calibration_gate(agg, suggested)
    if warnings:
        raise SystemExit(f"❌ 独立重算标定门禁失败: {warnings[:8]}")
    agg_s = cal._sanitize_json(agg)
    if not _json_close(obj.get("aggregate"), agg_s, tol=1e-7):
        raise SystemExit("❌ 标定 aggregate 与 rows 独立重算不一致")
    if not _json_close(obj.get("suggested_weights"), suggested, tol=1e-7):
        raise SystemExit("❌ 标定 suggested_weights 与 rows 独立重算不一致")
    if not _json_close(obj.get("suggested_weights_by_group"), by_group, tol=1e-7):
        raise SystemExit("❌ 标定 suggested_weights_by_group 与 rows 独立重算不一致")
    locked = obj.get("locked_weights") or {}
    keys = ("input_distance", "target_depth", "target_coverage", "chamfer")
    for k in keys:
        v = locked.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)) or float(v) <= 0:
            raise SystemExit(f"❌ 标定 locked_weights.{k}={v!r} 非有限正数")
    if abs(float(locked["input_distance"]) - w_in) > 1e-8 * max(1.0, w_in):
        raise SystemExit("❌ 标定 locked input_distance 与 input_weight 不一致")
    changed = False
    for k in ("target_depth", "target_coverage", "chamfer"):
        sv = suggested.get(k)
        if sv is not None:
            if abs(float(locked[k]) - float(sv)) > 1e-7 * max(1.0, abs(float(sv))):
                changed = True
        else:
            changed = True
    basis = obj.get("locked_basis")
    note = str(obj.get("adjustment_note") or "").strip()
    if changed and (basis != "manual" or not note):
        raise SystemExit("❌ 标定 locked_weights 偏离重新计算建议，但缺 manual/ adjustment_note")
    if not changed and basis != "suggested":
        raise SystemExit(f"❌ 未偏离标定建议时 locked_basis 应为 suggested，实际 {basis!r}")
    if obj.get("status") != "ok" or obj.get("warnings"):
        raise SystemExit("❌ 标定 status/warnings 与独立重算不一致")
    if abs(float(obj.get("input_weight", 0.0)) - float(cfg.training.a6_input_distance_weight)) > 1e-9 * max(1.0, w_in):
        raise SystemExit("❌ 标定 input_weight 与 YAML a6_input_distance_weight 不一致")
    return {"plan_windows": 32, "rows_matched": 32, "aggregate_recomputed": True,
            "suggested_recomputed": True, "replay_checked": 32}


def validate_a6_calibration(calib_path: str, init_ckpt: str, manifest: str, yaml_path: str,
                            code_dir: str, required: bool, data_list: str = "",
                            run_repo: str = "") -> dict:
    """Fail-closed validation of a locked A6 calibration file (P1-C/P1-K)."""
    import hashlib
    import json
    if not calib_path:
        if required:
            raise SystemExit("❌ 该模式必须提供 --a6-calibration-file（已锁定标定；calib 模式不需要）")
        return {}
    if not os.path.isfile(calib_path):
        raise SystemExit(f"❌ 标定文件不存在: {calib_path}")
    try:
        obj = json.loads(open(calib_path, encoding="utf-8").read())
    except Exception as exc:
        raise SystemExit(f"❌ 标定文件不是合法 JSON: {calib_path}: {exc}")
    if not isinstance(obj, dict):
        raise SystemExit("❌ 标定文件不是 JSON 对象")
    if obj.get("format") != "E6-2-A6-calibration-v3":
        raise SystemExit(f"❌ 标定文件 format 不符: {obj.get('format')!r}（需 E6-2-A6-calibration-v3）")
    if obj.get("status") != "ok":
        raise SystemExit(f"❌ 标定未通过门禁: status={obj.get('status')!r} warnings={obj.get('warnings')}")
    if int(obj.get("windows_fixed", -1)) != 32:
        raise SystemExit(f"❌ 标定窗口数 {obj.get('windows_fixed')} != 32")
    if not isinstance(obj.get("windows"), list) or len(obj["windows"]) != 32 or not obj.get("windows_sha256"):
        raise SystemExit("❌ 标定文件缺 32 个实际窗口记录或 windows_sha256")
    if obj.get("warnings"):
        raise SystemExit(f"❌ 标定 warnings 非空: {obj['warnings'][:3]}")
    if obj.get("step_equivalent") != 3000:
        raise SystemExit(f"❌ 标定 step_equivalent={obj.get('step_equivalent')!r} != 3000")
    counts = obj.get("window_source_counts") or {}
    exp_counts = {"hypersim": 4, "ue": 6, "gobjaverse": 4, "blendedmvs": 4,
                  "wildrgbd": 3, "scannetpp": 6, "dl3dv": 5}
    if counts != exp_counts:
        raise SystemExit(f"❌ 标定 window_source_counts 不符: {counts!r} != {exp_counts!r}")
    blob = json.dumps(obj["windows"], sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
    if obj.get("windows_sha256") != hashlib.sha256(blob).hexdigest():
        raise SystemExit("❌ 标定 windows_sha256 与 windows 内容不符（窗口记录被篡改）")
    ph = obj.get("payload_sha256")
    if not isinstance(ph, str) or len(ph) != 64:
        raise SystemExit("❌ 标定缺 payload_sha256")
    body = {k: v for k, v in obj.items() if k != "payload_sha256"}
    blob = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    if hashlib.sha256(blob).hexdigest() != ph:
        raise SystemExit("❌ 标定 payload_sha256 校验失败（有效载荷被篡改）")
    if obj.get("checkpoint_sha256") != _sha256_file(init_ckpt):
        raise SystemExit("❌ 标定 checkpoint_sha256 与 --init-ckpt 不符（错起点）")
    if not manifest or not os.path.isfile(manifest):
        raise SystemExit("❌ 校验标定需要 --a6-manifest 指向实际 manifest")
    if obj.get("manifest_sha256") != _sha256_file(manifest):
        raise SystemExit("❌ 标定 manifest_sha256 与 --a6-manifest 不符（错清单）")
    if not data_list or not os.path.isfile(data_list):
        raise SystemExit("❌ 校验标定需要 --data-list 指向实际有序训练清单")
    if obj.get("data_list_sha256") != _sha256_file(data_list):
        raise SystemExit("❌ 标定 data_list_sha256 与 --data-list 不符（训练清单已变或顺序/内容不同）")
    rt = _load_a6_runtime(code_dir)
    try:
        cur_code = rt.code_hash(code_dir)
    except Exception as exc:
        raise SystemExit(f"❌ 代码快照哈希失败: {exc}")
    if obj.get("code_sha256") != cur_code:
        try:
            from omegaconf import OmegaConf
            training = OmegaConf.load(yaml_path).training
            if not required or not run_repo or training.reset_training_state or not training.resume_ckpt:
                raise ValueError("only an explicit resume can use a recovery snapshot")
            rt.check_recovery_code(code_dir, run_repo, obj.get("code_sha256"), _sha256_file(calib_path))
        except (AttributeError, KeyError, ValueError, OSError) as exc:
            raise SystemExit(f"❌ 标定 code_sha256 与当前代码快照不符（代码已变，需重跑 calib）: {exc}")
        print(f"🔎 A6 4104 原标定兼容校验通过 {obj['code_sha256']} -> {cur_code}")
    if run_repo:
        try:
            cur_repo = rt.run_repo_hash(run_repo)
            cur_vgg = rt.vgg_sha256(run_repo)
        except Exception as exc:
            raise SystemExit(f"❌ 运行仓/VGG 校验失败: {type(exc).__name__}: {exc}")
        if not obj.get("run_repo_sha256") or obj.get("run_repo_sha256") != cur_repo:
            raise SystemExit("❌ 标定 run_repo_sha256 与当前补丁运行仓不符")
        if not obj.get("vgg_sha256") or obj.get("vgg_sha256") != cur_vgg:
            raise SystemExit("❌ 标定 vgg_sha256 与当前隔离运行仓 VGG 不符")
    elif required:
        raise SystemExit("❌ 校验标定需要 --repo 指向实际补丁运行仓（绑定源码和 VGG）")
    keys = ("input_distance", "target_depth", "target_coverage", "chamfer")
    lw = obj.get("locked_weights") or {}
    for k in keys:
        v = lw.get(k)
        if not isinstance(v, (int, float)) or not (v > 0) or v != v or v in (float("inf"), float("-inf")):
            raise SystemExit(f"❌ 标定 locked_weights.{k} 缺失或非有限正数: {v!r}")
    sug = obj.get("suggested_weights") or {}
    changed = any(sug.get(k) is not None and abs(float(sug[k]) - float(lw[k])) > 1e-9
                  for k in ("target_depth", "target_coverage", "chamfer"))
    if changed and not str(obj.get("adjustment_note") or "").strip():
        raise SystemExit("❌ locked_weights 与 suggested_weights 不同但 adjustment_note 为空")
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(yaml_path)
    yw = {"input_distance": float(cfg.training.a6_input_distance_weight),
          "target_depth": float(cfg.training.a6_target_depth_weight),
          "target_coverage": float(cfg.training.a6_coverage_weight),
          "chamfer": float(cfg.training.a6_chamfer_weight)}
    for k in keys:
        if abs(yw[k] - float(lw[k])) > 1e-9 * max(1.0, abs(yw[k])):
            raise SystemExit(f"❌ yaml 的 a6_{k}_weight={yw[k]} 与标定 locked_weights.{k}={lw[k]} 不符")
    recipe = rt.config_fingerprint(cfg)["sha256"]
    if obj.get("recipe_sha256") != recipe:
        raise SystemExit("❌ 标定 recipe_sha256 与当前训练配方不符（超参或权重被改）")
    plan_rep = _validate_calibration_plan(obj, manifest, data_list, cfg, code_dir)
    print(f"  ✅ 标定校验通过: status=ok locked={lw} basis={obj.get('locked_basis')} windows=32 "
          f"plan_rows={plan_rep['rows_matched']}")
    return {"locked_weights": lw, "recipe_sha256": recipe, "code_sha256": cur_code,
            "data_list_sha256": obj.get("data_list_sha256"), "plan": plan_rep}


def verify_a6_init_model(register_path: str, repo: str, cfg_path: str, init_ckpt: str) -> dict:
    """Build the real A6TwoExpert model and check every state key/shape against EMA."""
    import importlib
    import importlib.util
    import torch
    from omegaconf import OmegaConf
    if not register_path or not os.path.isfile(register_path):
        raise SystemExit(f"❌ --verify-init-model 需要 --a6-register 指向 156_register_a6_model.py: {register_path!r}")
    repo = os.path.abspath(repo or os.getcwd())
    rt = _load_a6_runtime(os.path.dirname(os.path.abspath(register_path)))
    try:
        rt.vgg_sha256(repo)
    except Exception as exc:
        raise SystemExit(f"❌ 运行仓感知损失权重校验失败: {type(exc).__name__}: {exc}")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    spec = importlib.util.spec_from_file_location("_a6_reg_13b", register_path)
    reg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reg)
    dotted = reg.register(repo, verbose=False)
    mod_name, cls_name = dotted.rsplit(".", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    cfg = OmegaConf.load(cfg_path)
    old_perc = cfg.training.get("perceptual_loss_weight", 0.0)
    cfg.training.perceptual_loss_weight = 0.0   # 只为构造 state_dict，避免下载 VGG 权重
    model = cls(cfg)
    sd = model.state_dict()
    del model
    ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    ema = ck.get("ema") if isinstance(ck, dict) else None
    if not isinstance(ema, dict) or not ema:
        raise SystemExit(f"❌ 起点 ckpt 无 ema state_dict: {init_ckpt}")
    missing = sorted(set(sd) - set(ema))
    extra = sorted(set(ema) - set(sd))
    shape = [(k, tuple(sd[k].shape), tuple(ema[k].shape)) for k in sd
             if k in ema and tuple(sd[k].shape) != tuple(ema[k].shape)]
    if missing or shape:
        raise SystemExit(
            f"❌ 起点 EMA 与真实 A6 模型不匹配: missing={missing[:8]} shape_mismatch={shape[:8]} "
            f"(model_keys={len(sd)}, ema_keys={len(ema)}, extra={extra[:5]})")
    if extra:
        print(f"  ⚠️ 起点 EMA 含 {len(extra)} 个模型外键（load_ckpt strict=False 会忽略）: {extra[:5]}")
    print(f"  ✅ 起点 EMA 与真实 A6 模型匹配: {len(sd)} keys")
    return {"n_keys": len(sd), "extra": extra}


def main() -> int:
    ap = argparse.ArgumentParser(description="生成运行 yaml 并跑 01g 断言")
    ap.add_argument("--src", required=True, help="机器无关的实验 yaml")
    ap.add_argument("--dst", required=True, help="运行 yaml 落点")
    ap.add_argument("--data-list", required=True, help="相机 json 绝对路径清单")
    ap.add_argument("--init-ckpt", required=True, help="mvp_weights_path（只取 ema 权重的起点）")
    ap.add_argument("--ckpt-dir", required=True, help="checkpoint_dir")
    ap.add_argument("--api-keys", required=True, help="api_keys.yaml 落点（离线 wandb 占位）")
    ap.add_argument("--stop-steps", required=True, type=int)
    ap.add_argument("--ckpt-every", required=True, type=int)
    ap.add_argument("--batch", required=True, type=int, help="batch_size_per_gpu（单桶）")
    ap.add_argument("--resume", default="0", choices=["0", "1"],
                    help="0=首次启动（只取权重，步数从 0）/ 1=断点恢复（接着步数走）")
    ap.add_argument("--lr", default="", help="覆写 training.lr（空=保持源值）")
    ap.add_argument("--warmup", default="", help="覆写 training.warmup（空=保持源值）")
    ap.add_argument("--target-select", default="", help="覆写 data.target_frame_select_type")
    ap.add_argument("--train-steps", default="", help="覆写 training.train_steps（cosine horizon；E6-2 分段 60K 用。空=保持源值）")
    ap.add_argument("--depth-w", default="", help="覆写 training.depth_loss_weight（E6 深度监督；空=保持源值）")
    ap.add_argument("--a5-target-depth-w", default="", help="覆写 A5 target rendered depth 系数")
    ap.add_argument("--a5-coverage-w", default="", help="覆写 A5 surface coverage 系数")
    ap.add_argument("--a5-chamfer-w", default="", help="覆写 A5 bidirectional Chamfer 系数")
    ap.add_argument("--a6-manifest", default="", help="覆写 data.a6_manifest（A6 动态采样清单）")
    ap.add_argument("--a6-input-distance-w", default="", help="覆写 A6 input distance 系数")
    ap.add_argument("--a6-target-depth-w", default="", help="覆写 A6 target rendered depth 系数")
    ap.add_argument("--a6-coverage-w", default="", help="覆写 A6 coverage 系数")
    ap.add_argument("--a6-chamfer-w", default="", help="覆写 A6 Chamfer 系数")
    ap.add_argument("--a6-init-ckpt", default="", help="A6 起点 EMA 路径（写进 training.a6_init_ckpt 供指纹使用；默认=--init-ckpt）")
    ap.add_argument("--a6-calibration-file", default="", help="锁定的 A6 标定 JSON（写进 training.a6_calibration_file）")
    ap.add_argument("--no-perceptual", action="store_true",
                    help="perceptual_loss_weight=0（偏离官方 0.2，报告必须写明）")
    ap.add_argument("--class-name", default="src.commands.exp448_entry.KnownCameraTwoExpert")
    ap.add_argument("--expect-opacity-bias", default="", help="硬断言 model.gaussians.opacity_bias")
    ap.add_argument("--expect-scale-bias", default="", help="硬断言 model.gaussians.scale_bias")
    ap.add_argument("--skip-01g", action="store_true", help="跳过 01g（只调试 yaml 生成时用）")
    ap.add_argument("--a6-code-dir", default="", help="A6 代码快照目录（写入 training.a6_code_dir，默认本脚本所在目录）")
    ap.add_argument("--a6-require-calibration", action="store_true", help="A6 消费标定模式：必须给 --a6-calibration-file 且校验通过")
    ap.add_argument("--a6-register", default="", help="156_register_a6_model.py 路径（--verify-init-model 用）")
    ap.add_argument("--repo", default="", help="已打补丁的隔离 2Xplat 仓库路径（--verify-init-model 用）")
    ap.add_argument("--verify-init-model", action="store_true", help="用真实 A6TwoExpert 模型核对起点 EMA 的必需键与形状")
    a = ap.parse_args()

    for p, label in ((a.src, "源 yaml"), (a.data_list, "数据清单"),
                     (a.init_ckpt, "起点权重"), (a.api_keys, "api_keys")):
        if not os.path.isfile(p):
            raise SystemExit(f"❌ {label}不存在: {p}")

    txt = open(a.src, encoding="utf-8").read()
    gpp = _getk(txt, "gaussians_per_patch")
    res = _getk(txt, "resize_h")

    # ── 可选硬断言：先查再改，E8 的 +4.0 / -5.5137 不被手改悄悄破坏 ──
    for key, want in (("opacity_bias", a.expect_opacity_bias), ("scale_bias", a.expect_scale_bias)):
        if not want:
            continue
        got = _getk(txt, key)
        if abs(float(got) - float(want)) > 1e-6:
            raise SystemExit(f"❌ model.gaussians.{key} = {got}，期望 {want}（续训谱系锁定的值）")
        print(f"  ✅ {key} = {got}")

    # ── 启动语义：必须在写 yaml 之前按目录实际内容判定 ──
    ckpts = sorted(glob.glob(os.path.join(a.ckpt_dir, "*.pt")))
    if a.resume == "1":
        if not ckpts:
            raise SystemExit(f"❌ --resume 1 但 {a.ckpt_dir} 里没有 .pt —— 假恢复，拒绝启动")
        print(f"  ♻️  断点恢复：{len(ckpts)} 个 ckpt，用最后一个 {os.path.basename(ckpts[-1])}")
    else:
        if ckpts:
            names = ", ".join(os.path.basename(c) for c in ckpts[:3])
            raise SystemExit(
                f"❌ 首次启动但 {a.ckpt_dir} 已有 {len(ckpts)} 个 .pt（{names}…）：\n"
                "   官方 `resume_ckpt or checkpoint_dir` 会 fallback 误加载旧模型并覆盖。\n"
                "   → 接着跑用 --resume 1；从 E3 重新开始请换新的 checkpoint_dir")
        print(f"  🆕 首次启动：{a.ckpt_dir} 为空，只取 {os.path.basename(a.init_ckpt)} 的权重，步数从 0")

    txt = _setk(txt, "data_path", f'"{a.data_list}"')
    txt = _setk(txt, "mvp_weights_path", f'"{a.init_ckpt}"')
    txt = _setk(txt, "checkpoint_dir", f'"{a.ckpt_dir}"')
    txt = _setk(txt, "api_key_path", f'"{a.api_keys}"')
    txt = _setk(txt, "class_name", f'"{a.class_name}"')
    txt = _setk(txt, "stop_steps", a.stop_steps)
    txt = _setk(txt, "checkpoint_every", a.ckpt_every)
    txt = _setk(txt, "batch_size_per_gpu", f"[{a.batch}]")
    if a.resume == "1":
        txt = _setk(txt, "resume_ckpt", f'"{a.ckpt_dir}"')
        txt = _setk(txt, "reset_training_state", "false")
    else:
        txt = _setk(txt, "resume_ckpt", '""')
        txt = _setk(txt, "reset_training_state", "true")

    overridden = []
    if a.lr:
        txt = _setk(txt, "lr", a.lr); overridden.append(f"lr={a.lr}")
    if a.warmup:
        txt = _setk(txt, "warmup", a.warmup); overridden.append(f"warmup={a.warmup}")
    if a.target_select:
        txt = _setk(txt, "target_frame_select_type", f'"{a.target_select}"')
        overridden.append(f"target_frame_select_type={a.target_select}")
    if a.train_steps:
        txt = _setk(txt, "train_steps", a.train_steps); overridden.append(f"train_steps={a.train_steps}")
    if a.depth_w:
        txt = _setk(txt, "depth_loss_weight", a.depth_w); overridden.append(f"depth_loss_weight={a.depth_w}")
    if a.a5_target_depth_w:
        txt = _setk(txt, "a5_target_depth_weight", a.a5_target_depth_w)
        overridden.append(f"a5_target_depth_weight={a.a5_target_depth_w}")
    if a.a5_coverage_w:
        txt = _setk(txt, "a5_target_coverage_weight", a.a5_coverage_w)
        overridden.append(f"a5_target_coverage_weight={a.a5_coverage_w}")
    if a.a5_chamfer_w:
        txt = _setk(txt, "a5_chamfer_weight", a.a5_chamfer_w)
        overridden.append(f"a5_chamfer_weight={a.a5_chamfer_w}")
    if a.a6_manifest:
        txt = _setk(txt, "a6_manifest", f'"{a.a6_manifest}"')
        overridden.append(f"a6_manifest={a.a6_manifest}")
    if a.a6_input_distance_w:
        txt = _setk(txt, "a6_input_distance_weight", a.a6_input_distance_w)
        overridden.append(f"a6_input_distance_weight={a.a6_input_distance_w}")
    if a.a6_target_depth_w:
        txt = _setk(txt, "a6_target_depth_weight", a.a6_target_depth_w)
        overridden.append(f"a6_target_depth_weight={a.a6_target_depth_w}")
    if a.a6_coverage_w:
        txt = _setk(txt, "a6_coverage_weight", a.a6_coverage_w)
        overridden.append(f"a6_coverage_weight={a.a6_coverage_w}")
    if a.a6_chamfer_w:
        txt = _setk(txt, "a6_chamfer_weight", a.a6_chamfer_w)
        overridden.append(f"a6_chamfer_weight={a.a6_chamfer_w}")
    if a.a6_init_ckpt:
        if not os.path.isfile(a.a6_init_ckpt):
            raise SystemExit(f"❌ --a6-init-ckpt 不存在: {a.a6_init_ckpt}")
        txt = _setk(txt, "a6_init_ckpt", f'"{a.a6_init_ckpt}"')
        overridden.append(f"a6_init_ckpt={a.a6_init_ckpt}")
    elif "A6TwoExpert" in a.class_name:
        txt = _setk(txt, "a6_init_ckpt", f'"{a.init_ckpt}"')
    if a.a6_calibration_file:
        if not os.path.isfile(a.a6_calibration_file):
            raise SystemExit(f"❌ --a6-calibration-file 不存在: {a.a6_calibration_file}")
        txt = _setk(txt, "a6_calibration_file", f'"{a.a6_calibration_file}"')
        overridden.append(f"a6_calibration_file={a.a6_calibration_file}")
    if a.no_perceptual:
        txt = _setk(txt, "perceptual_loss_weight", "0.0")
        overridden.append("perceptual_loss_weight=0.0（⚠️ 偏离官方 0.2）")

    _a6_code_dir = ""
    if "A6TwoExpert" in a.class_name:
        _a6_code_dir = os.path.abspath(a.a6_code_dir or _THIS_DIR)
        txt = _setk(txt, "a6_code_dir", f'"{_a6_code_dir}"')
    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    with open(a.dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print(f"  ✅ 已写 {a.dst}")

    # ── 起点 ckpt 与 yaml 的 gpp 一致性（2026-12-23）：防止「448/gpp64 配置 + 768/gpp16 起点」这类错配。
    #    解码器权重行数 = gpp × 23（每高斯 depth 1 + offset 2 + feature 12 + scale 3 + rot 4 + opacity 1），
    #    与分辩率无关，所以只能查 gpp；分辩率错配靠调用方显式 export E6_2_CFG_SRC 并在 01g 的 --expect-res 看。
    if True:
        import torch
        ck = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict):
            raise SystemExit(f"❌ 起点 ckpt 不是 dict: {a.init_ckpt}")
        if "A6TwoExpert" in a.class_name:
            if not isinstance(ck.get("ema"), dict):
                raise SystemExit(f"❌ A6 起点必须是含 'ema' 状态字（selected A5 EMA）的 ckpt: {a.init_ckpt}")
            sd = ck["ema"]
            if isinstance(ck.get("model"), dict) and set(ck["model"]) != set(sd):
                raise SystemExit(f"❌ 起点 ckpt 的 model/ema state_dict 键集合不一致: {a.init_ckpt}")
        else:
            sd = ck.get("ema") if isinstance(ck.get("ema"), dict) else ck.get("model", {})
        rows = next((v.shape[0] for k, v in sd.items() if k.endswith("gaussian_decoder.1.weight")), None)
        if rows is None:
            raise SystemExit(f"❌ 起点 ckpt 里找不到 gaussian_decoder.1.weight：{a.init_ckpt}")
        gpp_ckpt = rows // 23
        gpp_yaml = int(float(_getk(txt, "gaussians_per_patch")))
        print(f"  🔎 起点 ckpt 解码器 {rows} 行 → gpp={gpp_ckpt}；yaml gpp={gpp_yaml}")
        if rows % 23 or gpp_ckpt != gpp_yaml:
            raise SystemExit(
                f"❌ 起点 ckpt gpp={gpp_ckpt}（{rows} 行）与 yaml gpp={gpp_yaml} 不一致 —— 配置源选错了"
                f"（r0 应为 exp768_p8_gpp16_e6_2_depth.yaml）"
            )
        print("  ✅ 起点 ckpt 与 yaml 的 gpp 一致")
    if "A6TwoExpert" in a.class_name and (a.verify_init_model or a.a6_register):
        verify_a6_init_model(a.a6_register, a.repo or os.getcwd(), a.dst, a.init_ckpt)
    if "A6TwoExpert" in a.class_name:
        validate_a6_calibration(a.a6_calibration_file, a.init_ckpt, a.a6_manifest, a.dst,
                                _a6_code_dir or _THIS_DIR, required=a.a6_require_calibration,
                                data_list=a.data_list, run_repo=a.repo or "")
    print(f"     res={res} gpp={gpp} stop_steps={a.stop_steps} ckpt_every={a.ckpt_every} "
          f"batch=[{a.batch}] resume={a.resume}")
    if overridden:
        print(f"     ⚠️ override: {', '.join(overridden)}")

    if a.skip_01g:
        return 0
    cmd = [sys.executable, os.path.join(_THIS_DIR, "01g_check_exp448_2xplat_config.py"),
           "--config", a.dst, "--expect-res", res, "--expect-gpp", gpp]
    print("  🔍 01g:", " ".join(cmd[1:]))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())

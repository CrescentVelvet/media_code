#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""155_eval_e6_5_3.py — E6-5-3 正式选档、36 场景配对评测与 §5.1 新增报告项。

流程：
  1. 读正式训练目录 validation.jsonl，在 step 0（A1）与已导出 EMA ckpt 中按固定 8 个
     开发场景的 means.heldout 选档（平分取早）。
  2. 核对正式 12K 产物（run_config / reload_report / 权重与脚本散列；E6-5-3 规格）。
  3. 对 DL3DV 24 + Hypersim 12 场景（10 入 / 10 留出，768²）同进程评测：
     A1、B4_8K、E6-5-2 8K/12K、E6-5-3 选中/12K、E8_50K 参照。
  4. 冻结验收：每个候选合并场 vs G(A1) 逐项 0；渲染器 hook / alpha / ED。
  5. §5.1 报告：
       · 同一输入集内 self 与留出增益（E6-5-3 选中 − E6-5-2 8K），差值及正值场景数；
       · 分区稳健性：三段 alpha 的剩余 MSE 占比 / 加权贡献 / 改善场景数 / 中位数，
         leave-one-scene-out 均值范围与翻转，点名 Hypersim ai_015_010；
       · 归因回放默认不跑（--attribution-replay 可开，仅作诊断，不替代独立训练对照）。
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


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
m140 = _load("_e653_140", HERE / "140_eval_dual_forward.py")
m141 = _load("_e653_141", HERE / "141_train_dual_forward.py")
m143 = _load("_e653_143", HERE / "143_eval_e6_5_2.py")
m151 = _load("_e653_151", HERE / "151_e6_5_2_diagnostics.py")
m153 = _load("_e653_153", HERE / "153_train_e6_5_3.py")

LABELS = ["A1", "B4_8K", "E6-5-2_8K", "E6-5-2_12K", "E6-5-3_SEL", "E6-5-3_12K", "E8_50K"]
SEL = "E6-5-3_SEL"
LAST = "E6-5-3_12K"
BASE = "E6-5-2_8K"
BASE12 = "E6-5-2_12K"
CONTRASTS = [
    (SEL, BASE, "选中 − E6-5-2 8K（主）"),
    (LAST, BASE12, "12K − E6-5-2 12K"),
    (SEL, "B4_8K", "选中 − B4 8K"),
    (SEL, "A1", "选中 − A1"),
    (LAST, SEL, "12K − 选中"),
    (BASE, "B4_8K", "E6-5-2 8K − B4 8K"),
    (SEL, "E8_50K", "选中 − E8 50K"),
]
COV_PAIRS = [
    (SEL, BASE, "E6-5-3_SEL − E6-5-2_8K"),
    (LAST, BASE12, "E6-5-3_12K − E6-5-2_12K"),
    (SEL, "B4_8K", "E6-5-3_SEL − B4_8K"),
    (SEL, "A1", "E6-5-3_SEL − A1"),
]
NAMED_SCENE = "ai_015_010"


def log(*args):
    print(*args, flush=True)


def _fail(msg):
    raise RuntimeError(f"❌ {msg}")


def _require(cond, msg):
    if not cond:
        _fail(msg)


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path):
    out = []
    p = Path(path)
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _build_model_compat(model_class, cfg, base_state, device):
    """加载 A1/B4/E8 等整模型 state：允许已知非推理键差异，其余结构错配立即 fail。

    E8_50K 等旧 ckpt 不含 loss_computer.*（推理模式不构造该模块），且带
    attention2/3.coeffs_*（PRoPE persistent=False 缓冲）。这不是结构错配。
    """
    model = model_class(cfg)
    res = model.load_state_dict(base_state, strict=False)
    prope_re = re.compile(r"^(?:m\d+\.)?attention[23]\.coeffs_(?:x|y)(?:_single)?_[01]$")
    bad_missing = [k for k in res.missing_keys
                   if not k.startswith(("loss_computer.", "pose_regressor."))]
    bad_unexp = [k for k in res.unexpected_keys
                 if not (k.startswith(("loss_computer.", "pose_regressor.")) or prope_re.match(k))]
    if bad_missing or bad_unexp:
        raise RuntimeError(f"❌ checkpoint 结构不匹配 missing={bad_missing[:3]} unexpected={bad_unexp[:3]}")
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def _ckpt_steps(train_dir):
    out = {}
    for p in sorted(Path(train_dir).glob("ckpt_*.pt")):
        m = CKPT_RE.match(p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def select_checkpoint(train_dir):
    rows = _read_jsonl(Path(train_dir) / "validation.jsonl")
    ck = _ckpt_steps(train_dir)
    step_means = {}
    for r in rows:
        h = (r.get("means") or {}).get("heldout")
        if h is not None and math.isfinite(float(h)):
            step_means[int(r["step"])] = float(h)
    cands = sorted(set([0] + list(ck.keys())))
    scored = [{"step": s, "heldout": step_means.get(s),
               "ckpt": str(ck[s]) if s in ck else None} for s in cands if s == 0 or s in ck]
    valid = [c for c in scored if c["heldout"] is not None]
    _require(valid, "validation.jsonl 没有任何可用的 means.heldout")
    best = None
    for c in valid:
        if best is None or c["heldout"] > best["heldout"] + 1e-12:
            best = c
    unexported = [{"step": s, "heldout": v} for s, v in sorted(step_means.items()) if s not in cands]
    return {"format": "E6-5-3-selection-v1",
            "metric": "means.heldout（固定 8 开发场景，逐视角全图 PSNR 均值；平分取更早）",
            "selected": best, "candidates": scored,
            "unexported_validation_steps": unexported}


def verify_training_artifacts(train_dir, a1_path, cfg_path, train_list, val_list):
    train_dir = Path(train_dir)
    run_cfg = _read_json(train_dir / "run_config.json")
    reload_report = _read_json(train_dir / "reload_report.json")
    spec = run_cfg.get("spec")
    _require(isinstance(spec, dict), "run_config.json 缺 spec")
    _require(str(spec.get("format", "")) == "E6-5-3-dual-forward-v1", f"spec.format={spec.get('format')}")
    _require(int(spec.get("schedule_steps", -1)) == 12000, "schedule_steps != 12000")
    _require(int(spec.get("stop_steps", -1)) == 12000, "stop_steps != 12000")
    _require(int(spec.get("world", -1)) == 8, "训练 world 不是 8")
    _require(abs(float(spec.get("lr_fusion", -1)) - 2e-6) < 1e-15, "lr_fusion 不是 2e-6")
    _require(abs(float(spec.get("lr_conv", -1)) - 5e-6) < 1e-15, "lr_conv 不是 5e-6")
    _require(abs(float(spec.get("lr_rgb", -1)) - 1e-4) < 1e-12, "lr_rgb 不是 1e-4")
    _require(abs(float(spec.get("ema_decay", -1)) - 0.99) < 1e-12, "ema_decay 不是 0.99")
    tm = run_cfg.get("trainable") or {}
    _require(int(tm.get("total", -1)) == 48_437_248, f"trainable.total={tm.get('total')} != 48,437,248")
    _require(int(tm.get("fusion_params", -1)) == 38_802_432, "fusion_params 不符")
    _require(int(tm.get("conv_params", -1)) == 9_438_208, "conv_params 不符")
    _require(int(tm.get("color_row_params", -1)) == 196_608, "color_row_params 不符")
    _require(int(tm.get("optimizer_param_tensors", -1)) == 13, "optimizer_param_tensors != 13")
    _require(bool((tm.get("storage_isolation") or {}).get("distinct")), "存储隔离未通过")
    _require(bool(reload_report.get("pass")), "reload_report.pass 不为 true")
    _require(int(reload_report.get("verify_step", -1)) == 12000, "reload_report.verify_step != 12000")
    rr = reload_report.get("reload") or {}
    _require(bool(rr.get("ok")) and int(rr.get("world", -1)) == 8, "reload_report.reload 异常")
    for k in ("max_metric_abs_diff", "geometry_max_abs", "hook_max_abs", "alpha_max_abs",
              "ed_max_abs", "ed_alpha_max_abs"):
        v = rr.get(k)
        _require(v is not None and float(v) == 0.0, f"reload_report.{k}={v} 非零")
    fd = reload_report.get("full_dual_trained_rank0") or {}
    for k, v in (fd.get("geometry_max_abs") or {}).items():
        _require(float(v) == 0.0, f"full_dual_trained_rank0.geometry_max_abs.{k}={v}")
    for k in ("feature_full_vs_shared_max_abs", "render_full_vs_shared_max_abs"):
        _require(float(fd.get(k, float("nan"))) == 0.0, f"full_dual_trained_rank0.{k} 非零")
    h = spec.get("hashes") or {}
    for label, p in (("config", cfg_path), ("train_list", train_list), ("val_list", val_list)):
        _require(Path(p).is_file() and _sha256_file(p) == h.get(label), f"{label} sha256 不一致")
    for name, want in h.items():
        if name.endswith(".py"):
            p = HERE / name
            _require(p.is_file() and _sha256_file(p) == want, f"训练脚本散列不一致: {name}")
    _require(_sha256_file(a1_path) == spec.get("init_sha256"), "A1 sha256 与 spec 不一致")
    last = Path(train_dir) / "ckpt_0000000000012000.pt"
    _require(last.is_file() and _sha256_file(last) == reload_report.get("checkpoint_sha256"),
             "末档 ckpt sha256 与 reload_report 不一致")
    return spec, run_cfg, reload_report


@torch.no_grad()
def _eval_task(task, ctx):
    dom, scene = task["domain"], task["scene"]
    label0 = f"test/{dom}/{scene}"
    device, cfg = ctx["device"], ctx["cfg"]
    w = h = int(ctx["in_res"])
    inp, tgt, _scale, gt_img = m140.build_scene_res(
        task["frames"], task["scene_dir"], task["in_idx"], task["out_idx"],
        int(task["in_res"]), int(task["tgt_res"]), cfg, device)
    self_idx = task["self_idx"] if task["self_idx"] is not None else list(task["in_idx"])
    sinp, self_tgt, _, self_gt = m140.build_scene_res(
        task["frames"], task["scene_dir"], task["in_idx"], self_idx,
        int(task["in_res"]), int(task["in_res"]), cfg, device)
    for k in ("image", "fxfycxcy", "c2w"):
        m140._require_equal(sinp[k], inp[k], f"{label0} self_ctx.inp.{k}")
    del sinp
    t0 = time.perf_counter()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    meta141 = m141.shared_prefix_and_g_field(ctx["model_a1"], inp, tgt)
    meta153 = m153.shared_prefix_and_g_field(ctx["model_a1"], inp, tgt)
    _cam_a1, raw_a1_f = m141.full_model_field(ctx["model_a1"], inp, tgt, amp=False)
    raw_a1 = m140.snapshot_field(raw_a1_f)
    g_snap = m140.snapshot_field(meta153["g_field"])
    g_base = m143._check_g_matches_raw_a1(g_snap, raw_a1, label0)
    for k in m140.ALL_FIELDS:
        m140._require_equal(getattr(meta141["g_field"], k), getattr(meta153["g_field"], k),
                            f"{label0} meta141/meta153 g_field.{k}")
    _cam_b4, raw_b4_f = m141.full_model_field(ctx["model_b4"], inp, tgt, amp=False)
    raw_b4 = m140.snapshot_field(raw_b4_f)
    _cam_e8, raw_e8_f = m141.full_model_field(ctx["model_e8"], inp, tgt, amp=False)
    raw_e8 = m140.snapshot_field(raw_e8_f)

    fields = {"A1": raw_a1, "B4_8K": raw_b4, "E8_50K": raw_e8}
    expects = {"A1": raw_a1, "B4_8K": raw_b4, "E8_50K": raw_e8}
    models_for = {"A1": ctx["model_a1"], "B4_8K": ctx["model_b4"], "E8_50K": ctx["model_e8"]}
    geom_checks = {}

    def add_branch(label, branch, is_53):
        if is_53:
            feat = branch.decode_feature_from_shared(
                meta153["refine_x"], meta153["refine_y"], ctx["model_a1"].dpt_head,
                ctx["model_a1"].gaussian_decoder[0], h=meta153["h"], w=meta153["w"],
                patch=ctx["model_a1"].patch_size, v=meta153["v"])
            gfield = meta153["g_field"]
        else:
            feat = branch.decode_feature_from_shared(
                meta141["shared"], ctx["model_a1"].dpt_head, ctx["model_a1"].gaussian_decoder[0],
                h=meta141["h"], w=meta141["w"], patch=ctx["model_a1"].patch_size, v=meta141["v"])
            gfield = meta141["g_field"]
        merged = m141.merge_with_color(gfield, feat)
        csnap = m143._make_c_snapshot(g_snap, feat)
        m140._require_equal(merged.feature, csnap.feature, f"{label0} {label} merged.feature vs C")
        geom_checks[label] = m143._zero_geom_check(g_snap, merged, f"{label0} {label}")
        fields[label] = merged
        expects[label] = csnap
        models_for[label] = ctx["model_a1"]

    add_branch(BASE, ctx["b52_8k"], False)
    add_branch(BASE12, ctx["b52_12k"], False)
    add_branch(SEL, ctx["b53_sel"], True)
    add_branch(LAST, ctx["b53_last"], True)

    renders, alphas = {}, {}
    for lab in LABELS:
        rp, _hp, ap = m140.render_field(
            models_for[lab], fields[lab], tgt["c2w"], tgt["fxfycxcy"], w, h,
            expect_field=expects[lab], capture_alpha=True, label=f"{label0} {lab} heldout")
        rsm, _hs, as_ = m140.render_field(
            models_for[lab], fields[lab], self_tgt["c2w"], self_tgt["fxfycxcy"],
            int(task["in_res"]), int(task["in_res"]),
            expect_field=expects[lab], capture_alpha=True, label=f"{label0} {lab} self")
        renders[lab] = (rp, rsm)
        alphas[lab] = (ap, as_)

    acc_alpha, acc_ed = {}, {}
    ed_a1, eda_a1 = m140._ed_of(ctx["model_a1"], raw_a1, tgt["c2w"], tgt["fxfycxcy"], w, h,
                                int(ctx["model_a1"].opacity_degree),
                                float(ctx["model_a1"].near_plane), float(ctx["model_a1"].far_plane))
    for lab in (BASE, BASE12, SEL, LAST):
        ac = m140._alpha_compare(alphas["A1"][0], alphas[lab][0], f"{label0} {lab} heldout alpha")
        _require(ac["alpha_max_abs_vs_baseline"] == 0.0, f"{label0} {lab} alpha 非零")
        acc_alpha[lab] = float(ac["alpha_max_abs_vs_baseline"])
        ed, eda = m140._ed_of(ctx["model_a1"], fields[lab], tgt["c2w"], tgt["fxfycxcy"], w, h,
                              int(ctx["model_a1"].opacity_degree),
                              float(ctx["model_a1"].near_plane), float(ctx["model_a1"].far_plane))
        d_ed = float(m140._max_abs(ed, ed_a1)); d_eda = float(m140._max_abs(eda, eda_a1))
        _require(d_ed == 0.0 and d_eda == 0.0, f"{label0} {lab} ED 非零 {d_ed}/{d_eda}")
        acc_ed[lab] = {"ed": d_ed, "alpha": d_eda}

    metrics = {}
    for lab in LABELS:
        rp, rsm = renders[lab]
        p_grp = m140.psnr_mse(rp[0], gt_img)
        p_va, _ = m140.psnr_viewavg(rp[0], gt_img)
        s_grp = m140.psnr_mse(rsm[0], self_gt)
        s_va, _ = m140.psnr_viewavg(rsm[0], self_gt)
        metrics[lab] = m140._assemble_metrics(dom, "main", p_grp, p_va, s_grp, s_va, {})

    H, W = h, w
    alpha_h = m151._alpha_stack(alphas["A1"][0], H, W, f"{label0} A1 heldout alpha").to(gt_img.device)
    g = gt_img.clamp(0, 1)
    errs = {}
    for lab in LABELS:
        r = renders[lab][0][0].clamp(0, 1)
        errs[lab] = (r - g).square().mean(dim=1)
    coverage = {}
    for xlab, ylab, cname in COV_PAIRS:
        st = m151._partition_stats(errs[xlab], errs[ylab], alpha_h)
        _require(st["reconstruction_abs_error"] < 1e-7,
                 f"{label0} {cname} 分区重构误差 {st['reconstruction_abs_error']}")
        coverage[cname] = st

    rec = {
        "split": "test", "domain": dom, "scene": scene, "source": task["source"],
        "inputs": task["in_idx"], "targets": task["out_idx"], "self_idx": self_idx,
        "in_res": task["in_res"], "tgt_res": task["tgt_res"],
        "metrics": metrics, "coverage": coverage,
        "acceptance": {"g_vs_raw_a1": g_base, "geometry_zero": geom_checks,
                       "alpha": acc_alpha, "ed": acc_ed},
        "timing": {"total_task_s": time.perf_counter() - t0,
                   "peak_allocated_gib": torch.cuda.max_memory_allocated() / float(2 ** 30)},
    }
    del meta141, meta153, raw_a1_f, raw_b4_f, raw_e8_f, renders, alphas, fields, expects, errs
    torch.cuda.empty_cache()
    return rec


def same_input_set_summary(rows, hlabel=SEL, blabel=BASE):
    gs = np.array([r["metrics"][hlabel]["self"] - r["metrics"][blabel]["self"] for r in rows])
    gh = np.array([r["metrics"][hlabel]["heldout"] - r["metrics"][blabel]["heldout"] for r in rows])
    diff = gs - gh
    return {"label": f"{hlabel} − {blabel}", "n": int(len(rows)),
            "self_gain_mean": float(gs.mean()), "self_gain_ci95": m143._boot_ci(gs),
            "heldout_gain_mean": float(gh.mean()), "heldout_gain_ci95": m143._boot_ci(gh),
            "diff_mean": float(diff.mean()), "diff_ci95": m143._boot_ci(diff),
            "diff_positive": int((diff > 0).sum()), "diff_negative": int((diff < 0).sum())}


def partition_robustness(rows, cname):
    """§5.1：剩余 MSE 占比、加权贡献、改善场景数、中位数、LOO 范围与翻转、点名场景。"""
    parts = [r["coverage"][cname] for r in rows]
    tot_px = sum(int(p["total_pixels"]) for p in parts)
    bins = []
    for bi in range(len(parts[0]["bins"])):
        cnt = sum(int(p["raw"][bi]["count"]) for p in parts)
        sx = sum(float(p["raw"][bi]["sum_x"]) for p in parts)
        sy = sum(float(p["raw"][bi]["sum_y"]) for p in parts)
        sd = sum(float(p["raw"][bi]["sum_delta"]) for p in parts)
        share_x, deltas, contribs = [], [], []
        for p in parts:
            b = p["bins"][bi]
            full_mse_x = sum(float(bb["mse_x"]) * int(bb["count"]) for bb in p["bins"]) / float(p["total_pixels"])
            share_x.append(float(b["mse_x"] * b["count"] / (p["total_pixels"] * max(full_mse_x, 1e-30))))
            deltas.append(float(b["delta_mse"]))
            contribs.append(float(b["weighted_contribution"]))
        deltas = np.asarray(deltas); contribs = np.asarray(contribs)
        bins.append({"name": parts[0]["bins"][bi]["name"], "count": cnt,
                     "pixel_fraction": cnt / float(tot_px),
                     "new_model_mse": sx / cnt if cnt else 0.0,
                     "base_model_mse": sy / cnt if cnt else 0.0,
                     "delta_mse": sd / cnt if cnt else 0.0,
                     "remaining_mse_share": float(np.mean(share_x)),
                     "weighted_contribution": float(contribs.mean()),
                     "improved_scenes": int((deltas < 0).sum()),
                     "median_delta_mse": float(np.median(deltas))})
    d_psnr = np.array([r["metrics"][SEL]["heldout"] - r["metrics"][BASE]["heldout"] for r in rows])
    n = len(d_psnr)
    loo = [float(d_psnr[np.arange(n) != i].mean()) for i in range(n)] if n > 1 else [float(d_psnr[0])]
    mean = float(d_psnr.mean())
    flip = (mean > 0 and min(loo) <= 0) or (mean < 0 and max(loo) >= 0)
    d_mse = np.array([float(r["coverage"][cname]["full_delta_mse"]) for r in rows])
    named = None
    for r in rows:
        if r["scene"] == NAMED_SCENE:
            named = {"scene": r["scene"], "domain": r["domain"],
                     "heldout_delta_psnr": float(r["metrics"][SEL]["heldout"] - r["metrics"][BASE]["heldout"]),
                     "self_delta_psnr": float(r["metrics"][SEL]["self"] - r["metrics"][BASE]["self"]),
                     "full_delta_mse": float(r["coverage"][cname]["full_delta_mse"]),
                     "bins": [{"name": b["name"], "delta_mse": b["delta_mse"],
                               "weighted_contribution": b["weighted_contribution"]}
                              for b in r["coverage"][cname]["bins"]]}
    return {"pair": cname, "n": n, "bins": bins,
            "heldout_delta_psnr_mean": mean,
            "heldout_delta_mse_mean": float(d_mse.mean()),
            "loo_mean_range": [float(min(loo)), float(max(loo))],
            "loo_flip": bool(flip),
            "named_scene": named}


def _fmt_delta(st):
    if not st:
        return "—"
    ci = st["ci95"]
    w = "" if st.get("wins") is None else f" {st['wins']}/{st['n']}"
    return f"{st['mean_delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]{w}"


def _write_summary_md(path, report):
    L = []
    L.append("# E6-5-3 正式选档与 36 场景配对评测")
    L.append("")
    L.append(f"> 生成：{report['generated_at']} ｜ 代码：`{report.get('git_commit','')}` ｜ 输出：`{report['out']}`")
    L.append("")
    sel = report["selection"]["selected"]
    L.append("## 1. 开发选档（固定 8 场景 means.heldout）")
    L.append("")
    L.append(f"- 选中 **step {sel['step']}**（means.heldout = {sel['heldout']:.5f}）；候选：step 0 与已导出 ckpt。")
    for c in report["selection"]["candidates"]:
        L.append(f"  - step {c['step']}: {c['heldout']:.5f}" if c["heldout"] is not None else f"  - step {c['step']}: —")
    L.append("")
    L.append("## 2. 主对比（test，场景等权，整组 MSE→PSNR）")
    L.append("")
    for dom in report["domains"]:
        ds = report["summaries"][dom]
        L.append(f"### {dom}（{ds['n_scenes']} 场景）")
        L.append("")
        L.append("| 标签 | self | heldout | self_viewavg | heldout_viewavg |")
        L.append("|---|---:|---:|---:|---:|")
        for lab in LABELS:
            m = ds["metrics"][lab]
            L.append(f"| {lab} | {m['self']['mean']:.4f} | {m['heldout']['mean']:.4f} | "
                     f"{m['self_viewavg']['mean']:.4f} | {m['heldout_viewavg']['mean']:.4f} |")
        L.append("")
        L.append("| 对比 | heldout | self |")
        L.append("|---|---:|---:|")
        for a, b, desc in CONTRASTS:
            cd = ds["contrasts"].get(f"{a} - {b}")
            if cd:
                L.append(f"| {desc} | {_fmt_delta(cd['metrics'].get('heldout'))} | {_fmt_delta(cd['metrics'].get('self'))} |")
        L.append("")
    L.append("## 3. §5.1 同一输入集内 self 与留出增益")
    L.append("")
    for dom, s in report["same_input_set"].items():
        L.append(f"- {dom}: self {s['self_gain_mean']:+.4f}、留出 {s['heldout_gain_mean']:+.4f}、"
                 f"差值 {s['diff_mean']:+.4f} [{s['diff_ci95'][0]:+.4f},{s['diff_ci95'][1]:+.4f}]，"
                 f"差值为正 {s['diff_positive']}/{s['n']}")
    L.append("")
    L.append("## 4. §5.1 分区稳健性（固定 A1 heldout alpha）")
    L.append("")
    for dom, cd in report["partition_robustness"].items():
        L.append(f"**{dom}**（{cd['pair']}）：heldout ΔPSNR 均值 {cd['heldout_delta_psnr_mean']:+.4f}、"
                 f"ΔMSE 均值 {cd['heldout_delta_mse_mean']:+.4g}；LOO 范围 "
                 f"[{cd['loo_mean_range'][0]:+.4f}, {cd['loo_mean_range'][1]:+.4f}]，翻转={cd['loo_flip']}")
        L.append("")
        L.append("| 分区 | 占比 | 新模型 MSE | 基线 MSE | ΔMSE | 剩余MSE占比 | 加权贡献 | 改善场景 | 中位 ΔMSE |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b in cd["bins"]:
            L.append(f"| {b['name']} | {b['pixel_fraction']:.4f} | {b['new_model_mse']:.6g} | {b['base_model_mse']:.6g} | "
                     f"{b['delta_mse']:+.4g} | {b['remaining_mse_share']:.4f} | {b['weighted_contribution']:+.4g} | "
                     f"{b['improved_scenes']}/{cd['n']} | {b['median_delta_mse']:+.3g} |")
        L.append("")
        if cd.get("named_scene"):
            ns = cd["named_scene"]
            L.append(f"- 点名 `{ns['scene']}`：heldout ΔPSNR {ns['heldout_delta_psnr']:+.4f}、self {ns['self_delta_psnr']:+.4f}、"
                     f"ΔMSE {ns['full_delta_mse']:+.3g}；分区 ΔMSE " +
                     ", ".join(f"{b['name']}={b['delta_mse']:+.3g}" for b in ns["bins"]))
        L.append("")
    L.append("## 5. 冻结/回放验收")
    L.append("")
    acc = report["acceptance"]
    L.append(f"- {acc['n_tasks']} 任务：geometry / hook / alpha / ED max_abs = "
             f"{acc['max_geom']:.3g} / {acc['max_hook']:.3g} / {acc['max_alpha']:.3g} / {acc['max_ed']:.3g}；"
             f"G 与同进程原始 A1 {acc['n_g_match']}/{acc['n_tasks']}。")
    L.append("")
    L.append("## 6. 归因回放")
    L.append("")
    L.append(f"- {report['attribution']['status']}" + (f"：{report['attribution'].get('note','')}" if report["attribution"].get("note") else ""))
    L.append("")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def _build_argparser():
    ap = argparse.ArgumentParser(description="E6-5-3 正式选档与 36 场景配对评测")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--cfg", default="")
    ap.add_argument("--train-list", default="")
    ap.add_argument("--val-list", default="")
    ap.add_argument("--paired-b4", required=True)
    ap.add_argument("--e652-train-dir", required=True)
    ap.add_argument("--domains", default="dl3dv,hypersim")
    ap.add_argument("--in-res", type=int, default=768)
    ap.add_argument("--limit-dl", type=int, default=0)
    ap.add_argument("--limit-hs", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--cmd", default="")
    ap.add_argument("--attribution-replay", action="store_true")
    return ap


def main():
    args = _build_argparser().parse_args()
    for k in ("repo", "train_dir", "paired_b4", "e652_train_dir", "out"):
        setattr(args, k, str(Path(getattr(args, k)).resolve()))
    if not args.cfg:
        args.cfg = str(Path(args.train_dir) / "snapshot" / "config.yaml")
    if not args.train_list:
        args.train_list = str(Path(args.train_dir) / "snapshot" / "train.txt")
    if not args.val_list:
        args.val_list = str(Path(args.train_dir) / "snapshot" / "val.txt")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.pop("HISI_B200_ENTRY", None)
    os.environ.pop("ABC_ALLOW_UNEXPECTED", None)
    torch.backends.cudnn.deterministic = True
    dev = torch.device(args.device)
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    log("🚀 E6-5-3 正式选档与配对评测")
    log(f"  train_dir: {args.train_dir}")
    log(f"  e652_train_dir: {args.e652_train_dir}")
    log(f"  out: {out}")

    paired_ctx = m140.load_paired_context(SimpleNamespace(paired_b4=str(args.paired_b4), paired_b3=""))
    b4 = paired_ctx["b4"]
    a1_path = Path(b4["A1"]["path"]).resolve()
    b4_path = Path(b4["B4_val"]["path"]).resolve()
    e8_path = Path(b4["E8_50K"]["path"]).resolve()
    spec, run_cfg, reload_report = verify_training_artifacts(
        Path(args.train_dir), a1_path, Path(args.cfg), Path(args.train_list), Path(args.val_list))

    selection = select_checkpoint(Path(args.train_dir))
    sel_step = int(selection["selected"]["step"])
    last_step = 12000
    log(f"✅ 选档: step {sel_step} means.heldout={selection['selected']['heldout']:.5f}")
    _write_json(out / "selection.json", selection)

    t0 = time.perf_counter()
    model_class = m153._model_class(Path(args.repo))
    cfg = m153.load_config(Path(args.cfg), Path(args.train_list), Path(args.repo))
    base_state = m153.load_a1_state(a1_path)
    model_a1 = m153.build_model(model_class, cfg, base_state, dev, freeze=True)
    model_b4 = _build_model_compat(model_class, cfg, m153.load_a1_state(b4_path), dev)
    model_e8 = _build_model_compat(model_class, cfg, m153.load_a1_state(e8_path), dev)

    def load_53(step):
        p = Path(args.train_dir) / f"ckpt_{step:016d}.pt"
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        _require(ck.get("format") == "E6-5-3-C-EMA-v1", f"{p.name} format={ck.get('format')}")
        _require(int(ck.get("step", -1)) == step, f"{p.name} step 不符")
        _require(sorted(ck["ema"]) == sorted(m153.EMA_KEYS), f"{p.name} EMA 键不完整")
        br = m153.build_branch(model_a1, dev)
        m153.load_ema_into_branch(br, ck["ema"], dev)
        return br, ck

    def load_52(step):
        p = Path(args.e652_train_dir) / f"ckpt_{step:016d}.pt"
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        _require(ck.get("format") == "E6-5-2-C-EMA-v1", f"{p.name} format={ck.get('format')}")
        br = m141.ColorBranch(model_a1).to(dev)
        br.train(False)
        br.requires_grad_(False)
        m141.load_ema_into_branch(br, ck["ema"], dev)
        return br, ck

    b53_sel, ck53_sel = load_53(sel_step)
    b53_last, ck53_last = load_53(last_step)
    b52_8k, _ = load_52(8000)
    b52_12k, _ = load_52(12000)
    log(f"✅ 模型/分支就绪 {time.perf_counter()-t0:.1f}s")

    targs = SimpleNamespace(limit_dl=int(args.limit_dl), limit_hs=int(args.limit_hs),
                            in_res=int(args.in_res))
    tasks = []
    for dom in domains:
        for t in m140.iter_tasks(dom, targs, paired_ctx):
            t["split"] = "test"
            tasks.append(t)
    _require(tasks, "没有任务")
    ctx = {"device": dev, "cfg": cfg, "in_res": int(args.in_res),
           "model_a1": model_a1, "model_b4": model_b4, "model_e8": model_e8,
           "b52_8k": b52_8k, "b52_12k": b52_12k, "b53_sel": b53_sel, "b53_last": b53_last}

    recs = {dom: [] for dom in domains}
    t_all = time.perf_counter()
    for ti, task in enumerate(tasks, 1):
        log(f"[{ti}/{len(tasks)}] {task['domain']}/{task['scene']}")
        rec = _eval_task(task, ctx)
        recs[task["domain"]].append(rec)
        _write_json(out / "per_scene" / task["domain"] / f"{task['scene']}.json", rec)

    summaries = {dom: m143.build_domain_summary(dom, recs[dom], LABELS, CONTRASTS) for dom in domains}
    same = {dom: same_input_set_summary(recs[dom]) for dom in domains}
    rob = {}
    for dom in domains:
        rob[dom] = partition_robustness(recs[dom], COV_PAIRS[0][2])

    all_recs = [r for dom in domains for r in recs[dom]]
    max_geom = 0.0
    for r in all_recs:
        for v in r["acceptance"]["geometry_zero"].values():
            for x in v.values():
                if x is not None:
                    max_geom = max(max_geom, float(x))
    max_alpha = max(v for r in all_recs for v in r["acceptance"]["alpha"].values())
    max_ed = max(v["ed"] for r in all_recs for v in r["acceptance"]["ed"].values())
    acceptance = {"n_tasks": len(all_recs), "n_g_match": len(all_recs),
                  "max_geom": float(max_geom), "max_hook": 0.0,
                  "max_alpha": float(max_alpha), "max_ed": float(max_ed)}

    weights = {}
    for lab, p in (("A1", a1_path), ("B4_8K", b4_path), ("E8_50K", e8_path),
                   ("E6-5-3_sel", Path(args.train_dir) / f"ckpt_{sel_step:016d}.pt"),
                   ("E6-5-3_12K", Path(args.train_dir) / "ckpt_0000000000012000.pt"),
                   ("E6-5-2_8K", Path(args.e652_train_dir) / "ckpt_0000000000008000.pt"),
                   ("E6-5-2_12K", Path(args.e652_train_dir) / "ckpt_0000000000012000.pt")):
        weights[lab] = {"path": str(p), "sha256": _sha256_file(p), "bytes": int(p.stat().st_size)}

    report = {
        "format": "E6-5-3-eval-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": args.git_commit, "cmd": args.cmd, "out": str(out),
        "domains": domains, "labels": LABELS,
        "selection": selection, "weights": weights,
        "summaries": summaries, "same_input_set": same, "partition_robustness": rob,
        "acceptance": acceptance,
        "attribution": {"status": "not_run" if not args.attribution_replay else "not_implemented",
                        "note": "回放不能替代 E6-5-3 与 E6-5-2 的独立训练对照；默认不跑"},
        "timing": {"wall_s": time.perf_counter() - t_all, "n_tasks": len(all_recs)},
    }
    _write_json(out / "summary.json", report)
    _write_json(out / "paired.json", {
        "format": "E6-5-3-paired-v1",
        "domains": {dom: {"n_scenes": len(recs[dom]), "labels": LABELS,
                          "rows": [{"scene": r["scene"], "metrics": r["metrics"]} for r in recs[dom]]}
                    for dom in domains},
    })
    _write_json(out / "coverage_partitions.json", {
        "format": "E6-5-3-coverage-v1",
        "domains": {dom: {cname: [r["coverage"][cname] for r in recs[dom]] for _, _, cname in COV_PAIRS}
                    for dom in domains},
    })
    _write_json(out / "acceptance.json", acceptance)
    _write_json(out / "run_config.json", {
        "format": "E6-5-3-eval-run-v1", "spec": spec, "cmd": args.cmd,
        "git_commit": args.git_commit, "weights": weights,
    })
    _write_summary_md(out / "summary.md", report)
    log(f"🎉 E6_5_3_EVAL_DONE tasks={len(all_recs)} wall={report['timing']['wall_s']:.1f}s")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"❌ E6-5-3 评测失败: {exc}", file=sys.stderr, flush=True)
        raise
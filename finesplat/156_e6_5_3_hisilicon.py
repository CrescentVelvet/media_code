#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""156_e6_5_3_hisilicon.py — E6-5-3 §5.1 海思 34 例产品补测。

在同一批海思样例上评测 A1、B4 8K、E6-5-2 8K、E6-5-3 选中档、E8 50K：
  · self704：10 输入、768 输入分辨率、704 输出全图逐帧 PSNR 均值（产品主指标）+ 整组 PSNR；
  · heldout82：8 输入 / 2 留出，整组 MSE→PSNR 与逐视角均值；
  · §5.1 同一输入集内 self 与留出增益：heldout82 同次重建的 self / 留出增益（E6-5-3 − E6-5-2 8K）。
E6-5-3 用 153 的三组 ColorBranch（refinenet1 + output_conv1 + SH 行），E6-5-2 用 141 的
ColorBranch（output_conv1 + SH 行）；都不把增量 checkpoint 当普通单模型。B4 用 8K 完整权重。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
m151 = _load_file("_e653_151", HERE / "151_e6_5_2_diagnostics.py")
m143 = m151.m143
m140 = m151.m140
m141 = m151.m141
m70 = m151.m70
m153 = _load_file("_e653_153", HERE / "153_train_e6_5_3.py")

LABELS = ["A1", "B4_8K", "E6-5-2_8K", "E6-5-3_SEL", "E8_50K"]
SEL = "E6-5-3_SEL"
BASE = "E6-5-2_8K"
CONTRASTS = [
    (SEL, BASE, "E6-5-3 − E6-5-2 8K（主）"),
    (SEL, "B4_8K", "E6-5-3 − B4_8K"),
    (SEL, "A1", "E6-5-3 − A1"),
    (SEL, "E8_50K", "E6-5-3 − E8_50K"),
    (BASE, "B4_8K", "E6-5-2 8K − B4_8K"),
    ("E8_50K", "B4_8K", "E8_50K − B4_8K"),
]
PRIMARY = {
    "self704": ["self", "self_mse"],
    "heldout82": ["heldout", "heldout_viewavg", "self", "self_viewavg"],
}


def _write_json(path: Path, obj):
    m151._write_json(path, obj)


def log(*args):
    print(*args, flush=True)


def _require(cond: bool, msg: str):
    if not cond:
        raise RuntimeError(f"❌ {msg}")


def _render_or_none(model, field, cams, h, w, expect_field, label, capture_alpha=False):
    return m140.render_field(model, field, cams["c2w"], cams["fxfycxcy"], w, h,
                             expect_field=expect_field, capture_alpha=capture_alpha,
                             label=label)


def _metrics(tag, rp, rs, gt_img, self_gt):
    p_grp = m140.psnr_mse(rp[0], gt_img)
    p_va, _ = m140.psnr_viewavg(rp[0], gt_img)
    s_grp = s_va = None
    if rs is not None:
        s_grp = m140.psnr_mse(rs[0], self_gt)
        s_va, _ = m140.psnr_viewavg(rs[0], self_gt)
    return m140._assemble_metrics("hisilicon", tag, p_grp, p_va, s_grp, s_va, {})


def _same_input_set_summary(rows: list[dict], tag: str) -> dict:
    """§5.1：同一输入集内 self 与留出增益（选中 − E6-5-2 8K，整组 MSE→PSNR）。"""
    gs = np.array([r["metrics"][SEL]["self"] - r["metrics"][BASE]["self"] for r in rows], dtype=np.float64)
    gh = np.array([r["metrics"][SEL]["heldout"] - r["metrics"][BASE]["heldout"] for r in rows], dtype=np.float64)
    diff = gs - gh
    return {
        "tag": tag, "label": f"{SEL} − {BASE}", "n": int(len(rows)),
        "self_gain_mean": float(gs.mean()), "self_gain_ci95": m143._boot_ci(gs),
        "heldout_gain_mean": float(gh.mean()), "heldout_gain_ci95": m143._boot_ci(gh),
        "diff_mean": float(diff.mean()), "diff_ci95": m143._boot_ci(diff),
        "diff_positive": int((diff > 0).sum()), "diff_negative": int((diff < 0).sum()),
    }


@torch.no_grad()
def _eval_hisi_task(task, models, branches, device, cfg):
    dom, tag, scene = "hisilicon", task["task"], task["scene"]
    label0 = f"hisilicon/{scene}/{tag}"
    in_res, tgt_res = int(task["in_res"]), int(task["tgt_res"])
    inp, tgt, _scale, gt_img = m140.build_scene_res(
        task["frames"], task["scene_dir"], task["in_idx"], task["out_idx"],
        in_res, tgt_res, cfg, device,
    )
    self_idx = task["self_idx"]
    self_tgt = self_gt = None
    if self_idx is not None:
        sinp, self_tgt, _, self_gt = m140.build_scene_res(
            task["frames"], task["scene_dir"], task["in_idx"], self_idx,
            in_res, in_res, cfg, device,
        )
        for k in ("image", "fxfycxcy", "c2w"):
            m140._require_equal(sinp[k], inp[k], f"{label0} self_ctx.inp.{k}")
        del sinp

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_task = time.perf_counter()

    t0 = time.perf_counter()
    meta141 = m141.shared_prefix_and_g_field(models["A1"], inp, tgt)
    meta153 = m153.shared_prefix_and_g_field(models["A1"], inp, tgt)
    torch.cuda.synchronize()
    t_shared = time.perf_counter() - t0
    g_field = meta153["g_field"]
    g_snap = m140.snapshot_field(g_field)

    t0 = time.perf_counter()
    _c, raw_a1_f = m141.full_model_field(models["A1"], inp, tgt, amp=False)
    _c, raw_b4_f = m141.full_model_field(models["B4_8K"], inp, tgt, amp=False)
    _c, raw_e8_f = m141.full_model_field(models["E8_50K"], inp, tgt, amp=False)
    torch.cuda.synchronize()
    t_raw = time.perf_counter() - t0
    raw_a1 = m140.snapshot_field(raw_a1_f)
    raw_b4 = m140.snapshot_field(raw_b4_f)
    raw_e8 = m140.snapshot_field(raw_e8_f)
    g_check = m143._check_g_matches_raw_a1(g_snap, raw_a1, label0)
    geom_b4 = m151._geom_compare(raw_a1, raw_b4, f"{label0} B4_vs_A1")

    with torch.no_grad():
        feat52 = branches[BASE].decode_feature_from_shared(
            meta141["shared"], models["A1"].dpt_head, models["A1"].gaussian_decoder[0],
            h=meta141["h"], w=meta141["w"], patch=models["A1"].patch_size, v=meta141["v"],
        )
        feat53 = branches[SEL].decode_feature_from_shared(
            meta153["refine_x"], meta153["refine_y"], models["A1"].dpt_head,
            models["A1"].gaussian_decoder[0], h=meta153["h"], w=meta153["w"],
            patch=models["A1"].patch_size, v=meta153["v"],
        )
    merged52 = m141.merge_with_color(meta141["g_field"], feat52)
    merged53 = m141.merge_with_color(g_field, feat53)
    c52 = m143._make_c_snapshot(g_snap, feat52)
    c53 = m143._make_c_snapshot(g_snap, feat53)
    m143._zero_geom_check(g_snap, merged52, f"{label0} {BASE}")
    m143._zero_geom_check(g_snap, merged53, f"{label0} {SEL}")
    m140._require_equal(merged52.feature, c52.feature, f"{label0} {BASE} feature")
    m140._require_equal(merged53.feature, c53.feature, f"{label0} {SEL} feature")

    renders, hooks, alphas = {}, {}, {}
    for lab, model, field, expect in (
        ("A1", models["A1"], raw_a1, raw_a1),
        ("B4_8K", models["B4_8K"], raw_b4, raw_b4),
        (BASE, models["A1"], merged52, c52),
        (SEL, models["A1"], merged53, c53),
        ("E8_50K", models["E8_50K"], raw_e8, raw_e8),
    ):
        r, h, a = _render_or_none(model, field, tgt, tgt_res, tgt_res, expect,
                                  f"{label0} {lab} heldout", True)
        renders[lab] = r
        hooks[lab] = h
        alphas[lab] = a

    acc_alpha, acc_ed, acc_hook = {}, {}, {}
    ed_a1, eda_a1 = m140._ed_of(models["A1"], raw_a1, tgt["c2w"], tgt["fxfycxcy"],
                                tgt_res, tgt_res, int(models["A1"].opacity_degree),
                                float(models["A1"].near_plane), float(models["A1"].far_plane))
    for lab, merged in ((BASE, merged52), (SEL, merged53)):
        ac = m140._alpha_compare(alphas["A1"], alphas[lab], f"{label0} {lab} heldout alpha")
        am = float(ac["alpha_max_abs_vs_baseline"])
        _require(am == 0.0, f"{label0} {lab} heldout alpha max_abs={am}")
        ed, eda = m140._ed_of(models["A1"], merged, tgt["c2w"], tgt["fxfycxcy"],
                              tgt_res, tgt_res, int(models["A1"].opacity_degree),
                              float(models["A1"].near_plane), float(models["A1"].far_plane))
        dm = float(m140._max_abs(ed, ed_a1)); dam = float(m140._max_abs(eda, eda_a1))
        _require(dm == 0.0 and dam == 0.0, f"{label0} {lab} ED 非零 {dm}/{dam}")
        hg = m151._hook_geom_max(hooks[lab])
        _require(hg == 0.0, f"{label0} {lab} hook geom 非零 {hg}")
        acc_alpha[lab] = am
        acc_ed[lab] = {"ed": dm, "alpha": dam}
        acc_hook[lab] = hg

    rs = {}
    rs_alphas = {}
    if self_tgt is not None:
        for lab, model, field, expect in (
            ("A1", models["A1"], raw_a1, raw_a1),
            ("B4_8K", models["B4_8K"], raw_b4, raw_b4),
            (BASE, models["A1"], merged52, c52),
            (SEL, models["A1"], merged53, c53),
            ("E8_50K", models["E8_50K"], raw_e8, raw_e8),
        ):
            r, _h, a = _render_or_none(model, field, self_tgt, in_res, in_res,
                                       expect, f"{label0} {lab} self", True)
            rs[lab] = r
            rs_alphas[lab] = a
        # self 渲染用同一组输入视角：和 self 的 A1 alpha 比
        for lab in (BASE, SEL):
            ac = m140._alpha_compare(rs_alphas["A1"], rs_alphas[lab], f"{label0} {lab} self alpha")
            am = float(ac["alpha_max_abs_vs_baseline"])
            _require(am == 0.0, f"{label0} {lab} self alpha max_abs={am}")
            acc_alpha[lab] = max(acc_alpha[lab], am)

    metrics = {lab: _metrics(tag, renders[lab], rs.get(lab), gt_img, self_gt) for lab in LABELS}
    for k in m140.ALL_FIELDS:
        m140._require_equal(getattr(g_field, k), getattr(g_snap, k), f"{label0} G integrity {k}")
    timing = {
        "shared_forward_s": t_shared, "raw_a1_b4_e8_s": t_raw,
        "total_task_s": time.perf_counter() - t_task,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / float(2 ** 30),
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / float(2 ** 30),
    }
    rec = {
        "domain": dom, "task": tag, "scene": scene, "source": task["source"],
        "inputs": task["in_idx"], "targets": task["out_idx"], "self_idx": self_idx,
        "in_res": in_res, "tgt_res": tgt_res, "metrics": metrics,
        "acceptance": {
            "g_vs_raw_a1": g_check,
            "b4_geom_vs_a1": geom_b4,
            "alpha_max_abs": acc_alpha,
            "ed": acc_ed,
            "hook_geom_max_abs": acc_hook,
            "n_gaussians": int(merged53.xyz.shape[1]),
        },
        "timing": timing,
    }
    del meta141, meta153, g_field, g_snap, raw_a1_f, raw_b4_f, raw_e8_f
    del raw_a1, raw_b4, raw_e8, merged52, merged53, c52, c53, renders, hooks, alphas, rs, rs_alphas
    torch.cuda.empty_cache()
    return rec


def _summarize_tag(tag: str, rows: list[dict]) -> dict:
    ds = m143.build_domain_summary("hisilicon", rows, LABELS, CONTRASTS)
    order = PRIMARY.get(tag, []) + [k for k in ds["metrics"][LABELS[0]] if k not in PRIMARY.get(tag, [])]
    ds["metric_order"] = [k for k in order if k in ds["metrics"][LABELS[0]]]
    return ds


def _write_md(path: Path, report: dict, summaries: dict):
    L = []
    L.append("# E6-5-3 §5.1 海思 34 例产品补测")
    L.append("")
    L.append(f"> 生成：{report['generated_at']} ｜ 代码版本：`{report.get('git_commit', '')}` ｜ 输出：`{report['out']}`")
    L.append("")
    L.append("## 权重与口径")
    L.append("")
    for lab, w in report["weights"].items():
        L.append(f"- {lab}: `{w['path']}`（sha256 前 16 `{w['sha256'][:16]}`）")
    L.append(f"- B4 非颜色参数 vs A1：**{report['b4_vs_a1_noncolor']['noncolor_equal']}**"
             f"（mismatch={len(report['b4_vs_a1_noncolor']['noncolor_mismatches'])}）。")
    L.append(f"- cases：{report['n_cases']} 个唯一 case；任务数：{report['n_tasks']}；"
             "self704=10 输入 / 768→704 全图；heldout82=8 输入 / 2 留出（768）。")
    L.append("- 主指标：self704 报逐帧 PSNR 均值 `self`（另报 `self_mse` 整组 MSE→PSNR）；"
             "heldout82 报整组 `heldout` 与逐视角均值 `heldout_viewavg`、`self`、`self_viewavg`。")
    L.append("")
    for tag in ("self704", "heldout82"):
        ds = summaries.get(tag)
        if not ds:
            continue
        L.append(f"## {tag}（{ds['n_scenes']} cases）")
        L.append("")
        keys = ds["metric_order"]
        L.append("| 模型 | " + " | ".join(keys) + " |")
        L.append("|---|" + "|".join(["---:"] * len(keys)) + "|")
        for lab in LABELS:
            cells = [f"{ds['metrics'][lab][k]['mean']:.4f}" for k in keys]
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
        L.append("**配对差（2,000 次 bootstrap，seed 777；胜场按指标方向）**")
        L.append("")
        ckeys = [k for k in ("heldout", "heldout_viewavg", "self", "self_viewavg", "self_mse") if k in keys]
        if not ckeys:
            ckeys = keys[:2]
        L.append("| 对比 | " + " | ".join(ckeys) + " |")
        L.append("|---|" + "|".join(["---:"] * len(ckeys)) + "|")
        for a, b, desc in CONTRASTS:
            cname = f"{a} - {b}"
            if cname not in ds["contrasts"]:
                continue
            cells = []
            for k in ckeys:
                st = ds["contrasts"][cname]["metrics"].get(k)
                cells.append(m143._fmt_delta(st) if st else "—")
            L.append(f"| {desc} | " + " | ".join(cells) + " |")
        L.append("")
    sis = report.get("same_input_set") or {}
    if sis:
        L.append("## §5.1 同一输入集内 self 与留出增益（heldout82 同次重建，选中 − E6-5-2 8K）")
        L.append("")
        L.append(f"- self {sis['self_gain_mean']:+.4f} [{sis['self_gain_ci95'][0]:+.4f}, {sis['self_gain_ci95'][1]:+.4f}]；"
                 f"留出 {sis['heldout_gain_mean']:+.4f} [{sis['heldout_gain_ci95'][0]:+.4f}, {sis['heldout_gain_ci95'][1]:+.4f}]；"
                 f"差值 {sis['diff_mean']:+.4f} [{sis['diff_ci95'][0]:+.4f}, {sis['diff_ci95'][1]:+.4f}]，"
                 f"差值为正 {sis['diff_positive']}/{sis['n']}")
        L.append("")
    acc = report["acceptance"]
    L.append("## 冻结与回放")
    L.append("")
    L.append(f"- E6-5-3 相对 A1：geometry/hook/alpha/ED 最大绝对差 = "
             f"**{acc['max_geom']:.3g} / {acc['max_hook']:.3g} / {acc['max_alpha']:.3g} / {acc['max_ed']:.3g}**；"
             f"G 与同进程原始 A1 逐字段检查 {acc['n_g_match']}/{acc['n_tasks']}。")
    L.append(f"- 峰值 allocated / reserved：**{report['timing']['peak_allocated_gib']:.2f} / "
             f"{report['timing']['peak_reserved_gib']:.2f} GiB**；总耗时 {report['timing']['wall_s']:.1f} s。")
    L.append("")
    L.append("## 说明")
    L.append("")
    L.append("- 这是与 H100 36 场景独立的本地 WSL 3090 产品补测；E6-5-3 用 153 三组 ColorBranch 增量加载，E6-5-2 用 141 两组件 ColorBranch，B4 用 8K 完整权重。")
    L.append("- 海思结果与 H100 36 场景分开报告，不混合汇总。")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def _build_argparser():
    ap = argparse.ArgumentParser(description="E6-5-3 海思 34 例产品补测")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--a1", required=True)
    ap.add_argument("--b4-8k", required=True)
    ap.add_argument("--c52-8k", required=True)
    ap.add_argument("--c53", required=True)
    ap.add_argument("--e8", required=True)
    ap.add_argument("--hisi-root", required=True)
    ap.add_argument("--hisi-cases", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--cmd", default="")
    return ap


def main() -> int:
    args = _build_argparser().parse_args()
    for k in ("repo", "cfg", "a1", "b4_8k", "c52_8k", "c53", "e8", "hisi_root", "out"):
        setattr(args, k, str(Path(getattr(args, k)).resolve()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.pop("HISI_B200_ENTRY", None)
    os.environ.pop("ABC_ALLOW_UNEXPECTED", None)
    torch.backends.cudnn.deterministic = True
    dev = torch.device(args.device)
    log("🚀 E6-5-3 §5.1 海思补测")
    log(f"  out: {out}")

    for k in ("cfg", "a1", "b4_8k", "c52_8k", "c53", "e8", "hisi_root", "repo"):
        _require(Path(getattr(args, k)).exists(), f"缺 {k}: {getattr(args, k)}")
    ck52 = torch.load(args.c52_8k, map_location="cpu", weights_only=False)
    _require(ck52.get("format") == "E6-5-2-C-EMA-v1", f"C52 checkpoint format={ck52.get('format')}")
    ck53 = torch.load(args.c53, map_location="cpu", weights_only=False)
    _require(ck53.get("format") == "E6-5-3-C-EMA-v1", f"C53 checkpoint format={ck53.get('format')}")
    _require(sorted((ck53.get("ema") or {}).keys()) == sorted(m153.EMA_KEYS), "C53 EMA 键不完整")

    t0 = time.perf_counter()
    model_a1, cfg, info_a1 = m70.build_model(args.repo, args.cfg, args.a1, 768, False, dev)
    model_b4, _, info_b4 = m70.build_model(args.repo, args.cfg, args.b4_8k, 768, False, dev)
    model_e8, _, info_e8 = m70.build_model(args.repo, args.cfg, args.e8, 768, False, dev)
    for m in (model_a1, model_b4, model_e8):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    log(f"✅ 模型就绪 {time.perf_counter()-t0:.1f}s missing A1/B4/E8="
        f"{info_a1.get('missing')}/{info_b4.get('missing')}/{info_e8.get('missing')}")

    b52 = m141.ColorBranch(model_a1).to(dev)
    b52.train(False)
    b52.requires_grad_(False)
    m141.load_ema_into_branch(b52, ck52["ema"], dev)
    b53 = m153.ColorBranch(model_a1).to(dev)
    b53.train(False)
    b53.requires_grad_(False)
    m153.load_ema_into_branch(b53, ck53["ema"], dev)
    state_cmp = m151._state_compare_noncolor(model_a1, model_b4, b53.row_ids.detach().cpu())
    _require(state_cmp["noncolor_equal"], "B4 非颜色参数与 A1 不一致")

    targs = SimpleNamespace(
        hisi_root=args.hisi_root, hisi_cases=args.hisi_cases, hisi_limit=0,
        hisi_skip_self704=False, hisi_skip_heldout82=False,
        in_res=768, hisi_tgt_res=704, limit_dl=0, limit_hs=0,
    )
    tasks = list(m140.iter_tasks("hisilicon", targs, {"windows": {}}))
    _require(tasks, "海思任务为空")
    cases = sorted({t["scene"] for t in tasks})
    if not args.hisi_cases.strip():
        _require(len(cases) == 34, f"海思唯一 case 数不是 34: {len(cases)}")
    log(f"✅ 海思任务 {len(tasks)}，唯一 case {len(cases)}")

    rows_by_tag = {"self704": [], "heldout82": []}
    all_recs = []
    t_all = time.perf_counter()
    for ti, task in enumerate(tasks, 1):
        log(f"[{ti}/{len(tasks)}] {task['scene']} {task['task']}")
        rec = _eval_hisi_task(task, {"A1": model_a1, "B4_8K": model_b4, "E8_50K": model_e8},
                              {BASE: b52, SEL: b53}, dev, cfg)
        rows_by_tag[task["task"]].append(rec)
        all_recs.append(rec)
        _write_json(out / "per_case" / task["task"] / f"{task['scene']}.json", rec)
        mval = rec["metrics"]["A1"]
        key_show = "heldout" if "heldout" in mval else "self"
        log(f"  ✅ {task['task']} A1/B4/E652/E653/E8 {key_show}="
            f"{mval[key_show]:.3f}/{rec['metrics']['B4_8K'][key_show]:.3f}/"
            f"{rec['metrics'][BASE][key_show]:.3f}/{rec['metrics'][SEL][key_show]:.3f}/"
            f"{rec['metrics']['E8_50K'][key_show]:.3f}")

    summaries = {tag: _summarize_tag(tag, rows) for tag, rows in rows_by_tag.items() if rows}
    same_input = _same_input_set_summary(rows_by_tag["heldout82"], "heldout82") if rows_by_tag["heldout82"] else None
    acc_rows = [r["acceptance"] for r in all_recs]
    max_geom = 0.0
    max_hook = max(float(max(r["hook_geom_max_abs"].values())) for r in acc_rows)
    max_alpha = max(float(max(r["alpha_max_abs"].values())) for r in acc_rows)
    max_ed = max(float(max(v["ed"] for v in r["ed"].values())) for r in acc_rows)
    _require(max_hook == 0.0 and max_alpha == 0.0 and max_ed == 0.0, "海思 E6-5-3 冻结验收非零")

    weights = {}
    for lab, p in (("A1", Path(args.a1)), ("B4_8K", Path(args.b4_8k)),
                   ("E6-5-2_8K", Path(args.c52_8k)), ("E6-5-3_SEL", Path(args.c53)),
                   ("E8_50K", Path(args.e8))):
        weights[lab] = {"path": str(p), "sha256": m151._sha256_file(p),
                        "bytes": int(p.stat().st_size)}
    timing = {
        "n_tasks": len(all_recs), "wall_s": time.perf_counter() - t_all,
        "peak_allocated_gib": max(float(r["timing"]["peak_allocated_gib"]) for r in all_recs),
        "peak_reserved_gib": max(float(r["timing"]["peak_reserved_gib"]) for r in all_recs),
        "mean_shared_forward_s": float(np.mean([r["timing"]["shared_forward_s"] for r in all_recs])),
        "mean_raw_a1_b4_e8_s": float(np.mean([r["timing"]["raw_a1_b4_e8_s"] for r in all_recs])),
    }
    report = {
        "format": "E6-5-3-hisilicon-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": args.git_commit, "cmd": args.cmd, "out": str(out),
        "hisi_root": args.hisi_root, "hisi_cases": args.hisi_cases,
        "n_cases": len(cases), "n_tasks": len(all_recs),
        "weights": weights, "b4_vs_a1_noncolor": state_cmp,
        "task_summaries": summaries, "same_input_set": same_input,
        "acceptance": {"n_tasks": len(all_recs), "n_g_match": len(all_recs),
                       "max_geom": float(max_geom), "max_hook": float(max_hook),
                       "max_alpha": float(max_alpha), "max_ed": float(max_ed)},
        "timing": timing,
    }
    _write_json(out / "summary.json", report)
    _write_json(out / "timing.json", timing)
    paired = {"format": "E6-5-3-hisilicon-paired-v1", "tasks": {}}
    for tag in ("self704", "heldout82"):
        if tag in summaries:
            paired["tasks"][tag] = {
                "n_cases": len(rows_by_tag[tag]), "labels": LABELS,
                "rows": [{"scene": r["scene"], "metrics": r["metrics"]} for r in rows_by_tag[tag]],
                "contrasts": summaries[tag]["contrasts"],
            }
    paired["same_input_set"] = same_input
    _write_json(out / "paired.json", paired)
    _write_md(out / "summary.md", report, summaries)
    log(f"🎉 E6_5_3_HISI_DONE cases={len(cases)} tasks={len(all_recs)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"❌ E6-5-3 海思补测失败: {exc}", file=sys.stderr, flush=True)
        raise
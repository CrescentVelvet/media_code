#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""152_e6_5_2_hisilicon.py — E6-5-2 §4.5 海思 34 例产品补测。

在本地 WSL 3090 上对同一批海思样例评测 A1、B4 8K、E6-5-2 8K D、E8：
  · self704：10 输入、768 输入分辨率、704 输出全图逐帧 PSNR 均值 + 整组 PSNR；
  · heldout82：8 输入 / 2 留出，整组 MSE→PSNR 与逐视角均值；
  · D 使用 141 的 ColorBranch 增量权重加载，不把增量 checkpoint 当普通模型；
  · 保留逐例差、胜数、配对区间、实际耗时和显存。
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
m151 = _load_file("_e652_151", HERE / "151_e6_5_2_diagnostics.py")
m143 = m151.m143
m140 = m151.m140
m141 = m151.m141
m70 = m151.m70

LABELS = ["A1", "B4_8K", "D", "E8_50K"]
CONTRASTS = [
    ("D", "B4_8K", "D − B4_8K"),
    ("D", "A1", "D − A1"),
    ("D", "E8_50K", "D − E8_50K"),
    ("B4_8K", "A1", "B4_8K − A1"),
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


def _eval_hisi_task(task, models, branch_d, device, cfg):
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
    meta = m141.shared_prefix_and_g_field(models["A1"], inp, tgt)
    torch.cuda.synchronize()
    t_shared = time.perf_counter() - t0
    g_field = meta["g_field"]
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
        feat_d = branch_d.decode_feature_from_shared(
            meta["shared"], models["A1"].dpt_head, models["A1"].gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=models["A1"].patch_size, v=meta["v"],
        )
    merged_d = m141.merge_with_color(g_field, feat_d)
    c_d = m143._make_c_snapshot(g_snap, feat_d)
    m143._zero_geom_check(g_snap, merged_d, f"{label0} D")
    m140._require_equal(merged_d.feature, c_d.feature, f"{label0} D feature")

    r_a1, h_a1, al_a1 = _render_or_none(models["A1"], raw_a1, tgt, tgt_res, tgt_res,
                                        raw_a1, f"{label0} A1 heldout", True)
    r_b4, h_b4, al_b4 = _render_or_none(models["B4_8K"], raw_b4, tgt, tgt_res, tgt_res,
                                        raw_b4, f"{label0} B4 heldout", True)
    r_e8, h_e8, al_e8 = _render_or_none(models["E8_50K"], raw_e8, tgt, tgt_res, tgt_res,
                                        raw_e8, f"{label0} E8 heldout", True)
    r_d, h_d, al_d = _render_or_none(models["A1"], merged_d, tgt, tgt_res, tgt_res,
                                      c_d, f"{label0} D heldout", True)
    alpha_cmp = m140._alpha_compare(al_a1, al_d, f"{label0} D heldout alpha")
    alpha_max = float(alpha_cmp["alpha_max_abs_vs_baseline"])
    _require(alpha_max == 0.0, f"{label0} D heldout alpha max_abs={alpha_max}")
    ed_a1, eda_a1 = m140._ed_of(models["A1"], raw_a1, tgt["c2w"], tgt["fxfycxcy"],
                                tgt_res, tgt_res, int(models["A1"].opacity_degree),
                                float(models["A1"].near_plane), float(models["A1"].far_plane))
    ed_d, eda_d = m140._ed_of(models["A1"], merged_d, tgt["c2w"], tgt["fxfycxcy"],
                              tgt_res, tgt_res, int(models["A1"].opacity_degree),
                              float(models["A1"].near_plane), float(models["A1"].far_plane))
    ed_max = float(m140._max_abs(ed_d, ed_a1))
    eda_max = float(m140._max_abs(eda_d, eda_a1))
    _require(ed_max == 0.0 and eda_max == 0.0, f"{label0} D ED 非零 {ed_max}/{eda_max}")
    _require(m151._hook_geom_max(h_d) == 0.0, f"{label0} D hook 非零")

    rs = {}
    hs = {}
    als = {}
    if self_tgt is not None:
        for lab, model, field, expect in (
            ("A1", models["A1"], raw_a1, raw_a1),
            ("B4_8K", models["B4_8K"], raw_b4, raw_b4),
            ("E8_50K", models["E8_50K"], raw_e8, raw_e8),
            ("D", models["A1"], merged_d, c_d),
        ):
            r, h, a = _render_or_none(model, field, self_tgt, in_res, in_res,
                                      expect, f"{label0} {lab} self", True)
            rs[lab], hs[lab], als[lab] = r, h, a
        # self 渲染用同一组输入视角：必须和 self 的 A1 alpha 比，不是 heldout 的 al_a1
        alpha_s_cmp = m140._alpha_compare(als["A1"], als["D"], f"{label0} D self alpha")
        alpha_s_max = float(alpha_s_cmp["alpha_max_abs_vs_baseline"])
        _require(alpha_s_max == 0.0, f"{label0} D self alpha max_abs={alpha_s_max}")
        alpha_max = max(alpha_max, alpha_s_max)
        ed_a1_s, eda_a1_s = m140._ed_of(models["A1"], raw_a1, self_tgt["c2w"], self_tgt["fxfycxcy"],
                                        in_res, in_res, int(models["A1"].opacity_degree),
                                        float(models["A1"].near_plane), float(models["A1"].far_plane))
        ed_d_s, eda_d_s = m140._ed_of(models["A1"], merged_d, self_tgt["c2w"], self_tgt["fxfycxcy"],
                                      in_res, in_res, int(models["A1"].opacity_degree),
                                      float(models["A1"].near_plane), float(models["A1"].far_plane))
        _require(float(m140._max_abs(ed_d_s, ed_a1_s)) == 0.0 and
                 float(m140._max_abs(eda_d_s, eda_a1_s)) == 0.0, f"{label0} D self ED 非零")

    rp = {"A1": r_a1, "B4_8K": r_b4, "D": r_d, "E8_50K": r_e8}
    metrics = {lab: _metrics(tag, rp[lab], rs.get(lab), gt_img, self_gt) for lab in LABELS}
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
            "D_ed_max_abs": ed_max, "D_ed_alpha_max_abs": eda_max,
            "D_alpha_max_abs": alpha_max,
            "D_hook_geom_max_abs": m151._hook_geom_max(h_d),
            "n_gaussians": int(merged_d.xyz.shape[1]),
        },
        "timing": timing,
    }
    del meta, g_field, g_snap, raw_a1_f, raw_b4_f, raw_e8_f, raw_a1, raw_b4, raw_e8, merged_d, c_d
    del rp, rs, hs, als, r_a1, r_b4, r_e8, r_d
    torch.cuda.empty_cache()
    return rec

def _summarize_tag(tag: str, rows: list[dict]) -> dict:
    ds = m143.build_domain_summary("hisilicon", rows, LABELS, CONTRASTS)
    order = PRIMARY.get(tag, []) + [k for k in ds["metrics"][LABELS[0]] if k not in PRIMARY.get(tag, [])]
    ds["metric_order"] = [k for k in order if k in ds["metrics"][LABELS[0]]]
    return ds


def _write_md(path: Path, report: dict, summaries: dict):
    L = []
    L.append("# E6-5-2 §4.5 海思 34 例产品补测")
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
        L.append("**配对差（A−B；2,000 次 bootstrap，seed 777；胜场按指标方向）**")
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
    acc = report["acceptance"]
    L.append("## 冻结与回放")
    L.append("")
    L.append(f"- D 相对 A1：geometry/hook/alpha/ED 最大绝对差 = "
             f"**{acc['max_geom']:.3g} / {acc['max_hook']:.3g} / {acc['max_alpha']:.3g} / {acc['max_ed']:.3g}**；"
             f"G 与同进程原始 A1 逐字段检查 {acc['n_g_match']}/{acc['n_tasks']}。")
    L.append(f"- 峰值 allocated / reserved：**{report['timing']['peak_allocated_gib']:.2f} / "
             f"{report['timing']['peak_reserved_gib']:.2f} GiB**；总耗时 {report['timing']['wall_s']:.1f} s。")
    L.append("")
    L.append("## 说明")
    L.append("")
    L.append("- 这是与 H100 36 场景独立的本地 WSL 3090 产品补测；D 使用 141 ColorBranch 增量加载，B4 使用 8K 所有权重，未用 B4 12K 代替。")
    L.append("- 海思背景与 B4 口径不同；结果与 H100 36 场景分开报告，不混合汇总。")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def _build_argparser():
    ap = argparse.ArgumentParser(description="E6-5-2 海思 34 例产品补测")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--a1", required=True)
    ap.add_argument("--b4-8k", required=True)
    ap.add_argument("--c-8k", required=True)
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
    for k in ("repo", "cfg", "a1", "b4_8k", "c_8k", "e8", "hisi_root", "out"):
        setattr(args, k, str(Path(getattr(args, k)).resolve()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.pop("HISI_B200_ENTRY", None)
    os.environ.pop("ABC_ALLOW_UNEXPECTED", None)
    torch.backends.cudnn.deterministic = True
    dev = torch.device(args.device)
    log("🚀 E6-5-2 §4.5 海思补测")
    log(f"  out: {out}")

    for k in ("cfg", "a1", "b4_8k", "c_8k", "e8", "hisi_root", "repo"):
        _require(Path(getattr(args, k)).exists(), f"缺 {k}: {getattr(args, k)}")
    ck8 = torch.load(args.c_8k, map_location="cpu", weights_only=False)
    _require(ck8.get("format") == "E6-5-2-C-EMA-v1", "C checkpoint format 不符")
    _require(int(ck8.get("step", -1)) == 8000, f"C checkpoint step={ck8.get('step')} != 8000")
    _require(sorted((ck8.get("ema") or {}).keys()) == sorted(m141.EMA_KEYS), "C EMA 键不完整")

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

    branch_d = m141.ColorBranch(model_a1).to(dev)
    branch_d.train(False)
    branch_d.requires_grad_(False)
    m141.load_ema_into_branch(branch_d, ck8["ema"], dev)
    state_cmp = m151._state_compare_noncolor(model_a1, model_b4, branch_d.row_ids.detach().cpu())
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
                              branch_d, dev, cfg)
        rows_by_tag[task["task"]].append(rec)
        all_recs.append(rec)
        _write_json(out / "per_case" / task["task"] / f"{task['scene']}.json", rec)
        mval = rec['metrics']['A1']
        key_show = 'heldout' if 'heldout' in mval else 'self'
        log(f"  ✅ {task['task']} A1/B4/D/E8 {key_show}="
            f"{mval[key_show]:.3f}/{rec['metrics']['B4_8K'][key_show]:.3f}/"
            f"{rec['metrics']['D'][key_show]:.3f}/{rec['metrics']['E8_50K'][key_show]:.3f}")

    summaries = {tag: _summarize_tag(tag, rows) for tag, rows in rows_by_tag.items() if rows}
    acc_rows = [r["acceptance"] for r in all_recs]
    max_geom = 0.0
    max_hook = max(float(r["D_hook_geom_max_abs"]) for r in acc_rows)
    max_ed = max(float(r["D_ed_max_abs"]) for r in acc_rows)
    max_eda = max(float(r["D_ed_alpha_max_abs"]) for r in acc_rows)
    _require(max_hook == 0.0 and max_ed == 0.0 and max_eda == 0.0, "海思 D 冻结验收非零")

    weights = {}
    for lab, p in (("A1", Path(args.a1)), ("B4_8K", Path(args.b4_8k)),
                   ("C_8K", Path(args.c_8k)), ("E8_50K", Path(args.e8))):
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
        "format": "E6-5-2-hisilicon-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": args.git_commit, "cmd": args.cmd, "out": str(out),
        "hisi_root": args.hisi_root, "hisi_cases": args.hisi_cases,
        "n_cases": len(cases), "n_tasks": len(all_recs),
        "weights": weights, "b4_vs_a1_noncolor": state_cmp,
        "task_summaries": summaries,
        "acceptance": {
            "n_tasks": len(all_recs), "n_g_match": len(all_recs),
            "max_geom": float(max_geom), "max_hook": float(max_hook),
            "max_alpha": float(max(float(r["D_alpha_max_abs"]) for r in acc_rows)),
            "max_ed": float(max_ed),
        },
        "timing": timing,
    }
    _write_json(out / "summary.json", report)
    _write_json(out / "timing.json", timing)
    _write_json(out / "run_config.json", {
        "format": "E6-5-2-hisilicon-run-v1",
        "generated_at": report["generated_at"], "git_commit": args.git_commit,
        "cmd": args.cmd, "weights": weights,
        "script_sha256": {
            "151_e6_5_2_diagnostics.py": m151._sha256_file(HERE / "151_e6_5_2_diagnostics.py"),
            "152_e6_5_2_hisilicon.py": m151._sha256_file(HERE / "152_e6_5_2_hisilicon.py"),
            "143_eval_e6_5_2.py": m151._sha256_file(HERE / "143_eval_e6_5_2.py"),
            "141_train_dual_forward.py": m151._sha256_file(HERE / "141_train_dual_forward.py"),
        },
    })
    paired = {"format": "E6-5-2-hisilicon-paired-v1", "tasks": {}}
    for tag in ("self704", "heldout82"):
        if tag in summaries:
            paired["tasks"][tag] = {
                "n_cases": len(rows_by_tag[tag]),
                "labels": LABELS,
                "rows": [{"scene": r["scene"], "metrics": r["metrics"]} for r in rows_by_tag[tag]],
                "contrasts": summaries[tag]["contrasts"],
            }
    _write_json(out / "paired.json", paired)
    _write_md(out / "summary.md", report, summaries)
    log(f"🎉 E6_5_2_HISI_DONE cases={len(cases)} tasks={len(all_recs)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"❌ E6-5-2 海思补测失败: {exc}", file=sys.stderr, flush=True)
        raise
#!/usr/bin/env python3
"""Analyze E6-2-A6 LONG: H100 dev metrics, Hisilicon 160/91/71, trends, ROI and blind materials.

All metrics are raw (no training weights). Bootstrap CI uses seed 777 and 2000 resamples.
The script writes CSV/JSON/Markdown artifacts under the evaluation root; it never edits
the evaluation summaries themselves.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT_DEFAULT = Path(r"D:\dataset\实验结果\E6-2-A6-LONG-60K-开发评测")
STEPS = [5, 10, 20, 30, 40, 50, 60]
A5 = "A5_60K"
BASELINES = ["E8_50K", "A2_60K", "A6_5K_OLD"]
LONG_LABELS = [f"A6_long_{s}K" for s in STEPS]
ALL_LABELS = [A5] + BASELINES + LONG_LABELS
H100_GROUPS = {"hs": ["hypersim"], "scan": ["scannetpp"], "misc": ["ue", "dl3dv", "wildrgbd_original"]}

H100_METRICS = {
    "hypersim": [
        ("self_psnr", True), ("heldout_psnr", True), ("self_lpips", False), ("heldout_lpips", False),
        ("tgt_mae_m", False), ("tgt_p95_m", False), ("tgt_floater", False),
        ("wall_mae_m", False), ("wall_p95_m", False), ("wall_coverage_0.9", True),
        ("wall_off_plane_frac", False), ("wall_large_frac", False), ("wall_contrib_frac", False),
        ("floor_mae_m", False), ("floor_p95_m", False), ("floor_coverage_0.9", True),
        ("floor_off_plane_frac", False), ("floor_large_frac", False), ("floor_contrib_frac", False),
        ("input_alpha_alpha_lt_0.90", False), ("input_alpha_alpha_lt_0.99", False),
        ("target_alpha_alpha_lt_0.90", False), ("target_alpha_alpha_lt_0.99", False),
        ("input_alpha_bg_diff_mean", False), ("target_alpha_bg_diff_mean", False),
    ],
    "ue": [
        ("coverage_0.9", True), ("gap_rate", False), ("mae_mm", False), ("p95_mm", False),
        ("common_mae", False), ("common_p95", False), ("F_mean", False),
        ("off_plane_frac", False), ("large_radius_frac", False), ("front_share", True), ("in_tol_frac", True),
    ],
    "dl3dv": [
        ("self_psnr", True), ("heldout_psnr", True), ("self_lpips", False), ("heldout_lpips", False),
        ("coverage_holdout", True), ("cons_absrel", False), ("cons_p90", False),
    ],
    "wildrgbd_original": [
        ("in_mae_m", False), ("in_p95_m", False), ("in_absrel", False), ("valid_frac", True),
    ],
    "scannetpp": [
        ("self_psnr", True), ("heldout_psnr", True), ("self_lpips", False), ("heldout_lpips", False),
        ("in_dist_mae_m", False), ("in_dist_p95_m", False), ("tgt_depth_mae_m", False),
        ("tgt_depth_p95_m", False), ("coverage_0.9", True), ("floater", False), ("valid_rate", True),
        ("chamfer_p_to_gt", False), ("chamfer_gt_to_p", False),
    ],
}

HISI_METRICS = [
    ("self_psnr", True), ("self_lpips", False),
    ("input_alpha_alpha_lt_0.90", False), ("input_alpha_alpha_lt_0.99", False),
    ("input_alpha_bg_diff_mean", False), ("input_alpha_bg_diff_p95", False),
    ("midpoint_alpha_alpha_lt_0.90", False), ("midpoint_alpha_alpha_lt_0.99", False),
    ("midpoint_alpha_bg_diff_mean", False), ("midpoint_alpha_bg_diff_p95", False),
]
HISI91_METRICS = [("psnr", True), ("cons_absrel", False), ("cons_p90", False), ("dist_cv", False)]
ROI_DEFS = [(25, "face"), (25, "frame"), (25, "hand"), (25, "watch"), (11, "left"), (11, "right"), (16, "near")]


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def bootstrap_ci(diffs: np.ndarray, seed: int = 777, n: int = 2000) -> tuple[float | None, float | None]:
    if len(diffs) == 0:
        return None, None
    if len(diffs) == 1:
        return float(diffs[0]), float(diffs[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _unit(row: dict, domain: str) -> str:
    if domain == "hisilicon91":
        return str(row.get("_idx", f"{row.get('scene', '')}::{row.get('window', '')}"))
    if domain == "ue":
        return str(row.get("identity", row.get("scene", "")))
    if domain == "scannetpp":
        return str(row.get("scene", row.get("scene_path", "")))
    return str(row.get("scene", row.get("unit_key", row.get("scene_path", ""))))


def _valid_for(metric: str, row: dict) -> bool:
    if metric.startswith("wall_"):
        return row.get("wall_status") in (None, "ok") and row.get("wall_pixels", 1) not in (0, None)
    if metric.startswith("floor_"):
        return row.get("floor_status") in (None, "ok") and row.get("floor_pixels", 1) not in (0, None)
    return True


def aggregate_by_unit(rows: list[dict], metric: str, domain: str,
                      row_filter: Callable[[dict], bool] | None = None) -> dict[str, float]:
    acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if row_filter is not None and not row_filter(r):
            continue
        if not _valid_for(metric, r):
            continue
        v = r.get(metric)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            acc[_unit(r, domain)].append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


def paired_stats(ref_rows: list[dict], cand_rows: list[dict], metric: str, domain: str,
                 higher_better: bool, row_filter: Callable[[dict], bool] | None = None) -> dict:
    a = aggregate_by_unit(ref_rows, metric, domain, row_filter)
    b = aggregate_by_unit(cand_rows, metric, domain, row_filter)
    units = sorted(set(a) & set(b))
    if not units:
        return {"n": 0, "ref": None, "cand": None, "delta": None, "ci_low": None, "ci_high": None,
                "wins": 0, "ties": 0, "losses": 0}
    va = np.array([a[u] for u in units], dtype=float)
    vb = np.array([b[u] for u in units], dtype=float)
    diff = vb - va
    lo, hi = bootstrap_ci(diff)
    eps = 1e-12
    wins = int(np.sum(diff > eps)) if higher_better else int(np.sum(diff < -eps))
    losses = int(np.sum(diff < -eps)) if higher_better else int(np.sum(diff > eps))
    ties = int(len(diff) - wins - losses)
    return {"n": len(units), "ref": float(va.mean()), "cand": float(vb.mean()), "delta": float(diff.mean()),
            "ci_low": lo, "ci_high": hi, "wins": wins, "ties": ties, "losses": losses}


def load_job_map(root: Path) -> dict[str, dict[str, int]]:
    p = root / "H100" / "job_map.json"
    if not p.is_file():
        raise FileNotFoundError(f"missing job map: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def h100_rows(root: Path, job_map: dict, step: int, domain: str, label: str) -> list[dict]:
    group = next(g for g, doms in H100_GROUPS.items() if domain in doms)
    job = int(job_map[str(int(step) * 1000)][group])
    base = root / "H100" / f"eval_{job}_0" / "metrics" / "per_scene" / domain
    p = base / f"{label}.jsonl"
    return read_jsonl(p)


def hisi_rows(root: Path, label: str) -> list[dict]:
    return read_jsonl(root / "hisi_long" / "per_scene" / "hisilicon" / f"{label}.jsonl")


def raw_hisi_rows(root: Path, label: str) -> list[dict]:
    return read_jsonl(root / "hisi_long" / "raw_rows" / f"{label}.jsonl")


def add_row(rows: list[dict], step: int, domain: str, scope: str, metric: str, label: str,
            higher_better: bool, stat: dict) -> None:
    rows.append({"step": step, "domain": domain, "scope": scope, "metric": metric, "label": label,
                 "higher_better": higher_better, **stat})


def ue_flat_rows(rows: list[dict], which: str) -> list[dict]:
    """Flatten 160 UE per_target ref/cur/common metrics into one row per window."""
    out = []
    for r in rows:
        pt = r.get("per_target") or {}
        src = pt.get(which) or []
        common = pt.get("common") or []
        rec = {"identity": r.get("identity"), "scene": r.get("scene")}
        for k in ("coverage_0.9", "gap_rate", "mae_mm", "p95_mm", "F_mean",
                  "off_plane_frac", "large_radius_frac", "front_share", "in_tol_frac"):
            vals = [float(t[k]) for t in src if isinstance(t.get(k), (int, float)) and math.isfinite(float(t[k]))]
            rec[k] = float(np.mean(vals)) if vals else None
        for k in ("common_mae", "common_p95"):
            vals = [float(c[which][k]) for c in common if isinstance(c.get(which, {}).get(k), (int, float)) and math.isfinite(float(c[which][k]))]
            rec[k] = float(np.mean(vals)) if vals else None
        out.append(rec)
    return out

def h100_summary(root: Path, job_map: dict, step: int, domain: str) -> dict:
    group = next(g for g, doms in H100_GROUPS.items() if domain in doms)
    job = int(job_map[str(int(step) * 1000)][group])
    p = root / "H100" / f"eval_{job}_0" / "metrics" / "summary.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("domains", {}).get(domain, {})

def compute_h100(root: Path, job_map: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    base_rows: list[dict] = []
    for step in STEPS:
        cand = f"A6_long_{step}K"
        for domain, metrics in H100_METRICS.items():
            ref_rows = h100_rows(root, job_map, step, domain, A5)
            cand_rows = h100_rows(root, job_map, step, domain, cand)
            if domain == "ue":
                if not cand_rows:
                    continue
                ref_use = ue_flat_rows(cand_rows, "ref")
                cand_use = ue_flat_rows(cand_rows, "cur")
            else:
                if not ref_rows or not cand_rows:
                    continue
                ref_use, cand_use = ref_rows, cand_rows
            for metric, hb in metrics:
                st = paired_stats(ref_use, cand_use, metric, domain, hb)
                add_row(rows, step, domain, "all", metric, cand, hb, st)
            # ScanNet++ clean 49 and short/long slices
            if domain == "scannetpp":
                clean = lambda r: not str(r.get("scene", "")).startswith("d755b3d9d8")
                short = lambda r: r.get("window_kind") == "short"
                long = lambda r: r.get("window_kind") == "long"
                for scope, fn in (("clean49", clean), ("short", short), ("long", long)):
                    for metric, hb in metrics:
                        st = paired_stats(ref_rows, cand_rows, metric, domain, hb, fn)
                        add_row(rows, step, domain, scope, metric, cand, hb, st)
        # baseline means from the authoritative 60000 summary
        for domain in H100_METRICS:
            ent = h100_summary(root, job_map, 60, domain)
            labs = ent.get("labels") or {}
            for label in [A5, "E8_50K", "A2_60K"]:
                lv = labs.get(label) or {}
                for metric, hb in H100_METRICS[domain]:
                    v = lv.get(metric)
                    base_rows.append({"domain": domain, "scope": "all", "metric": metric, "label": label,
                                      "higher_better": hb, "n": 1 if v is not None else 0,
                                      "mean": float(v) if isinstance(v, (int, float)) else None})
    return pd.DataFrame(rows), pd.DataFrame(base_rows).drop_duplicates(subset=["domain", "scope", "metric", "label"], keep="first")


def _roi_value(raw: dict, cid: int, roi: str) -> float | None:
    if cid == 25:
        v = ((raw.get("case25_crops") or {}).get(roi) or {}).get("psnr")
    elif cid == 11:
        v = ((raw.get("hand_rois") or {}).get(roi) or {}).get("psnr")
    else:
        v = ((raw.get("hand_rois") or {}).get(roi) or {}).get("psnr")
    return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None


def compute_hisi(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for step in STEPS:
        cand = f"A6_long_{step}K"
        ref = hisi_rows(root, A5); cur = hisi_rows(root, cand)
        if not ref or not cur:
            continue
        for metric, hb in HISI_METRICS:
            st = paired_stats(ref, cur, metric, "hisilicon", hb)
            add_row(rows, step, "hisilicon", "160", metric, cand, hb, st)
        ref_raw = {int(r["case_id"]): r for r in raw_hisi_rows(root, A5)}
        cur_raw = {int(r["case_id"]): r for r in raw_hisi_rows(root, cand)}
        for cid, roi in ROI_DEFS:
            vals_ref, vals_cur = [], []
            for k in sorted(set(ref_raw) & set(cur_raw)):
                a = _roi_value(ref_raw[k], cid, roi); b = _roi_value(cur_raw[k], cid, roi)
                if a is not None and b is not None:
                    vals_ref.append(a); vals_cur.append(b)
            if vals_ref:
                va, vb = np.array(vals_ref), np.array(vals_cur); diff = vb - va; lo, hi = bootstrap_ci(diff)
                eps = 1e-12
                st = {"n": len(diff), "ref": float(va.mean()), "cand": float(vb.mean()), "delta": float(diff.mean()),
                      "ci_low": lo, "ci_high": hi, "wins": int((diff > eps).sum()), "ties": int((np.abs(diff) <= eps).sum()),
                      "losses": int((diff < -eps).sum())}
                add_row(rows, step, "hisilicon", f"roi_case{cid}_{roi}", f"roi_{roi}_psnr", cand, True, st)
    # 91 consistency
    p91 = root / "hisi_long" / "cons91.json"
    if p91.is_file():
        d = json.loads(p91.read_text(encoding="utf-8"))
        ck = d.get("ckpts") or {}
        # labels in 91 are A5_60K, A6_long_5K, ...
        for step in STEPS:
            cand = f"A6_long_{step}K"
            if A5 not in ck or cand not in ck:
                continue
            ref_rows = [{**r, "_idx": i} for i, r in enumerate(ck[A5].get("rows") or [])]
            cur_rows = [{**r, "_idx": i} for i, r in enumerate(ck[cand].get("rows") or [])]
            for metric, hb in HISI91_METRICS:
                st = paired_stats(ref_rows, cur_rows, metric, "hisilicon91", hb)
                add_row(rows, step, "hisilicon91", "8plus2", metric, cand, hb, st)
    return pd.DataFrame(rows)


def compute_hisi_model_means(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for lab in ALL_LABELS:
        rr = hisi_rows(root, lab); raw = raw_hisi_rows(root, lab)
        if not rr:
            continue
        raw_by = {int(r["case_id"]): r for r in raw}
        rec = {"label": lab, "n": len(rr)}
        for metric, _ in HISI_METRICS:
            vals = [float(r[metric]) for r in rr if isinstance(r.get(metric), (int, float)) and math.isfinite(float(r[metric]))]
            rec[metric] = float(np.mean(vals)) if vals else None
        for cid, roi in ROI_DEFS:
            vals = [v for r in raw_by.values() for v in [_roi_value(r, cid, roi)] if v is not None]
            rec[f"roi_case{cid}_{roi}_psnr"] = float(np.mean(vals)) if vals else None
        rows.append(rec)
    mean_df = pd.DataFrame(rows)
    rows91 = []
    p91 = root / "hisi_long" / "cons91.json"
    if p91.is_file():
        ck = json.loads(p91.read_text(encoding="utf-8")).get("ckpts") or {}
        for lab in ALL_LABELS:
            rr = ck.get(lab, {}).get("rows") or []
            if not rr:
                continue
            rec = {"label": lab, "n": len(rr)}
            for m, _ in HISI91_METRICS:
                vals = [float(r[m]) for r in rr if isinstance(r.get(m), (int, float)) and math.isfinite(float(r[m]))]
                rec[m] = float(np.mean(vals)) if vals else None
            rows91.append(rec)
    diag_rows = []
    for lab in ALL_LABELS:
        p = root / "hisi_long" / f"diag_{lab}.json"
        if not p.is_file():
            continue
        try:
            tl = json.loads(p.read_text(encoding="utf-8"))["ckpt_diag"]["timeline"]
            if not tl:
                continue
            t = tl[-1]
            p90 = float(np.mean([s["depth_z"]["p90"] for s in t.get("per_scene", [])])) if t.get("per_scene") else None
            diag_rows.append({"label": lab, "depth_z_median": t.get("depth_z_median"), "depth_z_p10": t.get("depth_z_p10"),
                              "depth_z_p90_mean": p90, "scale_exp_median": t.get("scale_exp_median"),
                              "scale_exp_p90": t.get("scale_exp_p90"), "opacity_alpha_median": t.get("opacity_alpha_median")})
        except Exception:
            pass
    return mean_df, pd.DataFrame(rows91), pd.DataFrame(diag_rows)

def metric_lookup(df: pd.DataFrame, step: int, domain: str, metric: str, scope: str = "all") -> dict | None:
    q = df[(df.step == step) & (df.domain == domain) & (df.scope == scope) & (df.metric == metric)]
    return q.iloc[0].to_dict() if len(q) else None


def _status_pass(ok: bool) -> str:
    return "通过" if ok else "失败"


def build_acceptance(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for step in STEPS:
        def add(code: str, name: str, status: str, stat: dict | None, note: str = "", value=None):
            rows.append({"step": step, "code": code, "item": name, "status": status,
                         "value": value if value is not None else (stat or {}).get("cand"),
                         "A5": (stat or {}).get("ref"), "delta": (stat or {}).get("delta"),
                         "n": (stat or {}).get("n"), "wins": (stat or {}).get("wins"),
                         "ties": (stat or {}).get("ties"), "losses": (stat or {}).get("losses"),
                         "ci_low": (stat or {}).get("ci_low"), "ci_high": (stat or {}).get("ci_high"),
                         "note": note})
        for region in ("wall", "floor"):
            st = metric_lookup(df, step, "hypersim", f"{region}_mae_m")
            if st and st.get("ref") and st.get("cand") is not None:
                rel = (st["cand"] / st["ref"] - 1.0) * 100.0
                add(f"G-{region}-mae", f"{region} MAE 相对 A5 ≤ +5%", _status_pass(rel <= 5.0), st, f"相对变化 {rel:+.2f}%")
            st = metric_lookup(df, step, "hypersim", f"{region}_coverage_0.9")
            if st and st.get("ref") is not None and st.get("cand") is not None:
                drop = (st["cand"] - st["ref"]) * 100.0
                add(f"G-{region}-cov", f"{region} α>0.9 覆盖下降 ≤1pp", _status_pass(drop >= -1.0), st, f"变化 {drop:+.2f}pp")
            for suffix, label in (("off_plane_frac", "离面贡献不升"), ("large_frac", "大半径贡献不升")):
                st = metric_lookup(df, step, "hypersim", f"{region}_{suffix}")
                if st and st.get("delta") is not None:
                    add(f"G-{region}-{suffix}", f"{region} {label}", _status_pass(st["delta"] <= 0), st)
        for domain, key, name, tol, lower in (
            ("hypersim", "heldout_psnr", "HS 留出 PSNR 降幅 ≤0.10 dB", -0.10, True),
            ("hypersim", "heldout_lpips", "HS 留出 LPIPS 增幅 ≤0.01", 0.01, False),
            ("dl3dv", "heldout_psnr", "DL3DV 留出 PSNR 降幅 ≤0.10 dB", -0.10, True),
            ("dl3dv", "heldout_lpips", "DL3DV 留出 LPIPS 增幅 ≤0.01", 0.01, False),
        ):
            st = metric_lookup(df, step, domain, key)
            if st and st.get("delta") is not None:
                ok = st["delta"] >= tol if lower else st["delta"] <= tol
                status = _status_pass(ok)
                if ok and domain == "hypersim" and key == "heldout_psnr" and st.get("ci_low") is not None and st["ci_low"] < tol:
                    status = "待验证（95% CI 跨阈值）"
                add(f"GEN-{domain}-{key}", name, status, st,
                    "CI 下界跨过 −0.10 dB 门槛" if status.startswith("待验证") else "")
        for metric, name, tol in (("coverage_0.9", "UE 前景覆盖下降 ≤1pp", -1.0), ("F_mean", "UE 前景可见贡献 F 不升", 0.0),
                                  ("gap_rate", "UE 前景缺口不增", 0.0), ("off_plane_frac", "UE 离面贡献不增", 0.0),
                                  ("large_radius_frac", "UE 大半径贡献不增", 0.0)):
            st = metric_lookup(df, step, "ue", metric)
            if st and st.get("delta") is not None:
                d = st["delta"] * 100.0 if metric == "coverage_0.9" else st["delta"]
                add(f"UE-{metric}", name, _status_pass(d >= tol if metric == "coverage_0.9" else d <= tol), st,
                    f"变化 {d:+.3f}{'pp' if metric == 'coverage_0.9' else ''}")
        st = metric_lookup(df, step, "hisilicon", "self_psnr", "160")
        if st and st.get("delta") is not None:
            ok = st["delta"] >= 0.20 and st.get("wins", 0) >= 18
            add("HSI-input-psnr", "海思 34 例输入 PSNR ≥ A5 +0.20 dB 且 ≥18/34 改善", _status_pass(ok), st,
                f"改善 {st.get('wins')}/34")
        for metric, name in (("input_alpha_alpha_lt_0.90", "输入 α<0.90 面积不增"),
                             ("midpoint_alpha_alpha_lt_0.90", "插值 α<0.90 面积不增"),
                             ("input_alpha_alpha_lt_0.99", "输入 α<0.99 面积下降"),
                             ("midpoint_alpha_alpha_lt_0.99", "插值 α<0.99 面积下降")):
            st = metric_lookup(df, step, "hisilicon", metric, "160")
            if st and st.get("delta") is not None:
                add("HSI-"+metric, name, _status_pass(st["delta"] <= 0), st)
        for cid, roi in ROI_DEFS:
            st = metric_lookup(df, step, "hisilicon", f"roi_{roi}_psnr", f"roi_case{cid}_{roi}")
            if st and st.get("delta") is not None:
                add(f"ROI-{cid}-{roi}", f"case{cid} {roi} PSNR", "待验证（人工盲评）" if (cid, roi) in ((25, "frame"), (25, "hand"), (25, "watch")) else "信息项", st)
        add("BLIND-HUMAN", "独立人工盲评（固定裁图/同轨迹视频）", "待验证", None,
            "已生成随机映射盲评材料；AI 抽帧观察不能代替人工盲评通过")
        add("DEV-ONLY", "选档前未打开独立测试集", "通过", None, "仅使用 dev / 原固定验证集")
        # overall
        hard = [r for r in rows if r["step"] == step and r["status"] == "失败"]
        overall = "失败" if hard else ("待验证" if any(r["step"] == step and r["status"].startswith("待验证") for r in rows) else "通过")
        add("OVERALL", "综合验收（§5 全部硬门槛 + 人工盲评）", overall, None,
            f"硬门槛失败 {len(hard)} 项" if hard else "硬门槛未全部通过或人工盲评未完成")
    return pd.DataFrame(rows)


def load_baseline_means(root: Path, job_map: dict) -> pd.DataFrame:
    rows = []
    for domain in H100_METRICS:
        for label in [A5, "E8_50K", "A2_60K"]:
            rr = h100_rows(root, job_map, 60, domain, label)
            for metric, hb in H100_METRICS[domain]:
                vals = [r.get(metric) for r in rr if _valid_for(metric, r) and isinstance(r.get(metric), (int, float)) and math.isfinite(float(r[metric]))]
                rows.append({"domain": domain, "scope": "all", "metric": metric, "label": label,
                             "higher_better": hb, "n": len(vals), "mean": float(np.mean(vals)) if vals else None})
    return pd.DataFrame(rows)


def make_trends(df: pd.DataFrame, base: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 140, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    def series(domain: str, metric: str, scope: str = "all"):
        s = df[(df.domain == domain) & (df.metric == metric) & (df.scope == scope)].sort_values("step")
        return s.step.tolist(), s.cand.tolist()

    def refval(domain: str, metric: str) -> float | None:
        q = base[(base.domain == domain) & (base.metric == metric) & (base.label == A5)]
        return float(q["mean"].iloc[0]) if len(q) else None

    panels = [
        ("wall_mae_m", "Hypersim wall MAE (m)", "hypersim", "all"),
        ("floor_mae_m", "Hypersim floor MAE (m)", "hypersim", "all"),
        ("wall_coverage_0.9", "Hypersim wall coverage α>0.9", "hypersim", "all"),
        ("floor_coverage_0.9", "Hypersim floor coverage α>0.9", "hypersim", "all"),
    ]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for a, (m, title, dom, sc) in zip(ax.flat, panels):
        x, y = series(dom, m, sc); a.plot(x, y, marker="o", color="#2b6cb0")
        rv = refval(dom, m)
        if rv is not None: a.axhline(rv, color="#718096", ls="--", lw=1, label="A5 60K")
        a.set_title(title); a.set_xlabel("A6 LONG step (K)"); a.legend(fontsize=8)
    fig.suptitle("E6-2-A6 LONG geometry trend (dev, raw metrics)"); fig.tight_layout(rect=[0,0,1,.96]); fig.savefig(out/"trend_hs_geometry.png"); plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for a, (dom, m, title) in zip(ax.flat, [
        ("hypersim", "heldout_psnr", "HS heldout PSNR"), ("dl3dv", "heldout_psnr", "DL3DV heldout PSNR"),
        ("hisilicon", "self_psnr", "Hisilicon 34-case input PSNR"), ("hisilicon91", "psnr", "Hisilicon 8+2 heldout PSNR")]):
        x, y = series(dom, m, "160" if dom == "hisilicon" else ("8plus2" if dom == "hisilicon91" else "all"))
        a.plot(x, y, marker="o", color="#2f855a")
        rv = refval(dom, m)
        if rv is not None: a.axhline(rv, color="#718096", ls="--", lw=1)
        a.set_title(title); a.set_xlabel("step (K)")
    fig.suptitle("Quality trend across 60K (A5 dashed reference)"); fig.tight_layout(rect=[0,0,1,.96]); fig.savefig(out/"trend_quality.png"); plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for a, (m, title) in zip(ax.flat, [
        ("input_alpha_alpha_lt_0.90", "Hisilicon input α<0.90 area"), ("midpoint_alpha_alpha_lt_0.90", "Hisilicon midpoint α<0.90 area"),
        ("input_alpha_alpha_lt_0.99", "Hisilicon input α<0.99 area"), ("midpoint_alpha_alpha_lt_0.99", "Hisilicon midpoint α<0.99 area")]):
        x, y = series("hisilicon", m, "160"); a.plot(x, y, marker="o", color="#805ad5")
        rv = refval("hisilicon", m)
        if rv is not None: a.axhline(rv, color="#718096", ls="--", lw=1)
        a.set_title(title); a.set_xlabel("step (K)")
    fig.suptitle("Transparency trend: low-alpha area (raw, lower is better)"); fig.tight_layout(rect=[0,0,1,.96]); fig.savefig(out/"trend_alpha.png"); plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for a, (cid, roi, title) in zip(ax.flat, [(25, "face", "case25 face"), (25, "frame", "case25 frame"), (25, "hand", "case25 hand"), (25, "watch", "case25 watch")]):
        x, y = series("hisilicon", f"roi_{roi}_psnr", f"roi_case{cid}_{roi}")
        a.plot(x, y, marker="o", color="#dd6b20"); rv = refval("hisilicon", f"roi_{roi}_psnr")
        # refval not in baseline table; use first step's ref from df
        q = df[(df.domain == "hisilicon") & (df.metric == f"roi_{roi}_psnr") & (df.scope == f"roi_case{cid}_{roi}")]
        if len(q): a.axhline(float(q["ref"].iloc[0]), color="#718096", ls="--", lw=1)
        a.set_title(title); a.set_xlabel("step (K)")
    fig.suptitle("case25 fixed ROI PSNR trend (A5 dashed reference)"); fig.tight_layout(rect=[0,0,1,.96]); fig.savefig(out/"trend_case25_roi.png"); plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for a, (dom, m, title, sc) in zip(ax.flat, [
        ("ue", "F_mean", "UE foreground visible contribution F", "all"),
        ("dl3dv", "heldout_psnr", "DL3DV heldout PSNR", "all"),
        ("scannetpp", "heldout_psnr", "ScanNet++ normal 49 heldout PSNR", "clean49"),
        ("wildrgbd_original", "in_mae_m", "WildRGB-D original 30 input MAE (m)", "all")]):
        x, y = series(dom, m, sc); a.plot(x, y, marker="o", color="#3182ce")
        rv = refval(dom, m)
        if rv is not None: a.axhline(rv, color="#718096", ls="--", lw=1)
        a.set_title(title); a.set_xlabel("step (K)")
    fig.suptitle("Cross-domain trend (dev, raw metrics)"); fig.tight_layout(rect=[0,0,1,.96]); fig.savefig(out/"trend_cross_domain.png"); plt.close(fig)


def make_roi_and_blind(root: Path, out: Path, blind_dir: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont
    key_path = root / "hisi_long" / "visuals" / "blind_key.json"
    if not key_path.is_file():
        return
    key = json.loads(key_path.read_text(encoding="utf-8"))
    entries = list((key.get("crops") or {}).values())
    by = defaultdict(dict)
    for e in entries:
        by[(int(e["case_id"]), str(e["roi"]))][str(e["label"])] = e
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    out.mkdir(parents=True, exist_ok=True); blind_dir.mkdir(parents=True, exist_ok=True)
    labels = [A5] + BASELINES + LONG_LABELS
    rng = np.random.default_rng(777)
    mapping = []
    for idx, ((cid, roi), m) in enumerate(sorted(by.items()), 1):
        if not m: continue
        gt_rel = next(iter(m.values())).get("gt")
        gt_img = Image.open(root / "hisi_long" / "visuals" / gt_rel).convert("RGB")
        panels = [("GT", gt_img)] + [(lab, Image.open(root / "hisi_long" / "visuals" / m[lab]["pred"]).convert("RGB")) for lab in labels if lab in m]
        def make_grid(items, cols, out_path):
            h = 180; gap = 4; top = 24
            rows = [items[i:i + cols] for i in range(0, len(items), cols)]
            laid = []
            for row in rows:
                r = []
                for name, im in row:
                    w = max(1, round(im.width * h / im.height))
                    r.append((name, im.resize((w, h), Image.Resampling.LANCZOS)))
                laid.append(r)
            W = max(sum(im.width for _, im in r) + gap * (len(r) - 1) for r in laid)
            H = len(laid) * (h + top) + gap * (len(laid) - 1)
            canvas = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(canvas)
            y = 0
            for r in laid:
                x = 0
                for name, im in r:
                    d.text((x + 4, y + 4), name, fill=(0, 0, 0), font=font)
                    canvas.paste(im, (x, y + top)); x += im.width + gap
                y += h + top + gap
            canvas.save(out_path)
        make_grid(panels, 6, out / f"roi_case{cid}_{roi}.png")
        # anonymous blind grid: only predictions, random order, 2 rows of up to 6
        perm = list(rng.permutation([lab for lab in labels if lab in m]))
        anon = [(chr(65 + i), Image.open(root / "hisi_long" / "visuals" / m[lab]["pred"]).convert("RGB")) for i, lab in enumerate(perm)]
        anon_name = f"anon_{idx:02d}.png"; make_grid(anon, 6, blind_dir / anon_name)
        gt_name = f"gt_{idx:02d}.png"; gt_img.save(blind_dir / gt_name)
        mapping.append({"anon": anon_name, "gt": gt_name, "case_id": cid, "roi": roi,
                        "slots": [{"slot": chr(65 + i), "label": lab} for i, lab in enumerate(perm)]})
    write_json(blind_dir / "blind_map.json", {"seed": 777, "note": "人工盲评材料；AI 抽帧观察不代替人工盲评", "items": mapping})
    (blind_dir / "README.txt").write_text(
        "E6-2-A6-LONG 盲评材料（待人工验收）\n"
        "匿名两行网格按固定 ROI 生成；A..K 为随机排列的 11 个模型预测，不含 GT。\n"
        "GT 单独保存在 gt_*.png；随机映射见 blind_map.json（seed=777）。\n"
        "尚未完成独立人工盲评，不得以 AI 自评代替人工盲评通过。\n", encoding="utf-8")


def write_acceptance_md(df: pd.DataFrame, path: Path) -> None:
    lines = ["# 七档验收矩阵（相对 A5 60K）", "", "状态口径：通过 / 失败 / 待验证；硬门槛按 A6 文档 §5，未因训练跑满 60K 放宽。", ""]
    for step in STEPS:
        sub = df[df.step == step]
        lines += [f"## {step}K", "", "| 项目 | 状态 | 候选值 | A5 | Δ | n | 胜/平/负 | 95% CI | 备注 |", "|---|---|---:|---:|---:|---:|---:|---|---|"]
        for _, r in sub.iterrows():
            def fmt(v):
                if v is None or (isinstance(v, float) and math.isnan(v)): return "—"
                if isinstance(v, (float, np.floating)): return f"{v:.5g}"
                return str(v)
            ci = f"[{fmt(r.ci_low)}, {fmt(r.ci_high)}]" if pd.notna(r.ci_low) and pd.notna(r.ci_high) else "—"
            wl = f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}" if pd.notna(r.wins) else "—"
            lines.append(f"| {r['item']} | {r['status']} | {fmt(r.value)} | {fmt(r.A5)} | {fmt(r.delta)} | {fmt(r.n)} | {wl} | {ci} | {r.note or ''} |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    root = args.root.resolve(); out = (args.out or root / "summary").resolve(); out.mkdir(parents=True, exist_ok=True)
    job_map = load_job_map(root)
    h100, base = compute_h100(root, job_map)
    hisi = compute_hisi(root)
    all_metrics = pd.concat([h100, hisi], ignore_index=True) if len(hisi) else h100
    all_metrics.to_csv(out / "metrics_all.csv", index=False)
    base.to_csv(out / "baseline_means.csv", index=False)
    hmean, h91, hdiag = compute_hisi_model_means(root)
    hmean.to_csv(out / "hisi_model_means.csv", index=False)
    h91.to_csv(out / "hisi91_model_means.csv", index=False)
    hdiag.to_csv(out / "gaussian_diag_summary.csv", index=False)
    acc = build_acceptance(all_metrics)
    acc.to_csv(out / "acceptance_matrix.csv", index=False)
    write_acceptance_md(acc, out / "acceptance_matrix.md")
    make_trends(all_metrics, base, root / "trends")
    make_roi_and_blind(root, root / "trends", root / "blind_long")
    print("✅ analysis written:", out, "metrics", len(all_metrics), "acceptance", len(acc), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
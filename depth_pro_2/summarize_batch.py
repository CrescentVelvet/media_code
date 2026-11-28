#!/usr/bin/env python3
"""Aggregate the per-case DP2 fusion packages into one table + one figure.

Reads each `case*_nopose_recentered/depth_pro_2/{scales,consistency,summary,
support_provenance}.json` plus `novel_view/novel_view.json`, writes
`<CASE_ROOT>/_logs/depth_pro_2_batch/batch_summary.{csv,json,png}`.

Env vars: CASE_ROOT, LOG_DIR (default <CASE_ROOT>/_logs/depth_pro_2_batch).
"""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

CN_FONTS = ["/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/simhei.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]


def load(path):
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # a half-written package must not kill the batch
        print(f"⚠️ cannot read {p}: {exc}")
        return None


def get_cons(cons, tag, key):
    if not cons:
        return None
    for row in cons.get("consistency", []):
        if row.get("tag") == tag:
            return row.get(key)
    return None


def main():
    root = Path(os.environ["CASE_ROOT"])
    log_dir = Path(os.environ.get("LOG_DIR", str(root / "_logs" / "depth_pro_2_batch")))
    log_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for d in sorted(root.glob("case*_nopose_recentered"),
                    key=lambda p: int("".join(c for c in p.name.split("_")[0] if c.isdigit()))):
        pkg = d / "depth_pro_2"
        scales = load(pkg / "scales.json")
        cons = load(pkg / "consistency.json")
        summ = load(pkg / "summary.json")
        prov = load(pkg / "support_provenance.json")
        novel = load(pkg / "novel_view" / "novel_view.json")
        if not scales:
            rows.append({"case": d.name, "status": "missing"})
            continue
        lam = [scales["per_frame"][k]["scale"] for k in sorted(scales["per_frame"], key=int)]
        anchors = [scales["per_frame"][k].get("n_anchors", 0) for k in scales["per_frame"]]
        bounds = load(next(iter(sorted(d.glob("*_stage1_bounds.json"))), Path("/nonexistent")))
        inf = load(pkg / "inference.json")
        p50 = None
        if inf:
            vals = [f["depth_quantiles_m"]["0.5"] for f in inf.get("frames", [])
                    if f.get("depth_quantiles_m")]
            p50 = float(sorted(vals)[len(vals) // 2]) if vals else None
        lam_med = float(sorted(lam)[len(lam) // 2]) if lam else None
        pc = (cons or {}).get("pose_set_comparison") or {}
        arms = (summ or {}).get("arms", {})
        nov = {a["arm"]: a for a in (novel or {}).get("arms", [])}
        r = {
            "case": d.name,
            "status": "ok" if summ else "partial",
            "n_views": len(lam),
            "lambda_median": lam_med,
            "lambda_min": min(lam) if lam else None,
            "lambda_max": max(lam) if lam else None,
            "lambda_spread_pct": 100 * (max(lam) / min(lam) - 1) if lam else None,
            "anchors_total": int(sum(anchors)) if anchors else None,
            "bounds_init_distance_m": (bounds or {}).get("initDistance"),
            "bounds_max_distance_m": (bounds or {}).get("maxDistance"),
            "dp2_depth_p50_m": p50,
            "lambda_x_p50_m": (lam_med * p50) if (lam_med and p50) else None,
            "cons_raw_all": get_cons(cons, "raw_depth+prior_pose", "median_of_pair_medians_all"),
            "cons_raw_app": get_cons(cons, "raw_depth+prior_pose", "median_of_pair_medians_appearance"),
            "cons_scaled_all": get_cons(cons, "scaled_depth+prior_pose", "median_of_pair_medians_all"),
            "cons_scaled_app": get_cons(cons, "scaled_depth+prior_pose", "median_of_pair_medians_appearance"),
            "cons_sfm_scaled_all": get_cons(cons, "scaled_depth+sfm_aligned_pose",
                                            "median_of_pair_medians_all"),
            "cons_sfm_scaled_app": get_cons(cons, "scaled_depth+sfm_aligned_pose",
                                            "median_of_pair_medians_appearance"),
            "sfm_umeyama_scale": pc.get("umeyama_scale"),
            "sfm_center_resid_m": pc.get("median_center_residual_m"),
            "sfm_skipped": bool(pc.get("skipped", False)) if pc else True,
            "b2_kept_fraction": (arms.get("deliverable_filtered") or {}).get("kept_fraction"),
            "mb_A": (arms.get("A_baseline_concat") or {}).get("bytes", 0) / 1e6
            if arms.get("A_baseline_concat") else None,
            "mb_B2": (arms.get("deliverable_filtered") or {}).get("bytes", 0) / 1e6
            if arms.get("deliverable_filtered") else None,
            "subject_kept_fraction": (prov or {}).get("kept_fraction_subject"),
            "novel_cov_A": nov.get("A 原始+拼接", {}).get("coverage"),
            "novel_cov_B": nov.get("B 逐帧λ+拼接", {}).get("coverage"),
            "novel_cov_B2": nov.get("B2 支持滤波", {}).get("coverage"),
            "novel_cov_C": nov.get("C TSDF", {}).get("coverage"),
            "novel_z_A": nov.get("A 原始+拼接", {}).get("z_median_m"),
            "novel_z_B": nov.get("B 逐帧λ+拼接", {}).get("z_median_m"),
            "novel_z_B2": nov.get("B2 支持滤波", {}).get("z_median_m"),
            "novel_z_C": nov.get("C TSDF", {}).get("z_median_m"),
        }
        rows.append(r)

    ok = [r for r in rows if r["status"] != "missing"]
    fields = list(rows[0].keys()) if rows else []
    with open(log_dir / "batch_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (log_dir / "batch_summary.json").write_text(
        json.dumps({"case_root": str(root), "count": len(rows), "cases": rows},
                   ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    print(f"{'case':30s} {'λ':>6} {'spread':>7} {'raw':>7} {'scaled':>7} {'sfm':>7} "
          f"{'bounds':>7} {'λ·p50':>7} {'B2keep':>7} {'novelB2':>8}")
    for r in rows:
        if r["status"] == "missing":
            print(f"{r['case']:30s}  (no package)")
            continue
        f = lambda v, fmt=".4f": "  n/a " if v is None else format(v, fmt)  # noqa: E731
        print(f"{r['case']:30s} {f(r['lambda_median'], '.2f'):>6} "
              f"{f(r['lambda_spread_pct'], '.1f'):>7} {f(r['cons_raw_app'], '.3f'):>7} "
              f"{f(r['cons_scaled_app'], '.3f'):>7} {f(r['cons_sfm_scaled_app'], '.3f'):>7} "
              f"{f(r['bounds_init_distance_m'], '.2f'):>7} {f(r['lambda_x_p50_m'], '.2f'):>7} "
              f"{f(r['b2_kept_fraction'], '.2f'):>7} {f(r['novel_cov_B2'], '.2f'):>8}")

    lam_all = [r["lambda_median"] for r in ok if r["lambda_median"]]
    if lam_all:
        print(f"\nλ median across cases: min={min(lam_all):.2f} max={max(lam_all):.2f} "
              f"median={sorted(lam_all)[len(lam_all) // 2]:.2f}")
    for key in ("cons_raw_app", "cons_scaled_app"):
        vals = [r[key] for r in ok if r[key] is not None]
        if vals:
            print(f"{key}: median={sorted(vals)[len(vals) // 2]:.4f} "
                  f"p90={sorted(vals)[min(len(vals) - 1, int(0.9 * len(vals)))]:.4f} n={len(vals)}")

    # ---- figure: λ and consistency per case
    for p in CN_FONTS:
        if Path(p).is_file():
            font_manager.fontManager.addfont(p)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    names = [r["case"].split("_")[0] for r in ok]
    x = range(len(ok))
    fig, ax = plt.subplots(2, 1, figsize=(max(11, 0.42 * len(ok) + 4), 7.8), sharex=True)
    ax[0].bar(x, [r["lambda_median"] or 0 for r in ok], color="#2f6fd0", width=0.62)
    # lambda spans 0.05 … 276 across samples, so the axis must be logarithmic or
    # every normal sample collapses to zero height.
    ax[0].set_yscale("log")
    ax[0].axhline(1.0, color="#888888", lw=0.9, ls="--")
    ax[0].set_ylabel("SIFT 逐帧 λ 中位（对数轴）")
    ax[0].set_title("每个样例的 DP2 尺度误差倍数与跨帧一致性（scaled = 逐帧 λ 校正后；下图纵轴截断到 60%）")
    ax[0].grid(axis="y", alpha=0.25, which="both")
    for i, r in enumerate(ok):
        lam = r["lambda_median"]
        if lam and (lam > 20 or lam < 0.5):
            ax[0].annotate(f"{lam:.2g}", (i, lam), textcoords="offset points",
                           xytext=(0, 3), ha="center", fontsize=8, color="#b03a2e")
    raw = [100 * (r["cons_raw_app"] or 0) for r in ok]
    sca = [100 * (r["cons_scaled_app"] or 0) for r in ok]
    ax[1].bar([i - 0.19 for i in x], raw, width=0.36, label="raw+prior（原始深度）", color="#d9534f")
    ax[1].bar([i + 0.19 for i in x], sca, width=0.36, label="scaled+prior（λ 校正）", color="#2f8f5b")
    ax[1].set_ylabel("相对 Z 误差中位 (%)")
    ax[1].set_ylim(0, 60)
    ax[1].set_xticks(list(x))
    ax[1].set_xticklabels(names, rotation=60, ha="right", fontsize=9)
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2,
                 frameon=False, fontsize=9)
    ax[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    png = log_dir / "batch_scale_consistency.png"
    fig.savefig(png, dpi=150)
    print(f"🎉 {log_dir / 'batch_summary.csv'}\n🎉 {png}")


if __name__ == "__main__":
    main()

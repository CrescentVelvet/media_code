#!/usr/bin/env python3
"""把 60 号批量跑出的 32 个案例汇总成一张表，给出三模式排序的统计依据。

输入（全部来自 55/58/59，本脚本不碰几何）：
  <case>/depthanything3_pointcloud/modes/modes_summary.json
  <case>/depthanything3_pointcloud/consistency_summary.json
  <case>/depthanything3_pointcloud/render_summary.json

三个主指标口径：
  一致性      cv_frac_under_1pct  跨视角重投影 |Δz|/z < 1% 的样本占比，越高越好
  PSNR        psnr_common_mean    三档共同覆盖像素上的 PSNR，越高越好（公平口径）
  飞点         frac_beyond_5m_conf0  conf0 点云里离相机 5m 外的比例，越低越好

为什么 PSNR 用 common 而不是 own：own 只在本档自己覆盖的像素上算，覆盖少的档
反而容易得高分（少而准）。common 强制三档比同一批像素。

配对统计只在「该案例三档都有」时做，缺档（case5/6 无 sfm）自动退出该配对。

Env:
  DATA_ROOT   数据集根
  OUT_DIR     输出目录（默认 DATA_ROOT/depthanything3_pointcloud_batch_report）
"""
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_ROOT = "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2"
MODES = ("rgb", "capture", "sfm")
MODE_LABEL = {"rgb": "无位姿", "capture": "采集位姿", "sfm": "SfM 位姿"}
COL = {"rgb": "#1A3358", "capture": "#3C6795", "sfm": "#6E90B8"}


def dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def load_case(case: Path):
    """返回 {mode: {指标...}}；缺文件的案例返回 None 并给出原因。"""
    root = case / "depthanything3_pointcloud"
    paths = {"modes": root / "modes/modes_summary.json",
             "cons": root / "consistency_summary.json",
             "rend": root / "render_summary.json"}
    for k, p in paths.items():
        if not p.is_file():
            return None, f"缺 {k}: {p.name}"
    try:
        sm = json.load(open(paths["modes"], encoding="utf-8"))
        cs = json.load(open(paths["cons"], encoding="utf-8"))
        rs = json.load(open(paths["rend"], encoding="utf-8"))
    except Exception as exc:
        return None, f"解析失败: {exc}"

    views = rs.get("render_views") or []
    vkeys = [f"view_{j:02d}" for j in views]
    rows = {}
    for mode in MODES:
        if mode not in sm.get("per_mode", {}) or mode not in cs.get("per_mode", {}):
            continue
        p = sm["per_mode"][mode]
        c = cs["per_mode"][mode]
        cv = (cs.get("cross_view") or {}).get(mode) or {}
        fu = (cs.get("frame_unification") or {}).get(mode) or {}
        nb = p.get("neighbor_vs_gaussian") or {}

        pv = (rs.get("per_mode") or {}).get(mode) or {}
        def avg(key):
            vals = [pv[k][key] for k in vkeys if k in pv and pv[k].get(key) is not None]
            return float(np.mean(vals)) if vals else None

        rows[mode] = {
            "n_views": p.get("n_views"),
            # 一致性（本模式坐标，尺度无关）
            "cv_rel_median": cv.get("rel_median"),
            "cv_rel_p90": cv.get("rel_p90"),
            "cv_frac_under_1pct": cv.get("frac_under_1pct"),
            "cv_n_pairs": cv.get("n_pairs"),
            # 飞点与规模（已统一米制）
            "frac_beyond_5m_conf0": c.get("frac_beyond_5m_conf0"),
            "frac_beyond_5m_conf_pct": c.get("frac_beyond_5m_conf_pct"),
            "n_points_conf_pct": c.get("n_points_conf_pct"),
            "robust_size": c.get("robust_size"),
            "frac_in_ref_object_bbox": c.get("frac_in_ref_object_bbox"),
            "camera_baseline_mean_m": c.get("camera_baseline_mean_m"),
            # 渲染
            "psnr_own_mean": avg("psnr_own"),
            "psnr_common_mean": avg("psnr_common"),
            "psnr_center_mean": avg("psnr_center"),
            "psnr_self_mean": avg("psnr_self_only"),
            "coverage_mean": avg("coverage"),
            "coverage_common_mean": avg("coverage_common"),
            # 解释项：相机残差决定 PSNR 上限
            "cam_err_mean_m": fu.get("cam_err_mean") if "cam_err_mean" in fu else p["world"].get("camera_err_mean_m"),
            "cam_err_max_m": fu.get("cam_err_max") if "cam_err_max" in fu else p["world"].get("camera_err_max_m"),
            "sim3_scale": p["world"].get("sim3_scale"),
            "depth_scale_verified": (p.get("depth_scale_verification") or {}).get("verdict"),
            "neighbor_g2p_p50": (nb.get("gaussian_to_point") or {}).get("p50"),
            "neighbor_within_2cm": nb.get("frac_gaussian_within_2cm"),
            "infer_seconds": p.get("infer_seconds"),
        }

    # 数据性失效标记：该档点云落位不可信时不能参与排名，否则结论被个别案例带偏。
    # 判据用「相机对齐残差均值」而非 max：max 会被单个离群视角放大，把正常档也误杀
    # （实测 case3 sfm max=0.066m 但一致性 29%、PSNR 13.9dB 属正常，mean 仅 0.023m）。
    # 覆盖判据用「自身覆盖」而非「共同覆盖」：某档全空会把三档共同区拉成 0，
    # 那是该档的问题，不能反过来把同案例其它正常档也标成可疑。
    for mode, r in rows.items():
        why = []
        if r.get("cam_err_mean_m") is not None and r["cam_err_mean_m"] > 0.05:
            why.append(f"相机对齐残差均值 {r['cam_err_mean_m']:.3f}m>0.05")
        if r.get("coverage_mean") is not None and r["coverage_mean"] < 0.05:
            why.append(f"自身渲染覆盖仅 {r['coverage_mean']:.1%}")
        if r.get("cv_frac_under_1pct") is not None and r["cv_frac_under_1pct"] < 0.05:
            why.append(f"一致性<1% 占比仅 {r['cv_frac_under_1pct']:.1%}")
        r["suspect"] = bool(why)
        r["suspect_reason"] = "; ".join(why) if why else ""
    return rows, None


def paired_stats(per_case: dict, key: str, higher_better=True):
    """同案例内配对比较：返回每对的差值中位数、胜负次数、符号秩检验 p 值。

    suspect 档（相机对齐残差过大 / 无覆盖）不参与，避免数据性问题污染排序。
    """
    from scipy.stats import wilcoxon
    out = {}
    for i, a in enumerate(MODES):
        for b in MODES[i + 1:]:
            diffs, cases = [], []
            for case, rows in per_case.items():
                ra, rb = rows.get(a) or {}, rows.get(b) or {}
                if ra.get("suspect") or rb.get("suspect"):
                    continue
                va, vb = ra.get(key), rb.get(key)
                if va is None or vb is None:
                    continue
                diffs.append(float(va) - float(vb))
                cases.append(case)
            if len(diffs) < 5:
                continue
            d = np.asarray(diffs)
            a_win = int((d > 0).sum()) if higher_better else int((d < 0).sum())
            b_win = int((d < 0).sum()) if higher_better else int((d > 0).sum())
            tie = int((d == 0).sum())
            try:
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            except Exception:
                p = None
            out[f"{a}_vs_{b}"] = {
                "n_pairs": len(d), "median_diff_a_minus_b": round(float(np.median(d)), 5),
                "mean_diff": round(float(d.mean()), 5),
                "a_win": a_win, "b_win": b_win, "tie": tie,
                "wilcoxon_p": None if p is None else float(f"{p:.4g}"),
                "significant_at_0.05": (p is not None and p < 0.05),
                "per_case_diff": {c: round(float(x), 5) for c, x in zip(cases, d)},
            }
    return out


def agg(vals):
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "mean": round(float(v.mean()), 4),
            "median": round(float(np.median(v)), 4),
            "std": round(float(v.std(ddof=1)), 4) if v.size > 1 else 0.0,
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}


def main():
    root = Path(os.environ.get("DATA_ROOT", DEFAULT_ROOT))
    out_dir = Path(os.environ.get("OUT_DIR", str(root / "depthanything3_pointcloud_batch_report")))
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted((p for p in root.iterdir()
                    if p.is_dir() and p.name.startswith("case")
                    and p.name.endswith("_nopose_recentered")),
                   key=lambda p: int(p.name.replace("case", "").split("_")[0]))
    per_case, skipped = {}, {}
    for case in cases:
        rows, why = load_case(case)
        if rows is None:
            skipped[case.name] = why
            continue
        per_case[case.name] = rows
    print(f"📂 可汇总 {len(per_case)} 个案例" + (f"，跳过 {len(skipped)}" if skipped else ""))
    for k, v in skipped.items():
        print(f"   ⏭️ {k}: {v}")
    if not per_case:
        sys.exit("❌ 没有可汇总的案例")

    # ---------- CSV ----------
    cols = ["case", "mode", "modes_available", "n_views",
            "cv_frac_under_1pct", "cv_rel_median", "cv_rel_p90", "cv_n_pairs",
            "frac_beyond_5m_conf0", "frac_beyond_5m_conf_pct", "n_points_conf_pct",
            "frac_in_ref_object_bbox", "camera_baseline_mean_m",
            "psnr_own_mean", "psnr_common_mean", "psnr_center_mean", "psnr_self_mean",
            "coverage_mean", "coverage_common_mean",
            "cam_err_mean_m", "cam_err_max_m", "sim3_scale",
            "neighbor_g2p_p50", "neighbor_within_2cm", "infer_seconds",
            "suspect", "suspect_reason"]
    csv_path = out_dir / "batch_pointcloud_metrics.csv"
    # utf-8-sig：带 BOM 才能让 Excel/WPS 直接双击时中文表头不乱码；pandas 也认
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for case, rows in per_case.items():
            avail = "+".join(m for m in MODES if m in rows)
            for mode in MODES:
                if mode not in rows:
                    continue
                r = rows[mode]
                line = [case, mode, avail] + [
                    (json.dumps(r[c], ensure_ascii=False) if isinstance(r.get(c), list)
                     else ("" if r.get(c) is None else r.get(c)))
                    for c in cols[3:]]
                w.writerow(line)
    print(f"✅ CSV: {csv_path}")

    # ---------- 聚合与配对 ----------
    metrics = {
        "cv_frac_under_1pct": True, "cv_rel_median": False, "cv_rel_p90": False,
        "psnr_common_mean": True, "psnr_own_mean": True, "psnr_center_mean": True,
        "frac_beyond_5m_conf0": False, "coverage_mean": True,
        "cam_err_mean_m": False,
    }
    summary = {
        "root": str(root), "n_cases": len(per_case), "skipped": skipped,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metric_note": {
            "cv_frac_under_1pct": "跨视角重投影 |Δz|/z<1% 占比，越高越好；尺度无关",
            "psnr_common_mean": "三档共同覆盖像素上的 PSNR 均值，越高越好",
            "psnr_own_mean": "各档自身覆盖区 PSNR 均值；覆盖少的档会占便宜",
            "frac_beyond_5m_conf0": "conf0 点云离相机 5m 外比例，越低越好（已统一米制）",
            "cam_err_mean_m": "该档相机对齐到 stage1 米制的平均残差，PSNR 的上限解释项",
        },
        "per_mode": {}, "n_modes_available": {}, "paired": {},
    }
    suspects = [{"case": c, "mode": m, "reason": rows[m]["suspect_reason"]}
                for c, rows in per_case.items() for m in MODES
                if m in rows and rows[m].get("suspect")]
    summary["suspects"] = suspects
    for s_ in suspects:
        print(f"   ⚠️ 可疑档 {s_['case']}/{s_['mode']}: {s_['reason']}（不参与排名）")
    for mode in MODES:
        avail = [c for c, rows in per_case.items()
                 if mode in rows and not rows[mode].get("suspect")]
        summary["n_modes_available"][mode] = len(avail)
        summary["per_mode"][mode] = {
            k: agg([per_case[c][mode].get(k) for c in avail]) for k in metrics}
    for k in metrics:
        summary["paired"][k] = paired_stats(per_case, k, metrics[k])

    # 指标内排名胜出次数（只在三档齐全的案例里比）
    full = [c for c, rows in per_case.items()
            if all(m in rows and not rows[m].get("suspect") for m in MODES)]
    wins = {k: {m: 0 for m in MODES} for k in metrics}
    for c in full:
        for k, hb in metrics.items():
            vals = {m: per_case[c][m].get(k) for m in MODES}
            if any(v is None for v in vals.values()):
                continue
            best = (max if hb else min)(vals.values())
            for m, v in vals.items():
                if v == best:
                    wins[k][m] += 1
    summary["win_counts_on_full_cases"] = {"n_cases": len(full), **wins}
    summary["cases_used_for_pairing"] = full

    # 两指标排序不一致的案例（一致性排名 ≠ PSNR 排名）
    conflict = []
    for c in full:
        cv_rank = sorted(MODES, key=lambda m: -(per_case[c][m].get("cv_frac_under_1pct") or -1))
        ps_rank = sorted(MODES, key=lambda m: -(per_case[c][m].get("psnr_common_mean") or -1))
        if cv_rank[0] != ps_rank[0]:
            conflict.append({"case": c, "consistency_best": cv_rank[0],
                             "psnr_best": ps_rank[0],
                             "cv": {m: per_case[c][m].get("cv_frac_under_1pct") for m in MODES},
                             "psnr_common": {m: per_case[c][m].get("psnr_common_mean")
                                             for m in MODES}})
    summary["conflict_cases"] = conflict
    dump_json(out_dir / "batch_pointcloud_summary.json", summary)
    print(f"✅ 汇总: {out_dir / 'batch_pointcloud_summary.json'}")

    # ---------- 控制台要点 ----------
    print("\n=== 三模式总体（均值） ===")
    hdr = f"{'指标':24s}" + "".join(f"{MODE_LABEL[m]:>12s}" for m in MODES)
    print(hdr)
    for k in ("cv_frac_under_1pct", "psnr_common_mean", "psnr_own_mean",
              "frac_beyond_5m_conf0", "cam_err_mean_m"):
        line = f"{k:24s}"
        for m in MODES:
            v = (summary["per_mode"][m].get(k) or {}).get("mean")
            line += f"{'-':>12s}" if v is None else f"{v:>12.4f}"
        print(line)
    print(f"\n三档齐全案例 {len(full)} 个；一致性≠PSNR 排名冲突 {len(conflict)} 个")

    make_figures(per_case, summary, out_dir, full)


def make_figures(per_case, summary, out_dir, full):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    for fp in ("/home/velvet/.local/share/fonts/msyh.ttc",
               "/usr/share/fonts/truetype/msttcorefonts/msyh.ttc",
               "/mnt/c/Windows/Fonts/msyh.ttc"):
        if Path(fp).is_file():
            try:
                fm.fontManager.addfont(fp)
                break
            except Exception:
                pass
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc", "text.color": "#222222", "axes.labelcolor": "#333333",
        "xtick.color": "#555555", "ytick.color": "#555555",
        "font.size": 12, "savefig.dpi": 200,
    })

    # f10：三指标 × 三模式的箱线图（逐案例一个点）
    specs = [("cv_frac_under_1pct", "一致性：|Δz|/z<1% 占比\n（越高越好）", True),
             ("psnr_common_mean", "共同区 PSNR（dB）\n（越高越好）", True),
             ("frac_beyond_5m_conf0", "5m 外飞点率\n（越低越好）", False)]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6))
    for ax, (key, title, hb) in zip(axes, specs):
        data, labels = [], []
        for m in MODES:
            v = [per_case[c][m][key] for c in per_case
                 if m in per_case[c] and not per_case[c][m].get("suspect")
                 and per_case[c][m].get(key) is not None]
            data.append(v)
            labels.append(f"{MODE_LABEL[m]}\nn={len(v)}")
        box_kw = dict(widths=0.55, patch_artist=True,
                      medianprops=dict(color="#222222", lw=1.4),
                      flierprops=dict(marker="o", ms=3, alpha=0.5))
        try:  # matplotlib>=3.9 把 labels 改名 tick_labels，旧版不认
            bp = ax.boxplot(data, tick_labels=labels, **box_kw)
        except TypeError:
            bp = ax.boxplot(data, labels=labels, **box_kw)
        for patch, m in zip(bp["boxes"], MODES):
            patch.set_facecolor(COL[m])
            patch.set_alpha(0.55)
            patch.set_edgecolor(COL[m])
            patch.set_linewidth(1.4)
        rng = np.random.default_rng(0)
        for i, v in enumerate(data, 1):
            ax.scatter(i + rng.normal(0, 0.045, len(v)), v, s=8, color=COL[MODES[i - 1]],
                       alpha=0.6, linewidths=0, zorder=3)
        ax.set_title(title, fontsize=12.5)
        ax.grid(True, axis="y", color="#eeeeee", linewidth=0.6)
    fig.suptitle(f"海思数据集 {len(per_case)} 例：DA3 点云三模式几何与渲染指标分布",
                 fontsize=13.5, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "f10_metrics_box.png")
    plt.close(fig)

    # f11：逐案例 PSNR 折线（按 capture 的 PSNR 排序，看模式差异是否稳定）
    order = sorted(full, key=lambda c: -(per_case[c]["capture"].get("psnr_common_mean") or 0))
    fig, ax = plt.subplots(figsize=(13.4, 4.8))
    x = np.arange(len(order))
    for m in MODES:
        y = [per_case[c][m].get("psnr_common_mean") for c in order]
        ax.plot(x, y, "-o", ms=3.4, lw=1.5, color=COL[m], label=MODE_LABEL[m])
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_nopose_recentered", "") for c in order],
                       rotation=60, ha="right", fontsize=9)
    ax.set_ylabel("共同区 PSNR（dB）", fontsize=12)
    ax.set_title("逐案例共同区 PSNR（左高右低按采集位姿排序）：三档差距是否稳定", fontsize=13)
    ax.grid(True, color="#eeeeee", linewidth=0.6)
    ax.legend(frameon=False, ncol=3, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "f11_psnr_per_case.png")
    plt.close(fig)

    # f12：一致性 vs PSNR 散点（看两指标是否一致）
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    for m in MODES:
        xs = [per_case[c][m]["cv_frac_under_1pct"] for c in full
              if per_case[c][m].get("cv_frac_under_1pct") is not None
              and per_case[c][m].get("psnr_common_mean") is not None]
        ys = [per_case[c][m]["psnr_common_mean"] for c in full
              if per_case[c][m].get("cv_frac_under_1pct") is not None
              and per_case[c][m].get("psnr_common_mean") is not None]
        ax.scatter(xs, ys, s=22, color=COL[m], alpha=0.6, linewidths=0,
                   label=MODE_LABEL[m])
    ax.set_xlabel("一致性：|Δz|/z<1% 占比", fontsize=12)
    ax.set_ylabel("共同区 PSNR（dB）", fontsize=12)
    ax.set_title("一致性与回投 PSNR 不是同一件事", fontsize=13)
    ax.grid(True, color="#eeeeee", linewidth=0.6)
    ax.legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "f12_consistency_vs_psnr.png")
    plt.close(fig)

    # f13：配对差直方图（capture 相对其它两档）
    pairs = [("capture", "rgb"), ("capture", "sfm")]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
    for ax, (a, b) in zip(axes, pairs):
        d = [(per_case[c][a]["psnr_common_mean"] - per_case[c][b]["psnr_common_mean"])
             for c in full
             if per_case[c][a].get("psnr_common_mean") is not None
             and per_case[c][b].get("psnr_common_mean") is not None]
        ax.hist(d, bins=max(6, min(14, len(d) // 2)), color=COL[a], alpha=0.75)
        ax.axvline(0, color="#c0392b", lw=1.3, ls="--")
        ax.axvline(float(np.median(d)), color="#222222", lw=1.5)
        ax.set_title(f"{MODE_LABEL[a]} − {MODE_LABEL[b]}（PSNR dB）\n"
                     f"中位 {np.median(d):+.2f} dB，"
                     f"{int((np.asarray(d) > 0).sum())}/{len(d)} 例为正", fontsize=12)
        ax.set_xlabel("差值（>0 表示左者更好）", fontsize=11)
        ax.set_ylabel("案例数", fontsize=11)
        ax.grid(True, axis="y", color="#eeeeee", linewidth=0.6)
    fig.suptitle("配对差分布：同案例内比较，抵掉案例难度差异", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "f13_paired_diff.png")
    plt.close(fig)
    print(f"🖼️ 图: {out_dir}/f1*.png")


if __name__ == "__main__":
    main()

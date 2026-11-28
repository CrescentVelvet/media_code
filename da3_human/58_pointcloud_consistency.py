#!/usr/bin/env python3
"""三模式 DA3 点云的几何对照：跨视角一致性、飞点率、统一坐标后的形状/覆盖。

口径要点（缺一不可）：
  1. 跨视角一致性在本模式自己的坐标下算——投影只用同一套 depth/K/w2c，与尺度无关，
     不需要也不能引入 Sim(3)；
  2. 飞点率、包围盒、覆盖必须先把三档统一到 stage1 米制世界再算。SfM 是任意尺度，
     直接按"米"统计会把单位差异当成几何缺陷（本轮实测 SfM 单位≈0.084 m，差 11.9 倍）；
  3. conf 阈值逐视角取百分位（官方默认 p40），避免 conf 分布差异造成假差异；
  4. 一致性报中位数与 p90，遮挡天然抬高尾部，不当成误差。

Env:
  CASE, OUT_DIR(默认 CASE/depthanything3_pointcloud), MODES=rgb,capture,sfm
  CONF_PCT=40, SUB=2（像素步长）, SAMPLE=300000（跨模式最近邻采样数）
  FIG_DIR 默认 OUT_DIR/figures_three_modes
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_CASE = "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered"
MODE_LABEL = {"rgb": "无位姿", "capture": "采集位姿", "sfm": "SfM 位姿"}


def dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def as44_batch(ext):
    ext = np.asarray(ext, dtype=np.float64)
    if ext.ndim != 3:
        raise ValueError(f"extrinsics 形状非法: {ext.shape}")
    if ext.shape[1:] == (4, 4):
        return ext
    h = np.tile(np.eye(4, dtype=np.float64), (len(ext), 1, 1))
    h[:, :3, :4] = ext
    return h


def unproject_view(depth, conf, K, w2c, conf_thr, sub):
    """单视角反投影；conf_thr 为该视角的绝对阈值（None 表示不做 conf 过滤）。"""
    h, w = depth.shape
    d = depth.reshape(-1)
    valid = np.isfinite(d) & (d > 0)
    if conf_thr is not None and conf is not None:
        valid &= conf.reshape(-1) >= conf_thr
    vidx = np.flatnonzero(valid)
    if vidx.size == 0:
        return None
    uu, vv = vidx % w, vidx // w
    keep = (uu % sub == 0) & (vv % sub == 0)
    vidx = vidx[keep]
    if vidx.size == 0:
        return None
    uu = (vidx % w).astype(np.float64)
    vv = (vidx // w).astype(np.float64)
    z = d[vidx].astype(np.float64)
    k_inv = np.linalg.inv(np.asarray(K, dtype=np.float64))
    rays = k_inv @ np.stack([uu, vv, np.ones_like(uu)])
    xc = rays * z[None, :]
    c2w = np.linalg.inv(as44_batch(w2c[None])[0])
    xw = (c2w @ np.vstack([xc, np.ones((1, xc.shape[1]))]))[:3].T
    return xw


def build_cloud(D, thr_list, sub):
    """thr_list 为逐视角阈值数组或 None(全量)。返回 (N,3) float32 与逐视角点数。"""
    pts, counts = [], []
    for i in range(len(D["depth"])):
        v = unproject_view(D["depth"][i], D["conf"][i], D["K"][i], D["w2c"][i],
                           None if thr_list is None else thr_list[i], sub)
        if v is None:
            counts.append(0)
            continue
        pts.append(v.astype(np.float32))
        counts.append(len(v))
    return (np.vstack(pts) if pts else np.zeros((0, 3), np.float32)), counts


def cross_view_stats(D, thr_list, sub):
    """把 view i 的点投到 view j 的深度图上，量 |Δz|/z。"""
    n = len(D["depth"])
    views = []
    for i in range(n):
        views.append(unproject_view(D["depth"][i], D["conf"][i], D["K"][i], D["w2c"][i],
                                    thr_list[i], sub))
    H, W = D["depth"].shape[1:]
    pairs, allrel = [], []
    for i in range(n):
        if views[i] is None:
            continue
        xyz = np.hstack([views[i], np.ones((len(views[i]), 1))])
        for j in range(n):
            if i == j:
                continue
            w2c_j = as44_batch(D["w2c"][j:j + 1])[0]
            K_j = np.asarray(D["K"][j], dtype=np.float64)
            xc = (w2c_j @ xyz.T)[:3].T
            z = xc[:, 2]
            m = z > 0.05
            if not np.any(m):
                continue
            xc, z = xc[m], z[m]
            u = K_j[0, 0] * xc[:, 0] / z + K_j[0, 2]
            v = K_j[1, 1] * xc[:, 1] / z + K_j[1, 2]
            ok = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
            if not np.any(ok):
                continue
            ui, vj = np.round(u[ok]).astype(int), np.round(v[ok]).astype(int)
            zt = np.asarray(D["depth"][j][vj, ui], dtype=np.float64)
            zz = z[ok]
            good = np.isfinite(zt) & (zt > 0)
            if not np.any(good):
                continue
            rel = np.abs(zz[good] - zt[good]) / zt[good]
            allrel.append(rel)
            pairs.append({"from": i, "to": j, "n": int(rel.size),
                          "rel_median": round(float(np.median(rel)), 4),
                          "rel_p90": round(float(np.percentile(rel, 90)), 4),
                          "frac_under_1pct": round(float((rel < 0.01).mean()), 4)})
    pooled = np.concatenate(allrel) if allrel else np.zeros(0)
    return {
        "n_pairs": len(pairs), "n_projected_samples": int(pooled.size),
        "rel_median": round(float(np.median(pooled)), 4) if pooled.size else None,
        "rel_p90": round(float(np.percentile(pooled, 90)), 4) if pooled.size else None,
        "frac_under_1pct": round(float((pooled < 0.01).mean()), 4) if pooled.size else None,
        "frac_under_5pct": round(float((pooled < 0.05).mean()), 4) if pooled.size else None,
        "pairs": pairs,
    }


def main():
    case = Path(os.environ.get("CASE", DEFAULT_CASE))
    modes = [m.strip() for m in os.environ.get("MODES", "rgb,capture,sfm").split(",") if m.strip()]
    out_root = Path(os.environ.get("OUT_DIR", str(case / "depthanything3_pointcloud")))
    in_root = out_root / "modes"
    conf_pct = float(os.environ.get("CONF_PCT", "40"))
    sub = int(os.environ.get("SUB", "2"))
    sample = int(os.environ.get("SAMPLE", "300000"))
    fig_dir = Path(os.environ.get("FIG_DIR", str(out_root / "figures_three_modes")))
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = {}
    for mode in modes:
        npz = in_root / mode / "da3_depth.npz"
        if not npz.is_file():
            sys.exit(f"❌ 缺 {npz}，先跑 55 号 MODES={mode}")
        z = np.load(npz)
        conf = z["conf"].astype(np.float32)
        data[mode] = {
            "depth": z["depth"].astype(np.float32), "conf": conf,
            "K": z["intrinsics"].astype(np.float64), "w2c": as44_batch(z["extrinsics"]),
            "names": [str(x) for x in z["image_names"]],
            "thr": np.array([np.percentile(conf[i], conf_pct) for i in range(len(conf))]),
            "ext_in": (as44_batch(z["camera_input_extrinsics"])
                       if z["camera_input_extrinsics"].size else None),
            "ext_target": (as44_batch(z["camera_target_extrinsics"])
                           if z["camera_target_extrinsics"].size else None),
            # 55 号保存的 depth/extrinsics 是原生量，rgb 落 stage1 靠这组 sim3
            "sim3": (z["sim3_rotation"].astype(np.float64),
                     z["sim3_translation"].astype(np.float64),
                     float(z["sim3_scale"])),
        }
        print(f"📂 {mode}: depth {data[mode]['depth'].shape} "
              f"conf p{conf_pct:g} 逐视角阈值均值={data[mode]['thr'].mean():.4f}", flush=True)

    # ---------- 1. 跨视角一致性（本模式坐标，尺度无关） ----------
    cv = {}
    for mode in modes:
        print(f"\n🔍 {mode}: 跨视角一致性（逐视角 conf p{conf_pct:g}，像素步长 {sub}）", flush=True)
        cvs = cross_view_stats(data[mode], data[mode]["thr"], sub)
        cv[mode] = cvs
        print(f"   |Δz|/z 中位={cvs['rel_median']:.4f} p90={cvs['rel_p90']:.4f} "
              f"<1%={cvs['frac_under_1pct']:.1%} | 投影样本={cvs['n_projected_samples']:,} "
              f"| 视角对={cvs['n_pairs']}", flush=True)

    # ---------- 2. 统一到 stage1 米制 ----------
    from depth_anything_3.utils.pose_align import align_poses_umeyama
    ref_mode = "capture" if "capture" in modes else modes[0]
    ref = data[ref_mode]
    ref_ext = ref["ext_target"] if ref["ext_target"] is not None else ref["ext_in"]
    idx_ref = {n: i for i, n in enumerate(ref["names"])}
    unify = {}
    for mode in modes:
        D = data[mode]
        if D["ext_in"] is None:  # rgb：用 55 号存的事后 Sim(3)，npz 里是原生量
            R, t, sc = D["sim3"]
            unify[mode] = {"T": (R, t, sc),
                           "how": "事后 Umeyama Sim(3)（55 号内完成，参数取自 da3_depth.npz）",
                           "scale": float(sc)}
            print(f"\n🧭 {mode} → stage1: scale={sc:.6f}（事后 Sim(3)，坐标平移 {np.round(t, 3)}）",
                  flush=True)
            continue
        idx = [idx_ref[n] for n in D["names"]]
        R, t, s = align_poses_umeyama(ref_ext[idx], D["ext_in"],
                                      ransac=len(D["names"]) >= 10, random_state=42)
        c = np.linalg.inv(D["ext_in"])[:, :3, 3]
        c_ref = np.linalg.inv(ref_ext[idx])[:, :3, 3]
        err = np.linalg.norm(s * (c @ R.T) + t - c_ref, axis=1)
        unify[mode] = {"T": (R, t, s), "how": "相机刚体 Sim(3)：本模式世界 → stage1 米制",
                       "scale": float(s), "cam_err_mean": round(float(err.mean()), 5),
                       "cam_err_max": round(float(err.max()), 5),
                       "rotation": R.tolist(), "translation": t.tolist()}
        print(f"\n🧭 {mode} → stage1: scale={s:.6f} 相机误差 mean={err.mean():.4f} "
              f"max={err.max():.4f} m", flush=True)

    # ---------- 3. 统一世界里的点云与指标 ----------
    clouds, results = {}, {}
    for mode in modes:
        D = data[mode]
        R, t, s = unify[mode]["T"]
        P40, counts = build_cloud(D, D["thr"], sub)
        P0, _ = build_cloud(D, None, sub)
        P40u = (s * (P40.astype(np.float64) @ R.T) + t)
        P0u = (s * (P0.astype(np.float64) @ R.T) + t)
        clouds[mode] = {"p40": P40u, "p0": P0u}
        cams = s * (np.linalg.inv(D["w2c"])[:, :3, 3] @ R.T) + t
        cc = cams.mean(0)
        dist = np.linalg.norm(P0u - cc, axis=1)
        dist40 = np.linalg.norm(P40u - cc, axis=1)
        results[mode] = {
            "n_points_conf_pct": int(len(P40u)),
            "n_points_conf0": int(len(P0u)),
            "per_view_points_conf_pct": counts,
            "camera_baseline_mean_m": round(float(np.linalg.norm(cams - cc, axis=1).mean()), 4),
            "camera_center_spread_m": cc.round(3).tolist(),
            "depth_median_native": round(float(np.median(D["depth"])), 4),
            "depth_median_metric": round(float(np.median(D["depth"]) * s), 4),
            "dist_to_cam_mean_conf0": {f"p{q}": round(float(np.percentile(dist, q)), 3)
                                       for q in (50, 90, 99)},
            "dist_to_cam_mean_conf_pct": {f"p{q}": round(float(np.percentile(dist40, q)), 3)
                                          for q in (50, 90, 99)},
            "frac_beyond_5m_conf0": round(float((dist > 5).mean()), 4),
            "frac_beyond_5m_conf_pct": round(float((dist40 > 5).mean()), 4),
            "frac_beyond_10m_conf0": round(float((dist > 10).mean()), 4),
            "bbox_min": P40u.min(0).round(3).tolist(),
            "bbox_max": P40u.max(0).round(3).tolist(),
            "bbox_size": (P40u.max(0) - P40u.min(0)).round(3).tolist(),
            "robust_lo": np.percentile(P40u, 2, axis=0).round(3).tolist(),
            "robust_hi": np.percentile(P40u, 98, axis=0).round(3).tolist(),
            "robust_size": (np.percentile(P40u, 98, axis=0)
                            - np.percentile(P40u, 2, axis=0)).round(3).tolist(),
        }
        print(f"📦 {mode}: conf p{conf_pct:g} {len(P40u):,} 点 | bbox 尺寸="
              f"{results[mode]['robust_size']} (p2-p98) | >5m(conf0)={results[mode]['frac_beyond_5m_conf0']:.1%} "
              f"| 相机基线={results[mode]['camera_baseline_mean_m']:.3f}m", flush=True)

    # 物体区以 capture 的 conf p40 的 2–98 分位包围盒为准，三档共用同一裁剪
    Dref = data[ref_mode]
    thr80 = np.array([np.percentile(Dref["conf"][i], 80) for i in range(len(Dref["conf"]))])
    refP80, _ = build_cloud(Dref, thr80, sub)
    Rs, ts_, ss = unify[ref_mode]["T"]
    refP80 = ss * (refP80.astype(np.float64) @ Rs.T) + ts_
    # 物体区 = 参考档 p80 点云的 2–98 分位框：更贴近主体，避免背景把框撑大
    obj_lo, obj_hi = np.percentile(refP80, 2, axis=0), np.percentile(refP80, 98, axis=0)
    for mode in modes:
        P = clouds[mode]["p40"]
        inside = np.all((P >= obj_lo) & (P <= obj_hi), axis=1)
        results[mode]["ref_object_bbox_min"] = obj_lo.round(3).tolist()
        results[mode]["ref_object_bbox_max"] = obj_hi.round(3).tolist()
        results[mode]["n_in_ref_object_bbox"] = int(inside.sum())
        results[mode]["frac_in_ref_object_bbox"] = round(float(inside.mean()), 4)
        print(f"🎯 {mode}: 物体区内 {inside.sum():,} 点（该档 {inside.mean():.1%}）", flush=True)

    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    nn = {}
    for a, b in [(modes[i], modes[j]) for i in range(len(modes)) for j in range(len(modes)) if i < j]:
        A, B = clouds[a]["p40"], clouds[b]["p40"]
        As = A[rng.choice(len(A), min(sample, len(A)), replace=False)]
        Bs = B[rng.choice(len(B), min(sample, len(B)), replace=False)]
        d_ab, _ = cKDTree(Bs).query(As, k=1, workers=-1)
        d_ba, _ = cKDTree(As).query(Bs, k=1, workers=-1)
        nn[f"{a}->{b}"] = {f"p{q}": round(float(np.percentile(d_ab, q)), 4) for q in (10, 50, 90)}
        nn[f"{b}->{a}"] = {f"p{q}": round(float(np.percentile(d_ba, q)), 4) for q in (10, 50, 90)}
        print(f"↔️ {a}↔{b}: {a}→{b} p50={nn[f'{a}->{b}']['p50']}m | "
              f"{b}→{a} p50={nn[f'{b}->{a}']['p50']}m", flush=True)

    summary = {
        "case": case.name, "modes": modes, "conf_percentile_per_view": conf_pct,
        "pixel_stride": sub, "reference_mode_for_object_bbox": ref_mode,
        "cross_view": cv,
        "frame_unification": {m: {k: v for k, v in u.items() if k != "T"}
                              for m, u in unify.items()},
        "per_mode": results,
        "cross_mode_nn": nn,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "跨视角一致性为几何自洽指标，非真值精度；遮挡抬高 p90，仅作相对比较；"
                 "飞点率/包围盒已统一到 stage1 米制",
    }
    dump_json(out_root / "consistency_summary.json", summary)
    make_figures(modes, clouds, results, cv, summary, fig_dir)
    print(f"\n🎉 完成: {out_root / 'consistency_summary.json'}", flush=True)


def make_figures(modes, clouds, results, cv, summary, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    # WSL 里雅黑不在 matplotlib 索引里，需显式注册；否则中文标签全部渲染成方框
    for _fp in ("/home/velvet/.local/share/fonts/msyh.ttc",
                "/usr/share/fonts/truetype/msttcorefonts/msyh.ttc",
                "/mnt/c/Windows/Fonts/msyh.ttc"):
        if Path(_fp).is_file():
            try:
                fm.fontManager.addfont(_fp)
                break
            except Exception:
                pass
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc", "text.color": "#222222",
        "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555",
        "font.size": 13, "savefig.dpi": 200,
    })
    COL = {"rgb": "#1A3358", "capture": "#3C6795", "sfm": "#6E90B8"}
    rng = np.random.default_rng(1)

    # f01：3 列（模式）× 2 行（正视 / 侧视），统一米制世界；宽高比贴 16:9
    views = [("正视（X-Y）", 0, 1), ("侧视（Z-Y）", 2, 1)]
    fig, axes = plt.subplots(len(views), len(modes), figsize=(10.8, 7.2))
    if len(modes) == 1:
        axes = axes[:, None]
    for r, (vtitle, a1, a2) in enumerate(views):
        for c, mode in enumerate(modes):
            P = clouds[mode]["p40"]
            S = P[rng.choice(len(P), min(200_000, len(P)), replace=False)]
            ax = axes[r][c]
            ax.scatter(S[:, a1], S[:, a2], s=0.4, c=COL[mode], alpha=0.42, linewidths=0)
            ax.set_aspect("equal")
            ax.grid(True, color="#eeeeee", linewidth=0.6)
            if r == 0:
                ax.set_title(f"{MODE_LABEL.get(mode, mode)}", fontsize=16, pad=10)
            if c == 0:
                ax.set_ylabel(vtitle, fontsize=14)
    fig.suptitle("DA3 深度点云 · 三种相机输入（统一到 stage1 米制，逐视角 conf p40）",
                 fontsize=15, y=0.995)
    fig.tight_layout(rect=[0.01, 0, 0.99, 0.945])
    fig.savefig(fig_dir / "f01_three_modes_views.png")
    plt.close(fig)

    # f02：指标三联
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6))
    x = np.arange(len(modes))
    labels = [MODE_LABEL.get(m, m) for m in modes]
    med = [cv[m]["rel_median"] * 100 for m in modes]
    p90 = [cv[m]["rel_p90"] * 100 for m in modes]
    ax = axes[0]
    good = [cv[m]["frac_under_1pct"] * 100 for m in modes]
    ax.bar(x, good, 0.5, color=[COL[m] for m in modes])
    for xi, (v, md) in enumerate(zip(good, med)):
        ax.text(xi, v + 1.5, f"{v:.1f}%", ha="center", fontsize=11)
        ax.text(xi, v * 0.5, f"p50 {md:.2f}%", ha="center", fontsize=9, color="white")
    ax.set_ylim(0, 100)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("误差 |Δz|/z < 1% 的投影占比（%）")
    ax.set_title("跨视角深度一致性（越高越好）", fontsize=13)
    ax.grid(True, axis="y", color="#eeeeee")

    ax = axes[1]
    fr0 = [results[m]["frac_beyond_5m_conf0"] * 100 for m in modes]
    fr4 = [results[m]["frac_beyond_5m_conf_pct"] * 100 for m in modes]
    ax.bar(x - 0.19, fr0, 0.36, color=[COL[m] for m in modes], label="全部点")
    ax.bar(x + 0.19, fr4, 0.36, color=[COL[m] for m in modes], alpha=0.45,
           label=f"conf p{summary['conf_percentile_per_view']:g}")
    top = max(max(fr0), max(fr4), 1.0)
    for xi, (a, b) in enumerate(zip(fr0, fr4)):
        ax.text(xi - 0.19, a + top * 0.02, f"{a:.1f}", ha="center", fontsize=9)
        ax.text(xi + 0.19, b + top * 0.02, f"{b:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("离相机中心超过 5 m 的点（%）")
    ax.set_title("飞点 / 外推点占比（米制世界）", fontsize=13)
    ax.legend(frameon=False); ax.grid(True, axis="y", color="#eeeeee")

    ax = axes[2]
    sizes = [np.asarray(results[m]["robust_size"]) for m in modes]
    w = 0.25
    for k, name in enumerate(("X", "Y", "Z")):
        ax.bar(x + (k - 1) * w, [s[k] for s in sizes], w, label=name,
               color=("#1A3358", "#3C6795", "#6E90B8")[k])
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("包围盒边长（m）")
    ax.set_title("场景范围 p2–p98（米制）", fontsize=13)
    ax.legend(frameon=False, ncol=3); ax.grid(True, axis="y", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(fig_dir / "f02_metrics.png")
    plt.close(fig)

    # f03：物体区正视放大（同一裁剪框）
    ref = summary["reference_mode_for_object_bbox"]
    lo = np.asarray(summary["per_mode"][ref]["ref_object_bbox_min"])
    hi = np.asarray(summary["per_mode"][ref]["ref_object_bbox_max"])
    pad = 0.05
    fig, axes = plt.subplots(1, len(modes), figsize=(4.8 * len(modes), 5.4))
    if len(modes) == 1:
        axes = [axes]
    grow = 0.35
    lo, hi = lo - pad * grow, hi + pad * grow
    lo[0] -= 0.10; hi[0] += 0.10; lo[1] -= 0.10; hi[1] += 0.10
    for ax, mode in zip(axes, modes):
        P = clouds[mode]["p40"]
        m = np.all((P >= lo) & (P <= hi), axis=1)
        S = P[m]
        if len(S) > 400_000:
            S = S[rng.choice(len(S), 400_000, replace=False)]
        # 按朝向相机的深度着色：同一颜色意味着同一深度壳层，形状和撕裂都能看出来
        zc = S[:, 2]
        ax.scatter(S[:, 0], S[:, 1], s=0.10, c=zc, cmap="Blues", alpha=0.55, linewidths=0)
        ax.set_aspect("equal")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.grid(True, color="#eeeeee", linewidth=0.6)
        ax.set_title(f"{MODE_LABEL.get(mode, mode)}   {int(m.sum()):,} pts", fontsize=12)
    fig.suptitle("Object region, front view (X-Y), identical metric crop — colour = depth along Z", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "f03_object_crop.png")
    plt.close(fig)
    print(f"🖼️ 图输出: {fig_dir}", flush=True)


if __name__ == "__main__":
    main()

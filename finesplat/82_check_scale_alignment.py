#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""82_check_scale_alignment.py — E6 §3.3 尺度验收 + 视差审计（转换后第 2 步）。

输入：81 号产物（<out>/jsons + <out>/split_report.csv）。
验收口径：
  - 尺度（§3.3）：运行时 `translation_scale = 1/(scene_scale × max|t|)`（2Xplat
    dataset_utils.py:140，scene_scale=1）。归一化 GT 深度 = 原始深度 × scale_f。
    **主判据（2026-12-17 黄区实测后改）：d_n<1 的有效像素占比**（d_n=深度×scale_f；
    d_n<1 ⇒ logit<−6.2 ⇒ σ′<中段的 1/100，深度 loss 学得慢）。≥0.9 FAIL / ≥0.5 WARN。
    旧判据 norm_p5>0.2 / norm_p95<100 降为参考打印。窗口模拟：按训练采样口径
    （帧距 [window_min, window_max] 连续窗口、input 10 帧均匀取样）逐窗口算 scale_f。
  - 视差（DEPTH_EXPERIMENT §3.2 同款思路，判定 RGB 稀释风险）：Hypersim 世界系
    各场景任意朝向，全局 yaw 无定义——改用**位置极差**（max 两两距离）+
    **forward 向量视角极差**（max 两两夹角，OpenCV z 轴=forward）。
  - 深度抽查：每轨迹抽 2 帧 npy，valid 占比>0 且 p50 与 81 报告容差比对。
判定：FAIL（某轨迹 d_n<1 占比 ≥0.9）/ WARN（≥0.5、p95 顶部饱和或抽查异常）/ PASS。
exit code：FAIL 时 1，否则 0（与 84 号一致）。

用法：
  python finesplat/82_check_scale_alignment.py --out ~/w00950754/dataset/Hypersim_e6_converted \
      [--windows 30] [--seed 777]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MIN_DIST, MAX_DIST = 40, 75   # 训练窗口（10 input 视角档，dynamic_dataset.py:32）
N_INPUT = 10                  # E3/E6 输入视角数
P5_MIN, P95_MAX = 0.2, 100.0  # §3.3 验收判据
MARGIN = 1.2                  # WARN 余量带


def _git_head():
    try:
        return subprocess.run(
            ["git", "-C", SCRIPT_DIR, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        return ""


def log(msg):
    print(msg, flush=True)


def load_report(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[(row["scene"], row["cam"])] = row
    return rows


def _pairwise_max(P, metric):
    """子采样点集的最大两两度量（distance 或 angle）。"""
    if metric == "dist":
        d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
        return float(d.max())
    # angle（度）：P 已归一化的方向向量
    sim = np.clip(P @ P.T, -1.0, 1.0)
    ang = np.degrees(np.arccos(sim))
    return float(ang.max())


def check_track(json_path, rep_row, rng, n_windows):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    frames = data["frames"]
    w2c = np.array([fr["w2c"] for fr in frames], dtype=np.float64)
    c2w = np.linalg.inv(w2c)                      # (N,4,4)
    C = c2w[:, :3, 3]                             # 位置（已含 S1 质心平移）
    fwd = c2w[:, :3, 2]                           # OpenCV z 轴 = forward
    fwd = fwd / np.linalg.norm(fwd, axis=1, keepdims=True)
    N = len(frames)

    # ⚠️ 与加载器同口径（dataset_utils.py:140）：`input_c2ws[:, :3, 3].abs().max()` 是
    #    **分量绝对值最大**，不是 L2 范数最大（两者最大差 √3 倍）。2026-12-17 审查修正。
    max_abs_t_full = float(np.abs(C - C.mean(axis=0)).max())
    scale_f_full = 1.0 / max(max_abs_t_full, 1e-9)

    # 窗口模拟（复刻运行时：连续窗口 + input 10 帧 linspace）
    sf_w = []
    d_hi = min(MAX_DIST, N - 1)
    d_lo = min(MIN_DIST, d_hi)
    for _w in range(n_windows):
        dist = int(rng.integers(d_lo, d_hi + 1))
        start = int(rng.integers(0, N - dist))
        win = np.arange(start, start + dist + 1)
        inp = win[np.linspace(0, dist, N_INPUT, dtype=int)]
        P = C[inp]
        mt = float(np.abs(P - P.mean(axis=0)).max())   # 同上：分量绝对值最大
        sf_w.append(1.0 / max(mt, 1e-9))
    sf_min, sf_max = float(min(sf_w)), float(max(sf_w))

    # 视差（子采样 200 帧）
    sub = rng.choice(N, size=min(N, 200), replace=False)
    pos_range = _pairwise_max(C[sub], "dist")
    fwd_angle = _pairwise_max(fwd[sub], "angle")

    # 深度分位（81 报告）× 窗口最坏 scale_f
    def _f(key):
        v = rep_row.get(key, "")
        return float(v) if v not in ("", None) else None
    p5, p95 = _f("depth_p5"), _f("depth_p95")
    norm_p5_min = p5 * sf_min if p5 is not None else None
    norm_p95_max = p95 * sf_max if p95 is not None else None

    # 深度抽查：2 帧 npy；同时算 d_n<1 占比（§3.3 主指标，2026-12-17 黄区实测后改）
    #   d_n = 深度 × scale_f；取窗口 scale_f 的几何中点作「典型窗口」，占比 = 有效像素中 d_n<1 的比例。
    #   d_n<1 ⇒ logit<−6.2 ⇒ σ′<0.002（中段的 1/100），深度 loss 在这些像素上学得慢。
    dn_lt1_fracs = []
    audit = "OK"
    try:
        picks = rng.choice(len(frames), size=min(2, len(frames)), replace=False)
        for pi in picks:
            d = np.load(frames[int(pi)]["depth_path"])
            v = np.isfinite(d) & (d > 0)
            if not v.any():
                audit = "帧全无效"
                break
            sf_geo = float(np.sqrt(max(sf_min, 1e-9) * max(sf_max, 1e-9)))
            dn_lt1_fracs.append(float((d[v].astype(np.float32) * sf_geo < 1.0).mean()))
            if p95 is not None:
                med = float(np.median(d[v].astype(np.float32)))
                p50 = _f("depth_p50")
                if p50 and not (p50 / 3.0 <= med <= p50 * 3.0):
                    audit = f"p50 不符 report={p50:.2f} spot={med:.2f}"
                    break
    except Exception as e:  # noqa: BLE001 - 审计脚本不挑剔
        audit = f"读取异常: {type(e).__name__}"

    dn_lt1 = float(np.mean(dn_lt1_fracs)) if dn_lt1_fracs else None
    norm_p50 = (_f("depth_p50") or 0) * float(np.sqrt(max(sf_min, 1e-9) * max(sf_max, 1e-9))) \
        if _f("depth_p50") is not None else None

    # 判定（2026-12-17 改）：主判据 = d_n<1 占比（sigmoid 低斜率区）。
    #   旧判据 p5>0.2 / p95<100 对 Hypersim 这种宽基线数据几乎必 FAIL 且区分不了真实风险，降为参考。
    #   ≥0.9 → FAIL（几乎全部像素在低斜率区，深度 loss 基本学不动，先缩短窗口）；
    #   ≥0.5 → WARN（主体在低斜率区，可跑但预期收敛慢，冒烟重点看 depth_mae_m 下降速度）。
    if dn_lt1 is not None and dn_lt1 >= 0.9:
        verdict = "FAIL"
        reason = f"d_n<1 占比 {dn_lt1:.2f}（≥0.9，几乎全在 sigmoid 低斜率区）"
    elif dn_lt1 is not None and dn_lt1 >= 0.5:
        verdict = "WARN"
        reason = f"d_n<1 占比 {dn_lt1:.2f}（0.5–0.9，主体在低斜率区，预期收敛慢）"
    elif norm_p5_min is None or norm_p95_max is None:
        verdict = "WARN"
        reason = "report-only 模式无深度分位（主判据 d_n<1 占比已由抽查帧算出）"
    elif norm_p95_max is not None and norm_p95_max > 490:
        verdict = "WARN"
        reason = f"norm_p95_max={norm_p95_max:.1f} 接近 max_dist=500（近静止窗口，顶部饱和）"
    else:
        verdict = "PASS"
        reason = ""
    if audit != "OK" and verdict == "PASS":
        verdict, reason = "WARN", f"深度抽查: {audit}"

    return {
        "scene": data["scene_name"], "cam": rep_row.get("cam", "?"),
        "split": rep_row.get("split", "?"), "n_frames": N,
        "max_abs_t_full": round(max_abs_t_full, 4),
        "scale_f_full": round(scale_f_full, 6),
        "win_sf_min": round(sf_min, 6), "win_sf_max": round(sf_max, 6),
        "depth_p5": p5, "depth_p50": _f("depth_p50"), "depth_p95": p95,
        "norm_p5_min": None if norm_p5_min is None else round(norm_p5_min, 4),
        "norm_p95_max": None if norm_p95_max is None else round(norm_p95_max, 4),
        "norm_p50": None if norm_p50 is None else round(norm_p50, 4),
        "dn_lt1_frac": None if dn_lt1 is None else round(dn_lt1, 4),
        "pos_range_m": round(pos_range, 3),
        "fwd_angle_deg": round(fwd_angle, 2),
        "depth_audit": audit, "verdict": verdict, "reason": reason,
    }


def main():
    global MIN_DIST, MAX_DIST
    ap = argparse.ArgumentParser(description="E6 §3.3 尺度验收 + 视差审计")
    ap.add_argument("--out", required=True, help="81 号输出根目录")
    ap.add_argument("--windows", type=int, default=30, help="每轨迹窗口模拟数")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--window-min", type=int, default=MIN_DIST,
                    help="训练窗口帧距下界（须与 yaml data.window_min_dist 一致；默认 40）")
    ap.add_argument("--window-max", type=int, default=MAX_DIST,
                    help="训练窗口帧距上界（须与 yaml data.window_max_dist 一致；默认 75）")
    args = ap.parse_args()
    MIN_DIST, MAX_DIST = args.window_min, args.window_max

    log("🧪 82_check_scale_alignment — 尺度验收 + 视差审计（E6 §3.3）")
    log(f"  窗口模拟：帧距 [{MIN_DIST}, {MAX_DIST}]（须与训练 yaml 一致；缩短窗口用 --window-min/--window-max 复验）")
    head = _git_head()
    if head:
        log(f"  HEAD: {head}")

    json_dir = os.path.join(args.out, "jsons")
    rep_csv = os.path.join(args.out, "split_report.csv")
    if not os.path.isdir(json_dir) or not os.path.isfile(rep_csv):
        log("❌ 缺 81 号产物（jsons/ 或 split_report.csv）")
        sys.exit(1)
    report = load_report(rep_csv)
    jsons = sorted(fn for fn in os.listdir(json_dir) if fn.endswith(".json"))
    log(f"  📁 产物: {args.out}（{len(jsons)} json，report {len(report)} 行）")

    rng = np.random.default_rng(args.seed)
    rows = []
    for fn in jsons:
        scene, cam = fn[:-5].split("__")
        rep_row = report.get((scene, cam), {"cam": cam, "split": "?"})
        rows.append(check_track(os.path.join(json_dir, fn), rep_row,
                                rng, args.windows))

    cols = ["scene", "cam", "split", "n_frames", "max_abs_t_full", "scale_f_full",
            "win_sf_min", "win_sf_max", "depth_p5", "depth_p50", "depth_p95",
            "norm_p5_min", "norm_p50", "norm_p95_max", "dn_lt1_frac", "pos_range_m", "fwd_angle_deg",
            "depth_audit", "verdict", "reason"]
    out_csv = os.path.join(args.out, "scale_report.csv")
    with open(out_csv, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    n_fail = sum(1 for r in rows if r["verdict"] == "FAIL")
    n_warn = sum(1 for r in rows if r["verdict"] == "WARN")
    n_pass = len(rows) - n_fail - n_warn
    pos = sorted(r["pos_range_m"] for r in rows)
    ang = sorted(r["fwd_angle_deg"] for r in rows)
    med = lambda xs: xs[len(xs) // 2]
    static = [r for r in rows if r["pos_range_m"] < 0.5 or r["fwd_angle_deg"] < 10]

    log("")
    log("─" * 78)
    log(f"📊 VERDICT: {'FAIL' if n_fail else 'WARN' if n_warn else 'PASS'} "
        f"（{n_pass}/{len(rows)} PASS +{n_warn}WARN -{n_fail}FAIL）")
    _dn = sorted(r["dn_lt1_frac"] for r in rows if r["dn_lt1_frac"] is not None)
    _p50 = sorted(r["norm_p50"] for r in rows if r["norm_p50"] is not None)
    log(f"    尺度主指标：d_n<1 占比 med={_dn[len(_dn)//2]:.2f} / max={_dn[-1]:.2f}；"
        f"d_n 中位 med={_p50[len(_p50)//2]:.2f}（§3.3：<1 即 sigmoid 低斜率区）")
    log(f"    参考（旧判据 p5>0.2 / p95<100，不再判定）：worst norm_p5_min="
        f"{min(r['norm_p5_min'] or 9e9 for r in rows):.3f}，worst norm_p95_max="
        f"{max(r['norm_p95_max'] or 0 for r in rows):.1f}")
    log(f"    视差：位置极差 med={med(pos):.2f}m / max={pos[-1]:.2f}m；"
        f"视角极差 med={med(ang):.1f}° / max={ang[-1]:.1f}°")
    if static:
        log(f"    ⚠️ 近静止候选 {len(static)} 条（位置极差<0.5m 或视角极差<10°），"
            f"RGB 稀释风险示例 {[r['scene'] for r in static[:5]]}")
    if n_fail:
        log(f"    ❌ FAIL 轨迹 {[ (r['scene'], r['reason']) for r in rows if r['verdict']=='FAIL'][:5]}")
        log("    → 退路（§3.3/§9）：缩短训练窗口——yaml 加 data.window_min_dist/window_max_dist，"
            "再用 --window-min/--window-max 复验本脚本；不得改 max_dist / 归一化（破坏暖启）")
    log(f"    📄 报告: {out_csv}")
    log("─" * 78)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

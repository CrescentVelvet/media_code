#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""82_check_scale_alignment.py — E6 §3.3 尺度验收 + 视差审计（转换后第 2 步）。

输入：81 号产物（<out>/jsons + <out>/split_report.csv）。
验收口径：
  - 尺度（§3.3）：运行时 `translation_scale = 1/(scene_scale × max|t|)`（2Xplat
    dataset_utils.py:140，scene_scale=1）。归一化 GT 深度 = 原始深度 × scale_f。
    **dist 可用区间判据：norm_p5 > 0.2（防 sigmoid 贴 0 饱和）且 norm_p95 < 100**
    （sigmoid ≤0.2 余量）。窗口模拟：按训练采样口径（dist∈[40,75] 连续窗口、
    input 10 帧均匀取样，dynamic_dataset.py:24-32/151-183）逐窗口算 scale_f，
    取 min/max 得最坏 p5 / 最坏 p95。
  - 视差（DEPTH_EXPERIMENT §3.2 同款思路，判定 RGB 稀释风险）：Hypersim 世界系
    各场景任意朝向，全局 yaw 无定义——改用**位置极差**（max 两两距离）+
    **forward 向量视角极差**（max 两两夹角，OpenCV z 轴=forward）。
  - 深度抽查：每轨迹抽 2 帧 npy，valid 占比>0 且 p50 与 81 报告容差比对。
判定：FAIL（任一轨迹越界）/ WARN（越界 1.2 倍余量内或抽查异常）/ PASS。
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

    # 深度抽查：2 帧 npy
    audit = "OK"
    try:
        picks = rng.choice(len(frames), size=min(2, len(frames)), replace=False)
        for pi in picks:
            d = np.load(frames[int(pi)]["depth_path"])
            v = np.isfinite(d) & (d > 0)
            if not v.any():
                audit = "帧全无效"
                break
            if p95 is not None:
                med = float(np.median(d[v].astype(np.float32)))
                p50 = _f("depth_p50")
                if p50 and not (p50 / 3.0 <= med <= p50 * 3.0):
                    audit = f"p50 不符 report={p50:.2f} spot={med:.2f}"
                    break
    except Exception as e:  # noqa: BLE001 - 审计脚本不挑剔
        audit = f"读取异常: {type(e).__name__}"

    # 判定
    if norm_p5_min is None or norm_p95_max is None:
        verdict = "WARN"
        reason = "report-only 模式无深度分位"
    elif norm_p5_min < P5_MIN or norm_p95_max > P95_MAX:
        verdict = "FAIL"
        reason = f"norm_p5_min={norm_p5_min:.3f}（>0.2）/ norm_p95_max={norm_p95_max:.1f}（<100）越界"
    elif norm_p5_min < P5_MIN * MARGIN or norm_p95_max > P95_MAX / MARGIN:
        verdict = "WARN"
        reason = f"norm_p5_min={norm_p5_min:.3f} / norm_p95_max={norm_p95_max:.1f} 在余量带内"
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
        "pos_range_m": round(pos_range, 3),
        "fwd_angle_deg": round(fwd_angle, 2),
        "depth_audit": audit, "verdict": verdict, "reason": reason,
    }


def main():
    ap = argparse.ArgumentParser(description="E6 §3.3 尺度验收 + 视差审计")
    ap.add_argument("--out", required=True, help="81 号输出根目录")
    ap.add_argument("--windows", type=int, default=30, help="每轨迹窗口模拟数")
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    log("🧪 82_check_scale_alignment — 尺度验收 + 视差审计（E6 §3.3）")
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
            "norm_p5_min", "norm_p95_max", "pos_range_m", "fwd_angle_deg",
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
    log(f"    尺度（§3.3 判据 p5>0.2 / p95<100）：worst norm_p5_min="
        f"{min(r['norm_p5_min'] or 9e9 for r in rows):.3f}，worst norm_p95_max="
        f"{max(r['norm_p95_max'] or 0 for r in rows):.1f}")
    log(f"    视差：位置极差 med={med(pos):.2f}m / max={pos[-1]:.2f}m；"
        f"视角极差 med={med(ang):.1f}° / max={ang[-1]:.1f}°")
    if static:
        log(f"    ⚠️ 近静止候选 {len(static)} 条（位置极差<0.5m 或视角极差<10°），"
            f"RGB 稀释风险示例 {[r['scene'] for r in static[:5]]}")
    if n_fail:
        log(f"    ❌ FAIL 轨迹 {[ (r['scene'], r['reason']) for r in rows if r['verdict']=='FAIL'][:5]}")
        log("    → 退路（§9）：调 S1 预平移基准；不得改 max_dist（破坏暖启）")
    log(f"    📄 报告: {out_csv}")
    log("─" * 78)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

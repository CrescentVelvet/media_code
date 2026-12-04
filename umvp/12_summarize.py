#!/usr/bin/env python3
"""汇总 11_infer_case.py 的结果（results.jsonl 或逐 case 的 <name>.json）。

输入两种格式都能吃：
  - <dir>/<case>.json      —— 11_infer_case.py --out-json 的单 case 结果
  - <dir>/results.jsonl    —— 02_run_inference.sh 追加的逐行 JSON
官方 metric_utils 的 metrics.json（{"summary":{...}}）也兼容。

Env vars: 无（参数走命令行）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# 优先用有效区 PSNR：letterbox 的左右灰边不该计入（详见 EXPERIMENTS.md）
PSNR_KEYS = ["psnr_valid", "psnr_full", "psnr"]


def _load_cases(root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}

    jl = root / "results.jsonl"
    if jl.exists():
        for line in jl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            case = m.get("case") or m.get("scene_name") or "?"
            out[case] = m

    for mp in sorted(root.glob("*.json")):
        if mp.name in ("results.json", "summary.json"):
            continue
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        # 官方 metrics.json 结构 {"summary": {...}, "per_view": [...]}
        if "summary" in m and isinstance(m["summary"], dict):
            s = m["summary"]
            case = s.get("scene_name", mp.stem)
            out[case] = {**s, "case": case}
        elif "case" in m or "psnr_full" in m or "psnr_valid" in m:
            out[m.get("case", mp.stem)] = m

    # 官方 inference 目录：<uid>_<scene>/metrics.json
    for mp in sorted(root.glob("*/metrics.json")):
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        s = m.get("summary", m)
        d = mp.parent.name
        case = s.get("scene_name") or (d.split("_", 1)[1] if "_" in d else d)
        if case not in out:
            out[case] = {**s, "case": case}
    return out


def _psnr(m: dict) -> float | None:
    for k in PSNR_KEYS:
        v = m.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True)
    p.add_argument("--csv", default="")
    p.add_argument("--cmp", nargs="*", default=[], help="对比目录（同协议其它方法）")
    a = p.parse_args()

    root = Path(a.dir)
    if not root.is_dir():
        sys.exit(f"❌ 目录不存在: {root}")
    cases = _load_cases(root)
    if not cases:
        sys.exit(f"❌ {root} 下没有可识别的结果文件")

    cols = ["psnr", "ssim", "lpips", "n_pad", "holdout", "n_target", "forward_s", "peak_gib"]
    rows = []
    for c in sorted(cases):
        m = cases[c]
        r = {"case": c}
        r["psnr"] = _psnr(m)
        for k in cols[1:]:
            v = m.get(k)
            r[k] = v if isinstance(v, (int, float)) else None
        rows.append(r)

    hdr = f"{'case':<30}" + "".join(f"{h:>9}" for h in
                                   ["PSNR", "SSIM", "LPIPS", "pad", "hold", "nTgt", "fwd(s)"])
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        line = f"{r['case']:<30}"
        for k, fmt in [("psnr", "{:>9.3f}"), ("ssim", "{:>9.4f}"), ("lpips", "{:>9.4f}"),
                       ("n_pad", "{:>9.0f}"), ("holdout", "{:>9.0f}"),
                       ("n_target", "{:>9.0f}"), ("forward_s", "{:>9.3f}")]:
            v = r[k]
            line += fmt.format(v) if v is not None else f"{'—':>9}"
        print(line)
    print("-" * len(hdr))

    # 均值：只报 PSNR / SSIM / LPIPS / 耗时，避免把 holdout、n_pad 这类计数当指标平均
    print()
    for key, label in [("psnr", "PSNR"), ("ssim", "SSIM"), ("lpips", "LPIPS"),
                       ("forward_s", "前向耗时(s)"), ("peak_gib", "峰值显存(GiB)")]:
        if key == "psnr":
            vals = [(_psnr(cases[c])) for c in sorted(cases)]
        else:
            vals = [cases[c].get(key) for c in sorted(cases)]
        vals = [float(v) for v in vals if isinstance(v, (int, float))]
        if vals:
            print(f"MEAN {label:<12} ({len(vals)} cases): {np.mean(vals):.3f}")
    pads = [r["n_pad"] for r in rows if r["n_pad"]]
    if pads:
        print(f"⚠️  {len(pads)}/{len(rows)} 个 case 有补帧（真实视角 < 16），指标不代表 16 视角性能")

    for cmp_dir in a.cmp:
        cp = Path(cmp_dir)
        if not cp.is_dir():
            print(f"\n⚠️  对比目录不存在: {cp}")
            continue
        cc = _load_cases(cp)
        common = sorted(set(cases) & set(cc))
        if not common:
            print(f"\n⚠️  {cp.name}: 无同名 case")
            continue
        d, w = [], 0
        for c in common:
            v1, v2 = _psnr(cases[c]), _psnr(cc[c])
            if v1 is not None and v2 is not None:
                d.append(v1 - v2)
                w += int(v1 > v2)
        if d:
            print(f"\n📊 vs {cp.name}: {len(common)} case, ΔPSNR {np.mean(d):+.3f} dB, 胜 {w}/{len(d)}")

    if a.csv:
        import csv
        with open(a.csv, "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["case"] + cols)
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v))
                             for k, v in r.items()})
        print(f"\n✅ CSV → {a.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

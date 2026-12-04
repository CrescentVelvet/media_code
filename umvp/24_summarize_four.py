#!/usr/bin/env python3
"""⚠️ 已废弃（2026-12-04）：本脚本报 960x544 原生口径，与另三方的 704² 不可比。

保留原因：它记录了 U-MVP 在自己原生分辨率下的真实水平（34 case mean 27.288 dB），
写文档时需要引用「原生 960×544」这个数。**做横向对比请用 27_eval_fair_704.py**，
那个脚本把四方法统一到「渲染 704² vs 原图 704² GT」，是唯一严格可比的口径。

下面是原说明，保留供追溯。
---
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

BENCH = Path("/mnt/d/output/results/hisilicon_bench")
MVPD = Path("/mnt/d/output/results/mvp_results/mvp")
UMVPJ = Path("/mnt/d/output/results/umvp_results/summary_umvp.json")

# (key, 显示名, 评测分辨率, 高斯来源)
METHODS = [
    ("hisi", "海思竞品 stage-1", "704²", "PLY 读回"),
    ("fs_s1_p", "FineSplat Stage-1", "704²（224 原生）", "PLY 读回"),
    ("mvp", "MVP", "704²", "同实例渲染"),
    ("umvp", "U-MVP", "960×544", "同实例渲染"),
]


def load_csv(p: Path) -> dict[str, dict]:
    if not p.is_file():
        return {}
    out = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("status", "ok") != "ok":
                continue
            out[r["case"]] = {
                "psnr": float(r["psnr_mean"]),
                "n_gaussians": int(r["n_gaussians"]) if r.get("n_gaussians") else None,
                "alpha": float(r["alpha_mean"]) if r.get("alpha_mean") else None,
            }
    return out


def load_umvp(p: Path) -> dict[str, dict]:
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    return {r["case"]: {"psnr": r["psnr_mean"],
                        "n_gaussians": r["n_gaussians"],
                        "alpha": None} for r in d["cases"]}


def fmt(v, n=3):
    return "—" if v is None else f"{v:.{n}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    data = {
        "hisi": load_csv(BENCH / "summary_hisi.csv"),
        "fs_s1_p": load_csv(BENCH / "summary_fs_s1_p.csv"),
        "mvp": load_csv(MVPD / "summary_mvp.csv"),
        "umvp": load_umvp(UMVPJ),
    }

    print("=" * 96)
    print("四方法全量指标（评测对象＝输入视角；PSNR↑）")
    print("=" * 96)
    hdr = f"{'方法':<20}{'n':>4}{'mean':>9}{'median':>9}{'min':>9}{'max':>9}{'高斯':>12}{'分辨率':>16}"
    print(hdr)
    print("-" * 96)
    summary = {}
    for key, name, res, src in METHODS:
        d = data[key]
        if not d:
            print(f"{name:<20}{'—':>4}  （无数据：{key}）")
            continue
        ps = [v["psnr"] for v in d.values()]
        gs = [v["n_gaussians"] for v in d.values() if v["n_gaussians"]]
        summary[key] = {
            "name": name, "n": len(ps), "mean": st.mean(ps),
            "median": st.median(ps), "min": min(ps), "max": max(ps),
            "gaussians_mean": st.mean(gs) if gs else None,
            "resolution": res, "gauss_source": src,
        }
        gtxt = f"{st.mean(gs)/1e4:.1f} 万" if gs else "—"
        print(f"{name:<20}{len(ps):>4}{st.mean(ps):>9.3f}{st.median(ps):>9.3f}"
              f"{min(ps):>9.3f}{max(ps):>9.3f}{gtxt:>12}{res:>16}")

    # 两两比较（只取双方都有的 case）
    print("\n" + "=" * 96)
    print("两两比较：Δmean = 行 − 列（只取共同 case，n 标注实际参与数）")
    print("=" * 96)
    keys = [k for k, *_ in METHODS if data[k]]
    print(f"{'':<20}" + "".join(f"{k:>18}" for k in keys))
    pairs = {}
    for kr in keys:
        line = f"{kr:<20}"
        for kc in keys:
            if kr == kc:
                line += f"{'—':>18}"
                continue
            common = sorted(set(data[kr]) & set(data[kc]))
            if not common:
                line += f"{'—':>18}"
                continue
            diffs = [data[kr][c]["psnr"] - data[kc][c]["psnr"] for c in common]
            wins = sum(1 for d in diffs if d > 0)
            pairs[f"{kr}-{kc}"] = {"n": len(common), "mean_diff": st.mean(diffs),
                                    "wins": wins, "min": min(diffs), "max": max(diffs)}
            line += f"{st.mean(diffs):>+10.3f}({wins}/{len(common)})"
        print(line)

    print("\n" + "-" * 96)
    print("⚠️  分辨率不可直接混比：U-MVP 是 960×544 原生；其余 704²（FineSplat 224² 原生）。")
    print("    U-MVP 若强行渲成 704² 会把 544 内容放大 1.29×，实测掉约 3 dB（分辨率损失，非质量差异）。")

    if a.json:
        out = {"summary": summary, "pairs": pairs,
               "resolution_warning": "U-MVP 960x544 原生；其余 704^2"}
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n✅ {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

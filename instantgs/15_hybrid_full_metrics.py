# -*- coding: utf-8 -*-
"""15_hybrid_full_metrics.py — 把 hyb_full / hyb_full_it100 两档结果并进 hybrid_summary.csv（14 号调用）。

--out/--csv：计算一个 case 的两档结果并合并进 CSV（已有行则只更新这几列）。
--csv --summary：打印全体均值与配对差。
"""
import argparse
import csv
import json
import re
import statistics as st
from pathlib import Path

import numpy as np
from PIL import Image

NEW_FIELDS = ["hyb_full_train8", "hyb_full_holdout2", "hyb_full_time", "hyb_full_gauss",
              "hyb_full_it100_train8", "hyb_full_it100_holdout2"]


def psnr_dir(d):
    if not (d and (d / "renders").exists() and (d / "gt").exists()):
        return "nan"
    vals = []
    for r in sorted((d / "renders").glob("*.png")):
        g = d / "gt" / r.name
        if not g.exists():
            continue
        a = np.asarray(Image.open(r).convert("RGB")).astype(np.float64)
        b = np.asarray(Image.open(g).convert("RGB")).astype(np.float64)
        m = ((a - b) ** 2).mean()
        vals.append(10 * np.log10(255.0 ** 2 / m) if m > 0 else 99.0)
    return f"{np.mean(vals):.3f}" if vals else "nan"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames or [], list(rd)


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "nan") for k in fields})


def summarize(path):
    _, rows = read_csv(path)
    rows = [r for r in rows if r.get("hyb_full_holdout2") not in (None, "", "nan")]

    def mean(k):
        v = [float(r[k]) for r in rows if r.get(k) not in (None, "", "nan")]
        return f"{st.mean(v):.3f}" if v else "nan"
    print(f"  case 数: {len(rows)}")
    for k, label in [("b005_self8", "B005 输入 8 视角"), ("b005_holdout2", "B005 留出 2 视角"),
                     ("igs_train8", "InstantGS 输入 8 视角"), ("igs_holdout2", "InstantGS 留出 2 视角"),
                     ("hyb_full_train8", "混合(完整,1000 步) 输入 8 视角"),
                     ("hyb_full_holdout2", "混合(完整,1000 步) 留出 2 视角"),
                     ("hyb_full_it100_train8", "混合(完整,100 步) 输入 8 视角"),
                     ("hyb_full_it100_holdout2", "混合(完整,100 步) 留出 2 视角")]:
        print(f"  {label:28s}: {mean(k)}")
    for a, b in [("hyb_full_holdout2", "b005_holdout2"), ("hyb_full_holdout2", "igs_holdout2"),
                 ("hyb_full_train8", "b005_self8"), ("hyb_full_it100_holdout2", "b005_holdout2")]:
        d = [float(r[a]) - float(r[b]) for r in rows
             if r.get(a) not in (None, "", "nan") and r.get(b) not in (None, "", "nan")]
        if d:
            print(f"  {a} − {b}: mean {st.mean(d):+.3f}  胜 {sum(x > 0 for x in d)}/{len(d)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--short-iters", type=int)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summarize(a.csv)
        return
    out = Path(a.out)
    fields, rows = read_csv(a.csv)
    for k in NEW_FIELDS:
        if k not in fields:
            fields.append(k)
    row = next((r for r in rows if r.get("case") == out.name), None)
    if row is None:
        row = {"case": out.name}
        rows.append(row)
    for tag, it in (("hyb_full", a.iters), ("hyb_full_it100", a.short_iters)):
        md = out / tag
        try:
            r = json.load(open(md / "results.json")).get(f"ours_{it}", {})
        except Exception:
            r = {}
        row[f"{tag}_train8"] = psnr_dir(md / "train" / f"ours_{it}")
        row[f"{tag}_holdout2"] = psnr_dir(md / "test" / f"ours_{it}")
        if tag == "hyb_full":
            row["hyb_full_time"] = f'{r.get("train_time_sec", float("nan")):.3f}'
            row["hyb_full_gauss"] = r.get("gaussian_number", "nan")
    rows.sort(key=lambda r: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", r["case"])])
    write_csv(a.csv, fields, rows)
    print(f'{out.name}: hyb_full {row["hyb_full_train8"]}/{row["hyb_full_holdout2"]}  '
          f'it100 {row["hyb_full_it100_train8"]}/{row["hyb_full_it100_holdout2"]}')


if __name__ == "__main__":
    main()

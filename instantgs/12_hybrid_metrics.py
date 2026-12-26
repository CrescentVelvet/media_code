# -*- coding: utf-8 -*-
"""12_hybrid_metrics.py — 把一个 case 的三路结果折成一行 CSV（11_hybrid_hisi.sh 调用）。

InstantGS 的 renders/*.png 对 gt/*.png 算白底整图 PSNR（与海思主榜同口径）；B005 的三个数
直接读 72 号 / 10 号写出的 metrics。缺的项写 nan。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

FIELDS = ["case", "b005_self10", "b005_self8", "b005_holdout2", "igs_self10", "igs_train8",
          "igs_holdout2", "igs_time", "igs_gauss", "hyb_train8", "hyb_holdout2", "hyb_time",
          "hyb_gauss", "hyb_init_pts", "hyb_geo_train8", "hyb_geo_holdout2", "hyb_geo_time", "hyb_geo_gauss",
          "hyb_it100_train8", "hyb_it100_holdout2", "hyb_it100_time", "hyb_it100_gauss"]
TAG_ITERS = {"hyb_it100": 100}  # 其余 tag 用命令行给的 --iters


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="某 case 的输出目录（含 igs/ igs10/ hyb/ b005_8v/）")
    ap.add_argument("--iters", type=int)
    ap.add_argument("--b005-10v", help="既有 10 视角结果的 metrics json")
    ap.add_argument("--header", action="store_true", help="只打印表头")
    a = ap.parse_args()
    if a.header:
        print(",".join(FIELDS))
        return
    out = Path(a.out)
    row = dict.fromkeys(FIELDS, "nan")
    row["case"] = out.name
    try:
        row["b005_self10"] = f'{json.load(open(a.b005_10v, encoding="utf-8"))["scenes"][0]["views"]["self"]["psnr"]:.3f}'
    except Exception:
        pass
    try:
        m = json.load(open(out / "b005_8v" / "b005_8v_metrics.json", encoding="utf-8"))
        row["b005_self8"] = f'{m["b005_self8_psnr"]:.3f}'
        row["b005_holdout2"] = f'{m["b005_holdout2_psnr"]:.3f}'
        row["hyb_init_pts"] = m["n_init_points"]
    except Exception:
        pass
    for tag in ("igs", "igs10", "hyb", "hyb_geo", "hyb_it100"):
        md = out / tag
        it = TAG_ITERS.get(tag, a.iters)
        try:
            r = json.load(open(md / "results.json")).get(f"ours_{it}", {})
        except Exception:
            r = {}
        if tag != "igs10":
            row[f"{tag}_time"] = f'{r.get("train_time_sec", float("nan")):.3f}'
            row[f"{tag}_gauss"] = r.get("gaussian_number", "nan")
        row[f"{tag}_train8" if tag != "igs10" else "igs_self10"] = psnr_dir(md / "train" / f"ours_{it}")
        if tag != "igs10":
            row[f"{tag}_holdout2"] = psnr_dir(md / "test" / f"ours_{it}")
    print(",".join(str(row[k]) for k in FIELDS))


if __name__ == "__main__":
    main()

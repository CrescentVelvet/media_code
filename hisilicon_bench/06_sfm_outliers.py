#!/usr/bin/env python3
"""逐 case 对比四方（含 s1_sfm），定位 SfM 的离群样本。

只读 summary_<tag>.csv，不做渲染。输出：
  1) 32 例（s1_sfm 有值的）逐 case 四模型 PSNR 表，按海思降序
  2) sfm-np / sfm-p 两个差值的排序，找离群
  3) 若剔除最差 k 例，s1_sfm 的均值会变成多少（判断均值是不是被少数案例拖累）
"""
import csv
import os
import statistics as st
import sys

ROOT = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
TAGS = ["hisi", "fs_s1_p", "fs_s1_sfm", "fs_s1_np"]


def load(tag):
    out = {}
    p = os.path.join(ROOT, "summary_%s.csv" % tag)
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("status") == "ok":
                out[r["case"]] = float(r["psnr_mean"])
    return out


def short(c):
    return c.replace("_nopose_recentered", "")


def main():
    data = {t: load(t) for t in TAGS}
    for t in TAGS:
        if not data[t]:
            sys.exit("missing summary_%s.csv, run 02_run_batch first" % t)

    common = sorted(set(data["hisi"]) & set(data["fs_s1_p"])
                    & set(data["fs_s1_sfm"]) & set(data["fs_s1_np"]),
                    key=lambda c: -data["hisi"][c])
    print("%-8s %8s %8s %9s %8s %8s %8s" %
          ("case", "hisi", "s1_p", "s1_sfm", "s1_np", "sfm-np", "sfm-p"))
    print("-" * 66)
    for c in common:
        h, p, s, n = (data["hisi"][c], data["fs_s1_p"][c],
                      data["fs_s1_sfm"][c], data["fs_s1_np"][c])
        print("%-8s %8.2f %8.2f %9.2f %8.2f %+8.2f %+8.2f"
              % (short(c), h, p, s, n, s - n, s - p))

    sv = [data["fs_s1_sfm"][c] for c in common]
    print()
    print("s1_sfm  n=%d  mean %.3f  median %.3f  min %.3f  max %.3f"
          % (len(sv), st.mean(sv), st.median(sv), min(sv), max(sv)))

    ds = sorted(((c, data["fs_s1_sfm"][c] - data["fs_s1_np"][c]) for c in common),
                key=lambda x: x[1])
    print("\nSfM 相对 DA3 最差 5 例：")
    for c, v in ds[:5]:
        print("  %-8s %+7.2f" % (short(c), v))
    print("SfM 相对 DA3 最好 5 例：")
    for c, v in ds[-5:]:
        print("  %-8s %+7.2f" % (short(c), v))

    print("\n若剔除最差 k 例后的 s1_sfm 均值：")
    for k in (0, 1, 2, 3):
        v = sorted(sv)[k:]
        print("  剔除 %d → mean %.3f (n=%d)" % (k, st.mean(v), len(v)))


if __name__ == "__main__":
    main()

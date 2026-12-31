#!/usr/bin/env python3
"""88b_merge_1080.py — 把 eval_1080 的 1080² 结果与现有 704² 结果合成宽表 + 汇总表。"""
import csv, os, statistics as st
ROOT = r"D:\dataset\实验结果\前馈式测试用例-B000-B003-B006-三方评测"
old = list(csv.DictReader(open(os.path.join(ROOT, "PSNR_PER_CASE.csv"), encoding="utf-8")))
new = list(csv.DictReader(open(os.path.join(ROOT, "eval_1080", "PSNR_1080_PER_CASE.csv"), encoding="utf-8")))
m704 = {(r["split"], r["model"], r["case_id"]): r for r in old}
m1080 = {(r["split"], r["model"], r["case_id"]): r for r in new}
assert len(m704) == len(m1080) == 156
cases = sorted({(r["split"], r["case_id"]) for r in old}, key=lambda x: (x[0] != "object", x[1]))
with open(os.path.join(ROOT, "PSNR_PER_CASE_704_1080.csv"), "w", encoding="utf-8", newline="\n") as f:
    w = csv.writer(f)
    w.writerow(["split", "case_id", "source_name", "B000_704", "B003_704", "B006_704",
                "B000_1080", "B003_1080", "B006_1080", "B000_delta", "B003_delta", "B006_delta"])
    for split, cid in cases:
        v = {m: (float(m704[(split, m, cid)]["psnr_704"]), float(m1080[(split, m, cid)]["psnr_mean"]))
             for m in ("B000", "B003", "B006")}
        w.writerow([split, cid, m704[(split, "B000", cid)]["source_name"],
                    *[f"{v[m][0]:.4f}" for m in ("B000", "B003", "B006")],
                    *[f"{v[m][1]:.4f}" for m in ("B000", "B003", "B006")],
                    *[f"{v[m][1]-v[m][0]:+.4f}" for m in ("B000", "B003", "B006")]])
rows = []
for split in ("object", "portrait", "all"):
    for mod in ("B000", "B003", "B006"):
        sel = [r for r in old if r["model"] == mod and (split == "all" or r["split"] == split)]
        v7 = [float(r["psnr_704"]) for r in sel]
        v10 = [float(m1080[(r["split"], mod, r["case_id"])]["psnr_mean"]) for r in sel]
        rows.append({"split": split, "model": mod, "n": len(sel),
                     "psnr_704": round(st.mean(v7), 4), "psnr_1080": round(st.mean(v10), 4),
                     "delta_1080_minus_704": round(st.mean(v10) - st.mean(v7), 4),
                     "psnr_704_std": round(st.stdev(v7), 4), "psnr_1080_std": round(st.stdev(v10), 4)})
with open(os.path.join(ROOT, "PSNR_SUMMARY_704_1080.csv"), "w", encoding="utf-8", newline="\n") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("ok")
#!/usr/bin/env python3
"""批量跑所有 case，汇总 CSV。复用 01_render_case 的逻辑（import 它太绕，直接子进程调）。

Env vars:
  DATASET_ROOT  数据集根（默认 /mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2）
  OUT_ROOT      输出根（默认 /mnt/d/output/results/hisilicon_bench）
  TAG           模型标签（默认 hisi_stage1）
  ONLY          可选，逗号分隔的 case 名过滤（如 case1_nopose_recentered,case3_nopose_recentered）
"""
import csv
import glob
import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    dataset_root = os.environ.get("DATASET_ROOT", "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
    out_root = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
    tag = os.environ.get("TAG", "hisi_stage1")
    only = [s for s in os.environ.get("ONLY", "").split(",") if s]

    cases = sorted(os.path.basename(p) for p in glob.glob(os.path.join(dataset_root, "case*_nopose_recentered")))
    if only:
        cases = [c for c in cases if c in only]
    if not cases:
        sys.exit("❌ 没有匹配 case")

    print(f"🚀 [02] 批量评估 {len(cases)} 个 case，tag={tag}")
    rows = []
    for i, case in enumerate(cases):
        case_dir = os.path.join(dataset_root, case)
        print(f"  [{i + 1}/{len(cases)}] {case}")
        env = dict(os.environ, CASE_DIR=case_dir, OUT_ROOT=out_root, TAG=tag, PLY_NAME="")
        r = subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "01_render_case.py")], env=env)
        if r.returncode != 0:
            print(f"  ❌ {case} FAILED，跳过")
            rows.append({"case": case, "tag": tag, "psnr_mean": "", "n_views": 0, "n_gaussians": "", "status": "failed"})
            continue
        with open(os.path.join(out_root, tag, case, "psnr.json"), encoding="utf-8") as f:
            s = json.load(f)
        rows.append({
            "case": case, "tag": tag, "psnr_mean": f"{s['psnr_mean']:.4f}",
            "n_views": s["n_views"], "n_gaussians": s["n_gaussians"], "status": "ok",
        })

    os.makedirs(out_root, exist_ok=True)
    csv_path = os.path.join(out_root, f"summary_{tag}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["case", "tag", "psnr_mean", "n_views", "n_gaussians", "status"])
        w.writeheader()
        w.writerows(rows)
    ok = [float(r["psnr_mean"]) for r in rows if r["status"] == "ok"]
    print(f"🎉 完成 {len(ok)}/{len(cases)}，总体 mean PSNR = {sum(ok) / len(ok):.3f} dB" if ok else "❌ 全部失败")
    print(f"  📊 {csv_path}")


if __name__ == "__main__":
    main()

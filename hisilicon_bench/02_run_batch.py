#!/usr/bin/env python3
"""批量跑所有 case，汇总 CSV。

Env vars:
  DATASET_ROOT  数据集根（默认 /mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2）
  OUT_ROOT      输出根（默认 /mnt/d/output/results/hisilicon_bench）
  MODEL         模型标签 hisi | fs_s1_p | fs_s1_np（同时作为 TAG 默认值）
  TAG           输出标签（默认取 MODEL）
  BG            背景灰度（默认 1.0）
  ONLY          可选，逗号分隔的 case 名过滤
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
    model = os.environ.get("MODEL", "hisi")
    tag = os.environ.get("TAG", model)
    bg = os.environ.get("BG", "1.0")
    only = [s for s in os.environ.get("ONLY", "").split(",") if s]

    cases = sorted(os.path.basename(p) for p in glob.glob(os.path.join(dataset_root, "case*_nopose_recentered")))
    if only:
        cases = [c for c in cases if c in only]
    if not cases:
        sys.exit("❌ 没有匹配 case")

    print(f"🚀 [02] 批量评估 {len(cases)} 个 case，model={model} tag={tag} bg={bg}")
    rows = []
    for i, case in enumerate(cases):
        case_dir = os.path.join(dataset_root, case)
        print(f"  [{i + 1}/{len(cases)}] {case}")
        env = dict(os.environ, CASE_DIR=case_dir, OUT_ROOT=out_root, TAG=tag, MODEL=model, BG=bg)
        r = subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "01_render_case.py")], env=env)
        pj = os.path.join(out_root, tag, case, "psnr.json")
        if r.returncode != 0 or not os.path.exists(pj):
            print(f"  ❌ {case} FAILED，跳过")
            rows.append({"case": case, "model": model, "tag": tag, "psnr_mean": "",
                         "alpha_mean": "", "n_views": 0, "n_gaussians": "", "status": "failed"})
            continue
        with open(pj, encoding="utf-8") as f:
            s = json.load(f)
        rows.append({
            "case": case, "model": model, "tag": tag,
            "psnr_mean": f"{s['psnr_mean']:.4f}", "alpha_mean": f"{s['alpha_mean']:.4f}",
            "n_views": s["n_views"], "n_gaussians": s["n_gaussians"], "status": "ok",
        })

    os.makedirs(out_root, exist_ok=True)
    csv_path = os.path.join(out_root, f"summary_{tag}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["case", "model", "tag", "psnr_mean",
                                         "alpha_mean", "n_views", "n_gaussians", "status"])
        w.writeheader()
        w.writerows(rows)
    ok = [float(r["psnr_mean"]) for r in rows if r["status"] == "ok"]
    if ok:
        print(f"🎉 完成 {len(ok)}/{len(cases)}，总体 mean PSNR = {sum(ok) / len(ok):.3f} dB")
    else:
        print("❌ 全部失败")
    print(f"  📊 {csv_path}")


if __name__ == "__main__":
    main()

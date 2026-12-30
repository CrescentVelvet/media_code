#!/usr/bin/env python3
"""汇总 B000 / B003 / B006 在前馈式物体与人像测试集上的 704² self PSNR。"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path


MODELS = [
    ("B000", "metrics_b000_704.json", "B000-海思竞品"),
    ("B003", "metrics_b003_448_704.json", "B003-448P8GPP64-80K"),
    ("B006", "metrics_b006_768_704.json", "B006-768P8GPP16-28K"),
]


def load_metric(path: Path, model_key: str) -> dict:
    js = json.loads(path.read_text(encoding="utf-8"))
    scene = js["scenes"][0]
    views = scene.get("views", {}).get("self", {})
    return {
        "psnr": float(views["psnr"]),
        "n_views": int(views.get("n_views", len(views.get("psnr_per_view", [])))),
        "n_gaussians": int(scene.get("ply_stats", {}).get("n_points", 0) or 0),
        "alpha_mean": scene.get("alpha_mean", scene.get("ply_stats", {}).get("alpha_mean")),
        "ply": scene.get("ply", ""),
        "png": scene.get("png", ""),
        "label": js.get("label", model_key),
    }


def agg(rows: list[dict]) -> dict:
    vals = [float(r["psnr_704"]) for r in rows]
    return {
        "n_cases": len(vals),
        "psnr_mean": float(sum(vals) / len(vals)) if vals else None,
        "psnr_std": float(st.pstdev(vals)) if len(vals) > 1 else 0.0 if vals else None,
        "psnr_median": float(st.median(vals)) if vals else None,
        "psnr_min": float(min(vals)) if vals else None,
        "psnr_max": float(max(vals)) if vals else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows: list[dict] = []
    missing: list[str] = []
    for c in manifest["cases"]:
        for model_key, metrics_name, _ in MODELS:
            mpath = args.out_root / model_key / c["split"] / c["case_id"] / metrics_name
            if not mpath.is_file():
                missing.append(f"{model_key}/{c['split']}/{c['case_id']} ({mpath})")
                rows.append({
                    "split": c["split"], "model": model_key, "case_id": c["case_id"],
                    "source_name": c["source_name"], "status": "missing",
                    "psnr_704": "", "n_views": c["n_views"], "n_gaussians": "",
                    "alpha_mean": "", "metrics_path": str(mpath), "ply": "", "png": "",
                    "source_flags": ";".join(c.get("flags", [])),
                })
                continue
            m = load_metric(mpath, model_key)
            rows.append({
                "split": c["split"], "model": model_key, "case_id": c["case_id"],
                "source_name": c["source_name"], "status": "ok",
                "psnr_704": m["psnr"], "n_views": m["n_views"],
                "n_gaussians": m["n_gaussians"],
                "alpha_mean": m["alpha_mean"], "metrics_path": str(mpath),
                "ply": m["ply"], "png": m["png"],
                "source_flags": ";".join(c.get("flags", [])),
            })

    summary_dir = args.out_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "split", "model", "case_id", "source_name", "status", "psnr_704",
        "n_views", "n_gaussians", "alpha_mean", "metrics_path", "ply", "png",
        "source_flags",
    ]
    with (summary_dir / "summary_all.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    (summary_dir / "summary_all.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        if r["status"] == "ok":
            groups.setdefault((r["split"], r["model"]), []).append(r)
    agg_rows = []
    for split in ("object", "portrait"):
        for model_key, _, model_name in MODELS:
            g = groups.get((split, model_key), [])
            a = agg(g)
            agg_rows.append({"split": split, "model": model_key, "model_name": model_name, **a})
    # 两份数据合并的总览单列，避免从分表手工平均。
    for model_key, _, model_name in MODELS:
        g = [r for r in rows if r["status"] == "ok" and r["model"] == model_key]
        agg_rows.append({"split": "all", "model": model_key, "model_name": model_name, **agg(g)})

    with (summary_dir / "summary_by_model_split.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)
    (summary_dir / "summary_by_model_split.json").write_text(
        json.dumps(agg_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 给跨会话窗口的稳定入口：根目录下直接可读，不必先猜 summary/ 的子路径。
    compact_cases = [
        {
            "split": r["split"], "model": r["model"], "case_id": r["case_id"],
            "source_name": r["source_name"], "psnr_704": float(r["psnr_704"]),
            "n_gaussians": int(r["n_gaussians"]) if r["n_gaussians"] != "" else None,
            "source_flags": r["source_flags"],
        }
        for r in rows if r["status"] == "ok"
    ]
    root_summary = {
        "metric": "self_psnr_704_db",
        "protocol": "10 input views; 704x704 full RGB; [0,1]; no mask; white-background alpha composite",
        "aggregates": agg_rows,
        "cases_file": "PSNR_PER_CASE.csv",
        "cases": compact_cases,
    }
    (args.out_root / "PSNR_SUMMARY.json").write_text(
        json.dumps(root_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.out_root / "PSNR_SUMMARY.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)
    with (args.out_root / "PSNR_PER_CASE.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

    readme = f"""# 前馈式测试用例 · B000 / B003 / B006 三方评测

## 数据

- 物体：{manifest['splits']['object']} 例；人像：{manifest['splits']['portrait']} 例；合计 {len(manifest['cases'])} 例、{sum(c['n_views'] for c in manifest['cases'])} 个视角。
- 每例取 `stage1_views.json` 指定的 10 张源图，cover-resize 后中心裁为 704×704。
- 相机修正（这批导出中已实测）：`K704[3]` 全为 0，按平方裁图中心回退为 `cy=cx`；原始 `w2c` 与 `c2w` 不互逆，统一以 `c2w` 为准并重算 `w2c=inv(c2w)`。
- 物体集保留了源目录自带的“不可用/不作为正式用例”标记，逐例结果中的 `source_flags` 可过滤。

## 模型与口径

| 模型 | 输入分辨率 | 说明 |
|---|---:|---|
| B000 海思竞品 | 704 | `hap_3dgs/scripts/run_video_to_3dgs.py`，dynamic / fp16_fast |
| B003 | 448 | `exp448_p8_gpp64_2xplat.yaml`，43/72 推理链 |
| B006 | 768 | `151_prepare_twinsplat_b006_repo.py` 独立副本补丁 + `exp768_p8_gpp16_e6_2_depth.yaml`，43/72 推理链 |

指标统一为 10 个输入视角自身的 704×704 self PSNR：整图 RGB、[0,1]、无 mask，白底 alpha 合成；B000 使用其输出 PLY 与 `cameras.json` 走 common gsplat，B003/B006 使用 72 号原生推理渲染口径（与上一轮已验证的 B006 口径一致）。

## 文件

- `summary_all.csv|json`：逐 split × model × case 明细。
- `summary_by_model_split.csv|json`：按 split 与合并全体的均值/标准差/中位数/最小/最大。
- 上级目录的 `PSNR_SUMMARY.json` / `PSNR_SUMMARY.csv` / `PSNR_PER_CASE.csv`：给其他会话窗口直接读取的稳定入口。
- 上级目录的 `B000/`、`B003/`、`B006/`：每例 PLY、metrics JSON 和 2×2 对照图。
- 另在 `D:\\dataset\\实验结果` 顶层建立符合既有命名的独立目录：
  `B000-海思竞品-前馈式测试-重建ply`、
  `E3-ABLATION_448_P8_GPP64-80K-前馈式测试-重建ply`、
  `TwinSplat-B006-ABLATION_768_P8_GPP16-28K-前馈式测试-重建ply`
  （PLY 为同盘硬链接，不重复占空间）。
"""
    (summary_dir / "README.md").write_text(readme, encoding="utf-8")

    print("| split | model | n | mean | std | median | min | max |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in agg_rows:
        print(f"| {r['split']} | {r['model']} | {r['n_cases']} | "
              f"{r['psnr_mean']:.4f} | {r['psnr_std']:.4f} | "
              f"{r['psnr_median']:.4f} | {r['psnr_min']:.4f} | {r['psnr_max']:.4f} |")
    print(f"\n汇总目录: {summary_dir}")
    if missing:
        print(f"❌ 缺失 {len(missing)} 份 metrics，前 10：")
        for m in missing[:10]:
            print("  -", m)
        if not args.allow_missing:
            sys.exit(2)


if __name__ == "__main__":
    main()

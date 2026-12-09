#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 <ob>/6v/*/run_*/report.json 汇总成一张表（本机主评测口径）。

用法:
    python 70_collect_eval_1b.py --ob /home/velvet/output/stage1_eval_local_1b
    python 70_collect_eval_1b.py --ob ... --base /home/velvet/output/stage1_eval_local \
        --base-label ckpt_120000_ema

输出: 终端表格 + <ob>/collected.json（供其他脚本消费）
"""
import argparse
import json
import re
from pathlib import Path


def pick_run(d: Path) -> Path | None:
    runs = sorted(d.glob("run_*/report.json"))
    return runs[-1] if runs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ob", required=True)
    ap.add_argument("--base", default="", help="1-a 评测根（给起点参照）")
    ap.add_argument("--base-label", default="ckpt_120000_ema")
    args = ap.parse_args()

    ob = Path(args.ob)
    stages = []
    for d in sorted((ob / "6v").iterdir()) if (ob / "6v").is_dir() else []:
        rp = pick_run(d)
        if rp is None:
            continue
        rep = json.loads(rp.read_text(encoding="utf-8"))
        if rep.get("status") not in (None, "succeeded", "ok"):
            print("[skip] %s status=%s" % (d.name, rep.get("status")))
            continue
        m = rep.get("mean") or {}
        step = rep.get("step")
        if not isinstance(step, int):
            mm = re.search(r"(\d+)", d.name)
            step = int(mm.group(1)) if mm else 0
        stages.append({
            "label": d.name, "step": int(step),
            "psnr": m.get("psnr"), "ssim": m.get("ssim"), "lpips": m.get("lpips"),
            "report": str(rp),
        })
        # 逐场景诊断（corr / 锐度）在 per_scene_diag 里；mean 只有 psnr/ssim/lpips
        # （report 顶层键实测：mean / median / per_scene / per_scene_diag / diag_agg）
        ps = rep.get("per_scene") or {}
        da = rep.get("diag_agg") or {}
        stages[-1]["corr"] = da.get("render_vs_gt_corr_mean")
        stages[-1]["grad_energy"] = da.get("grad_energy_ratio_mean")
        stages[-1]["per_scene"] = {k: v.get("psnr") for k, v in ps.items()
                                   if isinstance(v, dict)}

    if not stages:
        print("没有任何合格报告")
        return 1

    base = None
    if args.base:
        bd = Path(args.base) / "6v" / args.base_label
        rp = pick_run(bd) if bd.is_dir() else None
        if rp:
            rep = json.loads(rp.read_text(encoding="utf-8"))
            m = rep.get("mean") or {}
            ps = rep.get("per_scene") or {}
            da = rep.get("diag_agg") or {}
            base = {"label": args.base_label, "step": rep.get("step"),
                    "psnr": m.get("psnr"), "ssim": m.get("ssim"),
                    "lpips": m.get("lpips"),
                    "corr": da.get("render_vs_gt_corr_mean"),
                    "grad_energy": da.get("grad_energy_ratio_mean"),
                    "per_scene": {k: v.get("psnr") for k, v in ps.items()
                                  if isinstance(v, dict)}}

    stages.sort(key=lambda s: s["step"])
    hdr = "%-14s %7s %8s %8s %8s %8s %8s" % (
        "stage", "step", "PSNR", "SSIM", "LPIPS", "corr", "gradE")
    print(hdr)
    print("-" * len(hdr))

    def fmt(s):
        return "%-14s %7d %8.4f %8.4f %8.4f %8s %8s" % (
            s["label"].replace("ckpt_", "").replace("_ema", ""), s["step"],
            s["psnr"], s["ssim"], s["lpips"],
            ("%.4f" % s["corr"]) if s.get("corr") is not None else "-",
            ("%.4f" % s["grad_energy"]) if s.get("grad_energy") is not None else "-")

    if base:
        print(fmt(base) + "   ← 1-a 起点")
    for s in stages:
        print(fmt(s))

    # 相邻档的每 1K 增量（5K 间隔会掩盖拐点，必须换算）
    # ⚠️ 1-a 120K → 1-b 5K 是**跨阶段**（换表示后步数从 0 重计），不是相邻档，
    # 不能算每 1K（会算出 -115000 步 → -0.0012 这种无意义数字）。跳过。
    print("\n每 1K 增量（PSNR，仅 1-b 内部相邻档）：")
    prev = stages[0]
    for s in stages[1:]:
        d = s["psnr"] - prev["psnr"]
        ds = s["step"] - prev["step"]
        per = d / (ds / 1000.0) if ds else float("nan")
        print("  %6d → %6d   Δ=%+.4f  over %d 步  → 每1K %+.4f"
              % (prev["step"], s["step"], d, ds, per))
        prev = s

    if base:
        print("\n相对 1-a 起点（%s）：" % base["label"])
        for s in stages:
            w = sum(1 for k, v in s.get("per_scene", {}).items()
                    if v is not None and base["per_scene"].get(k) is not None
                    and v > base["per_scene"][k])
            n = len(s.get("per_scene", {}))
            print("  %6d  PSNR %+.4f  SSIM %+.4f  LPIPS %+.4f  胜 %d/%d"
                  % (s["step"], s["psnr"] - base["psnr"],
                     s["ssim"] - base["ssim"], s["lpips"] - base["lpips"], w, n))

    outp = ob / "collected.json"
    outp.write_text(json.dumps({"base": base, "stages": stages},
                               ensure_ascii=False, indent=2),
                    encoding="utf-8", newline="\n")
    print("\n已写: %s" % outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

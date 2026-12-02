#!/usr/bin/env python3
"""汇总视角数消融（v6 / v10）的 704 口径抽样结果，输出 markdown + 显著性。

数据来源：`20_render_ablation_704.py` 生成的 `<root>/<case>/{v6,v10}_704/000001_<case>/psnr.json`。
只统计两臂都齐全的 case，缺一臂的跳过并打印提示。

Env vars:
  ROOT   消融产物根目录（默认 /mnt/d/output/results/hisilicon_bench/vcount_ablation）
  CASES  空格分隔的 case 列表；不设则扫全部 case<N>
  OUT    输出 markdown 路径（默认 <ROOT>/vcount_704_summary.md）
"""
import glob
import json
import math
import os
import re
import statistics


def load(root, case, arm):
    p = os.path.join(root, case, f"{arm}_704", f"000001_{case}", "psnr.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def paired_stat(diffs):
    n = len(diffs)
    m = sum(diffs) / n
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("inf")
    t = m / se if se not in (0, float("inf")) else 0.0
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
    return dict(n=n, mean=m, sd=sd, se=se, t=t, p=p,
                lo=m - 1.96 * se, hi=m + 1.96 * se,
                win=sum(1 for x in diffs if x > 0))


def main():
    root = os.environ.get("ROOT", "/mnt/d/output/results/hisilicon_bench/vcount_ablation")
    env_cases = os.environ.get("CASES", "").split()
    if env_cases:
        cases = env_cases
    else:
        cases = []
        for d in glob.glob(os.path.join(root, "case*")):
            name = os.path.basename(d)
            if re.fullmatch(r"case\d+", name):
                cases.append(name)
        cases.sort(key=lambda x: int(x[4:]))

    rows, skipped = [], []
    for c in cases:
        a, b = load(root, c, "v6"), load(root, c, "v10")
        if a is None or b is None:
            skipped.append(c)
            continue
        rows.append((c, a, b))

    if not rows:
        raise SystemExit("❌ 没有任何两臂齐全的 case，先跑 20_render_ablation_704.py")

    diffs = [a["psnr_mean"] - b["psnr_mean"] for _, a, b in rows]
    S = paired_stat(diffs)
    no15 = [a["psnr_mean"] - b["psnr_mean"] for c, a, b in rows if c != "case15"]
    S2 = paired_stat(no15) if len(no15) > 1 else None

    m6 = sum(a["psnr_mean"] for _, a, _ in rows) / len(rows)
    m10 = sum(b["psnr_mean"] for _, _, b in rows) / len(rows)
    al6 = sum(a["alpha_mean"] for _, a, _ in rows) / len(rows)
    al10 = sum(b["alpha_mean"] for _, _, b in rows) / len(rows)
    g6 = rows[0][1]["n_gaussians"]
    g10 = rows[0][2]["n_gaussians"]

    L = ["# 视角数消融 704 口径：6 图 vs 10 图（同一批 6 个 GT 视角）", "",
         f"> 由 `20_render_ablation_704.py` 渲染、`21_summarize_704.py` 汇总。n={S['n']}，"
         f"704×704 原生 PLY 渲染，竞品位姿。", "",
         "## 结论", "",
         f"- 6 图 {m6:.3f} / 10 图 {m10:.3f}，配对差 **{S['mean']:+.3f} dB**"
         f"（se={S['se']:.3f}，t={S['t']:.2f}，**p={S['p']:.3f}**，"
         f"95%CI [{S['lo']:+.3f}, {S['hi']:+.3f}]）",
         f"- 6 图胜 **{S['win']}/{S['n']}** 例"]
    if S2:
        L.append(f"- 剔除 case15（单视角崩溃）后：**{S2['mean']:+.3f} dB**"
                 f"（n={S2['n']}，p={S2['p']:.3f}，CI [{S2['lo']:+.3f}, {S2['hi']:+.3f}]）")
    L += [f"- 高斯 {g6:,} vs {g10:,}（{(g6 / g10 - 1) * 100:+.0f}%），"
          f"alpha {al6:.4f} vs {al10:.4f}",
          "",
          f"**判读**：{'无显著差异' if S['p'] >= 0.05 else '差异显著'}。"
          "注意 224 与 704 绝对数值不可比（同 case 可差 10 dB 以上），"
          "本表只用于与其他 704 结果比较。",
          "", "## 逐例", "",
          "| case | 10 图 | 6 图 | Δ(6−10) | alpha 6/10 |", "|---|---|---|---|---|"]
    for c, a, b in rows:
        L.append(f"| {c} | {b['psnr_mean']:.3f} | {a['psnr_mean']:.3f} | "
                 f"{a['psnr_mean'] - b['psnr_mean']:+.3f} | "
                 f"{a['alpha_mean']:.4f} / {b['alpha_mean']:.4f} |")
    if skipped:
        L += ["", "跳过（两臂未齐）：" + " ".join(skipped)]

    out = os.environ.get("OUT", os.path.join(root, "vcount_704_summary.md"))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n✅ -> {out}")


if __name__ == "__main__":
    main()

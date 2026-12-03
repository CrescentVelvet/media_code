#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比两个 ckpt 的 ctx 扫描结果，判断「能力提升」还是「只是吃更多视角」。

判据设计：
- 若 ctx2 也同步提升 → 模型从像素/几何先验变强（真正收敛方向）。
- 若只有 ctx6 提升、ctx2 不升 → 只是更会用额外视角，单点收益可能是拟合。
- 同时看逐场景配对差：有多少场景改善、改善幅度分布、有没有系统性倒退。

用法: python 59_compare_ctxscan.py <summaryA.json> <summaryB.json> [--names A,B]
"""
import argparse
import json
import sys


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", default="A,B")
    args = ap.parse_args()
    na, nb = args.names.split(",")[:2]

    A, B = load(args.a), load(args.b)
    ca, cb = A["ctx_counts"], B["ctx_counts"]
    if ca != cb:
        print("⚠️ ctx_counts 不同: %s vs %s" % (ca, cb))
    counts = [c for c in ca if c in cb]

    print("=" * 66)
    print("%s(step=%s)  vs  %s(step=%s)" % (na, A["step"], nb, B["step"]))
    print("场景数 %d / %d" % (A["n_scenes"], B["n_scenes"]))
    print("=" * 66)
    print("%-8s %12s %12s %10s" % ("ctx", na, nb, "Δ"))
    for c in counts:
        k = "ctx%d" % c
        va = A["per_ctx"][k]["psnr_mean"]
        vb = B["per_ctx"][k]["psnr_mean"]
        print("%-8s %12.6f %12.6f %+10.4f" % (k, va, vb, vb - va))

    print("\n--- 边际增益（各自内部，看是否饱和）---")
    for name, S in ((na, A), (nb, B)):
        prev = None
        seg = []
        for c in counts:
            cur = S["per_ctx"]["ctx%d" % c]["psnr_mean"]
            if prev is not None:
                seg.append("ctx%d→ctx%d %+.4f" % (prev[0], c, cur - prev[1]))
            prev = (c, cur)
        print("  %-10s %s" % (name, "  |  ".join(seg)))

    # 逐场景配对差
    common = sorted(set(A["per_scene"]) & set(B["per_scene"]))
    print("\n--- 逐场景配对差（%s 为基准，正值=%s 更好）---" % (na, nb))
    for c in counts:
        k = "ctx%d" % c
        diffs, skipped = [], 0
        for s in common:
            va = A["per_scene"][s].get(k, {}).get("psnr")
            vb = B["per_scene"][s].get(k, {}).get("psnr")
            if va is None or vb is None:
                skipped += 1
                continue
            diffs.append((vb - va, s))
        if not diffs:
            print("%-6s 无可比场景" % k)
            continue
        vals = [d for d, _ in diffs]
        n_up = sum(1 for d in vals if d > 1e-9)
        n_dn = sum(1 for d in vals if d < -1e-9)
        mean = sum(vals) / len(vals)
        worst = sorted(diffs)[:3]
        best = sorted(diffs, reverse=True)[:3]
        print("%-6s n=%2d  上升 %2d / 下降 %2d / 持平 %2d  meanΔ %+.4f  max|Δ| %.4f"
              % (k, len(vals), n_up, n_dn, len(vals) - n_up - n_dn, mean,
                 max(abs(v) for v in vals)))
        if skipped:
            print("        跳过 %d 个缺项" % skipped)
        print("        最好: %s" % ", ".join("%s %+.3f" % (s[:10], d) for d, s in best))
        print("        最差: %s" % ", ".join("%s %+.3f" % (s[:10], d) for d, s in worst))

    # 结论提示
    print("\n--- 判读 ---")
    k2, k6 = "ctx2", "ctx%d" % max(counts)
    d2 = B["per_ctx"][k2]["psnr_mean"] - A["per_ctx"][k2]["psnr_mean"]
    d6 = B["per_ctx"][k6]["psnr_mean"] - A["per_ctx"][k6]["psnr_mean"]
    print("  少视角(%s) 提升 %+.4f dB | 多视角(%s) 提升 %+.4f dB" % (k2, d2, k6, d6))
    if d2 > 0.05:
        print("  → 少视角同步改善：模型先验/几何理解在变强，不只是吃更多输入。")
    elif d6 > 0.05:
        print("  → 仅多视角改善：更像在利用额外视角，单点提升需谨慎解读。")
    else:
        print("  → 两档都基本持平：这一区间可能已进入平台。")
    ratio = (d2 / d6) if abs(d6) > 1e-9 else float("nan")
    print("  少视角增益 / 多视角增益 = %.2f" % ratio)


if __name__ == "__main__":
    main()

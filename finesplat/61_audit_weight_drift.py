#!/usr/bin/env python3
"""61 号：审查相邻 checkpoint 的 EMA 权重漂移量级。

用途：当评测 PSNR 出现反常跳变时，用它区分两类原因——
  - 权重几乎没动但指标大变 → 问题在评测侧（数据/口径/文件错配）；
  - 权重变动明显超出常态   → 训练真的离开了该状态。
判据不是绝对阈值，而是**与相邻区间的横向比较**：跳变区间的漂移若与常态区间相当，
就不能用"权重剧变"解释落差。

用法：python 61_audit_weight_drift.py --steps 20000 25000 30000 35000
"""
from __future__ import annotations

import argparse

import torch


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    na = a.float().norm()
    d = (a.float() - b.float()).norm()
    return float(d / na) if na > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", type=int,
                    default=[20000, 25000, 30000, 35000])
    ap.add_argument("--ckpt-dir", default="/home/velvet/ckpt/stage1_1a_ema")
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    ems = {}
    for s in args.steps:
        p = f"{args.ckpt_dir}/ckpt_{s:016d}_ema.pt"
        ems[s] = torch.load(p, map_location="cpu", weights_only=False)["ema"]
    print("参数张量数:", len(ems[args.steps[0]]))

    for a, b in zip(args.steps, args.steps[1:]):
        rs = []
        for k in ems[a]:
            va = ems[a][k]
            if torch.is_tensor(va) and va.is_floating_point():
                rs.append((rel(va, ems[b][k]), k))
        rs.sort(reverse=True)
        mean_r = sum(r for r, _ in rs) / len(rs)
        print(f"\n{a}->{b}  相对变化均值 {mean_r:.5f}  最大 {rs[0][0]:.4f}")
        print("  top:", [(k, round(r, 4)) for r, k in rs[: args.topk]])

    print("\n判读：把「跳变区间」的均值与「常态区间」并排看；"
          "量级相当即不能用权重剧变解释落差。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

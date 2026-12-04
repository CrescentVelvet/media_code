#!/usr/bin/env python3
"""62 号：从训练日志提取逐 step 的 PSNR / loss 趋势。

为什么需要它：评测曲线出现回落时，必须先分清是"评测侧问题"还是"训练真的变差"。
训练日志里的 psnr 是训练集内部口径（与留出集不可直接比数值），但**趋势可比**——
若训练侧同期也在掉，就排除了评测脚本、数据、文件错配。

日志会被终端折行（`Param update step:` 与 `psnr:` 常不在同一行），所以先按
step 标记切块，再从块内找 psnr，不能逐行正则硬配——这是本脚本第一版踩的坑。

用法：
    python 62_train_trend.py r2.log --bin 250
    python 62_train_trend.py r1.log r2.log --bin 1000
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict

STEP_RE = re.compile(r"Param update step:\s*(\d+)")
PSNR_RE = re.compile(r"psnr:\s*([0-9.]+)")
LOSS_RE = re.compile(r"loss:\s*([0-9.]+)")


def analyze(path: str, bin_size: int) -> None:
    txt = open(path, "rb").read().decode("utf-8", "ignore")
    # 折行：先把所有空白压成单空格，再按 step 标记切块
    flat = re.sub(r"\s+", " ", txt)
    blocks = re.split(r"Param update step:\s*", flat)

    buckets = defaultdict(lambda: {"p": [], "l": []})
    steps = []
    for b in blocks[1:]:
        m = re.match(r"(\d+)", b)
        if not m:
            continue
        s = int(m.group(1))
        head = b[:400]  # 该 step 的日志头，psnr 必在其中
        pm = PSNR_RE.search(head)
        if not pm:
            continue
        steps.append(s)
        bk = buckets[s // bin_size * bin_size]
        bk["p"].append(float(pm.group(1)))
        lm = LOSS_RE.search(head)
        if lm:
            bk["l"].append(float(lm.group(1)))

    if not steps:
        print(f"{path}: 没解析到 step/psnr，检查日志格式")
        return
    print(f"\n=== {path} ===  {len(steps)} 个采样点  step {steps[0]}→{steps[-1]}"
          f"  分箱 {bin_size}")
    print(f"{'区间':>9} {'n':>5} {'psnr':>8} {'loss':>8}")
    prev = None
    for k in sorted(buckets):
        v = buckets[k]["p"]
        m = sum(v) / len(v)
        l = sum(buckets[k]["l"]) / len(buckets[k]["l"]) if buckets[k]["l"] else float("nan")
        flag = "  <<< 骤降" if prev is not None and m - prev < -0.8 else ""
        print(f"{k:>9} {len(v):>5} {m:>8.3f} {l:>8.4f}{flag}")
        prev = m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--bin", type=int, default=250)
    args = ap.parse_args()
    for p in args.logs:
        analyze(p, args.bin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

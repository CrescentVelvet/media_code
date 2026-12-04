#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stage1_curve.py —— 从 1-a 训练日志抽曲线，输出 CSV + 文本摘要。

为什么单独写：MVP 的日志是**人读格式且会折行**（`loss:` 行末尾断在 `|` 后，
下一行接 `perceptual_loss:`），直接 grep 只能拿到一半指标。这里按「step 块」
解析：先认 `Forwad step: N`（作者拼写），再把块内用 `|` 分隔的 k: v 全部摊平。

用法：
  python stage1_curve.py <log> [--csv out.csv] [--window 200] [--step-window 1000]

--window 与 --step-window 的区别（曾踩坑）：
  --window N       按 **N 条日志记录** 切块。日志是 print_every=20 打印一次，
                   且前 ~100 步逐步打印，所以 500 条记录 ≠ 500 步，头段块内
                   步数极少、会被逐步打印的低分拉低均值。
  --step-window N  按 **真实训练步数** 分箱（floor(step/N)*N），推荐用这个。
"""
import argparse
import collections
import csv
import math
import re
import sys

STEP_RE = re.compile(r"For[a-z]*d step:\s+(\d+)")
KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*):\s*(-?[0-9.]+(?:e[+-]?\d+)?|-?nan|-?inf)",
                   re.I)
ITER_RE = re.compile(r"Iter Time:\s*([0-9.]+)s")
LR_RE = re.compile(r"LR:\s*([0-9.eE+-]+)")


def parse(path):
    """把日志切成 [{step, {k: v}}]，容忍折行与进度条覆盖。"""
    rows, cur = [], None
    pending = ""          # 折行的续接缓冲
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            m = STEP_RE.search(line)
            if m:
                if cur:
                    rows.append(cur)
                cur = {"step": int(m.group(1)), "vals": {}}
                pending = ""
                it = ITER_RE.search(line)
                if it:
                    cur["vals"]["iter_s"] = float(it.group(1))
                continue
            if cur is None:
                continue
            # 折行拼接：行尾是 "|" 或本行没有 step、且疑似续行
            text = (pending + " " + line) if pending else line
            pending = ""
            if text.rstrip().endswith("|"):
                pending = text
                continue
            for k, v in KV_RE.findall(text):
                try:
                    cur["vals"][k.lower()] = float(v)
                except ValueError:
                    pass
            lr = LR_RE.search(text)
            if lr:
                try:
                    cur["vals"]["lr"] = float(lr.group(1))
                except ValueError:
                    pass
    if cur:
        rows.append(cur)
    return rows


KEYS = ("loss", "l2_loss", "psnr", "perceptual_loss", "opacity_loss", "lr", "iter_s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--csv", default="")
    ap.add_argument("--window", type=int, default=200,
                    help="按 N 条日志记录切块的滚动均值（默认 200）；"
                         "注意记录数≠步数，要按步数分箱请用 --step-window")
    ap.add_argument("--step-window", type=int, default=0,
                    help="按真实步数分箱（如 1000 = 每 1000 步一个均值块），"
                         "优先于 --window")
    args = ap.parse_args()

    rows = parse(args.log)
    if not rows:
        print("没有解析到任何 step 块（日志格式可能变了，先看原始日志）")
        return 1

    print(f"共 {len(rows)} 个 step 块，step {rows[0]['step']} → {rows[-1]['step']}")
    # 每步到底有哪些键（判据：关键指标必须都在，否则解析有漏）
    allk = set()
    for r in rows:
        allk |= set(r["vals"])
    print(f"解析到的指标: {sorted(allk)}")
    miss = [k for k in ("loss", "psnr") if k not in allk]
    if miss:
        print(f"⚠️  缺关键指标 {miss} —— 解析可能不完整")

    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step"] + list(KEYS))
            for r in rows:
                w.writerow([r["step"]] + [r["vals"].get(k, "") for k in KEYS])
        print(f"CSV -> {args.csv}")

    # 分段滚动均值：把整段按窗口切块，看趋势（比逐点更能说明"在学"）
    if args.step_window > 0:
        w = args.step_window
        print(f"\n=== 每 {w} 训练步均值（按真实步数分箱）===")
        buckets = collections.defaultdict(list)
        for r in rows:
            buckets[int(math.floor(r["step"] / w) * w)].append(r)
    else:
        w = args.window
        print(f"\n=== 每 {w} 条记录均值（注意：记录数≠步数，"
              f"print_every=1 的头段会偏小）===")
        print("    按步数更准：加 --step-window 1000")
        buckets = {}
        for i in range(0, len(rows), w):
            chunk = rows[i:i + w]
            if len(chunk) < max(3, w // 10):
                continue
            buckets[chunk[0]["step"]] = chunk

    print(f"{'步区间':>18} " + " ".join(f"{k:>12}" for k in ("loss", "psnr", "iter_s")))
    for k in sorted(buckets):
        chunk = buckets[k]
        lo, hi = chunk[0]["step"], chunk[-1]["step"]
        cells = []
        for name in ("loss", "psnr", "iter_s"):
            vs = [c["vals"][name] for c in chunk if name in c["vals"]]
            cells.append(f"{sum(vs) / len(vs):12.4f}" if vs else f"{'-':>12}")
        print(f"{lo:>8}-{hi:<8} " + " ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())

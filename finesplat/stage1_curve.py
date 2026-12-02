#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stage1_curve.py —— 从 1-a 训练日志抽曲线，输出 CSV + 文本摘要。

为什么单独写：MVP 的日志是**人读格式且会折行**（`loss:` 行末尾断在 `|` 后，
下一行接 `perceptual_loss:`），直接 grep 只能拿到一半指标。这里按「step 块」
解析：先认 `Forwad step: N`（作者拼写），再把块内用 `|` 分隔的 k: v 全部摊平。

用法：
  python stage1_curve.py <log> [--csv out.csv] [--window 200]
"""
import argparse
import csv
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
                    help="滚动均值窗口（默认 200 步）")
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
    print(f"\n=== 每 {args.window} 步均值 ===")
    hdr = f"{'步区间':>18} " + " ".join(f"{k:>12}" for k in ("loss", "psnr", "iter_s"))
    print(hdr)
    for i in range(0, len(rows), args.window):
        chunk = rows[i:i + args.window]
        if len(chunk) < max(3, args.window // 10):
            continue
        lo, hi = chunk[0]["step"], chunk[-1]["step"]
        cells = []
        for k in ("loss", "psnr", "iter_s"):
            vs = [c["vals"][k] for c in chunk if k in c["vals"]]
            cells.append(f"{sum(vs) / len(vs):12.4f}" if vs else f"{'-':>12}")
        print(f"{lo:>8}-{hi:<8} " + " ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""解析 8 卡短跑日志 v2：兼容 Forwad/Forward 拼写、Iter Time 折行、dmon 注释表头。"""
import re, csv, os
from collections import Counter

BASE = "/data/00950754/output/stage1_8card"

def parse_log(name):
    txt = open(os.path.join(BASE, "logs", name), encoding="utf-8", errors="replace").read()
    steps = [int(m) for m in re.findall(r"For(?:wa|wo)rd step:\s*(\d+)", txt)]
    times = [float(m) for m in re.findall(r"Iter Time:\s*\n?\s*([0-9.]+)s", txt)]
    losses = re.findall(r"loss:\s*\n?\s*([0-9.eE+\-]+|nan|inf)", txt)
    fl = [float(x) for x in losses if re.match(r"^[0-9.]", x) and float(x) != 0.0]
    oom = len(re.findall(r"out of memory", txt, re.I))
    buckets = Counter(re.findall(r"\{0: \d+, 1: \d+, 2: \d+, 3: \d+\}", txt))
    print(f"== {name} ==")
    if steps:
        print(f" steps: unique={len(set(steps))} max={max(steps)}")
    if times:
        # 跳过前 20 个 warmup 再取均值/中位数
        steady = times[20:] if len(times) > 40 else times[-20:]
        print(f" iter_time: n={len(times)} steady_avg={sum(steady)/len(steady):.2f}s median={sorted(steady)[len(steady)//2]:.2f}s max={max(times):.2f}s")
    print(f" losses: nonzero_finite={len(fl)}/{len(losses)} tail5={[round(v,4) for v in fl[-5:]]}")
    print(f" oom={oom} buckets={dict(buckets)}")

def dmon_peak(name):
    path = os.path.join(BASE, "dmon", name)
    peaks = {}
    with open(path) as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    # 列: gpu sm mem enc dec jpg ofa fb bar1 ccpm -> fb 索引 7
    for l in lines:
        p = l.split()
        if len(p) < 8: continue
        try:
            gpu, fb = p[0], int(p[7])
        except ValueError:
            continue
        peaks[gpu] = max(peaks.get(gpu, 0), fb)
    mx = max(peaks.values()) if peaks else 0
    print(f"== dmon {name}: per-gpu peak fb MiB = {dict(sorted(peaks.items()))} max={mx} ({mx/1024:.1f} GiB)")

for log in ["1a.log", "1b.log", "1c.log"]:
    parse_log(log)
for d in ["1a.csv", "1b.csv", "1c.csv"]:
    dmon_peak(d)

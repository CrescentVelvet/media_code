# -*- coding: utf-8 -*-
"""parse_retest_speed.py —— 解析 1-c 重测日志的稳态步速与 dmon 显存峰值。"""
import csv
import pathlib
import re
import sys

BASE = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                    else "/data/00950754/output/stage1_retest_1c")
for tag in ("1c_kept_full", "1c_kept_b6", "1c_kept_b12"):
    log = (BASE / "logs" / f"{tag}.log").read_text(encoding="utf-8", errors="replace")
    times = [float(m) for m in re.findall(r"Iter [Tt]ime:\s*\n?\s*([0-9.]+)s", log)]
    steady = sorted(times[5:])
    med = steady[len(steady) // 2] if steady else 0
    mem = []
    dmon = BASE / "dmon" / f"{tag}.csv"
    if dmon.exists():
        for row in csv.reader(open(dmon)):
            if row and row[0].strip().isdigit() and int(row[7] or 0) > 0:
                mem.append(int(row[7]))
    peak = max(mem) / 1024 if mem else 0
    print(f"{tag}: n={len(times)} med={med:.2f}s "
          f"min={steady[0] if steady else 0:.2f}s "
          f"max={steady[-1] if steady else 0:.2f}s dmon_fb_peak={peak:.1f}GB")

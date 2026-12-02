#!/usr/bin/env python3
import re
for name in ["1a", "1b", "1c"]:
    txt = open(f"/data/00950754/output/stage1_8card/logs/{name}.log",
               encoding="utf-8", errors="replace").read()
    t = [float(x) for x in re.findall(r"Iter [Tt]ime:\s*\n?\s*([0-9.]+)s", txt)]
    s = sorted(t[20:])
    n = len(s)
    print(name, "n=", n,
          "median=", round(s[n // 2], 2),
          "p75=", round(s[int(n * .75)], 2),
          "p90=", round(s[int(n * .9)], 2),
          "mean=", round(sum(s) / n, 2))

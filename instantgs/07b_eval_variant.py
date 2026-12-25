# -*- coding: utf-8 -*-
"""07b_eval_variant.py — 07_tune_floaters.sh 的单变体评测（被调用，不单独用）。

同时算 train / test PSNR：
  - train 对齐 FineSplat 的「输入视角自身」口径
  - test 是 InstantGS 官方口径（每 8 张留 1 张）

用法：python 07b_eval_variant.py <model_dir> <iters> <variant> <desc> <extra_args>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def stats(md, tag, iters):
    d = md / tag / f"ours_{iters}"
    rd, gd = d / "renders", d / "gt"
    if not rd.exists():
        return 0, float("nan")
    ps = []
    for f in sorted(rd.glob("*.png")):
        g = gd / f.name
        if not g.exists():
            continue
        r = np.asarray(Image.open(f).convert("RGB")).astype(np.float64)
        gg = np.asarray(Image.open(g).convert("RGB")).astype(np.float64)
        m = ((r - gg) ** 2).mean()
        ps.append(10 * np.log10(255.0 ** 2 / m) if m > 0 else 99.0)
    return len(ps), (float(np.mean(ps)) if ps else float("nan"))


def main():
    md, iters, v, desc, extra = (Path(sys.argv[1]), sys.argv[2], sys.argv[3],
                                 sys.argv[4], sys.argv[5])
    rj = md / "results.json"
    if not rj.exists():
        print(f"{v} | {desc} | ❌ 无 results.json")
        return
    res = json.load(open(rj)).get(f"ours_{iters}", {})

    ntr, ptr = stats(md, "train", iters)
    nte, pte = stats(md, "test", iters)

    print(f"{v} | {desc:44s} | N={res.get('gaussian_number', 0):>8} | "
          f"t={res.get('train_time_sec', 0):5.2f}s | "
          f"train={ptr:6.2f}(n={ntr}) | test={pte:6.2f}(n={nte}) | {extra}")


if __name__ == "__main__":
    main()

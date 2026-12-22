#!/usr/bin/env python3
"""98_compose_extrap_grid.py — 把 97 号存下的目标帧渲染拼成每场景一张对比图：行 = GT / B / E6，列 = 1 内插 + 3 外推。

每格标 PSNR（GT 行标该帧到输入质心的距离 / 输入半径）。输出 <views>/grid_<key>.png，并写 grid_index.json
（每场景平均外推 PSNR、距离范围）给 96 号排页用。

Env：VIEWS_DIR（默认 D:/output/results/finesplat_results/extrap_eval/views）
WSL: ~/miniconda3/envs/finesplat/bin/python 98_compose_extrap_grid.py
"""
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402


def _p(path):
    if not os.path.exists(path) and len(path) > 2 and path[1:3] == ":/":
        alt = "/mnt/" + path[0].lower() + path[2:]
        if os.path.exists(os.path.dirname(alt)):
            return alt
    return path


VIEWS = Path(_p(os.environ.get("VIEWS_DIR", "D:/output/results/finesplat_results/extrap_eval/views")))
NAMES = {"B": "B (E3 C80K)", "E6": "E6 (e6mix2 120K)"}
INK, INK2 = "#1A2230", "#4A5568"


def _img(d, stem):
    for e in (".png", ".jpg"):
        if (d / f"{stem}{e}").is_file():
            return Image.open(d / f"{stem}{e}")
    raise FileNotFoundError(d / stem)

ZH = os.path.isfile("/mnt/c/Windows/Fonts/msyh.ttc")   # 蓝区没有微软雅黑时标签用英文


def main():
    for f in ("/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/msyhbd.ttc"):
        if os.path.isfile(f):
            font_manager.fontManager.addfont(f)
    if ZH:
        plt.rcParams["font.family"] = font_manager.FontProperties(fname="/mnt/c/Windows/Fonts/msyh.ttc").get_name()
    plt.rcParams["axes.unicode_minus"] = True
    summary = json.load(open(VIEWS / "summary.json", encoding="utf-8"))
    index = {}
    for key in sorted(summary):
        d = VIEWS / key
        tags = sorted(summary[key], key=lambda t: (0 if t.startswith("interp") else 1, summary[key][t]["frame"]))
        fig, axes = plt.subplots(3, len(tags), figsize=(4 * len(tags), 12.6), constrained_layout=True)
        for ci, tag in enumerate(tags):
            rec = summary[key][tag]
            for ri, who in enumerate(("gt", "B", "E6")):
                ax = axes[ri, ci]
                ax.imshow(_img(d, f"{tag}_{who}"))
                ax.set_xticks([]); ax.set_yticks([])
                if ri == 0:
                    kind = ("内插" if tag.startswith("interp") else "外推") if ZH else ("interp" if tag.startswith("interp") else "extrap")
                    ax.set_title(f"{kind} · {'帧' if ZH else 'frame'} {rec['frame']} · {'距离' if ZH else 'dist'} "
                                 f"{rec['dist_ratio']:.2f}× {'半径' if ZH else 'R'}", fontsize=13, color=INK)
                else:
                    lab = "B" if who == "B" else "E6"
                    ps = rec["psnr"].get(lab)
                    other = rec["psnr"].get("E6" if lab == "B" else "B")
                    txt = f"PSNR {ps:.2f} dB" if ps is not None else "—"
                    if lab == "E6" and ps is not None and other is not None:
                        txt += f"（{ps - other:+.2f}）"
                    ax.set_xlabel(txt, fontsize=14, fontweight="bold",
                                  color="#E07B1A" if lab == "E6" else "#1E4FA8")
                if ci == 0:
                    ax.set_ylabel("GT" if who == "gt" else NAMES[who], fontsize=14, fontweight="bold", color=INK)
        ex = [summary[key][t]["psnr"] for t in tags if t.startswith("extrap")]
        index[key] = {
            "extrap_B": float(np.mean([p["B"] for p in ex])), "extrap_E6": float(np.mean([p["E6"] for p in ex])),
            "ratio": [min(summary[key][t]["dist_ratio"] for t in tags), max(summary[key][t]["dist_ratio"] for t in tags)],
            "interp_B": next((summary[key][t]["psnr"]["B"] for t in tags if t.startswith("interp")), None),
            "interp_E6": next((summary[key][t]["psnr"]["E6"] for t in tags if t.startswith("interp")), None),
        }
        # 蓝区 → 本机链路只有 ~10 KB/s，默认存 JPEG；本机重跑可设 PNG=1
        if os.environ.get("PNG", "0") == "1":
            fig.savefig(VIEWS / f"grid_{key}.png", dpi=100)
        else:
            fig.savefig(VIEWS / f"grid_{key}.jpg", dpi=85, pil_kwargs={"quality": 88})
        plt.close(fig)
        print(f"🖼️ grid_{key}  extrap B {index[key]['extrap_B']:.2f} / E6 {index[key]['extrap_E6']:.2f}", flush=True)
    json.dump(index, open(VIEWS / "grid_index.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("GRID_DONE", len(index))


if __name__ == "__main__":
    main()

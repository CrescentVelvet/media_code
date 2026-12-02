#!/usr/bin/env python3
"""四模型（海思 / s1_p / s1_np / s1_sfm）横向统计，供文档与 PPT 回填。

不重新渲染，只读已生成的 summary_<tag>.csv 做算术：
  - 各模型 mean / median / min / max / alpha 均值 / 高斯数
  - 成对胜率与均值差（含 s1_sfm 相对另外三者的位置）
  - 位姿净贡献分解：竞品位姿 − DA3 位姿、SfM 位姿 − DA3 位姿、竞品位姿 − SfM 位姿

缺位处理：
  case6 无可用 SfM（2/10 帧）、case14 仅 9/10 帧 → s1_sfm 缺位。
  成对比较时只取两模型都有的 case，并在输出里标注 n，绝不把缺位当 0。

Env vars:
  OUT_ROOT  结果根（默认 /mnt/d/output/results/hisilicon_bench）
  JSON_OUT  可选，额外落一份 JSON（默认只打印）
"""
import csv
import json
import os
import statistics as st
import sys

ROOT = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
TAGS = [
    ("hisi", "海思竞品 stage-1"),
    ("fs_s1_p", "FineSplat s1（竞品位姿）"),
    ("fs_s1_np", "FineSplat s1（DA3 位姿）"),
    ("fs_s1_sfm", "FineSplat s1（SfM 位姿）"),
]


def load(tag):
    p = os.path.join(ROOT, f"summary_{tag}.csv")
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("status") != "ok":
                continue
            out[r["case"]] = {
                "psnr": float(r["psnr_mean"]),
                "alpha": float(r["alpha_mean"]) if r.get("alpha_mean") else None,
                "n_gaussians": int(r["n_gaussians"]) if r.get("n_gaussians") else None,
            }
    return out


def fmt(vals, key):
    v = [x[key] for x in vals if x[key] is not None]
    if not v:
        return "—"
    return f"{st.mean(v):.3f}"


def main():
    data = {t: load(t) for t, _ in TAGS}
    avail = [(t, lab) for t, lab in TAGS if data[t]]
    if len(avail) < 2:
        sys.exit("❌ 可用模型不足 2 个，先跑 02_run_batch")

    print("═" * 78)
    print("一、各模型总体（只统计 status=ok 的 case）")
    print("═" * 78)
    print(f"{'模型':<26} {'n':>3}  {'mean':>7} {'median':>7} {'min':>7} {'max':>7} "
          f"{'alpha':>7} {'高斯数':>10}")
    for t, lab in avail:
        v = list(data[t].values())
        ps = [x["psnr"] for x in v]
        al = [x["alpha"] for x in v if x["alpha"] is not None]
        ng = [x["n_gaussians"] for x in v if x["n_gaussians"] is not None]
        print(f"{lab:<26} {len(ps):>3}  {st.mean(ps):>7.3f} {st.median(ps):>7.3f} "
              f"{min(ps):>7.3f} {max(ps):>7.3f} "
              f"{(f'{st.mean(al):.4f}' if al else '—'):>7} "
              f"{(f'{st.mean(ng):,.0f}' if ng else '—'):>10}")

    print()
    print("═" * 78)
    print("二、成对比较（只取两模型都有结果的 case）")
    print("═" * 78)
    pairs = [("hisi", "fs_s1_p"), ("hisi", "fs_s1_np"), ("hisi", "fs_s1_sfm"),
             ("fs_s1_p", "fs_s1_np"), ("fs_s1_p", "fs_s1_sfm"), ("fs_s1_sfm", "fs_s1_np")]
    lab_of = dict(TAGS)
    rows = []
    for a, b in pairs:
        if not data.get(a) or not data.get(b):
            continue
        common = sorted(set(data[a]) & set(data[b]))
        if not common:
            continue
        d = [data[a][c]["psnr"] - data[b][c]["psnr"] for c in common]
        win = sum(1 for x in d if x > 0)
        rows.append({
            "a": a, "b": b, "n": len(common),
            "dmean": st.mean(d), "dmedian": st.median(d),
            "win": win, "lose": len(d) - win,
            "dmax": max(d), "dmin": min(d),
        })
        print(f"{lab_of[a]:<26} − {lab_of[b]:<26} n={len(common):>2}  "
              f"Δmean {st.mean(d):+7.3f}  Δmed {st.median(d):+7.3f}  "
              f"胜 {win:>2}/{len(common)}  区间 [{min(d):+.2f}, {max(d):+.2f}]")

    print()
    print("═" * 78)
    print("三、位姿净贡献分解（同一 backbone / 权重 / 分辨率，只换输入位姿）")
    print("═" * 78)
    decomp = []
    for a, b, lab in [("fs_s1_p", "fs_s1_np", "竞品位姿 − DA3 位姿"),
                      ("fs_s1_sfm", "fs_s1_np", "SfM 位姿 − DA3 位姿"),
                      ("fs_s1_p", "fs_s1_sfm", "竞品位姿 − SfM 位姿")]:
        if not data.get(a) or not data.get(b):
            continue
        common = sorted(set(data[a]) & set(data[b]))
        d = [data[a][c]["psnr"] - data[b][c]["psnr"] for c in common]
        win = sum(1 for x in d if x > 0)
        decomp.append({"label": lab, "n": len(common), "dmean": st.mean(d),
                       "win": win, "dmax": max(d), "dmin": min(d)})
        print(f"{lab:<22} n={len(common):>2}  Δmean {st.mean(d):+7.3f}  "
              f"胜 {win:>2}/{len(common)}  区间 [{min(d):+.2f}, {max(d):+.2f}]")
    print()
    print("读法：竞品位姿 vs SfM 的差值反映「端侧宣称位姿」相对离线 SfM 的精度差；")
    print("      SfM vs DA3 的差值反映单目预测相对多视几何的精度差。")

    # 缺位说明
    print()
    print("═" * 78)
    print("四、缺位清单")
    print("═" * 78)
    for t, lab in avail:
        all_cases = set()
        p = os.path.join(ROOT, f"summary_{t}.csv")
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                all_cases.add(r["case"])
        miss = sorted(all_cases - set(data[t]))
        if miss:
            print(f"{lab}: 缺 {len(miss)}/{len(all_cases)} → {', '.join(miss)}")
        else:
            print(f"{lab}: 覆盖完整 {len(all_cases)}/{len(all_cases)}")

    if os.environ.get("JSON_OUT"):
        out = {
            "models": {t: {"n": len(data[t]),
                           "mean": st.mean([x["psnr"] for x in data[t].values()]),
                           "median": st.median([x["psnr"] for x in data[t].values()]),
                           "min": min(x["psnr"] for x in data[t].values()),
                           "max": max(x["psnr"] for x in data[t].values())}
                       for t, _ in avail},
            "pairs": rows, "decomp": decomp,
        }
        with open(os.environ["JSON_OUT"], "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n📄 {os.environ['JSON_OUT']}")


if __name__ == "__main__":
    main()

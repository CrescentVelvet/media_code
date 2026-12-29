#!/usr/bin/env python3
"""75_build_eval_summary.py — 把海思 v2 上所有评测结果汇总成一份 markdown。

数字全部从产物现算（log.log / summary_*.json / *.csv / flops_patch_gpp.json / gate1_v2/*.json），
不手抄。用法：python 75_build_eval_summary.py [--out <md 路径>]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics as st

R = "D:/output/results/hisilicon_bench"
HISI = 24.5923

# (显示名, 产物目录或 csv 列, 训练步数, 输入, 配方, 备注)
MODELS = [
    ("海思竞品", "csv:hisi", "—", 704, "竞品 stage1", "基准；1,240,064 高斯，SH degree 3"),
    ("FineSplat 原版", "csv:fs224", "官方", 224, "p4/gpp4", "125,440 高斯"),
    ("448 增训 B001", "csv:fs448", "46K", 448, "p4/gpp4", "501,760 高斯"),
    ("896 增训 B002", "csv:b002", "46K", 896, "p4/gpp4", "2,007,040 高斯"),
    ("B003（E3）", "csv:b003", "80K", 448, "p8/gpp64", "2,007,040 高斯"),
    ("B004（E4 depth3x）", "b004_e4_40k", "40K", 448, "p8/gpp64 · 6/12/24 层", "已判负归档；步数与 B003 不同"),
    ("E5 cascade", "b005_e5_80k", "80K", 448, "p8/gpp64 · 3×14 层", "与 B003 同步数"),
    ("E6-1 depth-supervision", "e6_depthsup_120k", "120K", 448, "p8/gpp64", "混合臂（DL3DV + Hypersim 各半）"),
    ("E7 alpha_bg", "e7_alpha_bg_80k", "E3 80K + 续训 80K", 448, "p8/gpp64", "随机背景 + alpha_dense_loss；非同步数"),
    ("E8 6K", "e8_768_6k", "6K", 768, "p8/gpp16", "bias −6.9 / −2.0"),
    ("E8 10K（6K+4K）", "e8_768_6k_4k", "10K", 768, "p8/gpp16", "同上"),
    ("E8 26K（6K+20K）", "e8_768_26k", "26K", 768, "p8/gpp16", "同上"),
    ("E8 40K（E8-1-A2）", "e8_768_40k", "40K", 768, "p8/gpp16", "设计值 −5.5137 / +4.0，独立起训，非 26K 续训"),
    ("E8-1-A1 50K（E6-2 起点）", "e8a1_50k_v2", "50K", 768, "p8/gpp16", "bias −6.9 / −2.0"),
    ("E6-2-A1 20K", "e6_2_a1_20k", "20K", 768, "p8/gpp16", "深度 + 外观联合"),
    ("E6-2-A1 40K", "e6_2_a1_40k", "40K", 768, "p8/gpp16", ""),
    ("E6-2-A1 60K", "e6_2_a1_60k", "60K", 768, "p8/gpp16", ""),
    ("E6-2-A2 20K", "e6_2_a2_20k", "20K", 768, "p8/gpp16", "depth-only，RGB 头未训，PSNR 不可与其它臂比"),
    ("E6-2-A2 40K", "e6_2_a2_40k", "40K", 768, "p8/gpp16", "同上"),
    ("E6-2-A2 60K", "e6_2_a2_60k", "60K", 768, "p8/gpp16", "同上；B2/B3 的起点"),
    ("E6-2-B1 4K", "e6_2_b1_4k", "4K", 768, "p8/gpp16", "从 A1 60K 起，V1，主干可训；选档 4K"),
    ("E6-2-B2 60K", "e6_2_b2_60k", "60K", 768, "p8/gpp16", "从 A2 60K 起，颜色清零 + V1；仅作对照"),
    ("E6-2-B3 10K", "e6_2_b3_10k", "10K", 768, "p8/gpp16", "从 A2 60K 起，几何严格冻结只训颜色；选档 10K"),
    ("E6-2-B3 12K", "e6_2_b3_12k", "12K", 768, "p8/gpp16", "与 10K 几乎相同"),
    ("E6-2-B4 8K", "e6_2_b4_8k", "8K", 768, "p8/gpp16", "从 A1 60K 起，几何严格冻结只训颜色；选档 8K"),
    ("E6-2-B4 12K", "e6_2_b4_12k", "12K", 768, "p8/gpp16", "与 8K 几乎相同"),
]
ACC = [("E8 26K 新位姿", "e8_768_26k_accpose", "e8_768_26k"),
       ("E8 40K 新位姿", "e8_768_40k_accpose", "e8_768_40k")]


def self_psnr(run):
    v = []
    for lg in glob.glob(os.path.join(R, run, "case*", "log.log")):
        m = re.search(r"self\s+PSNR = ([0-9.]+)", open(lg, encoding="utf-8", errors="replace").read())
        if m:
            v.append(float(m.group(1)))
    return v


def alpha(run):
    p = os.path.join(R, f"summary_{run}_704.json")
    if os.path.isfile(p):
        return json.load(open(p, encoding="utf-8")).get("alpha_mean")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="EVAL_SUMMARY.md")
    a = ap.parse_args()
    csvs = {}
    for f in ("fiveway.csv", "sixway.csv"):
        p = os.path.join(R, f)
        if os.path.isfile(p):
            for r in csv.DictReader(open(p, encoding="utf-8")):
                for k, v in r.items():
                    if k != "case":
                        csvs.setdefault(k, {})[r["case"]] = float(v)
    L = []
    L.append("# 海思端侧 v2 评测汇总（34 例）\n")
    L.append("> 本文件由 `hisilicon_bench/75_build_eval_summary.py` 从产物现算生成，改产物后重跑即可更新。")
    L.append("> 口径：海思端侧重建拍摄数据 v2，34 例 × 10 输入视角；输入分辨率各自原生；**渲染统一 704×704**；")
    L.append("> 整图 PSNR、alpha 合成白底、无 mask；**输入视角自一致（self）**，不是留出视角。")
    L.append("> 位姿：除「§2 新位姿」外全部用 v2 的 `cameras_mvp.json`。\n")
    L.append("## 1. 主表 · 旧位姿 v2\n")
    L.append("| 模型 | 训练 | 输入 | 配方 | self PSNR@704 | 相对海思 | alpha 均值 | n | 备注 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name, src, steps, res, recipe, note in MODELS:
        if src.startswith("csv:"):
            v = list(csvs.get(src[4:], {}).values())
        else:
            v = self_psnr(src)
        if not v:
            L.append(f"| {name} | {steps} | {res} | {recipe} | — | — | — | 0 | {note} |")
            continue
        m = st.mean(v)
        al = alpha(src) if not src.startswith("csv:") else None
        L.append(f"| {name} | {steps} | {res} | {recipe} | **{m:.4f}** | {m - HISI:+.4f} | "
                 f"{'%.4f' % al if al is not None else '—'} | {len(v)} | {note} |")
    L.append("")
    L.append("## 2. 新位姿 v3_accpose（同事重估，34 例中 6 例有实质修正）\n")
    L.append("| 模型 | 旧位姿 | 新位姿 | 差 |")
    L.append("|---|---|---|---|")
    for name, new, old in ACC:
        vo, vn = self_psnr(old), self_psnr(new)
        if vo and vn:
            L.append(f"| {name} | {st.mean(vo):.4f} | **{st.mean(vn):.4f}** | {st.mean(vn) - st.mean(vo):+.4f} |")
    L.append("\n海思 PLY 是旧位姿重建的，换新位姿渲染会大幅错位（case12 23.2→13.7），所以海思臂只能用旧位姿。\n")
    L.append("## 3. 算力（50 号，单卡 3090，10 视角纯前向）\n")
    fl = json.load(open(os.path.join(R, "flops_patch_gpp.json"), encoding="utf-8"))
    L.append("| 配置 | 输入 | 层数 | patch | gpp | token/视角 | 高斯总数 | 参数量 | GFLOPs | 时延(s) | 显存GiB | 时延来源 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in fl["results"]:
        L.append(f"| {r['note']} | {r['in_res']} | {r.get('n_layers','—')} | {r['patch']} | {r['gpp']} | "
                 f"{r['tokens_per_view']:,} | {r['n_gaussians_total']:,} | {r['n_param']/1e6:.2f} M | {r['gflops']:,.1f} | "
                 f"{r.get('fwd_sec', float('nan')):.3f} | {r.get('mem_gib', float('nan')):.2f} | {r.get('timing_source','—')} |")
    L.append("\n海思竞品只有产物 PLY、无推理代码，FLOPs / 参数量不可测。\n")
    g = os.path.join(R, "gate1_v2")
    cons = {}
    for f in sorted(glob.glob(os.path.join(g, "cons91_*.json"))):
        p = os.path.join(g, f)
        if os.path.isfile(p):
            for lab, v in json.load(open(p, encoding="utf-8"))["ckpts"].items():
                cons[lab] = v["rows"]
    if cons:
        L.append("## 4. E6-2 几何闸门（本机用海思 v2；90 号需 Hypersim GT 深度，本机跑不了）\n")
        L.append("91 号跨视角一致性（v2 每 case 10 帧，改 **8 输入 / 2 目标**，34 例均值）\n")
        L.append("| ckpt | 一致性 AbsRel↓ | p90↓ | dist cv↓ | 目标视角 PSNR |")
        L.append("|---|---|---|---|---|")
        order = ["B_start", "A1_20000", "A1_40000", "A1_60000", "A2_20000", "A2_40000", "A2_60000",
                 "B2_60000"]
        for lab in order + sorted(k for k in cons if k not in order):
            rows = cons.get(lab, [])
            if not rows:
                continue
            m = lambda k: st.mean(r[k] for r in rows if r.get(k) is not None)
            L.append(f"| {lab} | {m('cons_absrel'):.4f} | {m('cons_p90'):.4f} | {m('dist_cv'):.4f} | {m('psnr'):.2f} |")
        L.append("\n71 号高斯分布（前 6 场景，输入 768，无渲染）\n")
        L.append("| ckpt | depth_z 中位 | depth_z p10 | depth_z p90 | scale 中位 | scale p90 |")
        L.append("|---|---|---|---|---|---|")
        for lab in ("B_start", "A1_20000", "A1_40000", "A1_60000", "A2_20000", "A2_40000", "A2_60000",
                    "B2_60000", "B3_12000"):
            p = os.path.join(g, f"diag_{lab}.json")
            if not os.path.isfile(p):
                continue
            tl = json.load(open(p, encoding="utf-8"))["ckpt_diag"]["timeline"]
            if not tl:
                continue
            t = tl[-1]
            p90 = st.mean(s["depth_z"]["p90"] for s in t["per_scene"]) if t.get("per_scene") else float("nan")
            L.append(f"| {lab} | {t['depth_z_median']:.3f} | {t['depth_z_p10']:.3f} | {p90:.3f} | "
                     f"{t['scale_exp_median']:.4f} | {t['scale_exp_p90']:.4f} |")
        L.append("\nB2 60K 的 dist / scale 比 A2 大一个量级：V1 的 xyz detach 没有阻止几何回到大尺度分布。\n")
    L.append("## 5. 读表时必须带的限定\n")
    L.append("- A2 是 depth-only，RGB 头没训，PSNR 垫底是设计使然；B 段各臂的数据配比和步数也不同，PSNR 只回答「颜色恢复到什么程度 / 有没有坏」，不能直接比优劣。")
    L.append("- E7 / E6-2-A1 / E8 各档都是「E3 C80K 起 + 再训」，与 B003 非同步数；同家族内部才是同步数对照。")
    L.append("- E8 40K 与 26K 是两次独立训练，bias 谱系不同（40K 用设计值），不可当续训关系读。")
    L.append("- 海思每 case 仅 10 帧，没有真留出；PSNR 只能验证「模型没坏」，不能判几何作弊。")
    L.append("- 91 号的 8 输入 / 2 目标是 v2 专用口径，与 DL3DV 上的 10+10 不可直接比。\n")
    L.append("## 6. 产物索引\n")
    L.append("- 产物根：`D:\\output\\results\\hisilicon_bench\\`（各臂 `<run>/caseN/`：PLY、`*_2x2.png`、`log.log`、`metrics_*.json`）")
    L.append("- 重建点云（按臂整理）：`D:\\dataset\\实验结果\\*-重建ply\\`")
    L.append("- PPT：`D:\\ppt\\`（20261223-…E8-40K新旧位姿.pptx、20261221-…E8-新旧位姿.pptx 等）")
    L.append("- 细节与踩坑：`hisilicon_bench/EXPERIMENTS.md`（按日期倒序）、`BENCHMARK_PLAYBOOK.md`（操作手册）")
    L.append("- 汇总脚本：`hisilicon_bench/75_build_eval_summary.py`\n")
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print(f"✅ {a.out}（{len(L)} 行）")


if __name__ == "__main__":
    main()
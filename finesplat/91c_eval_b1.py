#!/usr/bin/env python3
"""91c_eval_b1.py —— E6-2-B1 选档（dev 8 场景）+ 36 场景配对评测（与 B3/B4 的 91b 同口径）。

B1 是完整模型续训（V1 只截断渲染副本 xyz 的梯度，共享特征与外观仍可训），不满足 91b 的
「颜色行冻结」假设，也没有训练期 validation.jsonl，所以本脚本做两件事：

  ① 选档：对每个候选 ckpt，在 B3/B4 验证用的同一批 8 个 DL3DV 场景（val 清单末 8 个）上，
     用 91b.evaluate 的同一渲染/指标路径（10 输入 + 10 留出，pick_views rng=777+i）算
     heldout PSNR 的场景均值，取最高者为 selected；
  ② 配对评测：在 91b 的同一批 24 DL3DV + 12 Hypersim 窗口上，用 91b.evaluate / report 算
     self / heldout PSNR 与几何指标（DL3DV: cons_absrel / cons_n；Hypersim: in_mae_m /
     tgt_mae_m / tgt_cov / tgt_floater），并对参照（E8-50K、A1-60K、B4-8K）做 2000 次
     bootstrap 配对（seed 777），逐 (模型 − 参照) 写 paired_extra.json。

用法（单卡）：
  python 91c_eval_b1.py --repo <2Xplat_e8> --cfg <B1 训练 yaml> --out <评测输出目录> \
      --val <DL3DV test 清单，末 8 个为 dev> --hs <Hypersim test 清单> \
      --ref E8_50K=<ckpt> --ref A1_60K=<ckpt> --ref B4_8K=<ckpt> \
      --ckpt B1_4K=<ckpt> --ckpt B1_8K=<ckpt> ... --pair-always B1_4K,B1_8K,B1_60K
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

e91 = importlib.import_module("91_eval_depth_consistency")
e90 = e91.e90
b91 = importlib.import_module("91b_eval_color_only")

DEV_N = 8


def read_list(path: Path):
    return [(path.parent / s.strip()).resolve() for s in path.read_text().splitlines()
            if s.strip() and not s.lstrip().startswith("#")]


def parse_label_path(items):
    out = []
    for s in items:
        if "=" not in s:
            raise SystemExit(f"❌ 需要 标签=路径: {s}")
        label, path = s.split("=", 1)
        out.append((label, Path(path).resolve()))
    return out


def dev_windows(val_paths, n_dev):
    """val 清单末 n_dev 个场景；窗口与 91b.windows 完全同一写法（rng = 777 + 序号）。"""
    cases = []
    for path in val_paths[-n_dev:]:
        frames = e90.mod70.load_frames(str(path))
        if len(frames) < 20:
            raise ValueError(f"❌ dev 场景帧数不足 20: {path}")
        inp, tgt = e90.pick_views(len(frames), 10, 10, np.random.default_rng(777 + len(cases)))
        if set(inp) & set(tgt) or len({frames[i]["file_path"] for i in inp + tgt}) != 20:
            raise ValueError(f"❌ dev 窗口输入/留出有重复帧: {path}")
        cases.append((path.parent.name, path, frames, inp, tgt))
    return cases


@torch.no_grad()
def dev_select(models, dev_cases, device):
    """每个候选 ckpt 在 dev 8 场景上算 heldout PSNR 场景均值（91b.evaluate 同口径）。"""
    scores = {}
    for label, path in models:
        model, mcfg, _ = e90.mod70.build_model(REPO, str(CFG), str(path), 768, False, device)
        rows = b91.evaluate(model, mcfg, dev_cases, False)
        vals = [r["metrics"]["heldout"] for r in rows]
        if not all(np.isfinite(vals)):
            raise ValueError(f"❌ {label} dev 分数非有限")
        scores[label] = dict(path=str(path), heldout_mean=float(np.mean(vals)),
                             self_mean=float(np.mean([r["metrics"]["self"] for r in rows])),
                             cons_absrel_mean=float(np.mean([r["metrics"]["cons_absrel"] for r in rows])),
                             scenes=[dict(scene=r["scene"], **r["metrics"]) for r in rows])
        print(f"  [select] {label:9s} dev heldout={scores[label]['heldout_mean']:.4f} "
              f"self={scores[label]['self_mean']:.4f} cons_absrel={scores[label]['cons_absrel_mean']:.4f} "
              f"({path.name})", flush=True)
        del model, mcfg
        torch.cuda.empty_cache()
    return scores


def pair_delta(x, ref):
    x = np.asarray(x, dtype=float)
    r = np.asarray(ref, dtype=float)
    d = x - r
    ci = np.percentile(np.random.default_rng(777).choice(d, (2000, len(d))).mean(1), [2.5, 97.5])
    return dict(mean=float(x.mean()), ref_mean=float(r.mean()), delta=float(d.mean()),
                ci95=[float(ci[0]), float(ci[1])], wins=int((d > 0).sum()), n=int(len(d)))


def main():
    global REPO, CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cfg", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True, help="DL3DV test 清单；末 8 个场景为 dev")
    ap.add_argument("--hs", type=Path, required=True)
    ap.add_argument("--ckpt", action="append", default=[], help="候选 标签=路径（参与选档）")
    ap.add_argument("--ref", action="append", default=[], help="参照 标签=路径（只评测不选档）")
    ap.add_argument("--pair-always", default="B1_4K,B1_8K,B1_60K",
                    help="除 selected 外，配对评测必含的候选标签（逗号分隔）")
    ap.add_argument("--n-dl", type=int, default=24)
    ap.add_argument("--n-hs", type=int, default=12)
    ap.add_argument("--skip-paired", action="store_true")
    a = ap.parse_args()

    # build_model 会 os.chdir 到 2Xplat 仓：所有路径必须在第一次建模型前解析成绝对路径
    a.val, a.hs, a.out = a.val.resolve(), a.hs.resolve(), a.out.resolve()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    REPO, CFG = str(a.repo.resolve()), str(a.cfg.resolve())
    refs = parse_label_path(a.ref)
    cands = parse_label_path(a.ckpt)
    if not cands:
        raise SystemExit("❌ 至少给一个 --ckpt 候选")
    if not refs:
        raise SystemExit("❌ 至少给一个 --ref 参照（首个作为配对基准）")
    for label, path in refs + cands:
        if not path.is_file():
            raise SystemExit(f"❌ 权重不存在: {label}={path}")
    labels_all = [l for l, _ in refs + cands]
    if len(set(labels_all)) != len(labels_all):
        raise SystemExit(f"❌ 标签重复: {labels_all}")

    os.environ.pop("HISI_B200_ENTRY", None)
    os.environ.pop("ABC_ALLOW_UNEXPECTED", None)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")

    # ① 选档
    val_paths = read_list(a.val)
    if len(val_paths) < DEV_N:
        raise SystemExit(f"❌ val 清单只有 {len(val_paths)} 个场景，不够 {DEV_N}")
    dev_cases = dev_windows(val_paths, DEV_N)
    print(f"🚀 [B1 选档] dev={DEV_N} 场景（val 清单末 {DEV_N} 个），候选 {len(cands)} 个", flush=True)
    scores = dev_select(cands, dev_cases, device)
    selected = max(scores, key=lambda k: scores[k]["heldout_mean"])
    sel_path = Path(scores[selected]["path"])
    sel = dict(dev_scenes=[c[0] for c in dev_cases], metric="heldout PSNR (91b.evaluate, mean over 8 dev scenes)",
               scores=scores, selected=selected, selected_path=str(sel_path),
               selected_heldout=scores[selected]["heldout_mean"])
    (out / "selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"✅ [B1 选档] selected={selected} dev heldout={scores[selected]['heldout_mean']:.4f}", flush=True)
    if a.skip_paired:
        print("🎉 B1_SELECT_DONE skip_paired", flush=True)
        return

    # ② 配对评测：refs + selected + pair-always 指定的候选（按标签去重）
    always = {s.strip() for s in a.pair_always.split(",") if s.strip()}
    chosen = list(refs) + [(selected, sel_path)]
    for label, path in cands:
        if label in always and label != selected:
            chosen.append((label, path))
    labels = [c[0] for c in chosen]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"❌ 配对标签重复: {labels}")

    print(f"🚀 [B1 配对] 模型 {len(chosen)} 个: {labels}", flush=True)
    cases = {"DL3DV": b91.windows(a.val, a.n_dl, False), "Hypersim": b91.windows(a.hs, a.n_hs, True)}
    dev_keys = {c[0] for c in dev_cases}
    if dev_keys & {x[0] for x in cases["DL3DV"]}:
        raise SystemExit("❌ DL3DV 测试集窗口与 dev 选档场景重合")

    results, first = {}, refs[0][0]
    for label, path in chosen:
        model, mcfg, _ = e90.mod70.build_model(REPO, CFG, str(path), 768, False, device)
        results[label] = {"path": str(path)}
        for domain, samples in cases.items():
            rows = b91.evaluate(model, mcfg, samples, domain == "Hypersim")
            summary = b91.report(rows, rows if label == first else results[first][domain]["rows"])
            results[label][domain] = dict(rows=rows, summary=summary)
            print(f"  {label:10s} {domain:8s} " + " ".join(
                f"{k}={v['mean']:.4f}" for k, v in summary.items()), flush=True)
        del model, mcfg
        torch.cuda.empty_cache()

    # 附：每个 (模型 − 参照) 的逐场景配对差（mean / delta / 95% CI / 胜场）
    extra = {}
    for a_label in labels:
        for r_label in [r[0] for r in refs]:
            if a_label == r_label:
                continue
            key = f"{a_label} - {r_label}"
            extra[key] = {}
            for domain in cases:
                a_rows = results[a_label][domain]["rows"]
                r_rows = results[r_label][domain]["rows"]
                extra[key][domain] = {
                    k: pair_delta([r["metrics"][k] for r in a_rows], [r["metrics"][k] for r in r_rows])
                    for k in a_rows[0]["metrics"]
                }
    tmp = out / "paired.json.part"
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(out / "paired.json")
    tmp = out / "paired_extra.json.part"
    tmp.write_text(json.dumps(extra, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(out / "paired_extra.json")
    print(f"🎉 B1_EVAL_DONE selected={sel_path.name} models={labels}", flush=True)


if __name__ == "__main__":
    main()

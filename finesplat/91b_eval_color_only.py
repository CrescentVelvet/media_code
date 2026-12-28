#!/usr/bin/env python3
"""B3 配对评测。复用 90/91 的几何定义，强制按父目录和帧号对齐，漏例即失败。"""
import argparse
import importlib
import json
import os
from pathlib import Path

import numpy as np
import torch

e91 = importlib.import_module("91_eval_depth_consistency")
e90 = e91.e90
HEAD = "gaussian_decoder.1.weight"


def check_frozen(init, final):
    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["ema"]
    a, b = load(init), load(final)
    if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a if k != HEAD):
        raise RuntimeError("❌ 非高斯头权重变化或键集合不符")
    changed = (a[HEAD] != b[HEAD]).any(dim=1)
    rgb = torch.arange(368).remainder(23)
    if changed.shape != rgb.shape or not changed.any() or (changed & ((rgb < 3) | (rgb >= 15))).any():
        raise RuntimeError("❌ 非颜色行发生变化或颜色未更新")
    print(f"✅ 非颜色权重逐项相同，颜色变化 {int(changed.sum())}/192 行", flush=True)


def select(out):
    scores = {}
    for line in (out / "validation.jsonl").read_text().splitlines():
        row = json.loads(line)
        path = out / f"ckpt_{row['step']:016d}.pt"
        if path.is_file():
            scores[path] = row["means"]["heldout"]
    if not scores:
        raise ValueError("❌ 未找到已验证的颜色权重")
    return max(scores, key=scores.get)


def windows(manifest, limit, hs):
    seen, cases = set(), []
    for f in e90.resolve_scene_paths(str(manifest)):
        path = Path(f)
        key = path.stem.split("__")[0] if hs else path.parent.name
        if key in seen:
            continue
        frames = e90.mod70.load_frames(f)
        if len(frames) < 20:
            continue
        inp, tgt = e90.pick_views(len(frames), 10, 10, np.random.default_rng(777 + len(cases)))
        if set(inp) & set(tgt) or len({frames[i]["file_path"] for i in inp + tgt}) != 20:
            raise ValueError(f"❌ {path} 输入/留出有重复帧")
        seen.add(key)
        cases.append((key, path, frames, inp, tgt))
        if len(cases) == limit:
            return cases
    raise ValueError(f"❌ {manifest} 独立场景只有 {len(cases)} 个，要求 {limit}")


@torch.no_grad()
def evaluate(model, cfg, cases, hs):
    rows = []
    fn = e90.evaluate_ckpt if hs else e91.evaluate_ckpt_no_gt
    g = cfg.model.gaussians
    for key, path, frames, inp, tgt in cases:
        rec = fn(model, cfg, frames, str(path.parent), inp, tgt, 768, "cuda",
                 float(g.near_plane), float(g.far_plane), int(g.opacity_degree))
        x, y, _, gt = e90.build_scene(frames, str(path.parent), inp, inp, 768, cfg, "cuda")
        _, render = e90.gaussians_of(model, x, y)
        fields = ("in_mae_m", "tgt_mae_m", "tgt_cov", "tgt_floater") if hs else ("cons_absrel", "cons_n")
        row = {k: float(rec[k]) for k in fields}
        row.update(self=e90.psnr_of(render, gt), heldout=float(rec["psnr"]))
        if not all(np.isfinite(v) for v in row.values()):
            raise ValueError(f"❌ {key} 指标非有限")
        rows.append(dict(scene=key, source=str(path), inputs=inp, targets=tgt, metrics=row))
    return rows


def report(rows, ref):
    summary = {}
    for key in rows[0]["metrics"]:
        x = np.array([r["metrics"][key] for r in rows])
        d = x - np.array([r["metrics"][key] for r in ref])
        ci = np.percentile(np.random.default_rng(777).choice(d, (2000, len(d))).mean(1), [2.5, 97.5])
        summary[key] = dict(mean=float(x.mean()), delta_vs_first=float(d.mean()), ci95=ci.tolist())
    return summary


def main():
    ap = argparse.ArgumentParser()
    for k in ("repo", "cfg", "init", "out", "hs", "dl"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--ref", action="append", default=[], help="标签=绝对路径")
    ap.add_argument("--n-hs", type=int, default=12)
    ap.add_argument("--n-dl", type=int, default=24)
    a = ap.parse_args()
    out = a.out.resolve()
    selected = select(out)
    check_frozen(a.init, selected)
    refs = [(label, Path(path).resolve()) for label, path in (s.split("=", 1) for s in a.ref)]
    tag = os.getenv("B3_TAG", "B3")          # B3 = 从 A2 起；B4 = 从 A1 起，同一冻结配方
    refs.extend([(os.getenv("B3_INIT_LABEL", "A2"), a.init.resolve()), (f"{tag}_val", selected)])
    last = sorted(out.glob("ckpt_*.pt"))[-1]
    if last != selected:
        check_frozen(a.init, last)
        refs.append((f"{tag}_last", last))
    cases = {"DL3DV": windows(a.dl, a.n_dl, False), "Hypersim": windows(a.hs, a.n_hs, True)}
    validation = {s["scene"] for line in (out / "validation.jsonl").read_text().splitlines()
                  for s in json.loads(line)["scenes"]}
    if validation & {x[0] for x in cases["DL3DV"]}:
        raise ValueError("❌ DL3DV 测试与选档验证重合")
    os.environ.pop("HISI_B200_ENTRY", None)
    os.environ.pop("ABC_ALLOW_UNEXPECTED", None)
    torch.backends.cudnn.deterministic = True
    repo, cfgpath = str(a.repo.resolve()), str(a.cfg.resolve())
    results, first = {}, refs[0][0]
    for label, path in refs:
        if label in results:
            raise ValueError(f"❌ 标签重复 {label}")
        model, cfg, _ = e90.mod70.build_model(repo, cfgpath, str(path), 768, False, torch.device("cuda"))
        results[label] = {"path": str(path)}
        for domain, samples in cases.items():
            rows = evaluate(model, cfg, samples, domain == "Hypersim")
            summary = report(rows, rows if label == first else results[first][domain]["rows"])
            results[label][domain] = dict(rows=rows, summary=summary)
            print(label, domain, {k: round(v["mean"], 5) for k, v in summary.items()}, flush=True)
        del model
        torch.cuda.empty_cache()
    tmp = out / "paired.json.part"
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(out / "paired.json")
    print(f"🎉 {os.getenv('B3_TAG', 'B3')}_EVAL_DONE selected={selected.name}", flush=True)


if __name__ == "__main__":
    main()

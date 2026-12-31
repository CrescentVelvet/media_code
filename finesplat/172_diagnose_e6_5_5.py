#!/usr/bin/env python3
"""E6-5-5 独立监督冲突诊断。只读 A1，固定两源训练窗口，逐场景求梯度，不建优化器。"""
import importlib
import math
import statistics

import numpy as np
import torch

train = importlib.import_module("171_train_e6_5_5")
m, c = train.m, train.c


def compare(left, right):
    """按整组梯度拼接的内积计算，不对每个参数的余弦做平均。"""
    a = sum(x.square().sum() for x in left)
    b = sum(x.square().sum() for x in right)
    dot = sum((x * y).sum() for x, y in zip(left, right, strict=True))
    u, v, d = map(float, (a.sqrt(), b.sqrt(), dot))
    c.require(all(math.isfinite(z) for z in (u, v, d)), "梯度非有限")
    return dict(left_norm=u, right_norm=v, ratio=v / u if u else None,
                cosine=max(-1., min(1., d / (u * v))) if u and v else None)


def gradients(model, branch, inp, target):
    """用同一个合并场求 MSE 与加权 VGG 对颜色侧的梯度。"""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cam, field = c.merged_forward(model, branch, inp, target)
        _, ref = m.full_model_field(model, inp, target)
        c.check_geometry(field, ref)
        m._require_zero(field.feature, ref.feature, "诊断初始颜色")
        _, losses = model._render_and_compute_loss(field, cam, target["image"])
        mse, vgg = losses["l2_loss"], .2 * losses["perceptual_loss"]
    groups = branch.groups()
    params = [p for ps in groups.values() for p in ps]
    gm = torch.autograd.grad(mse, params, retain_graph=True)
    gv = torch.autograd.grad(vgg, params)
    stats, total = {}, {}
    start = 0
    for group, ps in groups.items():
        end = start + len(ps)
        a, b = gm[start:end], gv[start:end]
        stats[group] = compare(a, b)
        total[group] = [x + y for x, y in zip(a, b)]
        start = end
    return dict(mse=float(mse.detach()), weighted_vgg=float(vgg.detach()), by_group=stats), total


def window(model, branch, pair):
    inp, tgt, meta = pair
    # 相同输入和同一套几何，分别渲染十个输入、十个非输入。SH0 opacity 与方向无关。
    a, ga = gradients(model, branch, inp, inp)
    b, gb = gradients(model, branch, inp, tgt)
    return dict(meta=meta, self=a, novel=b,
                self_vs_novel={k: compare(ga[k], gb[k]) for k in ga})


def summarize(rows):
    out = {}
    for key in ("self", "novel", "self_vs_novel"):
        out[key] = {}
        for group in c.GROUPS:
            values = [(r[key] if key == "self_vs_novel" else r[key]["by_group"])[group]
                      for r in rows]
            cos = [s["cosine"] for s in values if s["cosine"] is not None]
            ratios = [s["ratio"] for s in values if s["cosine"] is not None]
            out[key][group] = dict(n=len(values), zero_norm=len(values) - len(cos),
                                   negative=sum(x < 0 for x in cos),
                                   median_cosine=statistics.median(cos) if cos else None,
                                   median_ratio=statistics.median(ratios) if ratios else None)
    return out


def run():
    paths, spec, cfg, model, branch, manifest = train.setup(1)
    initial = [m.state_sha256(obj.state_dict()) for obj in (model, branch)]
    files = m.read_list(paths["train"])
    rng = np.random.default_rng(777)
    report = dict(spec=spec, trainable=manifest, source="A1 step 0", updates=0,
                  comparisons=["MSE vs 0.2 VGG on self and novel",
                               "self vs novel sum of component gradients"], domains={})
    for domain, key in (("dl3dv", "/dl3dv_2k_fs_768/"), ("hypersim", "/hypersim_fs/")):
        candidates = sorted(p for p in files if key in str(p))
        rows = []
        for i in rng.permutation(len(candidates)):
            path = candidates[int(i)]
            if len(train.read(path)["frames"]) < 20:
                m.log(f"⏭️ 帧数不足 {path}")
                continue
            pair = m.validation_pair(path, cfg, branch.rgb.device)
            pair[2]["scene"] = path.stem if domain == "hypersim" else path.parent.name
            row = window(model, branch, pair)
            rows.append(row)
            m.append_jsonl(paths["out"] / f"{domain}.jsonl", row)
            m.log(f"🔍 {domain} {len(rows)}/8 {row['meta']['scene']}")
            if len(rows) == 8:
                break
        c.require(len({r["meta"]["path"] for r in rows}) == 8, "训练诊断场景不足")
        report["domains"][domain] = summarize(rows)
    c.require(initial == [m.state_sha256(obj.state_dict()) for obj in (model, branch)],
              "诊断期间权重变化")
    m.write_json(paths["out"] / "conflicts.json", report)
    m.log("✅ 两域 16 个训练窗口诊断完成，未更新权重")


if __name__ == "__main__":
    train.distributed(run)

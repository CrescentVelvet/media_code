"""七源固定 32 窗，使用 1K 后有 DC 的联合状态，在全局 4K 等效步测双组梯度。"""
import json
import math
from pathlib import Path

import torch
from torch.utils.data import default_collate

from a6_step_sampler import fixed_windows, stable_seed, SOURCE_NAMES
from a7_model import private_module, require
from a7_probe import write

cal = private_module("161_calibrate_a6")
cal.GEOM_TERMS = ("input_distance", "target_depth", "chamfer", "chamfer_p_to_gt", "chamfer_gt_to_p")
cal.ALL_TERMS = cal.RGB_TERMS + cal.GEOM_TERMS
RATIOS = {"target_depth": .5, "chamfer": .2}
FORMAT = "E6-2-A7-calibration-v1"


def window(sample, source, item):
    return dict(source=source, planned=list(map(int, item)), scene=sample["scene_path"],
                sample_seed=int(sample["sample_seed"]), retries=json.loads(sample["retries"]),
                context=sample["input_indices"].flatten().tolist(),
                targets=sample["target_indices"].flatten().tolist())


def verify_windows(m, ordered):
    rows = m["windows32"]
    sources = [src for src in SOURCE_NAMES for _ in range(cal.WINDOW_COUNTS[src])]
    require([r["source"] for r in rows]==sources and len({r["scene"] for r in rows})==32,
            "fixed calibration distribution")
    require([Path(r["scene"]).parts[-3] for r in rows if r["source"]=="wildrgbd"]
            ==["cake","keyboard","stuffed_toy"], "fixed Wild categories")
    for r in rows:
        idx,bucket,seed = r["planned"]
        p,ids = r["scene"],r["targets"]
        excluded = m["excluded_frames"].get(p,{})
        require(0<=idx<len(ordered) and ordered[idx]==p and p in m["source_scene_lists"][r["source"]]
                and bucket==0 and len(r["retries"])<=1 and all(e["path"]==p for e in r["retries"])
                and r["sample_seed"]==(stable_seed(seed,1)%2**32 if r["retries"] else seed)
                and len(ids)==len(set(ids))==15 and r["context"]==ids[:10]
                and all(type(i) is int and i>=0 and str(i) not in excluded for i in ids),
                "fixed calibration window "+p)


def checked_window(sampler, sample, src, item, index):
    w = window(sample, src, item)
    if "wild46" in sampler.manifest:
        require(w==sampler.manifest["windows32"][index], "changed fixed window "+src)
    return w


def summarize(rows, anchor):
    require(len(rows) == 32, "需要 32 个固定窗")
    for row in rows:
        s, st = row["source"], row["stats"]
        require(st["source"] == s and st["coverage_total"] == 0 and not st["dl_soft_requires_grad"],
                f"{s} 来源、显式覆盖或 DL 梯度异常")
        depth = s != "dl3dv"
        if depth:
            require(min(st[k] for k in ("n_input_valid", "n_target_valid", "n_ed_supported", "chamfer_views",
                                        "chamfer_gt_points", "chamfer_pred_points")) > 0 and
                    st["chamfer_ramp"] == 1, f"{s} 几何无有效分母")
        else:
            require(st["bg"]["eligible_views"] == 0 and .2 <= st["dl_soft_mean"] <= 1 and
                    not any(st[k] for k in ("n_input_valid", "n_target_valid", "input_distance_raw",
                                            "target_depth_raw", "chamfer_p_to_gt_raw", "chamfer_gt_to_p_raw")),
                    "DL 几何或背景异常")
        for g in cal.GROUPS:
            vals = row["grad_norm"][g]
            require(set(vals) == set(cal.ALL_TERMS if depth else cal.RGB_TERMS) and
                    all(math.isfinite(v) and v >= 0 for v in vals.values()), f"{s}/{g} 梯度项异常")
    agg = cal._aggregate(rows, cal.SOURCES)
    require({k: v["windows"] for k,v in agg["per_source"].items()} == cal.WINDOW_COUNTS, "窗口分布")
    _, proposed = cal._gradient_weights(agg["overall"], anchor, RATIOS)
    issues = cal.calibration_gate(agg, proposed)
    require(not issues, f"梯度标定失败 {issues}")
    return agg, dict(input_distance=anchor, **proposed)


def measure_one(model, pair, src):
    require(not model.protected and model.gaussian_decoder[1].dc.any(), "禁止用保护期或零色头标定")
    model.train()
    model._a6_calibrate = True
    groups = {g: [] for g in cal.GROUPS}
    for name, param in model.named_parameters():
        if param.requires_grad and name.startswith(("dpt_head.", "gaussian_decoder.")):
            groups["dpt_head" if name.startswith("dpt_head.") else "gaussian_head"].append(param)
    require(all(groups.values()), "缺 DPT/Gaussian 梯度组")
    try:
        model.set_training_step(4000)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(*pair)
        terms = cal.RGB_TERMS if src == "dl3dv" else cal.ALL_TERMS
        return cal.measure_terms(model._a6_last_raw, groups, terms)
    finally:
        model._a6_calibrate = False
        model._a6_last_raw = {}


def measure(model, sampler, bind, anchor, out, device):
    from src.commands.train import build_input_target_dicts
    report = dict(format=FORMAT, bind=bind, status="blocked", rows=[])
    try:
        for src, item in fixed_windows(sampler):
            sample = sampler.dataset[item]
            selected = checked_window(sampler,sample,src,item,len(report["rows"]))
            pair = build_input_target_dicts(default_collate([sample]), device)
            grad = measure_one(model, pair, src)
            report["rows"].append(dict(**selected, stats=model._a6_last_stats,
                                       grad_norm=grad))
            print(f"🔍 {len(report['rows'])}/32 {src}", flush=True)
        agg, lock = summarize(report["rows"], anchor)
        report.update(aggregate=agg, locked=lock, status="ok")
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        write(out, cal._sanitize_json(report))


def verify(path, sampler, bind, anchor):
    doc = json.loads(Path(path).read_text(encoding="utf8"))
    require(doc["format"] == FORMAT and doc["status"] == "ok" and doc["bind"] == bind,
            "标定版本、状态或 1K 断点绑定错误")
    for i, (row, (src, item)) in enumerate(zip(doc["rows"], fixed_windows(sampler), strict=True)):
        for key, value in checked_window(sampler, sampler.dataset[item], src, item, i).items():
            require(row[key] == value, f"标定重放不符 {src}/{key}")
    agg, locked = summarize(doc["rows"], anchor)
    require(json.loads(json.dumps(agg)) == doc["aggregate"] and locked == doc["locked"],
            "汇总或三项标定值不符")
    return locked

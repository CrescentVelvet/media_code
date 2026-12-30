#!/usr/bin/env python3
"""默认沿用 A6 现有合格数据策略，保留历史 911 口径作为显式对照。"""
import argparse
import sys
from contextlib import nullcontext
from unittest.mock import patch
import json
from pathlib import Path
from types import SimpleNamespace

from a7_model import private_module, require, sha
from a7_probe import write

data = private_module("157_prepare_a6_data")
A4_SHA = "bd84bfe1467a6ff0320edcea9dea90e8b10a69bcf2905e243cc87840ad70fc2f"


def historical(rows, cat, train, val):
    pool = {p.parent.name for p in rows if p.parent.parent.name == cat}
    extra = sorted(pool - train)
    require(train and val and train <= pool and not pool & val and len(pool) == data.WILD[cat]
            and len(extra) == {"cake":0, "cellphone":7, "razor":51}[cat],
            f"Wild 历史/官方划分冲突 {cat}")
    return pool, extra


POLICY = "A7-historical-911-full-depth-pose-loader-v2"
AVAILABLE = "A7-official-available-loader-v1"


def adapter(rows, unlisted):
    wild = data.wild

    def split(root, cat):
        train, val = wild.load_nvs_split(root, cat)
        pool, unlisted[cat] = historical(rows, cat, train, val)
        return pool, val

    return patch.object(data, "wild", SimpleNamespace(load_nvs_split=split, cat_split_file=wild.cat_split_file))


def available_policy(m):
    require(m["experiment"] == "E6-2-A7" and m["integrity_policy"] in (POLICY, AVAILABLE)
            and m["a4_sha256"] == A4_SHA and m["status"] == "ok"
            and m["integrity_sha256"] == data.digest(m), "过期 A7 清单")
    return m["integrity_policy"] == AVAILABLE


def verify(m, rows, counts=data.STRICT_COUNTS, wild_counts=data.WILD):
    available = available_policy(m)
    extras = {}
    paths = [Path(x) for x in m["source_scene_lists"]["wildrgbd"]]
    with nullcontext() if available else adapter(paths, extras):
        check = dict(m, experiment="E6-2-A6", integrity_policy=data.AVAILABLE if available else data.POLICY)
        check["integrity_sha256"] = data.digest(check)
        data.verify(check, rows, counts, wild_counts)
    if available:
        require(set(m["wildrgbd_categories"]) == set(wild_counts) and
                all(m["wildrgbd_categories"].values()), "Wild 必须保留三类")
        excluded = {e["path"] for e in m["quarantine"]}
        held = sum(m["validations"].values(), []) + sum(m["excluded_scene_lists"].values(), [])
        require(excluded.isdisjoint(held), "隔离场景混入验证或测试")
    else:
        require(extras == m["wild_unlisted"], "历史 Wild 名单不一致")
    require(m["loader_counts"] == {k:len(v) for k,v in m["source_scene_lists"].items()}
            and sha(m["loader_report"]) == m["loader_sha256"], "真实 loader 审计不完整")
    for key, pool in m["source_scene_lists"].items():
        val = {"ue":"ue_dev","dl3dv":"dl3dv_dev","wildrgbd":"wildrgbd_original"}.get(key,key+"_val")
        held = m["validations"].get(val, [])
        test = m["excluded_scene_lists"].get(key+"_test", [])
        require(len(set(pool+held+test)) == len(pool+held+test), f"split overlap {key}")


def loader_audit(a, path, listing):
    import torch
    from omegaconf import OmegaConf
    from a7_model import CONFIG
    from a6_step_sampler import A6StepSampler
    sys.path.insert(0, str(a.loader_repo.resolve()))
    from src.datasets.dynamic_dataset import DynamicInputDataset
    cfg = OmegaConf.load(CONFIG)
    cfg.data.data_path, cfg.data.a6_manifest = str(listing), str(path)
    torch.set_num_threads(2)
    ds = DynamicInputDataset(cfg)
    sampler = A6StepSampler(ds, cfg)
    report = a.out_dir/"loader.jsonl"
    counts, failed = {}, 0
    with report.open("x", encoding="utf8") as log:
        for source, indices in sampler.source_indices.items():
            counts[source] = 0
            for idx in indices:
                row = dict(source=source, path=ds.data_path[idx])
                try:
                    sample = ds[(idx,0,777+idx)]
                    ids = sample["target_indices"].flatten().tolist()
                    require(sample["scene_path"] == row["path"] and len(ids) == len(set(ids)) == 15
                            and sample["input_indices"].flatten().tolist() == ids[:10], "10+5 mismatch")
                    require(bool(sample["target_depth_valid"].any()) == (source != "dl3dv"), "depth route")
                    row.update(indices=ids, retries=json.loads(sample["retries"]), seed=int(sample["sample_seed"]))
                    counts[source] += 1
                except Exception as exc:
                    failed += 1
                    row["error"] = str(exc)
                log.write(json.dumps(row)+"\n")
    require(not failed, f"{failed} loader rejections, see {report}")
    return dict(loader_report=str(report.resolve()), loader_counts=counts, loader_sha256=sha(report))


def main():
    p = argparse.ArgumentParser()
    for name in ("a4-manifest","a2-list","wild-raw-root","scan-root","out-dir","dl-zip-root","loader-repo"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--historical-911", action="store_true", help="仅用于复现原 A7 严格数据审计")
    a = p.parse_args()
    a.available_data = not a.historical_911
    prepare(a)


def prepare(a, counts=data.STRICT_COUNTS, wild_counts=data.WILD, wild_val_per_cat=10):
    a.audit_frames, a.strict_a6 = 3, True
    require(sha(a.a4_manifest) == A4_SHA, "需要已审计的 A4 历史划分")
    require((a.loader_repo/".a6-isolated").is_file(), "需要 158 私有 loader")
    require(not a.out_dir.exists() or not any(a.out_dir.iterdir()), "A7 需要新审计目录")
    policy = AVAILABLE if a.available_data else POLICY
    extras = {}
    context = nullcontext()
    if not a.available_data:
        source = json.loads(a.a4_manifest.read_text(encoding="utf8"))["sources"]["wildrgbd"]
        context = adapter(data.a4._read_list(Path(source["train_list"])), extras)
    try:
        with context:
            data.prepare(a, counts, wild_counts, wild_val_per_cat)
    finally:
        audit = a.out_dir/"integrity.json"
        if audit.exists():
            info = json.loads(audit.read_text())
            info.update(policy=policy, candidates={k:v[0] for k,v in counts.items()})
            if extras:
                info.update(wild_unlisted=extras,
                            wild_official={k:data.WILD[k]-len(v) for k,v in extras.items()})
            write(audit,info)
    original = a.out_dir/"a6_manifest.json"
    candidate = a.out_dir/"candidate.json"
    original.rename(candidate)
    listing = a.out_dir/"lists/train_a6.txt"
    manifest = json.loads(candidate.read_text())
    if extras:
        manifest["wild_unlisted"] = extras
    manifest.update(experiment="E6-2-A7", integrity_policy=policy,
                    **loader_audit(a,candidate,listing))
    manifest["integrity_sha256"] = data.digest(manifest)
    verify(manifest, listing.read_text().splitlines(), counts, wild_counts)
    print(f"✅ {policy} train={sum(manifest['loader_counts'].values())} "
          f"quarantine={len(manifest.get('quarantine', []))} {manifest['loader_counts']}", flush=True)
    listing.rename(a.out_dir/"lists/train_a7.txt")
    write(a.out_dir/"a7_manifest.json", manifest)


if __name__ == "__main__":
    main()

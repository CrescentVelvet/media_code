#!/usr/bin/env python3
"""复用 157 的逐场景审计，单独锁定 A7 指定的历史 Wild 三类划分。"""
import argparse
import sys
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


def adapter(rows, unlisted):
    wild = data.wild

    def split(root, cat):
        train, val = wild.load_nvs_split(root, cat)
        pool, unlisted[cat] = historical(rows, cat, train, val)
        return pool, val

    return patch.object(data, "wild", SimpleNamespace(load_nvs_split=split, cat_split_file=wild.cat_split_file))


def verify(m, rows):
    require(m["experiment"] == "E6-2-A7" and m["integrity_policy"] == POLICY
            and m["a4_sha256"] == A4_SHA and m["integrity_sha256"] == data.digest(m), "过期 A7 清单")
    paths = [Path(x) for x in m["source_scene_lists"]["wildrgbd"]]
    extras = {}
    with adapter(paths, extras):
        check = dict(m, experiment="E6-2-A6", integrity_policy=data.POLICY)
        check["integrity_sha256"] = data.digest(check)
        data.verify(check, rows)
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
    a = p.parse_args()
    a.audit_frames, a.strict_a6 = 3, True
    require(sha(a.a4_manifest) == A4_SHA, "需要已审计的 A4 历史划分")
    require((a.loader_repo/".a6-isolated").is_file(), "需要 158 私有 loader")
    source = json.loads(a.a4_manifest.read_text(encoding="utf8"))["sources"]["wildrgbd"]
    rows = data.a4._read_list(Path(source["train_list"]))
    extras = {}
    try:
        with adapter(rows, extras):
            data.prepare(a)
    finally:
        audit = a.out_dir/"integrity.json"
        if audit.exists():
            info = json.loads(audit.read_text())
            info.update(policy=POLICY, wild_unlisted=extras,
                        wild_official={k:data.WILD[k]-len(v) for k,v in extras.items()})
            write(audit,info)
    original = a.out_dir/"a6_manifest.json"
    candidate = a.out_dir/"candidate.json"
    original.rename(candidate)
    listing = a.out_dir/"lists/train_a6.txt"
    manifest = json.loads(candidate.read_text())
    manifest.update(experiment="E6-2-A7", integrity_policy=POLICY, wild_unlisted=extras,
                    **loader_audit(a,candidate,listing))
    manifest["integrity_sha256"] = data.digest(manifest)
    verify(manifest, listing.read_text().splitlines())
    listing.rename(a.out_dir/"lists/train_a7.txt")
    write(a.out_dir/"a7_manifest.json", manifest)


if __name__ == "__main__":
    main()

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
    if "wild46" in m:
        require(available, "Wild46 requires official splits")
        return private_module("170_expand_a7_wild").verify(m, rows)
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
    with Path(m["loader_report"]).open(encoding="utf8") as log:
        evidence=audited_rows(m,map(json.loads,log))
    if "loader_inputs" in m:
        verify_combined(Path(m["loader_report"]).parent.parent,m,evidence)
    for key, pool in m["source_scene_lists"].items():
        val = {"ue":"ue_dev","dl3dv":"dl3dv_dev","wildrgbd":"wildrgbd_original"}.get(key,key+"_val")
        held = m["validations"].get(val, [])
        test = m["excluded_scene_lists"].get(key+"_test", [])
        require(len(set(pool+held+test)) == len(pool+held+test), f"split overlap {key}")


def audited_rows(m, records):
    """Reject duplicates, substitutions, unhandled errors and truncated loader logs."""
    pools = {path:src for src,paths in m["source_scene_lists"].items() for path in paths}
    seen = {}
    for row in records:
        p = row["path"]
        require(p not in seen and p in pools and row["source"]==pools[p] and "error" not in row,
                "unverified loader scene "+p)
        ids = row["indices"]
        require(len(ids)==len(set(ids))==15 and all(type(i) is int and i>=0 for i in ids)
                and type(row["seed"]) is int and 0<=row["seed"]<2**32
                and len(row["retries"])<=1 and all(e["path"]==p for e in row["retries"]),
                "invalid 10+5 evidence "+p)
        seen[p]=row
    require(seen.keys()==pools.keys(), "incomplete loader coverage")
    return seen


def combine_loader(previous, current, original_log, segment_log):
    """Reuse a completed same-snapshot audit by scene, never by filtered list index.

    For the first cluster audit pose screening ran after the original loader.
    Keep both input logs intact. A fresh data run screens before loading.
    """
    for m in (previous,current):
        require(m["integrity_sha256"]==data.digest(m) and m["integrity_policy"]==data.AVAILABLE,
                "candidate integrity")
    for k in ("a4_sha256","list_sha256","scan_sha256","target_weights","excluded_frames",
              "validations","excluded_scene_lists","wildrgbd_categories"):
        require(previous[k]==current[k],"changed split or recipe "+k)
    actions=current["pose_actions"]
    replacements={p:r["derived"] for p,r in actions.items() if r["action"]=="segment"}
    dropped={p for p,r in actions.items() if r["action"]=="quarantine"}
    require(set(actions)==set(replacements)|dropped and
            {q["path"] for q in current["quarantine"]}=={q["path"] for q in previous["quarantine"]}|dropped,
            "inconsistent pose quarantine")
    src_by_path={p:k for k,paths in previous["source_scene_lists"].items() for p in paths}
    require(all(src_by_path.get(p)==r["source"] for p,r in actions.items()), "foreign pose record")
    for src,paths in previous["source_scene_lists"].items():
        require(current["source_scene_lists"][src]==[replacements.get(p,p) for p in paths if p not in dropped],
                "unexpected training list change "+src)
    retained, seen = [], set()
    for line in original_log:
        row=json.loads(line)
        p=row["path"]
        require(p not in seen and src_by_path.get(p)==row["source"],"duplicate or foreign raw log "+p)
        seen.add(p)
        if p not in actions:
            retained.append(row)
        elif "error" in row:
            reason="Det of target poses" if row["source"]=="hypersim" else "Large translation in target poses"
            require(reason in row["error"] and row["error"].count("ValueError:")==row["error"].count(reason)==2,
                    "unexpected loader rejection "+p)
    require(seen==src_by_path.keys(),"missing original rows")
    changed=[json.loads(line) for line in segment_log]
    require({r["path"] for r in changed}==set(replacements.values()),"missing segment replay")
    by_path=audited_rows(current,retained+changed)
    return [by_path[p] for src in data.SOURCE_NAMES for p in current["source_scene_lists"][src]]


def verify_combined(root, m, evidence):
    # Only the first audit was split. New runs never need the older directory.
    first,second="prepare/data/loader.jsonl","verified/pose_loader.jsonl"
    require(m["loader_inputs"]=={k:sha(root/k) for k in (first,second)}, "拆分审计输入已变")
    previous=json.loads((root/"prepare/data/candidate.json").read_text(encoding="utf8"))
    current=json.loads((root/"verified/pose_candidate.json").read_text(encoding="utf8"))
    for key in ("pose_actions","quarantine","overlay_sha256","source_scene_lists","excluded_frames",
                "validations","excluded_scene_lists","wildrgbd_categories","scan_sha256","list_sha256"):
        require(m[key]==current[key],"派生清单不一致 "+key)
    with (root/first).open(encoding="utf8") as a,(root/second).open(encoding="utf8") as b:
        joined=combine_loader(previous,current,a,b)
    require(joined==list(evidence.values()), "逐景审计重放不一致")


def pose_action(src, path, obj, masked, repo_utils):
    """Apply the private 2Xplat raw pose checks before drawing random windows."""
    import torch
    frames = obj["frames"]
    ids = [i for i,f in enumerate(frames)
           if str(i) not in masked and (src=="dl3dv" or f.get("depth_path"))]
    require(len(ids)>=15,"不足 10+5 "+path)
    poses = repo_utils._w2c_stack_to_c2w([frames[i] for i in ids])
    require(torch.isfinite(poses).all(), "非有限相机 "+path)
    # Match _validate_poses exactly. The 1e3 test is one-sided, before normalization.
    large = (poses[:,:3,3]>1e3).any(1)
    det = torch.det(poses[:,:3,:3])
    rot = ~torch.isclose(det,torch.ones_like(det))
    invalid = large | rot
    if not invalid.any():
        repo_utils._validate_poses(poses,"target")
        return None
    bad = [ids[i] for i in invalid.nonzero().flatten().tolist()]
    left = len(ids)-len(bad)
    if src=="blendedmvs" and large.any() and not rot.any() and left<15:
        return dict(source=src, rejected=bad, usable=left, action="quarantine")
    # Only the observed HS first-frame and sparse DL failures are eligible.
    require(len(ids)==len(frames) and ((src=="hypersim" and bad==[0] and rot.any() and not large.any())
            or (src=="dl3dv" and not rot.any())), "需复核新位姿异常 "+path)
    bounds = [-1,*bad,len(frames)]
    start,stop = max(((i+1,j) for i,j in zip(bounds,bounds[1:])),key=lambda w:w[1]-w[0])
    require(stop-start>=(76 if src=="dl3dv" else 41),
            "连续合格段不足 "+path)
    repo_utils._validate_poses(poses[start:stop],"target")
    return dict(source=src, rejected=bad, usable=left, action="segment", start=start, stop=stop)


def segment(path, obj, record):
    """Keep a contiguous interval and the original frame numbers and camera matrices."""
    start,stop = record["start"],record["stop"]
    frames = []
    require(not obj.get("opaque_masks_dir") and not (Path(path).parent/"opaque_masks").exists(),
            "派生片段须复核外部掩码 "+path)
    for f in obj["frames"][start:stop]:
        require(not any("mask" in k or "opaque" in k or "coverage" in k for k in f),
                "派生片段存在未核对的帧标注 "+path)
        copy = dict(f)
        for field in ("file_path","depth_path"):
            if f.get(field):
                copy[field]=str(Path(path).parent/f[field])
        frames.append(copy)
    return dict(obj, frames=frames, a7_original=path, a7_original_indices=list(range(start,stop)))


def condition(m, path, obj, record, original_sha, output):
    src = record["source"]
    pool = m["source_scene_lists"][src]
    require(path in pool and path not in m["pose_actions"], "重复或非训练场景 "+path)
    m["overlay_sha256"][path]=original_sha
    if record["action"]=="quarantine":
        pool.remove(path)
        m["quarantine"].append(dict(split=src+"_train",scene=obj["scene_name"],path=path,
            error=f"raw translation >1000, only {record['usable']} usable poses (<15)"))
    else:
        dst = output/"pose"/src/Path(path).parent.name/Path(path).name
        require(not dst.exists(), "派生片段重名 "+str(dst))
        write(dst,segment(path,obj,record))
        m["overlay_sha256"][str(dst)]=sha(dst)
        pool[pool.index(path)]=str(dst)
        record=dict(record,derived=str(dst))
    m["pose_actions"][path]=record


def pose_filter(a, m):
    sys.path.insert(0,str(a.loader_repo.resolve()))
    from src.utils import dataset_utils
    m["pose_actions"]={}
    for src in data.SOURCE_NAMES:
        for path in list(m["source_scene_lists"][src]):
            obj=json.loads(Path(path).read_text(encoding="utf8"))
            record=pose_action(src,path,obj,m["excluded_frames"].get(path,{}),dataset_utils)
            if record:
                condition(m,path,obj,record,sha(path),a.out_dir.resolve())
    m["integrity_sha256"]=data.digest(m)
    return [p for src in data.SOURCE_NAMES for p in m["source_scene_lists"][src]]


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
    if a.available_data:
        rows=pose_filter(a,manifest)
        data.verify(manifest,rows,counts,wild_counts)
        # Keep the original audit and inputs as evidence, never edit them in place.
        candidate=a.out_dir/"pose_candidate.json"
        listing=a.out_dir/"lists/train_pose.txt"
        write(candidate,manifest)
        listing.write_text("\n".join(rows)+"\n",encoding="utf8")
        write(a.out_dir/"pose_audit.json",dict(actions=manifest["pose_actions"],
              quarantine=manifest["quarantine"],counts={s:len(p) for s,p in manifest["source_scene_lists"].items()}))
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

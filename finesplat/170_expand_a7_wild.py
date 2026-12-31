#!/usr/bin/env python3
"""A7 Wild46. Extend an immutable three-category audit; never rebuild A6 in place."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import importlib
import json
import multiprocessing
from pathlib import Path
import sys

from omegaconf import OmegaConf
from a6_step_sampler import A6StepSampler, SOURCE_NAMES, fixed_windows, stable_seed
from a7_model import CONFIG, require, sha
from a7_probe import write

prep = importlib.import_module("164_prepare_a7_data")
OLD = set(prep.data.WILD)
EXPANDED = "wildrgbd_expanded"


def category(path):
    return Path(path).parts[-3]


def inventory(fs, parent):
    require((fs/"_PREP_DONE").is_file(), "Wild conversion incomplete")
    pools, hashes, grouped = {}, {}, defaultdict(set)
    seen = set()
    for key, n in (("train",21691), ("val",460), ("unlisted",898)):
        path = fs/"lists"/(key+".txt")
        hashes[str(path)] = sha(path)
        rows = path.read_text().splitlines()
        require(len(set(rows)) == len(rows) == n and not seen.intersection(rows), "Wild split "+key)
        require(all(Path(p).parent.parent.parent == fs and Path(p).name == "opencv_cameras.json"
                    for p in rows), "Wild path outside root")
        pools[key] = rows
        for p in rows:
            grouped[key,category(p)].add(p)
        seen.update(rows)
    cats = sorted(set(map(category, seen)))
    require(len(cats)==46 and OLD <= set(cats), "Wild categories")
    root = parent["wild_raw_root"]
    for cat in cats:
        train, val = prep.data.wild.load_nvs_split(root,cat)
        require(train and len(val)==10 and train.isdisjoint(val), "Wild NVS "+cat)
        for key, expected in (("train",train),("val",val)):
            paths = {str(fs/cat/s/"opencv_cameras.json") for s in expected}
            require(paths == grouped[key,cat], "official split "+cat)
        split = prep.data.wild.cat_split_file(root,cat)
        hashes[split] = sha(split)
    for key, orig in (("train",parent["source_scene_lists"]["wildrgbd"]),
                      ("val",parent["validations"]["wildrgbd_original"])):
        require({p for p in pools[key] if category(p) in OLD} == set(orig), "legacy Wild drift")
    return [(k,p) for k in ("val","train") for p in pools[k] if category(p) not in OLD], cats, hashes


def dataset(repo, listing, manifest):
    sys.path.insert(0,str(repo))
    from src.datasets.dynamic_dataset import DynamicInputDataset
    cfg = OmegaConf.load(CONFIG)
    cfg.data.data_path, cfg.data.a6_manifest = str(listing), str(manifest)
    return DynamicInputDataset(cfg),cfg


def inspect(i):
    from src.utils import dataset_utils
    key,p = tasks[i]
    path = Path(p)
    stats = Counter()
    r = dict(split=key,path=p,source="wildrgbd",stats=stats,index=i)
    try:
        obj = json.loads(path.read_text())
        r.update(camera=sha(path),scene=obj["scene_name"])
        exc = prep.data.audit(path,obj,"wildrgbd",3,stats,full=True)
        r["excluded"] = exc
        require(prep.pose_action("wildrgbd",p,obj,exc,dataset_utils) is None,"Wild pose")
        if exc:
            loader.a6_excluded_frames[p] = exc
        sample = loader[(i,0,777+i)]
        ids = sample["target_indices"].flatten().tolist()
        require(sample["scene_path"]==p and ids[:10]==sample["input_indices"].flatten().tolist(),"wrong scene/window")
        valid = sample["target_depth_valid"].reshape(15,-1).any(1)
        r.update(indices=ids,seed=int(sample["sample_seed"]),retries=json.loads(sample["retries"]),
                 depth_views=int(valid.sum()))
        check_row(r,i,key,p)
    except Exception as e:
        r["error"] = type(e).__name__+": "+str(e)
    return r


def decode_rgb(p):
    from PIL import Image
    path = Path(p)
    frames = read(path)["frames"]
    for frame in frames:
        with Image.open(path.parent/frame["file_path"]) as im:
            require(im.size==(frame["w"],frame["h"]), "RGB shape "+frame["file_path"])
            im.load()
    return dict(path=p,camera=sha(path),decoded=len(frames))


def rgb_audit(rows, log, workers):
    with log.open("x") as f, ProcessPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(decode_rgb,(p for _,p in rows)),1):
            print(json.dumps(row),file=f,flush=True)
            if i%500==0:
                print("RGB",i,flush=True)


def audit(rows, repo, out, workers):
    import torch
    global tasks, loader
    torch.set_num_threads(1)
    tasks = rows
    out.mkdir(parents=True,exist_ok=False)
    cats = defaultdict(list)
    for _,p in rows:
        cats[category(p)].append(p)
    paths = [p for _,p in rows]
    listing = out/"probe.txt"
    listing.write_text("\n".join(paths)+"\n")
    write(out/"probe.json",dict(source_scene_lists={"wildrgbd":paths},wildrgbd_categories=cats))
    loader,_ = dataset(repo,listing,out/"probe.json")
    with (out/"audit.jsonl").open("x") as f, ProcessPoolExecutor(
            workers,mp_context=multiprocessing.get_context("fork")) as pool:
        for i,row in enumerate(pool.map(inspect,range(len(rows))),1):
            print(json.dumps(row),file=f,flush=True)
            if i%100==0 or "error" in row:
                print(i,row.get("error",""),flush=True)


def check_row(r,i,key,p):
    require((r["index"],r["split"],r["path"],r["source"]) == (i,key,p,"wildrgbd")
            and r["scene"] == "wildrgbd__"+category(p)+"__"+Path(p).parent.name
            and len(r["camera"])==64, "Wild scene identity "+p)
    if "error" in r:
        st = r["stats"]
        valid = st["depth_checked_frames"]-st.get("empty_depth_frames",0)
        require(key=="train" and (
            0<=valid<15 and r["error"]==f"UnusableScene: no 10+5 {p}: valid={valid}"
            or valid>=15 and st.get("empty_depth_frames",0)>0
            and r["error"]=="UnusableScene: no wildrgbd 10+5 window "+p),
            "unresolved audit failure "+str(r))
        return
    st, ids, exc = r["stats"],r["indices"],r["excluded"]
    n = st["frames"]
    require(st["sampled"]>=3 and n==st["depth_checked_frames"] and n>=15 and
            n-len(exc)>=15 and len(exc)==st.get("empty_depth_frames",0)
            and all(str(int(j))==j and 0<=int(j)<n and v=="empty_depth"
            for j,v in exc.items()), "incomplete frame audit "+p)
    require(len(ids)==len(set(ids))==15 and all(type(j) is int and 0<=j<n and str(j) not in exc for j in ids)
            and r["depth_views"]==15 and len(r["retries"])<=1 and all(e["path"]==p for e in r["retries"])
            and r["seed"]==(stable_seed(777+i,1)%2**32 if r["retries"] else 777+i), "Wild loader "+p)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def parent_manifest(base):
    parent = read(base)
    require("wild46" not in parent and prep.available_policy(parent), "need A7 three-category parent")
    prep.verify(parent,(base.parent/"lists/train_a7.txt").read_text().splitlines())
    return parent


def derive(base, fs, audit_path, rgb_path, check_cameras=False):
    m = parent_manifest(base)
    tasks,categories,hashes = inventory(fs,m)
    by_path = {}
    with audit_path.open() as f:
        for line in f:
            rec = json.loads(line)
            require(rec["path"] not in by_path,"duplicate Wild audit")
            by_path[rec["path"]] = rec
    require(len(by_path)==len(tasks),"incomplete Wild audit")
    rgb = {}
    with rgb_path.open() as f:
        for r in map(json.loads,f):
            require(r["path"] not in rgb, "duplicate RGB scene")
            rgb[r["path"]] = r
    require(rgb.keys()==by_path.keys(), "RGB audit scope")
    held, extra, totals = {}, [], Counter()
    for i,(key,p) in enumerate(tasks):
        r = by_path[p]
        check_row(r,i,key,p)
        require(rgb[p]["camera"]==r["camera"] and rgb[p]["decoded"]==r["stats"]["depth_checked_frames"],
                "RGB/depth mismatch "+p)
        if check_cameras:
            require(sha(p)==r["camera"],"changed camera "+p)
        if "error" in r:
            m["quarantine"].append(dict(split="wildrgbd_train",path=p,scene=r["scene"],error=r["error"]))
            continue
        if key=="val":
            held[p] = dict(camera=r["camera"],indices=r["indices"][:10])
            continue
        totals.update(r["stats"])
        if r["excluded"]:
            m["excluded_frames"][p] = r["excluded"]
        m["wildrgbd_categories"].setdefault(category(p),[]).append(p)
        m["source_scene_lists"]["wildrgbd"].append(p)
        extra.append({k:r[k] for k in ("source","path","indices","seed","retries")})
    require(len(held)==430 and sorted(m["wildrgbd_categories"])==categories,"missing Wild validation/category")
    excluded = {e["path"] for e in m["quarantine"]}
    require(excluded.isdisjoint(m["source_scene_lists"]["wildrgbd"]) and excluded.isdisjoint(held),
            "quarantined Wild scene reused")
    m["validations"][EXPANDED] = list(held)
    m[EXPANDED] = "enabled"
    m["audit"]["wildrgbd_added_train"] = dict(totals)
    m["wild46"] = dict(version=1,base=str(base),base_sha256=sha(base),fs=str(fs),
                       categories=categories,windows=held,official=hashes,
                       rgb=str(rgb_path),rgb_sha256=sha(rgb_path),
                       audit=str(audit_path),audit_sha256=sha(audit_path))
    # Parent evidence and its split audit remain verified via parent_manifest.
    m.pop("loader_inputs",None)
    m.pop("loader_seed_policy",None)
    m["loader_counts"]["wildrgbd"] += len(extra)
    with Path(m["loader_report"]).open() as f:
        records = [json.loads(line) for line in f]+extra
    ordered = [p for s in SOURCE_NAMES for p in m["source_scene_lists"][s]]
    require(len(ordered)==len(set(ordered)), "duplicate train path")
    proof = prep.audited_rows(m,records)
    return m,ordered,[proof[p] for p in ordered]


def attach(m, log, windows):
    m.update(loader_report=str(log),loader_sha256=sha(log),windows32=windows)
    m["integrity_sha256"] = prep.data.digest(m)


def verify(m, rows):
    w = m["wild46"]
    expected, ordered, records = derive(Path(w["base"]),Path(w["fs"]),Path(w["audit"]),Path(w["rgb"]))
    log = Path(m["loader_report"])
    with log.open() as f:
        require(records==[json.loads(line) for line in f],"Wild loader replay")
    attach(expected,log,m["windows32"])
    require(m==expected and rows==ordered, "Wild46 manifest differs from audited inputs")
    from a7_calibration import verify_windows
    verify_windows(m,ordered)


def check_eval(repo, m, out):
    import numpy as np
    ev = importlib.import_module("160_eval_a6")
    ev.M144._ensure_imports(repo)
    cfg = ev._load_cfg(CONFIG)
    with (out/"eval_windows.jsonl").open("x") as f:
        for key in ("wildrgbd_original",EXPANDED):
            for i,p in enumerate(m["validations"][key]):
                ids = m["wild46"]["windows"][p]["indices"] if key==EXPANDED else None
                example = ev.M145.m144.load_window_sample(
                    Path(p),"wildrgbd",cfg,np.random.default_rng(30777+i),num_inputs=10,num_targets=0,
                    load_target_images=False,load_regions=False,eval_mode=True,
                    index_override=(ids,[]) if ids else None)
                actual = example["input_indices"].tolist()
                valid = int(example["input_depth_valid"].sum())
                require(len(set(actual))==len(actual)==10 and (ids is None or actual==ids)
                        and valid>0, "eval loader "+p)
                print(json.dumps(dict(domain=key,path=p,indices=actual,pixels=valid)),file=f,flush=True)


def build(base, fs, audit_path, rgb_path, repo, out):
    from a7_calibration import window
    m,rows,records = derive(base,fs,audit_path,rgb_path,True)
    out.mkdir(parents=True,exist_ok=False)
    lists = out/"lists"
    lists.mkdir()
    for key,paths in dict(train_a7=rows,wildrgbd_train=m["source_scene_lists"]["wildrgbd"],
                          **m["validations"]).items():
        (lists/(key+".txt")).write_text("\n".join(paths)+"\n")
    log = out/"loader.jsonl"
    with log.open("x") as f:
        for r in records:
            print(json.dumps(r),file=f)
    attach(m,log,[])
    write(out/"candidate.json",m)
    ds,cfg = dataset(repo,lists/"train_a7.txt",out/"candidate.json")
    sampler = A6StepSampler(ds,cfg,8,0)
    windows = []
    for src,item in fixed_windows(sampler):
        sample = ds[item]
        windows.append(window(sample,src,item))
        require(bool(sample["target_depth_valid"].any())==(src!="dl3dv"),"fixed depth "+src)
    attach(m,log,windows)
    verify(m,rows)
    write(out/"windows32.json",windows)
    plan = list(sampler.iter_records(0,200))
    require(Counter(r["source"] for r in plan)=={k:round(v*1600) for k,v in m["target_weights"].items()}
            and plan[800:]==list(sampler.iter_records(100,200)), "preflight distribution or restart")
    wild = [rows[r["scene_idx"]] for r in plan if r["source"]=="wildrgbd"]
    require(len(set(wild))==80 and sorted(Counter(map(category,wild)).values())==[1]*12+[2]*34,
            "Wild46 sampling")
    write(out/"plan200.json",plan)
    check_eval(repo,m,out)
    write(out/"a7_manifest.json",m)
    print("✅",m["loader_counts"],"validation",len(m["validations"][EXPANDED]),flush=True)


def main():
    import torch
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo","base","fs","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--audit",type=Path,help="Existing audit.jsonl; omit for a fresh full audit")
    parser.add_argument("--rgb",type=Path,help="Existing full RGB decode evidence")
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    base,fs,repo,out = (p.resolve() for p in (a.base,a.fs,a.repo,a.out))
    require((repo/".a6-isolated").is_file(),"require isolated repo")
    if a.audit:
        log = a.audit.resolve()
    else:
        folder = out.with_name(out.name+"_audit")
        audit(inventory(fs,parent_manifest(base))[0],repo,folder,a.workers)
        log = folder/"audit.jsonl"
    if a.rgb:
        rgb = a.rgb.resolve()
    else:
        rgb = out.with_name(out.name+"_rgb.jsonl")
        rgb_audit(inventory(fs,parent_manifest(base))[0],rgb,a.workers)
    build(base,fs,log,rgb,repo,out)


if __name__=="__main__":
    main()

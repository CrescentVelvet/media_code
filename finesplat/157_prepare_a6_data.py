#!/usr/bin/env python3
"""Build an independent, fail-closed seven-source A6 manifest."""
import argparse
import hashlib
import importlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from a6_data import REGIONS, align, masks
from a6_step_sampler import DEFAULT_WEIGHTS, SOURCE_NAMES

a4 = importlib.import_module("146_prepare_a4_data")
wild = importlib.import_module("23j_prepare_wildrgbd")
WILD = {"cake": 252, "cellphone": 75, "razor": 584}
DEV = {"emory", "natalia", "tori"}
FINAL = {"wallace", "fei", "zhen", "maria", "rowan"}
COUNTS = {"hypersim": (605, 75), "ue": (373, 9, 34), "gobjaverse": (10322,),
          "blendedmvs": (193,), "wildrgbd": (911, 30), "scannetpp": (856, 50, 50),
          "dl3dv": (None, 24, 24)}


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def audit(path, obj, src, n, stats):
    frames = obj["frames"]
    scan = src == "scannetpp"
    valid, excluded = [], {}
    for i, f in enumerate(frames):
        rgb = path.parent / f["file_path"]
        require(rgb.is_file(), f"missing RGB {rgb}")
        intr = np.array([f[k] for k in ("fx", "fy", "cx", "cy")])
        pose = np.array(f["w2c"])
        require(np.isfinite(intr).all() and min(intr[:2]) > 0 and np.isfinite(pose).all()
                and pose.shape in ((3, 4), (4, 4)), f"bad camera {path} frame {i}")
        if scan:
            require((f["w"], f["h"]) == (1024, 768), f"unexpected ScanNet++ size {path}")
        if src != "dl3dv":
            if not f.get("depth_path"):
                require(src != "hypersim", f"missing depth path {path} frame {i}")
                stats["missing_depth_frames"] += 1
                continue
            dp = path.parent / f["depth_path"]
            require(dp.is_file(), f"missing depth {dp}")
            if src == "hypersim":
                # A valid path can point to an entirely unobserved raw frame.
                # Check even the frames outside the RGB audit sample.
                depth = np.load(dp, allow_pickle=False)
                require(depth.shape == (f["h"], f["w"]), f"HS depth shape mismatch {dp}")
                stats["depth_checked_frames"] += 1
                if not (np.isfinite(depth) & (depth > 0)).any():
                    excluded[str(i)] = "empty_depth"
                    stats["empty_depth_frames"] += 1
                    continue
        valid.append(i)
    require(len(valid) >= 15, f"no 10+5 {path}")
    if excluded:
        require(any(r-l <= 75 for l, r in zip(valid, valid[14:])), f"no HS 10+5 window {path}")
        print(f"⚠️ {path}: excluded original indices {excluded}", flush=True)
    if scan:
        # Candidate bounds refer to converted frame numbers, not compacted valid ranks.
        spans = [(l, r) for j, l in enumerate(valid) for r in valid[j+14:j+41] if 20 <= r-l <= 40]
        require(spans, f"no ScanNet++ 20–40 window {path}")
        l, r = min(spans, key=lambda pair: (abs(pair[1]-pair[0]-30), abs(sum(pair)-len(frames))))
        valid = [i for i in valid if l <= i <= r]
        n = max(15, n)
    stats["frames"] += len(frames)
    for j in np.unique(np.linspace(0, len(valid)-1, min(n, len(valid)), dtype=int)):
        i = valid[j]
        f = frames[i]
        with Image.open(path.parent / f["file_path"]) as im:
            if "w" in f and "h" in f:
                require(im.size == (f["w"], f["h"]), f"camera/image mismatch {path} {i}")
            im.load()
        stats["sampled"] += 1
        if src == "dl3dv":
            continue
        depth = np.load(path.parent / f["depth_path"], allow_pickle=False).astype(np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if scan:
            require(depth.shape == (192, 256), f"unexpected ScanNet++ depth {path}")
        ok = np.isfinite(depth) & (depth > 0)
        require(ok.any(), f"empty depth {path} {i}")
        stats["depth_fraction_sum"] += float(ok.mean())
        bits, flags = masks(path, obj, src, i, (768, 768))
        if flags:
            v = align(ok.astype(np.uint8), (768, 768)).astype(bool)
            for k, name in enumerate(REGIONS):
                if flags & (1 << k):
                    count = int(((bits.numpy() & (1 << k) > 0) & v).sum())
                    stats[name+"_annotated"] += 1
                    stats[name+"_nonempty"] += int(count > 0)
                    stats[name+"_pixels"] += count
    return excluded


def prepare(a, counts=None, wild_counts=None, wild_val_per_cat=None):
    counts = COUNTS if counts is None else counts
    wild_counts = WILD if wild_counts is None else wild_counts
    wild_val_per_cat = 10 if wild_val_per_cat is None else int(wild_val_per_cat)
    m = json.loads(a.a4_manifest.read_text())
    require(m["status"] == "ok", "A4 manifest not accepted")
    require((a.scan_root / "_PREP_DONE").is_file(), f"missing {a.scan_root}/_PREP_DONE")
    require(a.audit_frames > 0, "audit_frames must be positive")
    hashes = {}

    def read(p):
        p = Path(p)
        hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        entries = a4._read_list(p)
        require(entries, f"empty {p}")
        return entries

    dropped = {Path(x).resolve() for paths in m["dropped_failed_scenes"].values() for x in paths}
    official = {}
    for cat in wild_counts:
        tr, va = wild.load_nvs_split(str(a.wild_raw_root), cat)
        require(tr and va and not tr & va, f"{cat} missing or overlapping nvs_list.json")
        official[cat] = {"train": tr, "val": va}
        p = wild.cat_split_file(str(a.wild_raw_root), cat)
        hashes[p] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    pools, validations, identities, categories = {}, {}, {}, defaultdict(list)
    split_scene_lists, excluded_frames = {}, {}
    seen, ids, roles = {}, {}, {}
    stats = defaultdict(Counter)
    for src in SOURCE_NAMES:
        splits = {key[:-5]: read(p) for key, p in m["sources"].get(src, {}).items()
                  if key in ("train_list", "val_list", "test_list", "dev_list")}
        if src == "scannetpp":
            splits = {k: read(a.scan_root / "lists" / (k+".txt")) for k in ("train", "val", "test")}
        if src == "dl3dv":
            require("dev" in splits and "test" in splits, "A4 manifest 缺 DL3DV dev/test 场景")
            excluded = {a4._original_dl3dv_id(p) for k in ("dev", "test") for p in splits[k]}
            dl = {}
            for p in dict.fromkeys(read(a.a2_list)):
                if "dl3dv" in str(p).lower():
                    sid = a4._original_dl3dv_id(p)
                    if sid in excluded:
                        continue
                    dl.setdefault(sid, p)
            require(dl, "DL3DV 训练池为空")
            splits["train"] = list(dl.values())
            print(f"✅ dl3dv 去重训练池 {len(dl)}（排除 dev/test {len(excluded)}）", flush=True)
        order = ["train", "dev" if src in ("ue", "dl3dv") else "val", "test"][:len(counts[src])]
        require(set(order) == set(splits), f"{src} split keys {splits.keys()}")
        for split, expected in zip(order, counts[src]):
            rows = splits[split]
            key = f"{src}_{split}"
            require(rows and (expected is None or len(rows) == expected), f"{key} {len(rows)} expected {expected}")
            cats, people, out = Counter(), set(), []
            for p in rows:
                path = p.resolve(strict=True)
                require(path not in dropped and path not in seen, f"{key} rejected/duplicate {path} {seen.get(path)}")
                seen[path] = key
                obj = json.loads(path.read_text())
                sid = a4._original_dl3dv_id(path) if src == "dl3dv" else obj["scene_name"].lower()
                require(sid and (src, sid) not in ids, f"duplicate scene {src} {sid}")
                ids[src, sid] = key
                if src == "ue":
                    cached = m["scene_meta"].get(str(p)) or m["scene_meta"].get(str(path)) or {}
                    identity = cached.get("identity")
                    method = cached.get("identity_source")
                    fresh, fresh_method = a4.infer_identity(path, obj, None)
                    if not identity or method in (None, "", "fallback_scene_name"):
                        if fresh_method != "fallback_scene_name":
                            identity, method = fresh, fresh_method
                    if fresh_method != "fallback_scene_name":
                        require(fresh == identity, f"UE identity mismatch {path}: {fresh!r} != {identity!r}")
                    require(identity not in ("", "unknown", None) and method
                            and method != "fallback_scene_name", f"unresolved UE identity {path}")
                    require(roles.setdefault(identity, split) == split, f"UE leak {identity} ({roles[identity]} vs {split})")
                    people.add(identity)
                    identities[str(path)] = identity
                if src == "wildrgbd":
                    cat = path.parent.parent.name
                    scene = path.parent.name
                    require(cat in wild_counts and scene in official[cat][split],
                            f"not official Wild {split}: cat={cat} scene={scene} {path}")
                    cats[cat] += 1
                    if split == "train":
                        categories[cat].append(str(path))
                if split != "test":
                    excluded = audit(path, obj, src, a.audit_frames, stats[key])
                    if excluded:
                        require(split == "train", f"invalid validation frames {path}: {excluded}")
                        excluded_frames[str(path)] = excluded
                elif src == "scannetpp":
                    require(not any(f.get("depth_path") for f in obj["frames"]), f"unexpected test depth {path}")
                out.append(str(path))
            if src == "ue":
                require(people == {"train": people - DEV - FINAL, "dev": DEV, "test": FINAL}[split],
                        f"UE {split} roles {people}")
            if src == "wildrgbd":
                require(cats == (wild_counts if split == "train" else dict.fromkeys(wild_counts, wild_val_per_cat)), f"{key} {cats}")
            split_scene_lists[key] = list(out)
            if split == "train":
                pools[src] = out
            elif split != "test" or src == "ue":
                validations["wildrgbd_original" if src == "wildrgbd" else key] = out
            print(f"✅ {key} {len(out)}", flush=True)
    excluded_scene_lists = {}
    for k in ("scannetpp_test", "ue_dev", "ue_test", "dl3dv_dev", "dl3dv_test"):
        if k in split_scene_lists:
            excluded_scene_lists[k] = split_scene_lists[k]
    # Hard isolation: training / validation pools must never intersect excluded splits.
    def _no_overlap(a_name, b_name):
        a, b = split_scene_lists.get(a_name) or [], split_scene_lists.get(b_name) or []
        hit = set(a) & set(b)
        require(not hit, f"A6 isolation leak {a_name} ∩ {b_name}: {len(hit)} scenes, e.g. {sorted(hit)[:3]}")
    _no_overlap("scannetpp_train", "scannetpp_test")
    _no_overlap("scannetpp_val", "scannetpp_test")
    _no_overlap("ue_train", "ue_dev")
    _no_overlap("ue_train", "ue_test")
    _no_overlap("ue_dev", "ue_test")
    _no_overlap("dl3dv_train", "dl3dv_dev")
    _no_overlap("dl3dv_train", "dl3dv_test")
    _no_overlap("wildrgbd_train", "wildrgbd_val")
    _no_overlap("hypersim_train", "hypersim_val")
    result = dict(format="E6-2-A6-manifest-v2", status="ok", target_weights=DEFAULT_WEIGHTS,
                  excluded_frames=excluded_frames,
                  excluded_scene_lists=excluded_scene_lists,
                  source_scene_lists=pools, wildrgbd_categories=categories, ue_identity=identities,
                  validations=validations, wildrgbd_expanded="not_enabled", audit=stats,
                  excluded_test={k: len(v) for k, v in ((s, [x for x in seen.values() if x == s+"_test"])
                                                        for s in ("scannetpp", "ue", "dl3dv"))},
                  list_sha256=hashes, a4_sha256=hashlib.sha256(a.a4_manifest.read_bytes()).hexdigest())
    folder = a.out_dir / "lists"
    folder.mkdir(parents=True, exist_ok=False)
    for k, rows in dict(validations, train_a6=sum(pools.values(), [])).items():
        (folder / (k+".txt")).write_text("\n".join(rows)+"\n")
    (a.out_dir / "a6_manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("a4-manifest", "a2-list", "wild-raw-root", "scan-root", "out-dir"):
        ap.add_argument("--"+flag, required=True, type=Path)
    ap.add_argument("--audit-frames", type=int, default=3)
    prepare(ap.parse_args())

#!/usr/bin/env python3
"""Build an independent, fail-closed seven-source A6 manifest."""
import argparse
import hashlib
import importlib
import io
import json
import re
import zipfile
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def restore_dl(path, obj, zip_root, repo, output):
    """Rebuild missing training PNGs in an A6-only overlay. Never patch the source."""
    sid = obj["scene_name"]
    require(re.fullmatch("[a-f0-9]{64}", sid) and obj.get("preresize") == 768,
            f"unexpected DL3DV scene or size {path}")
    require(zip_root and repo, f"missing RGB, need --dl-zip-root and --loader-repo for {path}")
    candidates = [p for p in zip_root.glob("*K/"+sid+".zip") if re.fullmatch(r"[1-9]\d?K",p.parent.name)]
    require(len(candidates) == 1, f"expected one original ZIP {sid}: {candidates}")
    dl = importlib.import_module("23_prepare_dl3dv")
    directory = (output/"dl3dv"/sid).resolve()
    frames, restored = [], {}
    with zipfile.ZipFile(candidates[0]) as z:
        names = Counter(z.namelist())
        key = sid+"/transforms.json"
        require(names[key] == 1, f"ambiguous/missing {key}")
        raw = dl.frames_from_transforms(json.loads(z.read(key)), 2., "images_2")
        require(len(raw) == len(obj["frames"]) and len({x["file_path"] for x in raw}) == len(raw),
                f"DL3DV camera count/uniqueness {path}")
        for f, source in zip(obj["frames"], raw):
            rgb = path.parent/f["file_path"]
            basename = Path(source["file_path"]).name
            require(rgb.name == basename and rgb.parent == path.parent/"images_768"
                    and np.allclose(f["w2c"], source["w2c"], rtol=0, atol=1e-8),
                    f"DL3DV camera order/pose {rgb}")
            if not rgb.is_file():
                key = sid+"/"+source["file_path"]
                require(names[key] == 1, f"ambiguous/missing {key}")
                data = z.read(key)
                with Image.open(io.BytesIO(data)) as im:
                    require(im.format == "PNG" and im.size == (source["w"],source["h"]), key)
                    im.verify()
                png, camera = dl._preresize_one_frame(data, source, 768, str(repo), 1)
                require(all(np.isclose(camera[k], f[k], rtol=0, atol=1e-6)
                            for k in ("w","h","fx","fy","cx","cy")), f"camera mismatch {rgb}")
                rgb = directory/"images_768"/basename
                restored[rgb] = png
            frames.append(dict(f, file_path=str(rgb.resolve())))
    require(restored, "no missing training PNG")
    (directory/"images_768").mkdir(parents=True, exist_ok=False)
    for rgb, png in restored.items():
        rgb.write_bytes(png)
    out = directory/path.name
    repaired = dict(obj, frames=frames, a6_original=str(path), a6_zip=str(candidates[0]))
    out.write_text(json.dumps(repaired, allow_nan=False))
    return out, repaired, {str(p): sha(p) for p in [path, out, *restored]}


def scan_pair(path, frames):
    """Bidirectional depth agreement at a flagged jump, diagnostic only.

    23f stores ray distance, with pixel coordinates as in 23g.z_to_ray.
    """
    y, x = np.indices((192, 256))
    cameras = []
    for f in frames:
        require(f.get("depth_path"), "missing jump-frame depth")
        ray = np.load(path.parent/f["depth_path"], allow_pickle=False)
        require(ray.shape == x.shape, "unexpected jump-frame depth size")
        fx, cx = f["fx"]*256/f["w"], f["cx"]*256/f["w"]
        fy, cy = f["fy"]*192/f["h"], f["cy"]*192/f["h"]
        rays = np.stack([(x-cx)/fx, (y-cy)/fy, np.ones_like(x)], axis=-1)
        z = ray / np.linalg.norm(rays, axis=-1)
        w = np.eye(4)
        w[:3] = np.asarray(f["w2c"])[:3]
        cameras.append((rays, z, w, fx, fy, cx, cy))
    result = []
    for src, dst in (cameras, cameras[::-1]):
        rays, z, w = src[:3]
        _, target, other, fx, fy, cx, cy = dst
        tr = other @ np.linalg.inv(w)
        ok = np.isfinite(z) & (z > 0)
        pts = (rays[ok]*z[ok, None]) @ tr[:3,:3].T + tr[:3,3]
        X,Y,Z = pts[pts[:,2] > 0].T
        u, v = np.rint(fx*X/Z+cx), np.rint(fy*Y/Z+cy)
        hit = (u>=0) & (u<256) & (v>=0) & (v<192)
        obs = target[v[hit].astype(int), u[hit].astype(int)]
        valid = np.isfinite(obs) & (obs>0)
        err = np.abs(obs[valid]-Z[hit][valid])
        result.append(dict(valid=int(ok.sum()), supported=len(err),
                           median_abs_z_m=float(np.median(err)) if len(err) else None))
    return result


class UnusableScene(ValueError):
    """Only explicit data-quality failures may quarantine a training scene."""


def audit(path, obj, src, n, stats, *, full=False, diagnostic=None):
    frames = obj["frames"]
    scan = src == "scannetpp"
    dense = full and src in ("wildrgbd", "gobjaverse")
    if scan and full:
        from a6_data import scan_pose_stats
        pose = scan_pose_stats(frames)
        if pose["review_required"]:
            j = pose["jump_index"]
            try:
                pose["depth_pair"] = scan_pair(path, frames[j:j+2])
            except Exception as exc:
                pose["depth_error"] = str(exc)
            if diagnostic is not None and obj["scene_name"] == "d755b3d9d8":
                diagnostic.append(str(path))
            else:
                raise UnusableScene(f"ScanNet++ pose review required {path}: {pose}")
    if full:
        require(len({str(path.parent/f["file_path"]) for f in frames}) == len(frames),
                f"duplicate RGB records {path}")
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
                require(src != "hypersim" and not dense,
                        f"missing depth path {path} frame {i}")
                stats["missing_depth_frames"] += 1
                continue
            dp = path.parent / f["depth_path"]
            require(dp.is_file(), f"missing depth {dp}")
            if src == "hypersim" or dense:
                # A valid path can point to an entirely unobserved raw frame.
                # Check even the frames outside the RGB audit sample.
                depth = np.load(dp, allow_pickle=False)
                if dense:
                    require(depth.ndim == 2 and min(depth.shape) > 0 and
                            abs(depth.shape[0] - depth.shape[1]*f["h"]/f["w"]) <= .5,
                            f"depth shape mismatch {dp}")
                else:
                    require(depth.shape == (f["h"], f["w"]), f"HS depth shape mismatch {dp}")
                stats["depth_checked_frames"] += 1
                ok = np.isfinite(depth) & (depth > 0)
                if dense:
                    ok = align(ok.astype(np.uint8), (768, 768))
                if not ok.any():
                    excluded[str(i)] = "empty_depth"
                    stats["empty_depth_frames"] += 1
                    continue
        valid.append(i)
    if len(valid) < 15:
        raise UnusableScene(f"no 10+5 {path}: valid={len(valid)}")
    if excluded:
        if not any(r-l <= 75 for l, r in zip(valid, valid[14:])):
            raise UnusableScene(f"no {src} 10+5 window {path}")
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


POLICY = "A6-official-911-full-depth-scan-pose-v1"
AVAILABLE = "A6-official-available-v1"
STRICT_COUNTS = dict(COUNTS, dl3dv=(10340, 24, 24))


def digest(m):
    return hashlib.sha256(json.dumps({k:v for k,v in m.items() if k != "integrity_sha256"},
                                     sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify(m, rows, counts=STRICT_COUNTS, wild_counts=WILD):
    available = m.get("integrity_policy") == AVAILABLE
    require(m.get("status") == "ok" and m.get("integrity_policy") in (POLICY, AVAILABLE)
            and m.get("experiment") == "E6-2-A6" and m.get("integrity_sha256") == digest(m),
            "missing/stale A6 integrity audit")
    removed = Counter()
    if available:
        require(m["target_weights"] == DEFAULT_WEIGHTS, "A6 recipe changed")
        quarantine = m["quarantine"]
        paths = {e["path"] for e in quarantine}
        require(len(paths) == len(quarantine) and paths.isdisjoint(rows), "quarantine overlap")
        require(all(e["split"] in {s+"_train" for s in SOURCE_NAMES} and e["error"]
                    for e in quarantine), "invalid quarantine record")
        removed = Counter(e["split"] for e in quarantine)
        wild_removed = Counter(Path(e["path"]).parent.parent.name for e in quarantine
                               if e["split"] == "wildrgbd_train")
        wild_counts = {k:v-wild_removed[k] for k,v in wild_counts.items()}
        require(min(wild_counts.values()) > 0, "empty Wild category")
        for p in m["scan_diagnostic"]:
            require(p in m["validations"]["scannetpp_val"] and
                    json.loads(Path(p).read_text())["scene_name"] == "d755b3d9d8",
                    "unapproved ScanNet++ diagnostic")
        require(len(m["scan_diagnostic"]) <= 1, "unexpected ScanNet++ diagnostic count")
    pools = m["source_scene_lists"]
    require(set(pools) == set(SOURCE_NAMES) and rows == [p for s in SOURCE_NAMES for p in pools[s]]
            and len(set(rows)) == len(rows), "A6 ordered train list mismatch")
    for src, sizes in counts.items():
        require(pools[src] and (sizes[0] is None or len(pools[src])+removed[src+"_train"] == sizes[0]),
                f"wrong train count {src}")
        if len(sizes) > 1:
            key = {"wildrgbd":"wildrgbd_original","ue":"ue_dev","dl3dv":"dl3dv_dev"}.get(src,src+"_val")
            require(len(set(m["validations"][key])) == sizes[1], f"wrong count {key}")
        if len(sizes) > 2:
            require(len(set(m["excluded_scene_lists"][src+"_test"])) == sizes[2], f"wrong test count {src}")
    cats = m["wildrgbd_categories"]
    require({k:len(v) for k,v in cats.items()} == wild_counts and
            set(sum(cats.values(), [])) == set(pools["wildrgbd"]), "Wild category membership")
    for cat in wild_counts:
        train, val = wild.load_nvs_split(m["wild_raw_root"], cat)
        selected = {Path(p).parent.name for p in cats[cat]}
        require(train and val and not train & val and len(selected) == wild_counts[cat]
                and selected <= train and all(Path(p).parent.parent.name == cat for p in cats[cat]),
                f"not official Wild train {cat}")
        held = [Path(p).parent.name for p in m["validations"]["wildrgbd_original"]
                if Path(p).parent.parent.name == cat]
        require(set(held) <= val and len(set(held)) == counts["wildrgbd"][1]//len(wild_counts),
                f"not official Wild val {cat}")
    require(set(m["scan_sha256"]) == set(pools["scannetpp"] + m["validations"]["scannetpp_val"]),
            "incomplete ScanNet++ camera bindings")
    for p, expected in m["list_sha256"].items():
        require(sha(p) == expected, f"changed audited input {p}")
    for p, expected in m["overlay_sha256"].items():
        require(sha(p) == expected, f"changed DL3DV overlay {p}")
    for p, expected in m["scan_sha256"].items():
        require(sha(p) == expected, f"changed ScanNet++ cameras {p}")


def prepare(a, counts=None, wild_counts=None, wild_val_per_cat=None):
    # 164 reuses the historical audit for A7. Only the A6 CLI emits this policy.
    strict = getattr(a, "strict_a6", False)
    available = strict and getattr(a, "available_data", False)
    quarantine, diagnostic = [], []
    failures, overlays, cameras = [], {}, {}
    if strict:
        require(a.audit_frames >= 3, "A6 needs at least three RGB audit frames")
        a.out_dir.mkdir(parents=True, exist_ok=True)
        require(not any(a.out_dir.iterdir()), f"need fresh A6 output {a.out_dir}")
        counts = STRICT_COUNTS if counts is None else counts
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
                    cats[cat] += 1
                if split != "test":
                    try:
                        if src == "wildrgbd":
                            if (available and split == "train" and cat in official
                                    and scene not in official[cat]["train"] | official[cat]["val"]):
                                raise UnusableScene(f"unlisted Wild {cat}/{scene}")
                            require(cat in wild_counts and scene in official[cat][split],
                                    f"not official Wild {split}: cat={cat} scene={scene} {path}")
                        if strict and key == "dl3dv_train" and any(
                                not (path.parent/f["file_path"]).is_file() for f in obj["frames"]):
                            path, obj, files = restore_dl(path, obj, getattr(a,"dl_zip_root",None),
                                                          getattr(a,"loader_repo",None),
                                                          a.out_dir/"overlay")
                            overlays.update(files)
                        excluded = audit(path, obj, src, a.audit_frames, stats[key], full=strict,
                                         diagnostic=diagnostic if available and key=="scannetpp_val" else None)
                        if strict and src == "scannetpp":
                            cameras[str(path)] = sha(path)
                        if key == "wildrgbd_train":
                            categories[cat].append(str(path))
                        if excluded:
                            require(split == "train", f"invalid validation frames {path}: {excluded}")
                            excluded_frames[str(path)] = excluded
                    except Exception as exc:
                        if not strict:
                            raise
                        if available and split == "train" and isinstance(exc, UnusableScene):
                            quarantine.append(dict(split=key, scene=sid, path=str(p.resolve()), error=str(exc)))
                            identities.pop(str(path), None)
                            print(f"⚠️ quarantine {key} {sid}: {exc}", flush=True)
                            continue
                        failures.append(dict(split=key, scene=sid, path=str(p),
                                             error=f"{type(exc).__name__}: {exc}"))
                        print(f"❌ {key} {sid}: {exc}", flush=True)
                        continue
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
            marker = "✅" if len(out)==len(rows) else "❌" if any(x["split"]==key for x in failures) else "⚠️"
            print(f"{marker} {key} {len(out)}/{len(rows)}", flush=True)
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
    if strict:
        policy = AVAILABLE if available else POLICY
        report = dict(policy=policy, failures=failures, excluded_frames=excluded_frames,
                      quarantine=quarantine, scan_diagnostic=diagnostic,
                      overlay_sha256=overlays, audit=stats, accepted={k:len(v) for k,v in split_scene_lists.items()},
                      wild_official={k:len(v["train"]) for k,v in official.items()})
        dest = a.out_dir/"integrity.json"
        dest.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        require(not failures, f"{len(failures)} rejected, see {dest}")
        if available:
            result.update(quarantine=quarantine, scan_diagnostic=diagnostic)
        result.update(experiment="E6-2-A6", integrity_policy=policy, overlay_sha256=overlays,
                      scan_sha256=cameras, wild_raw_root=str(a.wild_raw_root.resolve()))
        result["integrity_sha256"] = digest(result)
        verify(result, sum(pools.values(), []), counts, wild_counts)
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
    ap.add_argument("--dl-zip-root", type=Path)
    ap.add_argument("--loader-repo", type=Path)
    ap.add_argument("--available-data", action="store_true",
                    help="Use official eligible training scenes, retain all evaluation identities")
    ap.set_defaults(strict_a6=True)
    prepare(ap.parse_args())

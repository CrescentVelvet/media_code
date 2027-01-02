"""A8-only manifest, sampler and additive annotations. Never edit a scene JSON."""

import hashlib
import importlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from a6_data import align, mask_file
from a6_step_sampler import SOURCE_NAMES, A6StepSampler, fixed_windows, stable_seed

COUNTS = dict(zip(SOURCE_NAMES, (605, 372, 10321, 186, 21676, 851, 10339)))
RECIPE = dict(zip(SOURCE_NAMES, (0.20, 0.20, 0.10, 0.05, 0.05, 0.10, 0.30)))
CONFIG = Path(__file__).parent / "configs/stage1/exp768_p8_gpp16_e6_2_a8.yaml"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, x):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(x, f, ensure_ascii=False, allow_nan=False, indent=2)


def validate(m, rows):
    require(m["experiment"] == "E6-2-A8" and m["target_weights"] == RECIPE, "A8 recipe")
    pools = m["source_scene_lists"]
    require({k: len(v) for k, v in pools.items()} == COUNTS, "seven pools")
    require(
        rows == [p for s in SOURCE_NAMES for p in pools[s]] and len(set(rows)) == 44350,
        "ordered train mismatch",
    )
    cats = m["wildrgbd_categories"]
    require(
        len(cats) == 46
        and all(cats.values())
        and sorted(sum(cats.values(), [])) == sorted(pools["wildrgbd"])
        and all(Path(p).parts[-3] == c for c in cats for p in cats[c]),
        "Wild46 partition",
    )
    v = m["validations"]
    require(
        len(set(v["wildrgbd_original"])) == 30
        and len(set(v["wildrgbd_expanded"])) == 430
        and set(v["wildrgbd_original"]).isdisjoint(v["wildrgbd_expanded"]),
        "Wild val",
    )
    require(all(set(rows).isdisjoint(paths) for paths in v.values()), "validation leakage")
    require(m["order_sha"] == digest(rows), "order changed")


class Sampler(A6StepSampler):
    # Reuse the stateless, shuffled 20-step cycle, without A6's recipe/identity.
    def __init__(self, m, rows, rank=0, start=0, stop=5000, seed=777):
        validate(m, rows)
        require(0 <= rank < 8 and 0 <= start <= stop <= 20000, "invalid shard")
        self.world_size = self.global_batch = 8
        self.rank, self.seed, self.batch_size_per_gpu = rank, seed, 1
        self.start_step, self.stop_steps, self.train_steps = start, stop, 20000
        self.manifest, self.weights = m, RECIPE
        self._cycle_cache, self._perm_cache = {}, {}
        lookup = {p: i for i, p in enumerate(rows)}
        self.source_indices = {s: [lookup[p] for p in ps] for s, ps in m["source_scene_lists"].items()}
        self.wild_categories = {s: [lookup[p] for p in ps] for s, ps in m["wildrgbd_categories"].items()}
        self.wild_cat_names = sorted(self.wild_categories)

    def probes(self):
        return [
            (
                "wildrgbd",
                (
                    self._scene_from_cycle(cat, self.wild_categories[cat], 0),
                    0,
                    stable_seed("a8-46", cat, self.seed) % 2**32,
                ),
            )
            for cat in self.wild_cat_names
        ]


def audit_plan(sampler):
    rows = list(sampler.iter_records(0, 20000))
    for k in (200, 5000, 20000):
        require(
            Counter(r["source"] for r in rows[: 8 * k]) == {s: round(p * 8 * k) for s, p in RECIPE.items()},
            "window counts",
        )
    cat = {idx: c for c, v in sampler.wild_categories.items() for idx in v}
    seen = Counter()
    for r in rows:
        if r["source"] == "wildrgbd":
            seen[cat[r["scene_idx"]]] += 1
    require(sorted(seen.values()) == [173] * 4 + [174] * 42, "Wild imbalance")
    require(rows[40000:] == list(sampler.iter_records(5000, 20000)), "5K replay")
    return digest(rows)


def legacy_bg(bits, valid):
    if valid.ndim == 4:
        valid = valid.squeeze(1)
    require(valid.ndim == 3 and valid.shape[-2:] == bits.shape[-2:], "background dimensions")
    return valid[:10].bool() & ((bits[:10] & 63) != 0) & ((bits[:10] & 128) == 0)


def hs_annotations(scene, raw, out):
    """Export NYU40 from the audited training list only. No fallback to dev masks."""
    import h5py

    key_fn = importlib.import_module("162_prepare_a6_hs_masks").source_key
    obj = read(scene)
    root = out / sha(scene)
    root.mkdir()
    entries = {}
    for i, fr in enumerate(obj["frames"]):
        sid, cam, key = key_fn(Path(scene), obj, fr)
        prefix = raw / sid / "images" / ("scene_" + cam + "_geometry_hdf5")
        sp, dp = [prefix / (key + "." + kind + ".hdf5") for kind in ("semantic", "depth_meters")]
        with h5py.File(sp) as f:
            seg = f["dataset"][:]
        with h5py.File(dp) as f:
            depth = f["dataset"][:]
        require(
            seg.shape == depth.shape == (fr["h"], fr["w"])
            and seg.dtype.kind == "i"
            and seg.min() >= -1
            and seg.max() <= 40
            and not (seg == 0).any()
            and key not in entries,
            "HS binding " + key,
        )
        rgb = Path(scene).parent / fr["file_path"]
        converted = Path(scene).parent / fr["depth_path"]
        with Image.open(rgb) as im:
            require(im.size == seg.shape[::-1], "HS RGB dimensions")
        require(
            np.array_equal(depth, np.load(converted, allow_pickle=False), equal_nan=True),
            "HS depth registration " + key,
        )
        # 1 wall, 2 floor, 4 material veto. Unknown/glass/mirror never become opaque.
        veto = (seg <= 0) | np.isin(seg, [9, 18, 38]) | ~np.isfinite(depth) | (depth <= 0)
        bits = (seg == 1).astype("uint8") + 2 * (seg == 2).astype("uint8") + 4 * veto.astype("uint8")
        dest = root / (key + ".png")
        Image.fromarray(bits).save(dest)
        entries[key] = dict(
            index=i,
            frame=digest(fr),
            mask=sha(dest),
            sem=sha(sp),
            depth=sha(dp),
            rgb=sha(rgb),
            converted=sha(converted),
        )
    return dict(camera=sha(scene), entries=entries)


# Additional hand annotations are diagnostics only. Never write into A6's
# trust bits, background mask, or UE opaque-person eligibility.
LABELS = dict(material=4, rgb=8, frame=16, gap=32, reflect=64, hand=128)


def frame_inventory(sample, source):
    scene = sample["scene_path"]
    require(
        scene == sample["planned_path"] and SOURCE_NAMES[int(sample["source_id"])] == source,
        "annotation source",
    )
    path = Path(scene)
    obj = read(path)
    camera = sha(path)
    result = []
    for j, i in enumerate(sample["target_indices"].flatten().tolist()):
        fr = obj["frames"][i]
        rgb = path.parent / fr["file_path"]
        with Image.open(rgb) as im:
            size = list(im.size)
        require(size == [fr.get("w", size[0]), fr.get("h", size[1])], "annotation RGB dimensions")
        owner = dict(
            scene=scene,
            source=source,
            camera=camera,
            index=i,
            frame=digest(fr),
            rgb=sha(rgb),
            file=str(rgb),
            size=size,
        )
        result.append(dict(owner, id=digest(owner), group="C" if j < 10 else "N"))
    return result


def inventory(ds, sampler):
    from a6_data import fetch

    targets = []
    for source, item in fixed_windows(sampler):
        sample = fetch(ds.ds, item, attempts=2)
        require(sample["scene_path"] == ds.data_path[item[0]], "non-training annotation target")
        targets.extend(frame_inventory(sample, source))
    require(len(targets) == len({r["id"] for r in targets}) == 480, "invalid fixed annotation set")
    return targets


def read_binary(path, owner, checksum):
    require(path.is_file() and not path.is_symlink() and sha(path) == checksum, "annotation mask drift")
    with Image.open(path) as im:
        require(
            im.format == "PNG" and im.mode == "L" and list(im.size) == owner["size"], "annotation mask format"
        )
        arr = np.array(im)
    require(np.isin(arr, [0, 255]).all() and (arr == 0).any(), "expected binary non-full mask")
    return (arr > 0).astype(np.uint8)


def import_labels(source, targets, out):
    import shutil

    doc = read(source)
    require(
        doc["schema"] == "A8-overlay-v1"
        and doc["inventory"] == digest(targets)
        and isinstance(doc["origin"], str)
        and doc["origin"].strip()
        and doc["labels"],
        "annotation provenance",
    )
    allowed = {v["id"]: v for v in targets}
    entries = {}
    root = out / "annotations"
    root.mkdir(parents=True)
    for label in doc["labels"]:
        key, name = label["id"], label["name"]
        require(key in allowed and name in LABELS, "unknown annotation or non-training frame")
        target = allowed[key]
        owner = entries.setdefault(target["scene"], {}).setdefault(
            str(target["index"]), dict(target, masks={})
        )
        require(name not in owner["masks"], "duplicate annotation")
        filename = key + "." + name + ".png"
        src = source.parent / filename
        read_binary(src, target, label["sha"])
        shutil.copyfile(src, root / filename)
        require(sha(root / filename) == label["sha"], "annotation copy changed")
        owner["masks"][name] = label["sha"]
    return entries


def apply_labels(batch, extra, present, root, entries):
    source = SOURCE_NAMES[int(batch["source_id"])]
    for j, target in enumerate(frame_inventory(batch, source)):
        owner = entries.get(str(target["index"]))
        if owner is None:
            continue
        # A frame may occur in another role when sampled for training.
        require(all(owner[k] == v for k, v in target.items() if k != "group"), "annotation frame/RGB drift")
        for name, checksum in owner["masks"].items():
            mask = read_binary(root / (target["id"] + "." + name + ".png"), target, checksum)
            aligned = align(mask, tuple(extra.shape[-2:]))
            require(not aligned.all(), f"full aligned {name} mask {target['id']}")
            extra[j] |= torch.from_numpy(aligned.copy()) * LABELS[name]
            present[j] |= LABELS[name]


def check_aligned(bits, extra):
    # Independent categories may intersect. Identical nonempty masks cannot
    # serve as independent evidence for multiple kinds of fine detail.
    for b, e in zip(bits, extra, strict=True):
        if not (e & 240).any():
            continue
        regions = {k: (e & LABELS[k]) != 0 for k in ("frame", "gap", "reflect")}
        regions["hand"] = hand(b, e)
        seen = {}
        for name, mask in regions.items():
            if mask.any():
                require(not mask.all(), f"full aligned {name} mask")
                for other, prev in seen.items():
                    require(not torch.equal(prev, mask), f"duplicate aligned {name}/{other} masks")
                seen[name] = mask


def overlay_stats(sample):
    """Audit the final crop. Eligibility here precedes the GT plane and anchor checks."""
    extra, bits = sample["a8_regions"], sample["region_bits"]
    valid = sample["target_depth_valid"].reshape_as(bits).bool()
    usable = valid & ((bits & 128) == 0) & ((extra & (4 | 8 | 64)) == 0)
    masks = {k: (extra & v) != 0 for k, v in LABELS.items()}
    masks["hand"] = hand(bits, extra)
    result = {}
    for group, sl in (("C", slice(10)), ("N", slice(10, 15))):
        result[group] = {
            k: dict(
                frames=int(m[sl].flatten(1).any(1).sum()),
                pixels=int(m[sl].sum()),
                valid_depth=int((m[sl] & valid[sl]).sum()),
                usable=int((m[sl] & usable[sl]).sum()),
                overlap={other: int((m[sl] & x[sl]).sum()) for other, x in masks.items() if other != k},
            )
            for k, m in masks.items()
        }
    return result


def overlay_summary(areas):
    summary = {}
    for src in SOURCE_NAMES:
        rows = [r for r in areas if r["source"] == src]
        for group in ("C", "N"):
            for name in LABELS:
                supported = [r for r in rows if r["regions"][group][name]["pixels"]]
                summary[f"{src}.{group}.{name}"] = dict(
                    scenes=len({r["scene"] for r in supported}),
                    **{
                        k: sum(r["regions"][group][name][k] for r in supported)
                        for k in ("frames", "pixels", "valid_depth", "usable")
                    },
                )
    return summary


def require_labels(windows):
    require(len(windows) == 32, "expected 32 annotation windows")
    missing = []
    for group in ("C", "N"):
        for name in ("hand", "frame", "gap", "reflect"):
            rows = [w["labels"][group][name] for w in windows]
            if not any(r["frames"] > 0 and r["pixels"] > 0 for r in rows):
                missing.append(group + "." + name)
    require(not missing, "missing thin annotation support " + str(missing))


def hand(bits, extra):
    return ((bits & 4) != 0) | ((extra & LABELS["hand"]) != 0)


def edge_support(sample, noise):
    """The GT core uses the same Sobel threshold regardless of visibility weights."""
    import a8_loss as L

    counts = Counter()
    for j, image in enumerate(sample["target_image"]):
        extra = sample["a8_regions"][j]
        regions = {name: (extra & LABELS[name]) != 0 for name in ("frame", "gap", "reflect")}
        regions["hand"] = hand(sample["region_bits"][j], extra)
        if not any(mask.any() for mask in regions.values()):
            continue
        valid = torch.isfinite(image).all(0) & ((extra & 8) == 0)
        _, info = L.edge(
            image, image, valid, torch.ones_like(image[0]), False, noise, 0.0, 0.0, regions=regions
        )
        for (s, key), row in info.items():
            if key.startswith("thin_"):
                group = "C" if j < 10 else "N"
                counts[f"{group}.{s}.{key[5:]}"] += int(row["n"])
    return counts


def check_core(counts):
    missing = [
        f"{g}.{s}.{label}"
        for g in ("C", "N")
        for s in (1, 2, 4)
        for label in ("hand", "frame", "gap", "reflect")
        if not counts.get(f"{g}.{s}.{label}", 0)
    ]
    require(not missing, "no thin GT core " + str(missing))


def extra_masks(extra, scene, indices):
    frames = read(scene)["frames"]
    present = torch.zeros(len(indices), dtype=torch.long)
    for j, i in enumerate(indices):
        for field, bit in (
            ("material_exclude_path", 4),
            ("rgb_exclude_path", 8),
            ("thin_frame_path", 16),
            ("finger_gap_path", 32),
            ("reflection_path", 64),
        ):
            path = frames[i].get(field)
            if path:
                mask = mask_file(Path(scene).parent / path, tuple(extra.shape[-2:]), 0)
                extra[j] |= torch.from_numpy(mask.copy()) * bit
                present[j] |= bit
    return present


def annotate(batch, entry, root, entries=None):
    bits = batch["region_bits"]
    sid = SOURCE_NAMES[int(batch["source_id"])]
    idx = batch["target_indices"].flatten().tolist()
    require(
        len(set(idx)) == 15
        and idx[:10] == batch["input_indices"].flatten().tolist()
        and (
            all(min(idx[:10]) < i < max(idx[:10]) for i in idx[10:])
            or read(batch["scene_path"]).get("frame_window_mode") == "random"
        ),
        "non-interpolated target",
    )
    require(batch["planned_path"] == batch["scene_path"], "scene substitution")
    # Keep background eligibility bit-for-bit independent from new annotations.
    batch["a8_bg"] = legacy_bg(bits, batch["input_depth_valid"])
    extra = torch.zeros_like(bits)
    if sid == "hypersim":
        scene = Path(batch["scene_path"])
        obj = read(scene)
        require(entry["camera"] == sha(scene), "HS camera changed")
        source = importlib.import_module("162_prepare_a6_hs_masks")
        for t, i in enumerate(idx):
            fr = obj["frames"][i]
            key = source.source_key(scene, obj, fr)[2]
            e = entry["entries"][key]
            path = root / entry["camera"] / (key + ".png")
            require(
                e["index"] == i and e["frame"] == digest(fr) and sha(path) == e["mask"], "HS frame binding"
            )
            require(
                e["rgb"] == sha(scene.parent / fr["file_path"])
                and e["converted"] == sha(scene.parent / fr["depth_path"]),
                "HS RGB/depth drift",
            )
            with Image.open(path) as img:
                require(img.size == (fr["w"], fr["h"]), "HS original size")
                arr = align(np.array(img), tuple(bits.shape[-2:]))
                extra[t] = torch.from_numpy(arr.copy())
    batch["a8_present"] = extra_masks(extra, batch["scene_path"], idx)
    if entries:
        apply_labels(batch, extra, batch["a8_present"], root.parent / "annotations", entries)
    check_aligned(bits, extra)
    require(extra.data_ptr() != bits.data_ptr(), "aliased A8 label")
    batch["a8_regions"] = extra
    return batch


class Dataset(torch.utils.data.Dataset):
    annotations = None

    def __init__(self, cfg, manifest, listing):
        from src.datasets.dynamic_dataset import DynamicInputDataset

        cfg.data.data_path = str(listing)
        cfg.data.a6_manifest = str(manifest)
        self.ds = DynamicInputDataset(cfg)
        m = read(manifest)
        self.data_path = list(map(str, self.ds.data_path))
        validate(m, self.data_path)
        self.hs = m["hs_train"]
        self.annotations = m.get("annotations", {})
        self.root = Path(manifest).parent / "hs_train"

    def __len__(self):
        return len(self.data_path)

    def __getitem__(self, item):
        from a6_data import fetch

        sample = fetch(self.ds, item, attempts=2)
        path = sample["scene_path"]
        return annotate(sample, self.hs.get(path), self.root, (self.annotations or {}).get(path))


def label_support(sample):
    groups = {"C": {}, "N": {}}
    for key, bit in (("hand", 4), ("frame", 16), ("gap", 32), ("reflect", 64)):
        flags, bits = ("region_present", "region_bits") if key == "hand" else ("a8_present", "a8_regions")
        declared = (sample[flags].flatten() & bit) != 0
        area = ((sample[bits] & bit) != 0).reshape(15, -1).sum(1)
        if key == "hand":
            declared |= (sample["a8_present"].flatten() & 128) != 0
            area = hand(sample["region_bits"], sample["a8_regions"]).reshape(15, -1).sum(1)
        require(len(declared) == 15 and not area[~declared].any(), "pixels without annotation " + key)
        for group, idx in (("C", slice(0, 10)), ("N", slice(10, 15))):
            groups[group][key] = dict(frames=int(declared[idx].sum()), pixels=int(area[idx].sum()))
    return groups


def window(sample, src, item):
    return dict(
        source=src,
        labels=label_support(sample),
        planned=list(map(int, item)),
        scene=sample["scene_path"],
        sample_seed=int(sample["sample_seed"]),
        retries=json.loads(sample["retries"]),
        targets=sample["target_indices"].flatten().tolist(),
        depth_rate=float(sample["target_depth_valid"].float().mean()),
        content={
            k: hashlib.sha256(sample[k].contiguous().numpy().tobytes()).hexdigest()
            for k in (
                "input_depth_scale_f",
                "target_depth",
                "target_depth_valid",
                "a8_bg",
                "region_bits",
                "a8_regions",
                "target_image",
                "target_c2w",
                "target_fxfycxcy",
            )
        },
        masks=hashlib.sha256(
            torch.stack([sample["region_bits"], sample["a8_regions"]]).numpy().tobytes()
        ).hexdigest(),
    )


def prepare(parent, raw, out, repo, labels=None, targets_only=False):
    import sys

    from omegaconf import OmegaConf

    sys.path.insert(0, str(repo))
    audit = importlib.import_module("170_expand_a7_wild")
    base = read(parent)
    ordered = (parent.parent / "lists/train_a7.txt").read_text().splitlines()
    audit.verify(base, ordered)
    w = base["wild46"]
    audit.derive(Path(w["base"]), Path(w["fs"]), Path(w["audit"]), Path(w["rgb"]), check_cameras=True)
    m = {k: base[k] for k in ("source_scene_lists", "wildrgbd_categories", "validations", "excluded_frames")}
    m.update(
        experiment="E6-2-A8",
        target_weights=RECIPE,
        order_sha=digest(ordered),
        parent_sha=sha(parent),
        windows32=[],
        status="pending",
        hs_train={},
    )
    sampler = Sampler(m, ordered)
    m["plan"] = audit_plan(sampler)
    require(
        all(Path(p).parent.resolve() not in out.resolve().parents for p in ordered),
        "A8 outputs cannot be under a scene",
    )
    out.mkdir(parents=True, exist_ok=False)
    root = out / "hs_train"
    root.mkdir()
    listing = out / "train.txt"
    listing.write_text("\n".join(ordered) + "\n")
    draft = out / "pending.json"
    write(draft, m)
    ds = Dataset(OmegaConf.load(CONFIG), draft, listing)
    targets = inventory(ds, sampler)
    write(out / "annotation_targets.json", targets)
    m["inventory"] = digest(targets)
    print("A8 annotation inventory", m["inventory"], flush=True)
    if targets_only:
        return
    require(labels and raw, "need independent --labels and --hs-raw")
    m["annotations"] = import_labels(labels, targets, out)
    doc = read(labels)
    write(out / "annotations" / "labels.json", doc)
    m["annotation_source"] = dict(sha=sha(out / "annotations" / "labels.json"), origin=doc["origin"])
    ds.annotations = m["annotations"]
    for path in m["source_scene_lists"]["hypersim"]:
        m["hs_train"][path] = hs_annotations(path, raw, root)
    ds.hs = m["hs_train"]
    m["windows32"] = [window(ds[item], s, item) for s, item in fixed_windows(sampler)]
    require_labels(m["windows32"])
    # Reopen every scene through A8, including HS semantic alignment and exclusions.
    counts = Counter()
    with (out / "loader.jsonl").open("x") as log:
        for i, path in enumerate(ordered):
            item = (i, 0, stable_seed("a8-loader", i) % 2**32)
            sample = ds[item]
            src = SOURCE_NAMES[int(sample["source_id"])]
            require(i in sampler.source_indices[src], "source mismatch")
            counts[src] += 1
            row = window(sample, src, item)
            row["camera"] = sha(path)
            print(json.dumps(row), file=log)
    require(counts == COUNTS, "loader audit")
    m["loader_sha"] = sha(out / "loader.jsonl")
    m["extended46"] = [window(ds[item], s, item) for s, item in sampler.probes()]
    # Export side-by-side witnesses from exactly the tensors seen by training.
    overlays = out / "overlays"
    overlays.mkdir()
    m["overlays"] = {}
    for wi, row in enumerate(m["windows32"]):
        if row["source"] != "hypersim":
            continue
        sample = ds[tuple(row["planned"])]
        for j, rgb in enumerate(sample["target_image"]):
            image = (255 * rgb.permute(1, 2, 0)).round().clamp(0, 255).byte().numpy()
            mask = sample["a8_regions"][j].numpy()
            overlay = image.copy()
            for bit, color in [(1, [255, 99, 0]), (2, [0, 180, 255]), (4, [255, 0, 180])]:
                ok = mask & bit != 0
                overlay[ok] = 0.5 * image[ok] + 0.5 * np.array(color)
            path = overlays / f"{wi}_{j}_{row['targets'][j]}.png"
            Image.fromarray(np.concatenate((image, overlay), axis=1)).save(path)
            m["overlays"][path.name] = sha(path)
    area = Counter()
    with (out / "cpu1600.jsonl").open("x") as log:
        for rec in sampler.iter_records(0, 200):
            item = (rec["scene_idx"], 0, rec["sample_seed"])
            sample = ds[item]
            for label, bit in (("wall", 1), ("floor", 2)):
                area[label] += int((sample["a8_regions"] & bit).bool().sum())
            print(json.dumps(window(sample, rec["source"], item)), file=log)
    require(min(area.values()) > 0, "empty HS wall/floor training labels")
    m.update(cpu_sha=sha(out / "cpu1600.jsonl"), hs_area=dict(area), status="loader_ok")
    m["signature"] = digest(m)
    write(out / "manifest.json", m)

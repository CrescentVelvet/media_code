#!/usr/bin/env python3
"""Export Hypersim NYU40 masks outside the dataset. The index is written last."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

# Hypersim frame.IIII.semantic.hdf5 uses NYU40, not semantic_instance IDs.
# https://github.com/apple/ml-hypersim#dataset-organization
LABELS = {"wall": 1, "floor": 2}
FORMAT = "A6-Hypersim-NYU40-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_key(scene, obj, frame):
    rgb = Path(frame["file_path"])
    scene_name, cam = rgb.parents[2].name, rgb.parent.name
    match = re.fullmatch(r"scene_(cam_\d{2})_final_preview", cam)
    if not match or not re.fullmatch(r"ai_\d{3}_\d{3}", scene_name):
        raise ValueError(f"unknown Hypersim preview layout: {rgb}")
    camera = match[1]
    if scene.stem != f"{scene_name}__{camera}" or obj["scene_name"] != f"{scene_name}_{camera}":
        raise ValueError(f"Hypersim scene/camera mismatch: {scene} vs {rgb}")
    key = re.fullmatch(r"(frame\.\d{4})\.tonemap\.jpg", rgb.name)
    if not key:
        raise ValueError(f"invalid Hypersim frame name: {rgb}")
    return scene_name, camera, key[1]


def export_masks(paths, raw, out):
    import h5py
    paths = [p.resolve(strict=True) for p in paths]
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("missing or duplicate HS scene")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    index = {"format": FORMAT, "labels": LABELS.copy(), "root": str(out), "scenes": {}}
    for scene in paths:
        obj = json.loads(scene.read_text(encoding="utf8"))
        rows = []
        for region in LABELS:
            (out / scene.stem / region).mkdir(parents=True)
        seen = set()
        for frame in obj["frames"]:
            sid, camera, key = source_key(scene, obj, frame)
            if key in seen:
                raise ValueError(f"duplicate HS frame: {scene} {key}")
            seen.add(key)
            folder = raw / sid / "images" / f"scene_{camera}_geometry_hdf5"
            with h5py.File(folder / (key+".semantic.hdf5"), "r") as f:
                seg = f["dataset"][:]
            with h5py.File(folder / (key+".depth_meters.hdf5"), "r") as f:
                depth = f["dataset"][:]
            shape = (frame["h"], frame["w"])
            if (seg.shape != shape or seg.dtype.kind != "i" or seg.min() < -1
                    or seg.max() > 40 or (seg == 0).any()):
                raise ValueError(f"invalid NYU40 map: {scene} {key}")
            with Image.open(scene.parent / frame["file_path"]) as im:
                if im.size != shape[::-1]:
                    raise ValueError(f"RGB shape mismatch: {scene} {key}")
            converted = np.load(scene.parent / frame["depth_path"], allow_pickle=False)
            if depth.shape != shape or not np.array_equal(depth, converted, equal_nan=True):
                raise ValueError(f"depth registration mismatch: {scene} {key}")
            row = {"file_path": frame["file_path"]}
            for region, label in LABELS.items():
                mask = seg == label
                dest = out / scene.stem / region / (key+".png")
                Image.fromarray(mask.astype(np.uint8)*255).save(dest, compress_level=1)
                row[region] = {"path": str(dest), "sha256": digest(dest),
                               "pixels": int(mask.sum()), "nyu40": label}
            rows.append(row)
        if not rows:
            raise ValueError(f"empty HS scene: {scene}")
        index["scenes"][str(scene)] = {"scene_sha256": digest(scene), "frames": rows}
        print(f"✅ {scene.stem} {len(rows)} frames", flush=True)
    (out / "hs_masks.json").write_text(json.dumps(index, indent=2)+"\n", encoding="utf8")
    return index


def scene_rows(index, scene, obj):
    if index.get("format") != FORMAT or index.get("labels") != LABELS:
        raise ValueError("unknown HS mask index or NYU40 mapping")
    entry = index["scenes"].get(str(scene.resolve()))
    if (not entry or entry["scene_sha256"] != digest(scene)
            or len(entry["frames"]) != len(obj["frames"])):
        raise ValueError(f"HS mask index scene mismatch: {scene}")
    return entry["frames"]


def bound_path(index, rows, scene, obj, fi, region):
    frame, row = obj["frames"][fi], rows[fi]
    _, _, key = source_key(scene, obj, frame)
    mask = row[region]
    path = Path(index["root"]) / scene.stem / region / (key+".png")
    if (row["file_path"] != frame["file_path"] or mask["nyu40"] != LABELS[region]
            or path.resolve() != path or str(path) != mask["path"] or digest(path) != mask["sha256"]):
        raise ValueError(f"HS mask binding or digest mismatch: {scene} {key} {region}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "raw-scenes", "out"):
        ap.add_argument("--"+arg, type=Path, required=True)
    a = ap.parse_args()
    manifest = json.loads(a.manifest.read_text(encoding="utf8"))
    if manifest["status"] != "ok":
        raise ValueError("manifest not accepted")
    if "sources" in manifest:
        hs = manifest["sources"]["hypersim"]
        paths = [Path(x) for x in Path(hs["val_list"]).read_text().splitlines() if x.strip()]
        train = Path(hs["train_list"]).read_text().splitlines()
    else:
        paths = list(map(Path, manifest["validations"]["hypersim_val"]))
        train = manifest["source_scene_lists"]["hypersim"]
    if len(paths) != 75 or not train or {p.stem for p in paths} & {Path(x).stem for x in train}:
        raise ValueError("expected 75 HS validation scenes disjoint from training")
    index = export_masks(paths, a.raw_scenes, a.out)
    print(f"✅ HS scenes={len(paths)} frames={sum(len(s['frames']) for s in index['scenes'].values())}")


if __name__ == "__main__":
    main()

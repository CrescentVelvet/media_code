#!/usr/bin/env python3
"""Bind independently annotated, original-size binary PNGs to the A8 training inventory."""

import argparse
from pathlib import Path

import a8_data as D


def pack(targets, folder, origin):
    index = {t["id"]: t for t in targets}
    D.require(len(index) == len(targets) and origin.strip(), "invalid inventory or provenance")
    labels = []
    for path in sorted(folder.iterdir()):
        parts = path.name.split(".")
        D.require(
            len(parts) == 3 and parts[0] in index and parts[1] in D.LABELS and parts[2] == "png",
            "expected <id>.<name>.png, found " + path.name,
        )
        key, name, _ = parts
        checksum = D.sha(path)
        D.read_binary(path, index[key], checksum)
        labels.append(dict(id=key, name=name, sha=checksum))
    D.require(labels, "empty annotation folder")
    return dict(schema="A8-overlay-v1", inventory=D.digest(targets), origin=origin, labels=labels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets", required=True, type=Path)
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--origin", required=True)
    args = p.parse_args()
    targets = D.read(args.targets)
    D.require(len(targets) == 480, "expected fixed 32 training windows")
    doc = pack(targets, args.folder, args.origin)
    D.write(args.folder / "labels.json", doc)
    print("A8 overlay", doc["inventory"], len(doc["labels"]))

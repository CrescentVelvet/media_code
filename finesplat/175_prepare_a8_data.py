#!/usr/bin/env python3
"""Read only A7 inputs, publish independent A8 lists only after CPU replay."""

import argparse
from pathlib import Path

from a8_data import prepare

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("parent", "out", "repo"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--hs-raw", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--targets-only", action="store_true")
    group.add_argument("--labels", type=Path)
    args = p.parse_args()
    if args.labels and not args.hs_raw:
        p.error("--labels requires --hs-raw")
    prepare(
        args.parent.resolve(),
        args.hs_raw and args.hs_raw.resolve(),
        args.out.resolve(),
        args.repo.resolve(),
        args.labels and args.labels.resolve(),
        args.targets_only,
    )

#!/usr/bin/env python3
"""Read only A7 inputs, publish independent A8 lists only after CPU replay."""

import argparse
from pathlib import Path

from a8_data import prepare

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("parent", "hs-raw", "out", "repo"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    prepare(args.parent.resolve(), args.hs_raw.resolve(), args.out.resolve(), args.repo.resolve())

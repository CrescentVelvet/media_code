#!/usr/bin/env python3
"""复用 157 的逐场景审计，单独锁定 A7 指定的历史 Wild 三类划分。"""
import argparse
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("a4-manifest", "a2-list", "wild-raw-root", "scan-root", "out-dir"):
        p.add_argument("--"+name, required=True, type=Path)
    a = p.parse_args()
    a.audit_frames = 3
    require(sha(a.a4_manifest) == A4_SHA, "需要已审计的 A4 历史划分")
    source = json.loads(a.a4_manifest.read_text(encoding="utf8"))["sources"]["wildrgbd"]
    rows = data.a4._read_list(Path(source["train_list"]))
    wild = data.wild
    unlisted = {}

    def split(root, cat):
        train, val = wild.load_nvs_split(root, cat)
        pool, unlisted[cat] = historical(rows, cat, train, val)
        return pool, val

    data.wild = SimpleNamespace(load_nvs_split=split, cat_split_file=wild.cat_split_file)
    data.prepare(a)
    # 保留动态采样器所需的 v2 格式，但不让历史 911 被误用作 A6 官方训练划分。
    original = a.out_dir/"a6_manifest.json"
    manifest = json.loads(original.read_text(encoding="utf8"))
    manifest.update(experiment="E6-2-A7", wild_policy="historical_911", wild_unlisted=unlisted)
    original.rename(a.out_dir/"a7_manifest.json")
    write(a.out_dir/"a7_manifest.json", manifest)
    (a.out_dir/"lists/train_a6.txt").rename(a.out_dir/"lists/train_a7.txt")
    print("✅ A7 独立清单，Wild 853 个官方训练场景和 58 个历史未列入场景")


if __name__ == "__main__":
    main()

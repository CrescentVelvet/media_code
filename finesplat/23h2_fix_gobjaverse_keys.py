#!/usr/bin/env python3
"""23h2_fix_gobjaverse_keys.py — 把 G-Objaverse 转换产物 json 的 `scene` 键改名为 `scene_name`。

背景（2026-12-23）：H100 上全量转换用的 23h 是旧版，json 顶层写成 "scene"；2Xplat 加载器读
`data_json["scene_name"]`（81 号契约），不改名会在首样本 KeyError。新版 23h 已直接写 scene_name，
本脚本只用于修已经转出来的产物（幂等：已有 scene_name 的跳过）。

用法（H100，转换全部结束后跑一遍；中途也可跑，正在写入的坏 json 会被跳过并计数）：
  python finesplat/23h2_fix_gobjaverse_keys.py --root /data/sata/00950754/datasets/gobjaverse_fs
"""
import argparse
import glob
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="G-Objaverse json：scene → scene_name")
    ap.add_argument("--root", required=True, help="gobjaverse_fs 根目录（含 group*/*/*.json）")
    a = ap.parse_args()
    paths = glob.glob(a.root + "/group*/*/opencv_cameras.json")
    fixed = skipped = bad = 0
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
        except (OSError, ValueError) as e:  # 正在写入或损坏：记录，不中断
            bad += 1
            print(f"  ⚠️ 跳过 {p}: {type(e).__name__}")
            continue
        if "scene_name" in j:
            skipped += 1
            continue
        j["scene_name"] = j.pop("scene", p.split("/")[-2])
        with open(p, "w", encoding="utf-8") as f:
            json.dump(j, f, indent=1)
        fixed += 1
    print(f"✅ 改名 {fixed}，已有 scene_name 跳过 {skipped}，读不出 {bad}，共 {len(paths)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

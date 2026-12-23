#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""117_fix_scene_json_keys.py — 修补已转换场景 json 的契约键（幂等）。

背景（2026-12-23）：23g / 23h 首版把加载器要读的 `scene_name` 写成了 `scene`，23g 还漏写
`frame_window_mode: random`。H100 上 23g / 23h 的全量转换若用首版跑，转完后不必重转，用本脚本
就地修补：scene → scene_name；--random-view 时补 frame_window_mode=random。只改 json 顶层键，
不碰 frames / npy。

用法：
  python finesplat/117_fix_scene_json_keys.py --root <out 根目录> [--random-view] [--dry]
  例：BlendedMVS：--root datasets/blendedmvs_fs --random-view
      G-Objaverse：--root datasets/gobjaverse_fs
"""
import argparse
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="转换输出根目录（递归找 opencv_cameras.json）")
    ap.add_argument("--random-view", action="store_true", help="同时补 frame_window_mode=random（无序视角源）")
    ap.add_argument("--dry", action="store_true", help="只报告不写")
    a = ap.parse_args()
    n = fixed = already = bad = 0
    for dp, _, fs in os.walk(a.root):
        if "opencv_cameras.json" not in fs:
            continue
        p = os.path.join(dp, "opencv_cameras.json")
        n += 1
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"❌ 读失败 {p}: {e}")
            continue
        changed = False
        if "scene_name" not in d:
            if "scene" in d:
                d["scene_name"] = d.pop("scene")
                changed = True
            else:
                bad += 1
                print(f"❌ 既无 scene_name 也无 scene：{p}")
                continue
        if a.random_view and d.get("frame_window_mode") != "random":
            d["frame_window_mode"] = "random"
            changed = True
        if not d.get("frames"):
            bad += 1
            print(f"❌ frames 为空：{p}")
            continue
        if changed:
            fixed += 1
            if not a.dry:
                tmp = p + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(d, f, indent=1)
                os.replace(tmp, p)
        else:
            already += 1
    print(f"📋 共 {n} 个 json：修补 {fixed}（{'dry 未写' if a.dry else '已写'}），本就正确 {already}，异常 {bad}")
    print("FIX_KEYS_DONE" if bad == 0 else "FIX_KEYS_HAS_BAD")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""把标注 json 里引用了「磁盘上已不存在的文件」的帧剔除（修复本地盘坏块造成的缺文件）。

背景：登录节点本地盘有坏块，迁移时 50 多个文件读不出来（见 _migrate/bad_files.txt）。训练加载器按 json 里的
file_path / depth_path 读文件，遇到缺失会在该场景报错。缺的都是单帧，把对应帧从 json 里去掉即可，场景保留。
相对路径（DL3DV 的 file_path 相对 json 目录、Hypersim 清单行相对清单目录）按各自规则解析。

用法（共享目录上运行；默认 dry-run 只统计）：
  python dubai_h100/17_prune_missing_frames.py --list "<清单>" [--list ...]
  python dubai_h100/17_prune_missing_frames.py --list ... --apply --backup-dir "<目录>"
"""
import argparse
import json
import os
import shutil
import sys
import collections


def resolve(p: str, base: str) -> str:
    return p if os.path.isabs(p) else os.path.join(base, p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="append", required=True, help="训练/测试清单 txt，可重复")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--backup-dir", default="")
    a = ap.parse_args()
    if a.apply and not a.backup_dir:
        sys.exit("❌ --apply 必须同时给 --backup-dir")

    stat = collections.Counter()
    scenes_hit = collections.defaultdict(set)
    for lst in a.list:
        list_dir = os.path.dirname(os.path.abspath(lst))
        rows = [resolve(l.strip(), list_dir) for l in open(lst, encoding="utf-8") if l.strip()]
        stat["json_total"] += len(rows)
        for jp in rows:
            try:
                d = json.load(open(jp, encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                stat["json_unreadable"] += 1
                print(f"  ⚠️ 读不了 json（原样保留）: {jp}: {e}")
                continue
            base = os.path.dirname(jp)
            frames = d.get("frames", [])
            keep = []
            for fr in frames:
                missing = [k for k in ("file_path", "depth_path")
                           if fr.get(k) and not os.path.isfile(resolve(fr[k], base))]
                if missing:
                    stat["frames_dropped"] += 1
                    scenes_hit[jp.split("/datasets/")[-1].split("/")[0] if "/datasets/" in jp else "dl3dv"].add(jp)
                else:
                    keep.append(fr)
            if len(keep) != len(frames):
                stat["json_changed"] += 1
                if a.apply:
                    if not keep:
                        print(f"  ❌ 整个场景的帧都没了，不改写（需人工处理）: {jp}")
                        stat["json_all_missing"] += 1
                        continue
                    dst = os.path.join(a.backup_dir, os.path.relpath(jp, "/"))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(jp, dst)
                    d["frames"] = keep
                    tmp = jp + ".prune.tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(d, f, indent=1)
                    os.replace(tmp, jp)
    print(("✅ 已剔除并改写" if a.apply else "🔍 dry-run（未改写）"))
    print(f"   json 总数 {stat['json_total']}，需要改写 {stat['json_changed']}，剔除帧 {stat['frames_dropped']}，"
          f"读不了的 json {stat['json_unreadable']}，整场景缺失 {stat['json_all_missing']}")
    for k, v in sorted(scenes_hit.items()):
        print(f"   {k}: 涉及 {len(v)} 个场景，例如 {sorted(v)[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

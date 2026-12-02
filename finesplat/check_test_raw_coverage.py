#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""查官方 test_scenes.txt 各场景在 DL3DV-ALL-480P 原始卷中的覆盖（本地快照版）。

把 test_scenes.txt 与各卷目录落点作为参数传入，避免 SSH 内联转义问题本身在远程重复踩坑；
实际在服务器执行。输出 JSON：total/missing/present 列表与缺失明细。
"""
import json
import os
import sys


def main(scenes_txt: str, raw_root: str, out_json: str) -> int:
    with open(scenes_txt, encoding="utf-8") as f:
        scenes = [l.strip() for l in f if l.strip()]
    # 扫描 1K..11K 卷下各场景目录
    index = {}
    for vol in sorted(os.listdir(raw_root)):
        vp = os.path.join(raw_root, vol)
        if not os.path.isdir(vp):
            continue
        for s in os.listdir(vp):
            if os.path.isdir(os.path.join(vp, s)):
                index.setdefault(s, []).append(vol)
    missing = [s for s in scenes if s not in index]
    dupes = {s: v for s, v in index.items() if len(v) > 1}
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            {
                "total": len(scenes),
                "missing_count": len(missing),
                "missing": missing,
                "present_count": len(scenes) - len(missing),
                "dupes_in_raw": dupes,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"total={len(scenes)} missing={len(missing)}")
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))

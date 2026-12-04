#!/usr/bin/env bash
# 本地场景状态一览
set -o pipefail
D=/home/velvet/datasets/dl3dv_480_fs/test
FIX=/home/velvet/repos/FineSplat/src/data/DL3DV/eval_ctx6_tgt8.json
PY=/home/velvet/miniconda3/envs/mvp/bin/python

echo "=== 进程"
n=$(ps aux | grep "[5]2_pull_frames" | wc -l)
echo "运行中的 52 号进程: $n"

echo ""
echo "=== 各场景帧数（应为 14）"
"$PY" - "$D" "$FIX" <<'PYEOF'
import json
import os
import sys

base, fix = sys.argv[1], sys.argv[2]
fx = json.load(open(fix, encoding="utf-8"))
ok = part = 0
for sid in sorted(os.listdir(base)):
    p = os.path.join(base, sid)
    if not os.path.isdir(p) or sid.startswith(".") or sid.endswith(".tmp"):
        continue
    j = os.path.join(p, "opencv_cameras.json")
    need = 0
    if os.path.isfile(j):
        d = json.load(open(j, encoding="utf-8"))
        info = fx.get(sid)
        if info:
            idx = sorted(set(info["context"]) | set(info["target"]))
            need = len(idx)
    have = 0
    im = os.path.join(p, "images_8")
    if os.path.isdir(im):
        have = len([f for f in os.listdir(im) if f.endswith(".png")])
    mark = "✓" if (need and have >= need) else " "
    if mark == "✓":
        ok += 1
    else:
        part += 1
    print("  %s %s  %2d/%2d 帧" % (mark, sid[:12], have, need))

print("\n完整 %d 个，不完整 %d 个" % (ok, part))
PYEOF

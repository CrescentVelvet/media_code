#!/usr/bin/env python
"""确定 monitor32 里究竟哪一份场景不可用（用于版本化 monitor31 协议）。

**直接 import evaluate_stage1 的 check_scenes**，保证判据与评测完全一致
（自己重写判据 = 两份口径漂移，已被 8f 那批"判定逻辑自身失效"的坑教训过）。

用法：python pin_monitor31.py <eval_script_dir> <repo> <data_root> [views] [out_txt]
输出：可用 id 列表、被剔除 id + 原因；有剔除则写显式清单。
"""
import importlib.util
import json
import os
import sys

if len(sys.argv) < 4:
    sys.exit("用法: pin_monitor31.py <eval_script_dir> <repo> <data_root> "
             "[views] [out_txt]")
EVAL_DIR = sys.argv[1]
REPO = sys.argv[2]
DATA_ROOT = sys.argv[3]
VIEWS = int(sys.argv[4]) if len(sys.argv) > 4 else 6

_spec = importlib.util.spec_from_file_location(
    "evalmod", os.path.join(EVAL_DIR, "evaluate_stage1.py"))
evalmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evalmod)

ts = os.path.join(REPO, "src/data/DL3DV/test_scenes.txt")
with open(ts, encoding="utf-8") as f:
    all_ids = sorted(l.strip() for l in f if l.strip())
want = all_ids[:32]

fx = os.path.join(REPO, f"src/data/DL3DV/eval_ctx{VIEWS}_tgt8.json")
with open(fx, encoding="utf-8") as f:
    fixture = json.load(f)

print(f"test_scenes 总数={len(all_ids)}  monitor32=前 {len(want)}")
print(f"data_root={DATA_ROOT}")
print(f"fixture={fx}")
print(f"判据来源: {os.path.join(EVAL_DIR, 'evaluate_stage1.py')}::check_scenes")

good, bad = evalmod.check_scenes(DATA_ROOT, want, fixture)
print(f"\n可用 {len(good)}/{len(want)}")
if bad:
    print("不可用（含原因）:")
    for sid, why in bad:
        print(f"  {sid}  <- {why}")
else:
    print("全部可用，monitor32 已完整，无需 monitor31")

if bad:
    out = (sys.argv[5] if len(sys.argv) > 5
           else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "monitor31_scenes.txt"))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(good) + "\n")
    print(f"\n已写 monitor31 清单: {out}（{len(good)} 行）")

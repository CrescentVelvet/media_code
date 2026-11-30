"""把一个图片目录切成 context / holdout 两份，构成位姿-free 的新视角评测（`02` 的 TARGET_DIR 输入）。

为什么要单独切：`02_run_inference.sh` 不给 `TARGET_DIR` 时用 context 图自身当 target，
得到的是**重渲染自一致**指标；要有意义的新视角数字必须留出一批没进 context 的帧。
两类帧都来自同一段采集（DA3 在同一 gauge 下预测位姿，再由官方 Sim(3) 对齐到 context 基准）。

产出目录结构（软链，省磁盘；`--copy` 改为复制）：

    <out>/ctx/ctx_00__<原名>.png ...
    <out>/tgt/tgt_00__<原名>.png ...
    <out>/split.json          # 记录源目录、选中的原始文件名、参数

用法：
    python 02a_make_holdout_split.py --images ~/.../images --out ~/fs_hold --num-ctx 6 --num-tgt 8
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

from ext_dataset import list_images


def evenly(n: int, k: int) -> list[int]:
    return sorted({int(round(i * (n - 1) / max(k - 1, 1))) for i in range(k)})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-ctx", type=int, default=6)
    ap.add_argument("--num-tgt", type=int, default=8)
    ap.add_argument("--copy", action="store_true", help="复制而非软链")
    args = ap.parse_args()

    names = list_images(args.images)
    if len(names) < args.num_ctx + args.num_tgt:
        sys.exit(f"❌ {args.images} 只有 {len(names)} 张，不够 ctx {args.num_ctx} + tgt {args.num_tgt}")

    ctx_idx = evenly(len(names), args.num_ctx)
    rest = [i for i in range(len(names)) if i not in set(ctx_idx)]
    tgt_idx = [rest[i] for i in evenly(len(rest), args.num_tgt)]

    ctx_dir, tgt_dir = os.path.join(args.out, "ctx"), os.path.join(args.out, "tgt")
    for d in (ctx_dir, tgt_dir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):  # 重跑时清掉旧切片，避免两张不同划分混在一起
            os.remove(os.path.join(d, f))

    def place(indices: list[int], prefix: str, out_dir: str) -> list[str]:
        placed = []
        for k, i in enumerate(indices):
            dst = os.path.join(out_dir, f"{prefix}_{k:02d}__{names[i]}")
            src = os.path.join(args.images, names[i])
            if args.copy:
                shutil.copy2(src, dst)
            else:
                os.symlink(os.path.abspath(src), dst)
            placed.append(names[i])
        return placed

    ctx_names = place(ctx_idx, "ctx", ctx_dir)
    tgt_names = place(tgt_idx, "tgt", tgt_dir)
    split = {
        "images_dir": os.path.abspath(args.images),
        "num_ctx": args.num_ctx,
        "num_tgt": args.num_tgt,
        "ctx_files": ctx_names,
        "tgt_files": tgt_names,
    }
    with open(os.path.join(args.out, "split.json"), "w", encoding="utf-8") as fh:
        json.dump(split, fh, ensure_ascii=False, indent=2)

    print(f"✅ 切分完成：{len(ctx_names)} context / {len(tgt_names)} holdout")
    print(f"   {ctx_dir}\n   {tgt_dir}")
    print("   下一步：IMAGES_DIR=<out>/ctx TARGET_DIR=<out>/tgt NUM_VIEWS=%d NUM_TARGET=%d "
          "bash finesplat/02_run_inference.sh" % (args.num_ctx, args.num_tgt))
    return 0


if __name__ == "__main__":
    sys.exit(main())

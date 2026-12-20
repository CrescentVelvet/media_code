#!/usr/bin/env python3
"""23b_prepare_dl3dv_960.py — DL3DV-ALL 960P / 2K 转换薄壳（train + test 两套）。

**本文件不含转换逻辑**，只做三件高分辨率档特有的事，然后转调 23 号：

  1. 缺省参数改为对应档（`--960` 或 `--2k`）：960P → `SCALE=4.0`、`images_4/`、
     `--src DL3DV-ALL-960P`、`--out dl3dv_960_fs`；2K → `SCALE=2.0`、`images_2/`、
     `--src DL3DV-ALL-2K`、`--out dl3dv_2k_fs`；两者都默认全量 11 卷
  2. **强制要求 `--subset`**（train/test 必须分别跑）。理由见下。
  3. 转换结束后做**场景清单核对**：train/test 不得有交集、清单覆盖要与
     `--scenes-file` 对齐，并把结果写进 `<out>/_manifest_<subset>.json`。

⚠️ **2K 档（2026-12-20 新增，实测）**：`DL3DV-ALL-2K` 的 zip 内图像在
   `images_2/`，实测 1920×1080，而 `transforms.json` 仍写 `w=3840 h=2160`
   → `scale=2.0`（k=4 相对 480P）。**注意 w/h 不统一**：抽样 270 个 zip 里
   95.2% 声明 3840×2160、4.8% 声明 1920×1080（产物 960×540）、极少数 640×360。
   所以「实际像素 == 声明/scale」这条约束对 2K 不能硬断言在 3840 上，见 23 号
   `--verify-cross-scale` 的口径（它对的是 w2c 与倍数关系，不假设单一名义分辨率）。

## 为什么必须分 train / test 两次跑（这是 50 号评测的前提）

`50_eval_context_fit.py:315` 读的是 `<data_root>/test/<scene_id>/`，而 23 号
默认只写 `<out>/train/`。**只转 train 的话，评测数据不会自动出现**，评测会在
每个场景上 `no json` 跳过，最后 `:372` 报「没有一个场景可评」。

两套清单的来源不同：
  train → `MVP/data/dl3dv_train.txt`（**是相机 json 路径，不是场景 ID**，
          需要 `sed` 抽出 scene_id；且服务器版 10347 行 / 本机版 9995 行内容不同）
  test  → `FineSplat/src/data/DL3DV/test_scenes.txt`（140 行，纯 scene_id）

## 为什么 960P 没有 --verify

官方处理包 `HwasikJeong/FineSplat_Datasets` 只有 `dl3dv_480` 档，没有 960 基准，
所以无法逐位对拍。**替代判据是「位姿与分辨率无关」**：同一份 `transforms.json`
按 SCALE=8 与 SCALE=4 各算一次，w2c 必须逐位相同、内参与 w/h 必须恰为 2 倍。
用 `--verify-cross-scale` 跑（实现在 23 号里，本薄壳只转调）。

用法（服务器，finesplat env）：
  # 0) 先验 960P 档本身（不需要全量转换，抽 3 个 zip 即可，1 分钟内）
  python 23b_prepare_dl3dv_960.py --verify-cross-scale

  # 1) train（全量约 2.8T；**workers=2，约 24h**，见下方「并发」一节）
  python 23b_prepare_dl3dv_960.py --subset train \
      --scenes-file /tmp/dl3dv_train_ids.txt --workers 2

  # 2) test（140 个场景，几分钟）
  python 23b_prepare_dl3dv_960.py --subset test \
      --scenes-file /c/code/FineSplat/src/data/DL3DV/test_scenes.txt --workers 2

## 并发：为什么默认 workers 从 12 改成 2（2026-12-10 实测）

`/data/sata` 是 **linear LVM**（不是 stripe）：实测写 10GB 只落在 `sdd` 一块盘上，
其余 5 盘增量 0.00GB。源 zip 与产物又同在 `satavg-satalv` 上，所以转换本质是
**在同一块机械盘上交替读 zip、写 png**。单盘读写共享上限约 55MB/s。

四组各 ≥8 分钟的对照（`Dirty` 全程稳定，非缓存假象）：

| workers | 场景/分钟 | MB/s |
|---|---|---|
| 1 | 5.23 | 27.2 |
| **2** | **6.34** | **34.4** |
| 3 | 5.2 | ~21 |
| 4 | 2.33 | 9.5 |

**worker 越多越慢**：w4 只有 w2 的 37%。多进程在单盘上互相打断寻道。
⚠️ 别用短窗口测速——本机 `dirty_background_ratio=10%` = 151GB，写 1~2GB 全被内存
吸收，测出 290~742MB/s 的假值。必须跑 ≥8 分钟并确认 `Dirty` 没持续增长。
完整推导与两个被证伪的优化（按物理顺序读、整包读进内存）见 `NOTES.md` 第 48 条。

  # 3) 小试（先转 5 个场景测速，再决定全量）
  python 23b_prepare_dl3dv_960.py --subset train --limit 5 --dry

⚠️ 输出根目录 `dl3dv_960_fs` **不得与 480P 的 `dl3dv_480_fs` 混用**：
场景 ID 两套完全相同，混放会静默读到错误的图像目录（`images_8` vs `images_4`）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PREP = os.path.join(SCRIPT_DIR, "23_prepare_dl3dv.py")

D960 = "/data/sata/00950754/dl3dv/DL3DV-ALL-960P"
O960 = "/data/sata/00950754/dl3dv/dl3dv_960_fs"
# 2K 档（2026-12-20 实测：images_2 / 1920×1080 / scale=2.0）
D2K = "/data/sata/00950754/dl3dv/DL3DV-ALL-2K"
O2K = "/data/sata/00950754/dl3dv/dl3dv_2k_fs"


def check_manifest(out_root: str, subset: str, want_path: str,
                   images_dir: str = "images_4", scale: float = 4.0,
                   recipe: str = "960P") -> int:
    """核对转换产物 vs 期望清单；写 _manifest_<subset>.json。"""
    sdir = os.path.join(out_root, subset)
    have = set()
    if os.path.isdir(sdir):
        for d in os.listdir(sdir):
            if os.path.isfile(os.path.join(sdir, d, "opencv_cameras.json")):
                have.add(d)
    want = set()
    if want_path and os.path.isfile(want_path):
        with open(want_path, encoding="utf-8") as f:
            want = {l.strip() for l in f if l.strip()}

    gaps = sorted(want - have) if want else []
    extra = sorted(have - want) if want else []
    man = {"subset": subset, "out_root": out_root,
           "n_have": len(have), "n_want": len(want),
           "n_gap": len(gaps), "n_extra": len(extra),
           "gap_sample": gaps[:20], "extra_sample": extra[:20],
           "images_dir": images_dir, "scale": scale,
           "recipe": recipe,
           "note": f"{recipe}：SCALE={scale} / {images_dir}；与 480P 的场景 ID 相同但目录不同"}
    mp = os.path.join(out_root, f"_manifest_{subset}.json")
    os.makedirs(out_root, exist_ok=True)
    with open(mp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)

    print(f"\n📊 [{subset}] 就绪 {len(have)}" +
          (f" / 期望 {len(want)}，缺口 {len(gaps)}" if want else "（未提供清单，不核对覆盖）"))
    for g in gaps[:10]:
        print(f"   MISSING {g[:16]}…")
    if extra:
        print(f"   ⚠️ 多出 {len(extra)} 个不在清单里（前 3: "
              f"{[e[:12] for e in extra[:3]]}）")
    print(f"   清单 → {mp}")
    return 0 if not gaps else 1


def check_disjoint(out_root: str) -> int:
    """train 与 test 不得有交集——有交集意味着同一个场景既是训练又是评测。"""
    sets = {}
    for sub in ("train", "test"):
        d = os.path.join(out_root, sub)
        sets[sub] = ({x for x in os.listdir(d)
                      if os.path.isfile(os.path.join(d, x, "opencv_cameras.json"))}
                     if os.path.isdir(d) else set())
    both = sorted(sets["train"] & sets["test"])
    if both:
        print(f"\n❌ train 与 test 交集 {len(both)} 个场景（前 5: "
              f"{[b[:12] for b in both[:5]]}）")
        print("   训练/评测必须互斥，否则评测数字虚高。请检查两份 scenes-file。")
        return 1
    if sets["train"] or sets["test"]:
        print(f"\n✅ train({len(sets['train'])}) 与 test({len(sets['test'])}) 互斥")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="960P / 2K 转换薄壳（转调 23 号）")
    ap.add_argument("--subset", choices=["train", "test"], default="",
                    help="必填（除了 --verify-cross-scale 之外）。train/test 必须分别跑")
    ap.add_argument("--scenes-file", default="", help="scene_id 清单（一行一个）")
    ap.add_argument("--2k", dest="use_2k", action="store_true",
                    help="切 2K 档（scale=2.0 / images_2），默认路径改 DL3DV-ALL-2K / dl3dv_2k_fs")
    ap.add_argument("--src", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=2,
                    help="默认 2（实测最优）；>2 会在单盘上互相打断寻道，见模块 docstring")
    ap.add_argument("--volumes", default="", help="默认全量 1K..11K")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--verify-cross-scale", dest="verify_cross", action="store_true",
                    help="只做跨档自洽性检查（w2c 与分辨率无关）")
    ap.add_argument("--verify-n", type=int, default=3)
    ap.add_argument("--no-manifest", action="store_true",
                    help="跳过转换后的清单核对")
    ap.add_argument("--preresize", type=int, default=0,
                    help=">0：转换时按训练 loader 同款函数预缩成 N×N（E8 train 用 768；test 保持原生）。"
                         "⚠️ 必须用训练 env 的 python（twoxplat）跑，PIL 版本要与训练一致")
    ap.add_argument("--loader-repo", default="/data/00950754/repos/2Xplat")
    ap.add_argument("--png-level", type=int, default=1)
    args = ap.parse_args()

    if not os.path.isfile(PREP):
        print(f"❌ 找不到 {PREP}")
        return 1

    recipe = "2K" if args.use_2k else "960P"
    scale = 2.0 if args.use_2k else 4.0
    images_dir = "images_2" if args.use_2k else "images_4"
    out_images_dir = f"images_{args.preresize}" if args.preresize else images_dir
    src = args.src or (D2K if args.use_2k else D960)
    out = args.out or (O2K if args.use_2k else O960)

    base = [sys.executable, PREP, "--2k" if args.use_2k else "--960",
            "--src", src, "--out", out]
    if args.volumes:
        base += ["--volumes", args.volumes]

    if args.verify_cross:
        cmd = base + ["--verify-cross-scale", "--verify-n", str(args.verify_n)]
        print(f"🚀 {recipe} 跨档自洽性检查（不需要全量数据）")
        return subprocess.call(cmd)

    if not args.subset:
        print("❌ 必须显式指定 --subset train 或 --subset test")
        print("   理由：50 号评测读 <data_root>/test/，23 号默认只写 train/。")
        print("   只转 train 会让评测在每个场景 no json 跳过，最后报「没有一个场景可评」。")
        return 1

    cmd = base + ["--subset", args.subset, "--workers", str(args.workers)]
    if args.preresize:
        cmd += ["--preresize", str(args.preresize), "--loader-repo", args.loader_repo,
                "--png-level", str(args.png_level)]
    if args.scenes_file:
        cmd += ["--scenes-file", args.scenes_file]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.dry:
        cmd += ["--dry"]

    print(f"🚀 [{recipe}/{args.subset}] 转调 23 号")
    print(f"  📁 源: {src}")
    print(f"  💾 出: {out}/{args.subset}/  ({out_images_dir}, SCALE={scale}"
          f"{f', 预缩 {args.preresize}²' if args.preresize else ', 原生'})")
    if args.preresize and "twoxplat" not in sys.executable:
        print(f"  ⚠️  当前 python 是 {sys.executable}，不是训练 env（twoxplat）——"
              f"预缩要求 PIL 与训练一致，否则 loader 侧不再逐位等价")
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f"❌ 23 号返回 {rc}")
        return rc

    if not args.dry and not args.no_manifest:
        rc2 = check_manifest(out, args.subset, args.scenes_file,
                             images_dir=out_images_dir, scale=scale, recipe=recipe)
        check_disjoint(out)   # 只在两套都在时才报，否则静默
        return rc2
    return 0


if __name__ == "__main__":
    sys.exit(main())

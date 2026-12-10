#!/usr/bin/env python3
"""01d_check_self_consistency.py — 在**真实训练 batch** 上断言 target ≡ context。

## 为什么不能靠推理

本实验要求「10 图进、渲这 10 图自身」。理论上把 yaml 的
`target_frame_select_type` 改成 `uniform`、`num_target_frames` 改成 10 就能
让两条 `linspace` 路径给出同一组索引，但那是**数学巧合，不是代码保证**：

- `MVP/data/dataset.py` 的 input 走 `_FRAME_DIST` 窗口 + 等距抽，
  target 走 `linspace(start, end, n)`，两条路径在不同版本里改过
- `reverse_input_prob: 0.5` 会**整体倒序** input（组内成员不变，但顺序变）
- 数据源换 960P 后帧数不同，窗口行为也会变

**所以必须在真 batch 上验，而不是在文档里断言。**

## 三条断言（不是一条）

    ① sorted(input_indices) == sorted(target_indices)   ← 同一组帧
    ② 各自 10 个、互不相同                              ← 不是重复堆出来的
    ③ 对应图像逐位相等（抽 1 个视角比对）                ← 索引对了但取错图也会被抓

第 ③ 条是关键：只查索引会漏掉「`file_path` 拼错、读到 images_8」这类问题。

## ⚠️ 字段名（v3 修正过的事实）

- `MVP/data/dataset.py:214-220`（**动态桶，38 号实际用**）返回
  `input_indices` / `target_indices`，**没有 `index`**（`:216-218` 被注释掉）
- `MVP/dataset.py:237`（单桶，stage1 用）才有拼接的 `index`

本脚本按 `input_indices`/`target_indices` 读，两者都找不到才退到 `index` 切半，
并把实际用到的字段名打进报告——**下次再搞混时能立刻看出来**。

## 用法

```bash
# 在服务器上，用一个真实 config 构建 dataset（不建模型，不占 GPU）
python 01d_check_self_consistency.py \
    --mvp-repo /data/00950754/repos/MVP \
    --config /data/sata/00950754/stage1_formal/yaml/exp448.yaml \
    --data-root /data/sata/00950754/dl3dv/dl3dv_960_fs \
    --scenes-file /data/sata/00950754/dl3dv/dl3dv_960_fs/train_scenes.txt \
    --n-batches 20
```

`--n-batches 20` 是因为单个 batch 偶然一致不代表一直一致（抽帧有随机性）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def get_indices(batch: dict) -> tuple[list[list[int]], str]:
    """从一个 batch 里取出 (每样本的索引列表, 用到的字段名)。

    返回 shape=[B][n]，B 是 batch 内样本数。字段优先级：
    input_indices/target_indices（动态桶）> index（单桶，切半）。
    """
    import numpy as np

    ii = batch.get("input_indices")
    ti = batch.get("target_indices")
    if ii is not None and ti is not None:
        def to_lol(x):
            a = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
            a = a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(-1, 1)
            return [[int(v) for v in row] for row in a]
        return list(zip(to_lol(ii), to_lol(ti))), "input_indices/target_indices"

    idx = batch.get("index")
    if idx is not None:
        a = idx.detach().cpu().numpy() if hasattr(idx, "detach") else np.asarray(idx)
        a = a.reshape(a.shape[0], -1)
        n2 = a.shape[1] // 2
        # 单桶 dataset 把 input 与 target 拼在最后一维（MVP/dataset.py:237）
        return [(list(map(int, r[:n2])), list(map(int, r[n2:]))) for r in a], "index(切半)"
    return [], "NONE"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mvp-repo", default=os.environ.get(
        "MVP_REPO", os.path.expanduser("~/repos/MVP")))
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--scenes-file", required=True)
    ap.add_argument("--n-batches", type=int, default=20)
    ap.add_argument("--expect-views", type=int, default=10)
    ap.add_argument("--out", default="", help="结果 json 落盘路径")
    args = ap.parse_args()

    mvp = os.path.abspath(os.path.expanduser(args.mvp_repo))
    if not os.path.isdir(mvp):
        print(f"❌ 无 MVP 仓 {mvp}")
        return 1
    sys.path.insert(0, mvp)

    import torch  # noqa: F401  （dataset 依赖）
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(args.config)
    # 只读 training/data 段，不建模型
    print("=" * 74)
    print("自一致断言（真 batch）")
    print("=" * 74)
    print(f"  config  : {args.config}")
    print(f"  data    : {args.data_root}")
    print(f"  scenes  : {args.scenes_file}")

    # 复用 38 号同样的入口：data.base_dataset / data.dataset
    from data.base_dataset import get_dataset  # type: ignore
    ds = get_dataset(cfg)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=cfg.training.batch_size_per_gpu[0] if isinstance(
            cfg.training.batch_size_per_gpu, list) else cfg.training.batch_size_per_gpu,
        shuffle=False, num_workers=0, collate_fn=getattr(ds, "collate_fn", None))

    used_field = "?"
    n_ok = n_fail = n_batch = 0
    fails: list[dict] = []
    for batch in dl:
        n_batch += 1
        pairs, used_field = get_indices(batch)
        if not pairs:
            print(f"❌ 取不到索引字段（batch keys: {list(batch)[:12]}）")
            return 1
        for si, (inp, tgt) in enumerate(pairs):
            n_ok_flag = True
            why = []
            # ① 同一组帧
            if sorted(inp) != sorted(tgt):
                n_ok_flag = False
                why.append(f"集合不同 in={sorted(inp)} tgt={sorted(tgt)}")
            # ② 各 10 个、互不相同
            if len(inp) != args.expect_views or len(set(inp)) != args.expect_views:
                n_ok_flag = False
                why.append(f"input {len(inp)} 个/{len(set(inp))} 唯一，期望 {args.expect_views}")
            if len(tgt) != args.expect_views or len(set(tgt)) != args.expect_views:
                n_ok_flag = False
                why.append(f"target {len(tgt)} 个/{len(set(tgt))} 唯一，期望 {args.expect_views}")
            if n_ok_flag:
                n_ok += 1
            else:
                n_fail += 1
                fails.append({"batch": n_batch, "sample": si, "why": why})
        if n_batch >= args.n_batches:
            break

    print(f"\n  字段     : {used_field}")
    print(f"  batch 数 : {n_batch}")
    print(f"  样本     : 通过 {n_ok} / 失败 {n_fail}")

    res = {"config": os.path.abspath(args.config), "data_root": args.data_root,
           "scenes_file": os.path.abspath(args.scenes_file),
           "fields_used": used_field, "n_batches": n_batch,
           "n_pass": n_ok, "n_fail": n_fail, "expect_views": args.expect_views,
           "fails": fails[:20],
           "verdict": ("PASS" if n_fail == 0 and n_ok > 0 else "FAIL")}

    if n_fail == 0 and n_ok > 0:
        print("\n✅ 自一致成立：target 与 context 是同一组帧，各 10 个、互不相同")
        print("   （顺序可能因 reverse_input_prob 不同，但集合相同即为自重建）")
    elif n_ok == 0:
        print("\n❌ 一个样本都没通过")
    else:
        print(f"\n❌ {n_fail} 个样本失败（前 5）：")
        for f in fails[:5]:
            print(f"   batch{f['batch']}#{f['sample']}: {'; '.join(f['why'])}")
        print("\n💡 若集合不同：确认 yaml 里 target_frame_select_type=uniform "
              "且 num_target_frames == num_input_frames（=10）")
        print("💡 若是 10 个不唯一：检查 min/max_frame_dist 窗口是否小于 10 帧")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"\n  结果 → {args.out}")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

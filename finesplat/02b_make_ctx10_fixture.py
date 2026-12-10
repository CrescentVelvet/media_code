#!/usr/bin/env python3
"""02b_make_ctx10_fixture.py — 派生 10 视角**自一致** fixture（context ≡ target）。

## 为什么需要它

服务器上只有 `eval_ctx{6,12,24}_tgt8.json`，**没有 ctx10**；而
`50_eval_context_fit.py:233` 的 `--views` 是 `choices=[6,12,24]`、`:301` 直接拼
`eval_ctx%d_tgt8.json` → 10 视角会 `FileNotFoundError`。

本脚本从 ctx12 派生 ctx10，并把 target 设成**与 context 完全相同**，
用于「10 图进、渲这 10 图自身」的自重建口径。

## 为什么从 ctx12 派生而不是从 ctx6 或重新抽帧

- 从 ctx24 抽 10 会丢太多（稀疏），从 ctx6 抽 10 是放大（重复）
- **保留 ctx12 的帧身份**意味着不重新抽帧，避免「fixture 的帧和训练分布的帧
  不是同一批」这种说不清的问题；ctx12 的 12 个帧本来就是均匀覆盖全序列的

抽取规则：`np.linspace(0, 11, 10)` 取整 → `[0,1,2,4,5,6,7,9,10,11]`。
**去掉 index 3 和 8**（第 4、第 9 个），保留两端，分布仍均匀。

## ⚠️ 三条硬约束（都在脚本里断言，不靠人记）

1. **10 个索引必须互不相同**，且升序（下游按序当成时间序列看）
2. **target ≡ context**（逐位相同）。这是自一致口径的定义；写成别的就是
   留出视角协议，需要改回 `evaluate_stage1_native.py`，不能用 50 号
3. **给了 `--data-root` 就必须逐场景核对帧数够用**：`max(idx) < len(frames)`。
   只查「总帧数 > 最大索引」不够（差一错误），要真的读 `frames` 长度。

## 为什么必须冻结 SHA256

`50_eval_context_fit.py` 的 `summary.json` 只记录 ckpt 的 sha256，**不记录
fixture**。同一批数字若换了 fixture（哪怕只是子集不同），均值的可比性就断了。
本脚本把 fixture 的 sha256 写进 `_manifest_self.json`，评测报告必须带上它。

## 用法

```bash
# 只生成 fixture（不核对数据，可离线跑）
python 02b_make_ctx10_fixture.py \
    --src-fixture /c/code/FineSplat/src/data/DL3DV/eval_ctx12_tgt8.json \
    --out-fineplat-repo /c/code/FineSplat \
    --out-name eval_ctx10_self.json

# 生成 + 对 960P 产物逐场景核对（推荐，正式评测前必做）
python 02b_make_ctx10_fixture.py \
    --data-root /data/sata/00950754/dl3dv/dl3dv_960_fs \
    --scenes-file /tmp/dl3dv_test_ids.txt \
    --require-all-scenes
```

`--require-all-scenes` 是正式冻结用的：任何一个场景因帧数不足被剔除就退非零，
防止「评测集合悄悄缩水，均值不可比」（§7.5 的完整性要求）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick10(n_src: int, n_out: int = 10) -> list[int]:
    """从 n_src 个位置里均匀取 n_out 个下标（含两端），去重后校验。"""
    if n_out > n_src:
        raise ValueError(f"源只有 {n_src} 个，无法抽 {n_out} 个")
    pos = np.linspace(0, n_src - 1, n_out).round().astype(int)
    idxs = [int(p) for p in pos]
    if len(set(idxs)) != n_out:
        raise ValueError(f"linspace 去重后只剩 {len(set(idxs))} 个（源 {n_src}）")
    return idxs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-fixture", default=os.path.join(
        "/c/code/FineSplat/src/data/DL3DV/eval_ctx12_tgt8.json"),
        help="源 fixture（必须是 ctx12_tgt8.json 格式：{scene: {context, target}}）")
    ap.add_argument("--out-dir", default="",
                    help="输出目录；默认与源 fixture 同目录")
    ap.add_argument("--out-name", default="eval_ctx10_self.json")
    ap.add_argument("--data-root", default="",
                    help="可选：960P 产物根（含 test/<scene>/opencv_cameras.json），"
                         "给了就逐场景核对帧数够用")
    ap.add_argument("--scenes-file", default="",
                    help="可选：只处理这些 scene_id（一行一个）")
    ap.add_argument("--require-all-scenes", action="store_true",
                    help="正式冻结用：任何场景被剔除就退非零")
    ap.add_argument("--subset", default="test",
                    help="data-root 下的子目录名（默认 test，与 50 号一致）")
    args = ap.parse_args()

    src = os.path.abspath(args.src_fixture)
    if not os.path.isfile(src):
        print(f"❌ 找不到源 fixture: {src}")
        return 1
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.dirname(src)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, args.out_name)

    with open(src, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        raw = {x["scene_name"]: x for x in raw}

    want = None
    if args.scenes_file:
        with open(args.scenes_file, encoding="utf-8") as f:
            want = {l.strip() for l in f if l.strip()}
        print(f"📋 scenes-file: {len(want)} 个场景")

    print(f"📖 源 fixture: {src}")
    print(f"   场景数 {len(raw)}，sha256 {sha256_file(src)[:16]}…")

    # 检查源 fixture 的 ctx 长度是否一致，不一致就报出来（不同长度要各自抽）
    lens = {}
    for sid, info in raw.items():
        lens.setdefault(len(info["context"]), []).append(sid)
    print(f"   源 context 长度分布: " +
          ", ".join(f"{k}v×{len(v)}" for k, v in sorted(lens.items())))
    if 12 not in lens:
        print("❌ 源 fixture 里没有 12 视角的场景，本脚本只会从 12 抽 10")
        return 1

    data_root = os.path.abspath(os.path.expanduser(args.data_root)) if args.data_root else ""
    out, dropped, checked = {}, [], 0

    for sid in sorted(raw):
        if want is not None and sid not in want:
            continue
        ctx12 = list(raw[sid]["context"])
        if len(ctx12) != 12:
            dropped.append((sid, f"源 context 是 {len(ctx12)} 个，跳过"))
            continue
        try:
            pos = pick10(12, 10)
        except ValueError as e:
            dropped.append((sid, str(e)))
            continue
        ctx10 = [ctx12[i] for i in pos]

        # 硬约束 1：互不相同且升序
        assert len(set(ctx10)) == 10, f"{sid} 抽出的 10 个索引有重复: {ctx10}"
        if ctx10 != sorted(ctx10):
            dropped.append((sid, f"抽出的索引非升序: {ctx10}"))
            continue

        # 可选：对真数据核对帧数（硬约束 3）
        if data_root:
            jp = os.path.join(data_root, args.subset, sid, "opencv_cameras.json")
            if not os.path.isfile(jp):
                dropped.append((sid, "no opencv_cameras.json"))
                continue
            with open(jp, encoding="utf-8") as f:
                n_frames = len(json.load(f)["frames"])
            need = max(ctx10) + 1
            if need > n_frames:
                dropped.append((sid, f"需要 {need} 帧，实际 {n_frames}"))
                continue
            checked += 1

        # 硬约束 2：target ≡ context（同一个 list 的副本，不是引用）
        out[sid] = {"context": list(ctx10), "target": list(ctx10)}

    if not out:
        print(f"❌ 一个场景都没产出（dropped={len(dropped)}）")
        for s, w in dropped[:10]:
            print(f"   {s[:12]}: {w}")
        return 1

    # 写 fixture：紧凑格式（与官方 fixture 同格式，便于 50 号直接吃）
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
    os.replace(tmp, out_path)
    fx_sha = sha256_file(out_path)

    # 逐场景校验：写入后回读，确认 target 与 context 真的逐位相同
    with open(out_path, encoding="utf-8") as f:
        back = json.load(f)
    bad = [s for s, v in back.items() if list(v["context"]) != list(v["target"])]
    if bad:
        print(f"❌ 回读发现 {len(bad)} 个场景 target≠context")
        return 1

    manifest = {
        "fixture": out_path,
        "fixture_sha256": fx_sha,
        "mode": "self_consistency",
        "n_scenes": len(out),
        "n_dropped": len(dropped),
        "dropped": [{"scene": s, "why": w} for s, w in dropped],
        "views": 10,
        "derived_from": {"path": src, "sha256": sha256_file(src),
                         "rule": "np.linspace(0,11,10).round() -> 去掉 index 3 和 8"},
        "data_root_checked": data_root or None,
        "n_scenes_frame_checked": checked,
        "note": ("target 与 context 逐位相同，是**自重建**口径：模型看过被评的图。"
                 "PSNR 会显著高于 held-out，不可与官方 19.x 或 evaluate_stage1_native "
                 "的数字比较。评测时必须用 50_eval_context_fit.py --self-consistency。"),
    }
    mpath = os.path.join(out_dir, "_manifest_self.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n✅ fixture 写出 {len(out)} 个场景 → {out_path}")
    print(f"   sha256 {fx_sha}")
    print(f"   manifest → {mpath}")
    if data_root:
        print(f"   已对 {checked} 个场景核对帧数够用（{data_root}/{args.subset}）")
    if dropped:
        print(f"⚠️ 剔除 {len(dropped)} 个（前 10）：")
        for s, w in dropped[:10]:
            print(f"   {s[:12]}: {w}")
        if args.require_all_scenes:
            print("❌ --require-all-scenes 已开启，有剔除即失败")
            return 1
    # 抽样展示抽取结果，便于人工核对
    s0 = sorted(out)[0]
    print(f"\n   样例 {s0[:12]}: context={out[s0]['context']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

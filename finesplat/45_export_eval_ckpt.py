#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""13 号：把完整训练 ckpt 导出成「评测专用精简 ckpt」（只留 ema + 步数）。

## 为什么可以只留 ema

`evaluate_stage1_native.py` 读 ckpt 的字段只有两处：
  - `ck["ema"]`            → `load_ema_weights` / 自一致门
  - `param_update_step`    → 报告里的 step
`model` / `optimizer` / `lr_scheduler` 一次都不读。

实测一份 ckpt（2026-12-03）：
    总大小   4.978 GB
    model    1.593 GB   ← 评测不用
    ema      1.593 GB   ← 评测要用
    optimizer 极小（本配置 AdamW 状态在 fp32 主权重里另存，未膨胀）
    lr_scheduler / step 忽略不计

> 注：optimizer 只有 2 个 key、几乎不占空间属本配置特殊（adam 状态随 model 一起
> 存在 checkpoint["model"] 里）。导出后从 4.98GB 降到 1.59GB，约省 68%。

## ⚠️ 身份链

导出会改写文件字节，**hash 必然与原 ckpt 不同**。所以本脚本在精简 ckpt 里额外
写入 `_export` 元数据，记录源文件的
  - 路径、大小、sha256(头部 16MB + 尾部 16MB)（与评测器 `sha256_partial` 同算法）
  - 源 ckpt 的 step
这样 report 里出现"本机用的是导出副本"时可回溯到源文件，不会出现无法核对的数字。

## 用法

    python 13_export_eval_ckpt.py \
        --src /path/ckpt_xxx.pt --out /path/ckpt_xxx_ema.pt

在服务器上跑（避免把 4.98GB 拉回本机）：
    ssh h100 'python 13_export_eval_ckpt.py --src ... --out ...'
"""
import argparse
import hashlib
import os
import sys

# 与 evaluate_stage1_native.py 的 sha256_partial 保持同一算法，便于交叉核对
HEAD = 16 << 20


def sha256_partial(path):
    h = hashlib.sha256()
    size = os.path.getsize(path)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(HEAD))
        if size > 2 * HEAD:
            f.seek(-HEAD, os.SEEK_END)
            h.update(f.read(HEAD))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="完整训练 ckpt")
    ap.add_argument("--out", required=True, help="导出的精简 ckpt")
    ap.add_argument("--fp16", action="store_true",
                    help="ema 转 fp16（再省一半，但会有数值损失，默认不用）")
    args = ap.parse_args()

    import torch

    if not os.path.isfile(args.src):
        sys.exit("❌ 源 ckpt 不存在: %s" % args.src)

    src_size = os.path.getsize(args.src)
    src_hash = sha256_partial(args.src)
    print("源 ckpt: %s" % args.src)
    print("  size %d bytes (%.3f GB)" % (src_size, src_size / 1e9))
    print("  sha256_partial(16MB head/tail) = %s" % src_hash)

    ck = torch.load(args.src, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "ema" not in ck:
        sys.exit("❌ 源 ckpt 缺 'ema' 键（顶层=%s）" % list(ck)[:8])

    ema = ck["ema"]
    if not isinstance(ema, dict):
        sys.exit("❌ ckpt['ema'] 不是 dict，类型 %s" % type(ema).__name__)

    step = ck.get("param_update_step", ck.get("fwdbwd_pass_step", ck.get("step")))
    n_ema = sum(v.numel() for v in ema.values() if hasattr(v, "numel"))
    print("  ema: %d keys, %d params (%.3f GB fp32)" % (len(ema), n_ema, n_ema * 4 / 1e9))

    out_ema = ema
    if args.fp16:
        out_ema = {k: v.half() if getattr(v, "is_floating_point", lambda: False)() else v
                   for k, v in ema.items()}
        print("  ⚠️ ema 已转 fp16（数值有损，仅用于显存/带宽受限时）")

    payload = {
        "ema": out_ema,
        "param_update_step": step,
        "fwdbwd_pass_step": ck.get("fwdbwd_pass_step"),
        "_export": {
            "policy": "ema_only_for_eval",
            "src_path": os.path.abspath(args.src),
            "src_size_bytes": src_size,
            "src_sha256_partial": src_hash,
            "src_top_keys": sorted(str(k) for k in ck),
            "dropped_keys": [k for k in ck if k not in ("ema", "param_update_step",
                                                        "fwdbwd_pass_step")],
            "ema_dtype": "float16" if args.fp16 else "float32",
            "note": ("评测器只读 ema 与 step；model/optimizer/lr_scheduler 不参与评测，"
                     "故丢弃。hash 已变，数字须连同 src_sha256_partial 一起引用。"),
        },
    }
    tmp = args.out + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, args.out)

    out_size = os.path.getsize(args.out)
    print("已写出: %s" % args.out)
    print("  size %d bytes (%.3f GB)  缩减 %.0f%%"
          % (out_size, out_size / 1e9, (1 - out_size / src_size) * 100))
    print("  新 sha256_partial = %s" % sha256_partial(args.out))


if __name__ == "__main__":
    main()

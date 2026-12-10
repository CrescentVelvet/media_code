#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""78 号：把官方 `mvp.pt` 的主干权重搬进 1-a 的模型布局，产出暖启动初始化 ckpt。

## 为什么需要

1-a（`model.mvp.MVPModel`，patch4/gpp16/SH0/opacity0，head 224 行）与官方
`mvp.pt`（patch8/gpp64/SH1/opacity2，head 1984 行）**共有 162 键、160 个完全同形**，
只有 2 个形状不同：

    gaussian_decoder.1.weight   mvp (1984,1024)  vs  1-a (224,1024)
    image_tokenizer.1.weight    mvp (256,768)    vs  1-a (256,192)

实测主干距离异常小（`image_tokenizer` 0.1449、`stage1` 0.7358），
**显著低于两次独立随机初始化应有的 ~1.0** ⇒ 两者可能共享初始化或早期轨迹。
本脚本造一份「主干来自 mvp.pt、头随机」的初始化，用 200 步对照实验判这个假设。

## 搬什么、不搬什么

| 键 | 处理 | 理由 |
|---|---|---|
| 160 个同形主干键 | ✅ 从 mvp.pt 拷 | 形状一致，可直接搬 |
| `gaussian_decoder.1.weight/bias` | ❌ **保持随机** | 头布局完全不同（1984 vs 224），搬了是噪声 |
| `image_tokenizer.1.weight` | ❌ **保持随机** | in_channels 不同（768 vs 192） |
| `loss_computer.*`（66 键） | 🧊 **原样保留 1-a 的** | mvp.pt 没有；冻结的 VGG19，删掉会缺权重或触发 wget |

## 产物格式

写成 `train_stage3.py` 的 `auto_resume_job` 能吃的格式：
`{model: sd, ema: sd, optimizer: {}, lr_scheduler: {}, fwdbwd_pass_step: 0, param_update_step: 0}`
配 `reset_training_state: true` → **只加载权重，不恢复 optimizer/scheduler/步数**。

⚠️ `ema` 必须写且等于 `model`：我们的补丁要求 resume 时 ckpt 有 EMA
（`training_utils.py` 的 `[stage1-repro]` 会检查 `if "ema" not in checkpoint: raise`）。
但 `reset_training_state: true` 时那段代码**不执行**，故写不写都不触发；
仍写上以兼容 `reset_training_state: false` 的误用（那时会因 optimizer 为空而报错，
这是期望行为——暖启动本就不该当续训用）。
"""
from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mvp-pt", default=os.path.expanduser("~/model/mvp/mvp.pt"))
    ap.add_argument("--ref-1a", default="/mnt/d/output/model/finesplat/"
                                        "ckpt_0000000000120000_ema.pt",
                    help="只用来取 1-a 的键集与形状（**不拷它的数值**）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch

    for p in (a.mvp_pt, a.ref_1a):
        if not os.path.isfile(p):
            sys.exit("❌ 不存在: %s" % p)

    src = torch.load(a.mvp_pt, map_location="cpu", weights_only=True)["ema"]
    ref = torch.load(a.ref_1a, map_location="cpu", weights_only=True)["ema"]
    print("mvp.pt  keys=%d" % len(src))
    print("1-a ref keys=%d  head=%s" % (len(ref), tuple(ref["gaussian_decoder.1.weight"].shape)))

    g = torch.Generator().manual_seed(a.seed)
    out_sd, copied, random_kept, frozen_kept = {}, [], [], []
    for k, v in ref.items():
        if k not in src:
            # ⚠️ mvp.pt 没有的 66 个键全是 loss_computer.perceptual_loss_module.*
            # （冻结的 VGG19）。它们**必须原样保留** —— 删掉会让 LossComputer
            # 缺权重而报错，或触发 model/loss.py 的 wget 联网下载。
            out_sd[k] = v.clone()
            frozen_kept.append(k)
            continue
        s = src[k]
        if tuple(s.shape) == tuple(v.shape):
            out_sd[k] = s.clone()
            copied.append(k)
        else:
            # 形状不同 → 用 1-a 自己的随机初始化（不搬数值）
            out_sd[k] = torch.empty(v.shape, dtype=v.dtype).normal_(
                0.0, float(v.float().std()), generator=g)
            random_kept.append((k, tuple(s.shape), tuple(v.shape)))

    print()
    print("✅ 从 mvp.pt 搬入: %d 键" % len(copied))
    print("🎲 保持随机（形状不同）: %d 键" % len(random_kept))
    for k, x, y in random_kept:
        print("     %-34s mvp%s → 1-a%s" % (k, x, y))
    print("🧊 1-a 独有、原样保留（冻结 VGG）: %d 键" % len(frozen_kept))
    if frozen_kept:
        print("     前 3: %s" % frozen_kept[:3])

    # 硬门：搬入的键数必须等于「同形键数」，否则说明 ref/src 版本对不上
    same = sum(1 for k in ref if k in src and tuple(src[k].shape) == tuple(ref[k].shape))
    if len(copied) != same:
        sys.exit("❌ 搬入 %d != 同形 %d，版本对不上" % (len(copied), same))
    if len(out_sd) != len(ref):
        sys.exit("❌ 产物 %d 键 != 1-a %d 键" % (len(out_sd), len(ref)))

    payload = {
        "model": out_sd,
        "ema": {k: v.clone() for k, v in out_sd.items()},
        "optimizer": {},
        "lr_scheduler": {},
        "fwdbwd_pass_step": 0,
        "param_update_step": 0,
        "_warmstart": {
            "src": a.mvp_pt, "ref_layout": a.ref_1a,
            "copied": len(copied), "random_kept": len(random_kept),
            "frozen_kept_from_ref": len(frozen_kept),
            "note": "主干来自官方 mvp.pt；高斯头与 image_tokenizer 因布局不同保持随机。"
                    "仅作初始化，配 reset_training_state=true 使用，不可当续训。",
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    tmp = a.out + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, a.out)
    print()
    print("💾 %s  %.2f GB" % (a.out, os.path.getsize(a.out) / 1e9))

    r = torch.load(a.out, map_location="cpu", weights_only=True)
    assert len(r["model"]) == len(ref), "回读键数不符"
    assert r["param_update_step"] == 0
    print("✅ 回读自检通过：%d 键 / step=0" % len(r["model"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

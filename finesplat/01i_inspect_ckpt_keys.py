#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""01i_inspect_ckpt_keys.py —— 对比多个 ckpt 的 state_dict 键，找出缺失/多出的模块。

## 为什么写这个

峰哥报「5K 和 10K 的渲染图**位姿错了**」（40K 正常）。70 号灌权重用的是
`model.load_state_dict(sd, strict=False)`，**只对三类关键键报错**：
`image_tokenizer.` / `gaussian_decoder.` / `stage1.`

而模型实际有 14 个顶层模块（`src/model/model.py:363-382`）：
    image_tokenizer ✅  stage1 ✅  gaussian_decoder ✅
    stage2 ❌  stage3 ❌  merge_block1/2 ❌  resize_block1/2 ❌
    attention2/3 ❌  dpt_head ❌  register_token_init ❌

→ **除三类白名单外的模块缺失都不报错**。`dpt_head`（DPT 深度头）与位姿/几何
相关，若 5K/10K 的 ckpt 缺它，模型会**静默用随机初始化** → 渲染位姿错。

## 用法（在黄区跑）

    python finesplat/01i_inspect_ckpt_keys.py \\
        ~/w00950754/model/exp448/4gpu_b2/ckpt_formal/ckpt_0000000000005000.pt \\
        ~/w00950754/model/exp448/4gpu_b2/ckpt_formal/ckpt_0000000000010000.pt \\
        ~/w00950754/model/exp448/4gpu_b2/ckpt_formal/ckpt_0000000000040000.pt

输出：每个 ckpt 的顶层模块覆盖表 + 相互之间的差异（以第一个为基准）。
**重点看 5K/10K 有而 40K 没有、或反过来的模块。**
"""
import os
import sys
from collections import OrderedDict


def top_modules(sd):
    """把 state_dict 的键归到顶层模块名（'a.b.c' → 'a'）。"""
    mods = OrderedDict()
    for k in sd.keys():
        top = k.split(".", 1)[0]
        mods[top] = mods.get(top, 0) + 1
    return mods


def load_sd(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    which = "ema" if "ema" in ck else ("model" if "model" in ck else "<裸 state_dict>")
    sd = ck.get("ema", ck.get("model", ck))
    if not isinstance(sd, dict):
        raise RuntimeError(f"{path} 里没有 ema/model 字典")
    return sd, which, ck


def main():
    paths = sys.argv[1:]
    if not paths:
        print(__doc__)
        raise SystemExit(1)

    infos = []
    for p in paths:
        if not os.path.isfile(p):
            print(f"❌ 不存在: {p}")
            raise SystemExit(1)
        sd, which, ck = load_sd(p)
        mods = top_modules(sd)
        infos.append((p, which, mods, sd, ck))
        print(f"✅ {os.path.basename(p)}  取用={which}  顶层模块={len(mods)}  总键数={len(sd)}")
        # 顶层 ckpt 字典里还有啥（看是否存了 optimizer / 步数）
        other = [k for k in ck.keys() if k not in ("ema", "model")]
        print(f"   ckpt 顶层键: {sorted(ck.keys())}")
        if other:
            print(f"   （另有非权重键 {len(other)} 个）")
        # 步数
        for sk in ("fwdbwd_pass_step", "param_update_step", "step"):
            if sk in ck:
                print(f"   {sk} = {ck[sk]}")
        print()

    # ── 覆盖表 ──
    all_mods = []
    for _, _, mods, _, _ in infos:
        for m in mods:
            if m not in all_mods:
                all_mods.append(m)

    print("=" * 78)
    print("顶层模块覆盖表（数字=该模块的键数；'--' = 完全没有）")
    print("=" * 78)
    hdr = "模块".ljust(26) + "".join(
        f"{os.path.basename(p)[-24:]:>26s}" for p, _, _, _, _ in infos)
    print(hdr)
    print("-" * len(hdr))
    for m in sorted(all_mods):
        row = m.ljust(26)
        for _, _, mods, _, _ in infos:
            row += f"{str(mods.get(m, '--')):>26s}"
        print(row)

    # ── 差异（以第一个为基准）──
    if len(infos) > 1:
        print()
        print("=" * 78)
        print(f"差异（基准 = {os.path.basename(infos[0][0])}）")
        print("=" * 78)
        base_mods = infos[0][2]
        base_keys = set(infos[0][3].keys())
        for p, which, mods, sd, _ in infos[1:]:
            miss = [m for m in base_mods if m not in mods]
            extra = [m for m in mods if m not in base_mods]
            ks = set(sd.keys())
            only_base = base_keys - ks
            only_this = ks - base_keys
            print(f"\n▸ {os.path.basename(p)}  取用={which}")
            print(f"  缺失模块 ({len(miss)}): {miss or '无'}")
            print(f"  多出模块 ({len(extra)}): {extra or '无'}")
            print(f"  基准有而它没有的键: {len(only_base)}")
            if only_base:
                # 按模块归类，看缺的是哪一块
                grp = {}
                for k in only_base:
                    grp.setdefault(k.split(".", 1)[0], []).append(k)
                for m, ks2 in sorted(grp.items(), key=lambda x: -len(x[1]))[:8]:
                    print(f"      {m:26s} 缺 {len(ks2)} 键  例: {ks2[0]}")
            print(f"  它有而基准没有的键: {len(only_this)}")
            if only_this:
                grp = {}
                for k in only_this:
                    grp.setdefault(k.split(".", 1)[0], []).append(k)
                for m, ks2 in sorted(grp.items(), key=lambda x: -len(x[1]))[:8]:
                    print(f"      {m:26s} 多 {len(ks2)} 键  例: {ks2[0]}")

    print()
    print("⚠️ 判读提示：")
    print("   · 5K/10K 缺而 40K 有的模块（尤其 dpt_head / stage2 / stage3 /")
    print("     merge_block* / resize_block* / attention*）→ 很可能就是位姿错的根因")
    print("   · 70 号的 strict=False 只对 image_tokenizer/gaussian_decoder/stage1 报错，")
    print("     **其余模块缺失会静默用随机初始化**")
    print("   · 若三者键完全一致 → 位姿错不是权重加载问题，要查别的（如 ckpt 本身损坏）")


if __name__ == "__main__":
    main()

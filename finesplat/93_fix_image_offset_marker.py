#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""93 号：给 Stage-1 ckpt 补 `_image_offset_version` 布局标记（**按需**，不是必经步骤）。

## 什么时候需要它

FineSplat 的 `Stage1Model.load_state_dict` 被覆写成先调 `_expand_gaussian_head`
（`stage1.py:1161`），而它靠 `"_image_offset_version" in state_dict` 判断布局
（`stage1.py:1101`）：

    image_offset = "_image_offset_version" in state_dict
    if image_offset and w.shape == self.gaussian_decoder[1].weight.shape:
        return state_dict                     # 直通

**如果权重缺这个键、但高斯头形状已经等于模型期望**，就会走进转换分支：
把 `[depth, offset_x, offset_y]` 三行当成 `xyz` 求平均、offset 清零 ——
**形状仍然对、不报错、权重静默损坏**（2Xplat `model.py:847-861` 记录的真事故）。

0-e 的迁移产物正是这种形态：它是 p8/gpp64、已经是 depth+offset 布局，
若源 ckpt 没带该 buffer，它就没有。

## 但**先别急着跑这个脚本**

`92_ue_step0_align.py` 的加载器会在装入后**实测**高斯头是否被改写
（比对模型里实际权重与源值）。两条路：

- 92 号通过 → 说明迁移产物本来就没问题（源里有该 buffer，10 号原样拷过来了），
  **不需要本脚本**；
- 92 号报「**高斯头在装入过程中被改写了**」→ 才是本文说的情形，跑本脚本补键。

## 它做什么

只往 ckpt 的 `ema` 字典里加一个 buffer 键 `_image_offset_version = tensor(1)`，
**其余键一个字节都不动**（逐键 sha 校验前后一致）。值恒为 1，与官方
`register_buffer(..., torch.tensor(1))`（`stage1.py:801`）一致。

## 用法

    # 先看现状（不写盘）
    python finesplat/93_fix_image_offset_marker.py --ckpt <迁移产物.pt>

    # 补键（原地写，先自动备份）
    python finesplat/93_fix_image_offset_marker.py --ckpt <迁移产物.pt> --apply

    # 指定输出，不动原文件
    python finesplat/93_fix_image_offset_marker.py --ckpt in.pt --out out.pt
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys

MARKER = "_image_offset_version"
HEAD = "gaussian_decoder.1.weight"


def _sha256_of_tensor(t) -> str:
    import torch
    h = hashlib.sha256()
    h.update(str(tuple(t.shape)).encode())
    h.update(str(t.dtype).encode())
    h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def inspect(ckpt_path: str) -> int:
    """只报告：有没有标记、头形状、能否 direct-load。"""
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck))
    if not isinstance(sd, dict):
        print(f"❌ 顶层没有 ema/model 字典（实得 {list(ck) if isinstance(ck, dict) else type(ck)}）",
              file=sys.stderr)
        return 1
    has = MARKER in sd
    head = sd.get(HEAD)
    print(f"📄 {ckpt_path}")
    print(f"  顶层键     : {list(ck) if isinstance(ck, dict) else type(ck)}")
    print(f"  张量数     : {len(sd)}")
    print(f"  {MARKER:<29}: {'✅ 有' if has else '❌ 缺'}")
    if head is not None:
        print(f"  {HEAD:<29}: {tuple(head.shape)}")
    gpp = None
    if head is not None:
        # 23 = 1 depth + 2 offset + 12 feature + 3 scale + 4 rot + 1 opacity
        if head.shape[0] % 23 == 0:
            gpp = head.shape[0] // 23
    print(f"  推断 gaussians_per_patch : {gpp}")
    print()
    if has:
        print("✅ 已有标记。若 92 号仍报「头被改写」，那是别的原因，先查配置是否配套。")
    else:
        print("⚠️  缺标记。若 92 号报「高斯头在装入过程中被改写了」，用 --apply 补上。")
        print("    若 92 号没报那个错，说明没走到危险分支，**不必补**。")
    return 0


def apply(ckpt_path: str, out_path: str) -> int:
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    key = "ema" if "ema" in ck else ("model" if "model" in ck else None)
    if key is None:
        print("❌ 找不到 ema/model 字典", file=sys.stderr)
        return 1
    sd = ck[key]
    if MARKER in sd:
        print(f"⏭  已有 {MARKER}，无需修改（值 {sd[MARKER]}）")
        return 0

    # 记录改前指纹（用于证明其余键未被改动）
    before = {k: _sha256_of_tensor(v) for k, v in sd.items()}
    n_before = len(sd)

    new_sd = dict(sd)
    new_sd[MARKER] = torch.tensor(1)
    ck2 = dict(ck)
    ck2[key] = new_sd

    dst = out_path or ckpt_path
    if dst == ckpt_path:
        bak = ckpt_path + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(ckpt_path, bak)
            print(f"🗂  已备份 {bak}")
        else:
            print(f"🗂  备份已存在，不覆盖: {bak}")

    torch.save(ck2, dst)

    # 复核：重新读回，逐键比对
    back = torch.load(dst, map_location="cpu", weights_only=False)
    sd2 = back.get(key)
    after = {k: _sha256_of_tensor(v) for k, v in sd2.items() if k != MARKER}
    changed = [k for k in before if after.get(k) != before[k]]
    added = [k for k in after if k not in before]

    print(f"\n📊 写回复核 {dst}")
    print(f"  张量数 {n_before} → {len(sd2)}（+{len(sd2)-n_before}）")
    print(f"  {MARKER} = {sd2.get(MARKER)}")
    if changed:
        print(f"  ❌ {len(changed)} 个原有键被改动（前 5）：{changed[:5]}")
        return 1
    if added:
        print(f"  ❌ 出现意外新增键：{added}")
        return 1
    print(f"  ✅ 原有 {len(before)} 键**逐键指纹一致**，仅新增 {MARKER}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="", help="输出路径；缺省原地写（自动备份）")
    ap.add_argument("--apply", action="store_true", help="真正写入；不给则只检查")
    a = ap.parse_args()
    if not os.path.isfile(a.ckpt):
        print(f"❌ 不存在: {a.ckpt}", file=sys.stderr)
        return 1
    return apply(a.ckpt, a.out) if a.apply else inspect(a.ckpt)


if __name__ == "__main__":
    sys.exit(main())

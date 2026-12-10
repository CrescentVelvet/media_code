#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""72 号：把 TwoExpertModel 权重剥成 MVP 评测栈能吃的 EMA-only ckpt。

## 为什么需要它（2026-12-10 实测）

1-c 的 ckpt 与官方 `train/stage1_224res.pt` 键结构**完全同构**：

    TwoExpertModel.state_dict() = 914 键
      = 229 个 appearance 键（image_tokenizer / stage1..3 / merge_block /
        resize_block / dpt_head / gaussian_decoder / register_token_init /
        loss_computer / _image_offset_version）
      + 685 个 pose_regressor.*（DA3 geometry 分支）

而 `evaluate_stage1_native.py` 的 `build_model` 构造的是
`model.mvp_offset.MVPModel`，其 `state_dict()` **正好是那 229 个键**，
自一致门（`check_ckpt_against`，evaluate_stage1_native.py:141-169）要求
键集与形状**完全相等**。所以整份 914 键灌不进去。

**但剥掉 pose_regressor 是合法的**：`mvp_offset.MVPModel.forward`
（`model/mvp_offset.py:215-245`）吃的是 `input_data_dict["c2w"]`，
评测器在 `evaluate_stage1_native.py:519-536` 喂的是**外部 GT 位姿**，
全程不读 pose_regressor。所以剥离不改变评测语义，评出来的是
「appearance 分支 + 外部 GT 位姿」口径。

> ⚠️ 40/41 号脚本里「50/51 号评测栈构造不出 TwoExpertModel、ckpt 键集合
> 也不匹配 → 1-c 不自动评测」的判断**是错的**。它用
> `grep TwoExpertModel 50_eval_context_fit.py` 当能力门，找错了地方：
> 评测栈从不需要构造 TwoExpertModel，只需要那 229 个 appearance 键。

## 与 45 号的分工

45 号（`45_export_eval_ckpt.py`）做的是「完整训练 ckpt → EMA-only」，
**不删任何键**；1-b 的 ckpt 只有 229 键，45 号够用。
本脚本额外做「删掉 pose_regressor.*」，用于 1-c 与官方权重。

## 身份链

剥离改写字节，hash 必然变。故在产物里写 `_export`：
  src_path / src_size_bytes / src_sha256_partial（与评测器同算法）/
  src_top_keys / dropped_prefix / dropped_count / kept_count / src step。
报告里引用数字时必须连同 src_sha256_partial 一起写。

## 用法

    # 官方权重（本机）
    python 72_strip_pose_ckpt.py \
        --src ~/model/finesplat/train/stage1_224res.pt \
        --out /mnt/d/output/model/finesplat/official_stage1_224res_nopose_ema.pt

    # 1-c ckpt（服务器上跑，避免 23.5GB 过链路）
    python 72_strip_pose_ckpt.py \
        --src /data/sata/.../ckpt_1c/ckpt_0000000000001000.pt \
        --out  /data/sata/.../ckpt_1c_nopose/ckpt_0000000000001000_nopose_ema.pt

`--expect-nonpose 229` 是硬门：剥离后键数不符即失败退出，
不写文件（防「剥错前缀却静默产出」）。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

# 与 evaluate_stage1_native.py / 45 号的 sha256_partial 保持同一算法，便于交叉核对
HEAD = 16 << 20
POSE_PREFIX = "pose_regressor"
EXPECT_NONPOSE = 229      # mvp_offset.MVPModel.state_dict() 键数
EXPECT_HEAD = (92, 1024)  # gpp4 + SH1 的高斯头


def sha256_partial(path: str) -> str:
    """大小 + 头尾各 16MB。⚠️ 查不出中间块损坏，交付前仍需全量 sha256sum。"""
    h = hashlib.sha256()
    size = os.path.getsize(path)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(HEAD))
        if size > 2 * HEAD:
            f.seek(-HEAD, os.SEEK_END)
            h.update(f.read(HEAD))
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="含 pose_regressor 的 ckpt（1-c 或官方）")
    ap.add_argument("--out", required=True, help="剥离后的 EMA-only ckpt")
    ap.add_argument("--expect-nonpose", type=int, default=EXPECT_NONPOSE,
                    help="剥离后应剩的键数，0=不校验（默认 %d）" % EXPECT_NONPOSE)
    ap.add_argument("--expect-head", default="%d,%d" % EXPECT_HEAD,
                    help="gaussian_decoder.1.weight 期望形状，'0,0'=不校验")
    ap.add_argument("--overwrite", action="store_true", help="输出已存在时覆盖")
    args = ap.parse_args()

    import torch

    src = os.path.abspath(os.path.expanduser(args.src))
    out = os.path.abspath(os.path.expanduser(args.out))
    if not os.path.isfile(src):
        print("❌ 源 ckpt 不存在: %s" % src)
        return 1
    if os.path.exists(out) and not args.overwrite:
        print("❌ 输出已存在（加 --overwrite 覆盖）: %s" % out)
        return 1

    src_size = os.path.getsize(src)
    src_hash = sha256_partial(src)
    print("源 ckpt : %s" % src)
    print("  size  : %d bytes (%.3f GB)" % (src_size, src_size / 1e9))
    print("  sha256_partial(头尾各16MB) = %s" % src_hash)

    ck = torch.load(src, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "ema" not in ck:
        print("❌ 源 ckpt 缺 'ema' 键（顶层=%s）" % list(ck)[:8] if isinstance(ck, dict)
              else "❌ 顶层不是 dict（类型 %s）" % type(ck).__name__)
        return 1
    ema = ck["ema"]
    if not isinstance(ema, dict):
        print("❌ ckpt['ema'] 不是 dict（类型 %s）" % type(ema).__name__)
        return 1

    # step：1-c 用 param_update_step（可信）；官方只有 'step'（语义未核实，必须标注）
    step = ck.get("param_update_step")
    step_field = "param_update_step"
    if step is None:
        step = ck.get("fwdbwd_pass_step", ck.get("step"))
        step_field = ("fwdbwd_pass_step" if "fwdbwd_pass_step" in ck
                      else ("step" if "step" in ck else "none"))
    print("  step  : %s（来源字段 %s%s）" % (
        step, step_field,
        "，⚠️ 非 param_update_step，语义未核实" if step_field != "param_update_step" else ""))

    dropped = sorted(k for k in ema if k.startswith(POSE_PREFIX))
    kept = {k: v for k, v in ema.items() if k not in set(dropped)}
    print("  ema   : %d keys → 剥 %d 个 %s.* → 剩 %d keys"
          % (len(ema), len(dropped), POSE_PREFIX, len(kept)))

    if not dropped:
        print("❌ 一个 %s.* 都没找到——这份 ckpt 可能已经是剥离件，或前缀不对。" % POSE_PREFIX)
        print("   顶层键样例: %s" % sorted(ema)[:8])
        return 1

    # ---- 硬门 1：键数 ----
    if args.expect_nonpose and len(kept) != args.expect_nonpose:
        print("❌ 剥离后键数 %d != 期望 %d，不写文件。" % (len(kept), args.expect_nonpose))
        print("   多出: %s" % sorted(set(kept))[:8])
        return 1

    # ---- 硬门 2：高斯头形状 ----
    want_head = tuple(int(x) for x in args.expect_head.split(","))
    w = kept.get("gaussian_decoder.1.weight")
    got_head = tuple(w.shape) if w is not None else ()
    if want_head != (0, 0) and got_head != want_head:
        print("❌ gaussian_decoder.1.weight = %s，期望 %s，不写文件。"
              % (got_head, want_head))
        return 1

    # ---- 硬门 3：数值有限 ----
    bad = [k for k, v in kept.items()
           if torch.is_tensor(v) and v.is_floating_point() and not bool(v.isfinite().all())]
    if bad:
        print("❌ %d 个张量含 NaN/Inf（e.g. %s），不写文件。" % (len(bad), bad[:3]))
        return 1

    n_params = sum(v.numel() for v in kept.values() if torch.is_tensor(v))
    print("  params: %d（%.3f GB fp32）" % (n_params, n_params * 4 / 1e9))
    print("  head  : %s" % (got_head,))
    print("  非有限张量: 0 ✅")

    payload = {
        "ema": kept,
        "param_update_step": step,
        "fwdbwd_pass_step": ck.get("fwdbwd_pass_step", step),
        "_export": {
            "policy": "strip_pose_regressor_for_mvp_eval",
            "src_path": src,
            "src_size_bytes": src_size,
            "src_sha256_partial": src_hash,
            "src_top_keys": sorted(str(k) for k in ck),
            "src_step_field": step_field,
            "src_step_value": step,
            "dropped_prefix": POSE_PREFIX,
            "dropped_count": len(dropped),
            "kept_count": len(kept),
            "ema_dtype": "float32",
            "note": ("剥掉 TwoExpertModel 的 DA3 pose_regressor 分支，使键集等于 "
                     "mvp_offset.MVPModel.state_dict()（229 键），从而通过 "
                     "evaluate_stage1_native 的自一致门。mvp_offset.MVPModel.forward "
                     "读 input_data_dict['c2w']（评测器喂外部 GT 位姿），不读 "
                     "pose_regressor，故剥离不改变评测语义。口径 = appearance 分支 + "
                     "外部 GT 位姿，**不是端到端分数**。"),
        },
    }

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out)

    out_size = os.path.getsize(out)
    print("已写出  : %s" % out)
    print("  size  : %d bytes (%.3f GB)  缩减 %.1f%%"
          % (out_size, out_size / 1e9, (1 - out_size / src_size) * 100))
    print("  sha256_partial = %s" % sha256_partial(out))

    # ---- 回读自检：防 torch.save 静默写坏 ----
    r = torch.load(out, map_location="cpu", weights_only=True)
    if len(r["ema"]) != len(kept) or r.get("param_update_step") != step:
        print("❌ 回读自检失败：keys %d（期望 %d）step %s（期望 %s）"
              % (len(r["ema"]), len(kept), r.get("param_update_step"), step))
        return 1
    print("✅ 回读自检通过：%d keys / step=%s" % (len(r["ema"]), r["param_update_step"]))
    print("⚠️ 交付前请跑全量 sha256sum（partial 查不出中间块损坏）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

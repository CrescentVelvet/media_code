#!/usr/bin/env python3
"""43b: 把 mvp.pt 的 ema 权重转成 train_stage3 可加载的初始化 ckpt。

背景（已实测，见 finesplat/ADAPT_UE_PORTRAIT_448.md §5.3）：
  - /data/00950754/model/mvp/mvp.pt 顶层只有 ['ema'] 一个 key（162 个张量）
  - training_utils.auto_resume_job 硬读 checkpoint['model'] -> 直接喂会 KeyError
  - mvp.pt['ema'] 与模型 162 个非 loss 张量 100% 对齐（0 缺失 / 0 shape 不匹配）
  - 其余 66 个张量是 loss_computer.perceptual_loss_module（从 VGG .mat 自加载，与 ckpt 无关）

本脚本只做一次**纯 key 重映射**，不改任何权重数值：
  out = {"model": ema_sd, "ema": ema_sd}   # 同一份参数同时作为 model 与 EMA 初值

不写 optimizer / lr_scheduler / fwdbwd_pass_step / param_update_step：
  auto_resume_job 在 reset_training_state=True 时不读这些字段（§4.1 首次增训语义）。

用法：
  python 43b_prepare_init_ckpt.py --src mvp.pt --dst mvp_init.pt
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import torch


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="原始 mvp.pt（顶层只有 ema）")
    ap.add_argument("--dst", required=True, help="输出初始化 ckpt")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的 dst")
    ap.add_argument("--expect-src-sha256", default=None,
                    help="若给出，源文件 sha256 必须等于此值（锁定权重版本）")
    args = ap.parse_args()

    if not os.path.isfile(args.src):
        print(f"❌ 源文件不存在: {args.src}", file=sys.stderr)
        return 2

    src_sha = sha256(args.src)
    print(f"源 sha256 {src_sha}")
    if args.expect_src_sha256 and src_sha != args.expect_src_sha256:
        print(f"❌ 源权重哈希不符：期望 {args.expect_src_sha256} 实际 {src_sha}", file=sys.stderr)
        return 3

    # ---- 复用前必须核对来源（原实现只判「文件存在」就 return 0）----
    # 风险：换过 MVP_WEIGHT 或改过源权重后，旧的 INIT_CKPT 会被静默复用，
    #       三臂初始化不一致 -> A2−A0 / A2−A1 的差值失去意义。
    if os.path.exists(args.dst) and not args.force:
        try:
            old = torch.load(args.dst, map_location="cpu", weights_only=False)
        except Exception as e:                                    # noqa: BLE001
            print(f"⚠️ 已存在的 dst 无法解析，将重建：{e}")
            old = None
        if isinstance(old, dict):
            prov = old.get("_provenance", {}) or {}
            old_sha = prov.get("src_sha256")
            old_field = prov.get("src_field")
            old_numel = prov.get("n_numel")
            issues = []
            if old_sha != src_sha:
                issues.append(f"来源权重不符：文件内 {old_sha} ≠ 当前源 {src_sha}")
            if old_field not in ("ema", "model"):
                issues.append(f"来源字段缺失/异常：{old_field!r}")
            if issues:
                print("❌ 已存在的初始化 ckpt 与本次源不一致，拒绝复用（消除三臂初始化漂移）：")
                for i in issues:
                    print("   - " + i)
                print(f"   文件: {args.dst}")
                print("   处理：确认 MVP_WEIGHT 后加 --force 重建，或换个 --dst 路径")
                return 4
            print(f"✅ 已存在且来源一致，跳过: {args.dst}")
            print(f"   src_sha256 {old_sha} / 字段 {old_field} / {old_numel:,} 参数")
            return 0
        print("⚠️ 已存在的 dst 不是预期结构，将重建")

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        print(f"❌ 源不是 dict: {type(ckpt)}", file=sys.stderr)
        return 3

    keys = sorted(ckpt.keys())
    print(f"源顶层 key: {keys}")

    # 字段优先级（§4.1：A0 推理口径用 EMA，A0/A1/A2 初始化必须同源）：
    #   官方 mvp.pt 只有 ['ema']，但若源里同时有 model 与 ema，**必须取 ema**。
    #   原实现先判 "model" in ckpt -> 会静默选中 model，与 A0 评测用的 EMA 不是同一份，
    #   直接破坏三臂可比性。
    if "ema" in ckpt:
        src_sd, src_name = ckpt["ema"], "ema"
    elif "model" in ckpt:
        src_sd, src_name = ckpt["model"], "model"
    else:
        print(f"❌ 找不到 model/ema 任一 key，顶层为 {keys}", file=sys.stderr)
        return 3
    if src_name == "model" and "ema" in ckpt:
        print("  ⚠️ 意外：同时存在 ema 却选了 model（不应发生，请检查上面的分支）")

    if not isinstance(src_sd, dict) or not src_sd:
        print("❌ 取出的 state_dict 非法", file=sys.stderr)
        return 3

    n_tensor = sum(1 for v in src_sd.values() if torch.is_tensor(v))
    n_numel = sum(v.numel() for v in src_sd.values() if torch.is_tensor(v))
    print(f"源字段 '{src_name}': {len(src_sd)} 项 / {n_tensor} 个张量 / {n_numel:,} 参数")

    # 关键：同一份参数同时作为 model 与 EMA 初值
    out = {
        "model": src_sd,
        "ema": {k: v.clone() for k, v in src_sd.items()},
        "_provenance": {
            "src": os.path.abspath(args.src),
            "src_sha256": sha256(args.src),
            "src_field": src_name,
            "n_tensors": n_tensor,
            "n_numel": n_numel,
            "note": "ema->model key remap only; optimizer/scheduler/steps intentionally absent",
        },
    }

    dst_dir = os.path.dirname(os.path.abspath(args.dst))
    os.makedirs(dst_dir, exist_ok=True)
    tmp = args.dst + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, args.dst)

    size = os.path.getsize(args.dst)
    print(f"✅ 写出 {args.dst}")
    print(f"   大小 {size:,} B ({size / 1024 ** 3:.2f} GiB)")
    print(f"   sha256 {sha256(args.dst)}")
    print(f"   model 与 ema 张量数一致: {len(out['model']) == len(out['ema'])}")
    print("   注意：本文件不含 optimizer/scheduler/steps，只能配合 reset_training_state=true 使用")
    return 0


if __name__ == "__main__":
    sys.exit(main())

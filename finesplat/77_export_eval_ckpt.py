#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""77_export_eval_ckpt.py —— 从训练 ckpt 导出「仅评测用」的瘦身 pt（只留 EMA）。

> 2026-12-14 立项，峰哥要求。动机：训练 ckpt 5.0 GB（model 1.60 + ema 1.60 +
> optimizer 1.93），下载到本机评测太慢；只留 ema 后 **1.54 GB（3.2×）**。

═══════════════════════════════════════════════════════════════════
为什么「只留 ema」对评测零影响（回原文核实过）
═══════════════════════════════════════════════════════════════════
  · `70_eval_abc_dl3dv.py:481`  `sd = ck.get("ema", ck.get("model", ck))`
    —— **本来就优先读 ema**，导出的 pt 读到的 state_dict 与原 ckpt 逐字节相同。
  · 官方 `model.py:1265` `load_ckpt` 也是 `checkpoint["ema"]` —— 训练入口同样认。

所以导出 pt 的评测结果与原 ckpt **完全一致**，不是近似、不是有损。

═══════════════════════════════════════════════════════════════════
红线（峰哥 2026-12-14 明确要求）
═══════════════════════════════════════════════════════════════════
  1. **原始 pt 不删、不改、不覆盖** —— 只读源文件，写到**另一个目录**。
  2. **不做 fp16 / 量化** —— 任何精度改动都会让本地评测与服务器不可比。
  3. 导出 pt **不能用于续训**（缺 optimizer/EMA 之外的训练状态）。

用法：
  python finesplat/77_export_eval_ckpt.py \\
      --ckpt /path/ckpt_0000000000080000.pt \\
      --out-dir /path/ckpt_eval

  # 批量（按步数挑）
  python finesplat/77_export_eval_ckpt.py \\
      --ckpt-dir /path/ckpt_formal --steps 5000,10000,80000 \\
      --out-dir /path/ckpt_eval
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# 保留的顶层键（其余 optimizer / lr_scheduler 一律不导）
KEEP_KEYS = ("ema", "fwdbwd_pass_step", "param_update_step")


def log(m):
    print(m, flush=True)


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.2f} {u}"
        n /= 1024
    return f"{n:.2f} TB"


def export_one(src, out_dir, force=False):
    """导出单个 ckpt。返回 (dst_path, src_bytes, dst_bytes) 或 None（跳过）。"""
    import torch

    name = os.path.basename(src)
    dst = os.path.join(out_dir, name)
    if os.path.isfile(dst) and not force:
        log(f"  ⏭️  已存在，跳过（--force 可覆盖）: {dst}")
        return None

    src_bytes = os.path.getsize(src)
    log(f"  📂 源  {src}  ({human(src_bytes)})")

    # 🔴 map_location="cpu"：只读，绝不碰源文件
    t0 = time.time()
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise RuntimeError(f"{src} 顶层不是 dict（实际 {type(ck)}）")
    if "ema" not in ck:
        raise RuntimeError(
            f"{src} 里没有 'ema' 键（有 {sorted(ck.keys())[:8]}）—— "
            f"这不是 2Xplat 训练 ckpt，不能导评测 pt")

    out = {k: ck[k] for k in KEEP_KEYS if k in ck}
    dropped = [k for k in ck if k not in out]
    log(f"     保留 {sorted(out.keys())}  丢弃 {dropped}  "
        f"(load {time.time()-t0:.1f}s)")

    # 🔴 原子落盘：先写 .tmp 再 replace —— 中途失败不留半截文件
    os.makedirs(out_dir, exist_ok=True)
    tmp = dst + ".tmp"
    t1 = time.time()
    torch.save(out, tmp)
    os.replace(tmp, dst)
    dst_bytes = os.path.getsize(dst)
    log(f"  💾 导出 {dst}  ({human(dst_bytes)}, "
        f"{src_bytes/max(dst_bytes,1):.2f}× 压缩, save {time.time()-t1:.1f}s)")

    # 🔴 自校验：重新读回逐键核对，确认与源 ema 完全一致
    back = torch.load(dst, map_location="cpu", weights_only=False)
    if set(back.keys()) != set(out.keys()):
        raise RuntimeError(f"回读键不一致: {sorted(back.keys())} vs {sorted(out.keys())}")
    n_t = n_bad = 0
    for k in ("ema",):
        if k not in out:
            continue
        a, b = out[k], back[k]
        if set(a.keys()) != set(b.keys()):
            raise RuntimeError(f"回读 {k} 的键集合不一致")
        for kk in a:
            n_t += 1
            va, vb = a[kk], b[kk]
            if torch.is_tensor(va):
                if va.dtype != vb.dtype or va.shape != vb.shape:
                    raise RuntimeError(f"回读 {kk} dtype/shape 变了")
                if not torch.equal(va, vb):
                    n_bad += 1
            elif va != vb:
                n_bad += 1
    if n_bad:
        raise RuntimeError(f"🔴 回读校验失败：{n_bad}/{n_t} 个键与源不一致")
    log(f"  ✅ 回读校验通过（{n_t} 个键逐一 torch.equal）")
    return dst, src_bytes, dst_bytes


def main():
    ap = argparse.ArgumentParser(
        description="导出仅评测用 ckpt（只留 EMA），原始文件只读不改")
    ap.add_argument("--ckpt", default="", help="单个 ckpt 路径")
    ap.add_argument("--ckpt-dir", default="", help="ckpt 目录（配合 --steps）")
    ap.add_argument("--steps", default="",
                    help="要导的步数，逗号分隔（如 5000,10000,80000）；"
                         "空 = 目录下全部")
    ap.add_argument("--out-dir", required=True,
                    help="输出目录（必须与源目录不同！）")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的导出文件")
    args = ap.parse_args()

    if not args.ckpt and not args.ckpt_dir:
        sys.exit("❌ 给 --ckpt 或 --ckpt-dir 之一")

    # 🔴 红线：输出目录不能是源目录（否则会覆盖原始 ckpt）
    srcs = []
    if args.ckpt:
        srcs.append(os.path.abspath(args.ckpt))
    if args.ckpt_dir:
        d = os.path.abspath(args.ckpt_dir)
        allpt = sorted(f for f in os.listdir(d)
                       if f.startswith("ckpt_") and f.endswith(".pt"))
        if args.steps:
            want = set()
            for s in args.steps.split(","):
                s = s.strip()
                if not s:
                    continue
                if not s.isdigit():
                    sys.exit(f"❌ --steps 含非数字: {s!r}")
                want.add(f"ckpt_{int(s):016d}.pt")
            miss = want - set(allpt)
            if miss:
                sys.exit(f"❌ 目录里没有这些步数: {sorted(miss)}\n"
                         f"   现有: {allpt[:6]}{'...' if len(allpt) > 6 else ''}")
            allpt = [f for f in allpt if f in want]
        if not allpt:
            sys.exit(f"❌ {d} 里没有 ckpt_*.pt")
        srcs += [os.path.join(d, f) for f in allpt]

    out_dir = os.path.abspath(args.out_dir)
    for s in srcs:
        if os.path.dirname(s) == out_dir:
            sys.exit(f"🔴 输出目录不能是源目录（会覆盖原始 ckpt）: {out_dir}")

    log("🚀 77_export_eval_ckpt —— 导出仅评测用 pt（只留 EMA）")
    log(f"  源   : {len(srcs)} 个文件")
    log(f"  输出 : {out_dir}")
    log("  红线 : 原始 pt 只读不改；不做 fp16/量化；导出 pt 不可续训")
    log("")

    done, tot_src, tot_dst = [], 0, 0
    for s in srcs:
        if not os.path.isfile(s):
            log(f"  ❌ 不存在: {s}")
            continue
        try:
            r = export_one(s, out_dir, args.force)
        except Exception as e:
            log(f"  ❌ 失败 {os.path.basename(s)}: {type(e).__name__}: {e}")
            continue
        if r:
            done.append(r[0])
            tot_src += r[1]
            tot_dst += r[2]
        log("")

    log("=" * 70)
    log(f"🎉 导出 {len(done)} 个")
    if tot_dst:
        log(f"   源合计   {human(tot_src)}")
        log(f"   导出合计 {human(tot_dst)}  （{tot_src/tot_dst:.2f}× 压缩）")
        log("")
        log("⚠️ 评测口径不变：70 号优先读 ema，导出 pt 读到的 state_dict 与原 ckpt 相同。")
        log("   但导出 pt **不能续训**（缺 optimizer）；续训仍用原始 ckpt。")
    if len(done) < len(srcs):
        log(f"⚠️ 有 {len(srcs)-len(done)} 个未导出（失败或已存在），见上面日志")


if __name__ == "__main__":
    main()

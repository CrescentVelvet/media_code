#!/usr/bin/env python3
"""63 号：核对精简 ckpt 的导出链 —— 本地文件是否真来自它声称的服务器源 ckpt。

背景（2026-12-04 踩坑）：第一次写这个校验时把 HEAD 当成 1MB，而
`45_export_eval_ckpt.py:44` 是 `HEAD = 16 << 20`（16MB）。算法不一致导致
25K/30K/35K 三份全部误报 MISMATCH，差点把"文件拿错"当成结论。
**校验脚本的算法必须与生成脚本逐字一致**，否则它只会生产假警报。

算法（与 45_export_eval_ckpt.py 的 sha256_partial 完全相同）：
    sha256( str(file_size) + 前 16MB + 后 16MB )

用法：
    # 在服务器上跑（源 ckpt 只在那儿）
    python 63_audit_export_chain.py --steps 25000 30000 35000 40000
    # 只打印源侧 hash，由本机侧比对
    python 63_audit_export_chain.py --src-only --steps 25000 30000

判读：全部 OK 才说明"本地数字对应的确实是这些源权重"；任一 MISMATCH 就该停手查
拷贝过程，不要继续用那批数字。
"""
from __future__ import annotations

import argparse
import hashlib
import os

HEAD = 16 << 20  # 必须与 45_export_eval_ckpt.py 的 HEAD 一致


def sha256_partial(path: str) -> str:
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
    ap.add_argument("--steps", nargs="+", type=int, required=True)
    ap.add_argument("--src-dir", default="/data/sata/00950754/stage1_formal/ckpt_1a")
    ap.add_argument("--local-dir", default="/home/velvet/ckpt/stage1_1a_ema")
    ap.add_argument("--src-only", action="store_true",
                    help="只打印源文件 hash（源不在本机时用）")
    args = ap.parse_args()

    if args.src_only:
        for s in args.steps:
            p = os.path.join(args.src_dir, f"ckpt_{s:016d}.pt")
            print(f"{s} {sha256_partial(p) if os.path.exists(p) else 'MISSING'}")
        return 0

    import torch

    bad = 0
    for s in args.steps:
        local = os.path.join(args.local_dir, f"ckpt_{s:016d}_ema.pt")
        if not os.path.exists(local):
            print(f"{s}: 本地精简版不存在 {local}")
            bad += 1
            continue
        ck = torch.load(local, map_location="cpu", weights_only=False)
        exp = ck.get("_export") or {}
        src = exp.get("src_path")
        want = exp.get("src_sha256_partial")
        if not src or not want:
            print(f"{s}: 精简版缺 _export 元数据，无法校验")
            bad += 1
            continue
        if not os.path.exists(src):
            print(f"{s}: 源文件不在本机（{src}），请在服务器上跑 --src-only 后比对")
            bad += 1
            continue
        got = sha256_partial(src)
        ok = got == want
        bad += 0 if ok else 1
        print(f"{s}: {'OK' if ok else 'MISMATCH'}  step={ck.get('param_update_step')}")
        if not ok:
            print(f"    src_actual={got[:32]}  recorded={want[:32]}")
            print(f"    src={src}")

    print("\n结论:", "全部一致 —— 本地数字确实对应这些源权重" if bad == 0
          else f"有 {bad} 处不一致，停手查拷贝过程，不要用这批数字")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

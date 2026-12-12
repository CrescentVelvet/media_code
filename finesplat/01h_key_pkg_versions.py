#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""01h_key_pkg_versions.py —— 打印关键包版本（供 16 号装 matplotlib 前后复核用）。

为什么单独一个文件：16 号要在**装前/装后**比对 numpy 与 torch 有没有被 pip
"顺手"换掉。若写成一行 `python -c`，缺包时会整体抛错、拿不到任何版本，
而且 shell 引号嵌套极易出错（今天已踩过）。

numpy / torch 是本 env 的红线：
  · numpy 1.26.4 是 2Xplat 钉死的，升级会让官方代码行为变化
  · gsplat 的 .so 链着 torch ABI 编的，torch 一换就崩（10 号第 316 行）

用法：
  python 01h_key_pkg_versions.py            # 打印 "numpy=1.26.4 torch=2.8.0+cu128"
  python 01h_key_pkg_versions.py --json     # 打印 JSON
缺包时该包记为 `<缺失>`，**不抛错**（退出码恒 0），便于 shell 直接比对字符串。
"""
import argparse
import json
import sys

KEYS = ("numpy", "torch")


def get_ver(mod_name):
    try:
        mod = __import__(mod_name)
    except Exception as e:            # ImportError 或 ABI 崩都算缺失
        return f"<缺失:{type(e).__name__}>"
    return str(getattr(mod, "__version__", "?"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    vers = {k: get_ver(k) for k in KEYS}
    if args.json:
        print(json.dumps(vers, ensure_ascii=False))
    else:
        print(" ".join(f"{k}={v}" for k, v in vers.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

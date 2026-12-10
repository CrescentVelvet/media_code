#!/usr/bin/env python3
"""00_run_local_selftests.py — 448² 实验的**本机可跑**自测总入口（不占 GPU）。

只跑不依赖 torch / cv2 / 服务器数据的部分。需要 GPU 或真实数据的门禁见
各脚本的 `--full` / `--verify` 分支，在服务器上单独跑。

覆盖：
  test_23_prepare_dl3dv.py        23 号参数化（480P/960P）
  test_23b_prepare_dl3dv_960.py   960P 薄壳端到端（合成 zip）
  test_02b_make_ctx10_fixture.py  ctx10 自一致 fixture 派生
  test_50_summary_modes.py        50 号汇总分支（自一致 vs 留出）
  01c_check_preproc_parity.py     训练/评测预处理差异量化
  01e_check_opacity_equiv.py      opacity 降阶数学恒等
  01f_check_exp448_config.py      配置语义 40 项断言

⚠️ `test_mvp_pt_to_p8_op0.py`（9 号转换逻辑）需要 torch，**不在本入口的默认列表里**：
   本机 WorkBuddy 内置 Python 没装 torch。在 WSL/服务器上用含 torch 的 env 单独跑：
     ~/miniconda3/envs/mvp/bin/python finesplat/test_mvp_pt_to_p8_op0.py
   该测试覆盖「按 31 行一组切 23 行」的切片位置，是最容易静默写错的一处。

用法：
    python3 finesplat/00_run_local_selftests.py
    python3 finesplat/00_run_local_selftests.py --verbose
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

TESTS = [
    ("23  参数化 480P/960P", "test_23_prepare_dl3dv.py", []),
    ("23b 960P 薄壳", "test_23b_prepare_dl3dv_960.py", []),
    ("02b ctx10 fixture", "test_02b_make_ctx10_fixture.py", []),
    ("50  汇总分支", "test_50_summary_modes.py", []),
    ("01c 预处理差异", "01c_check_preproc_parity.py",
     ["--resize-h", "448", "--patch-size", "8", "--patch-factor", "4"]),
    ("01e opacity 等价", "01e_check_opacity_equiv.py", []),
    ("01f 配置语义", "01f_check_exp448_config.py", []),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", "-v", action="store_true", help="打印每个脚本的完整输出")
    args = ap.parse_args()

    results = []
    for name, script, extra in TESTS:
        path = os.path.join(SCRIPT_DIR, script)
        if not os.path.isfile(path):
            results.append((name, None, "脚本不存在"))
            continue
        r = subprocess.run([sys.executable, path] + extra,
                           capture_output=True, text=True)
        ok = r.returncode == 0
        tail = ""
        if not ok:
            # 只留最后 12 行，够定位
            lines = (r.stdout + r.stderr).strip().splitlines()
            tail = "\n".join(lines[-12:])
        results.append((name, ok, tail))
        if args.verbose:
            print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
            print(r.stdout)
            if r.stderr:
                print("STDERR:", r.stderr)

    print("\n" + "=" * 70)
    print("本机自测汇总")
    print("=" * 70)
    n_ok = 0
    for name, ok, tail in results:
        if ok is None:
            print(f"  ⚠️  {name}  —— {tail}")
        elif ok:
            print(f"  ✅ {name}")
            n_ok += 1
        else:
            print(f"  ❌ {name}")
            for line in tail.splitlines():
                print(f"       {line}")
    n_total = sum(1 for _, ok, _ in results if ok is not None)
    print(f"\n  {n_ok}/{n_total} 通过")

    print("\n" + "-" * 70)
    print("需要 GPU / 真实数据的门禁（本机不跑，服务器上单独执行）：")
    print("  test_mvp_pt_to_p8_op0.py        需 torch（35 项切片断言，WSL mvp env 已全绿）")
    print("  test_mvp_offset_conversion.py   需 torch（1472 用例已补，未在本机执行）")
    print("  01d_check_self_consistency.py   需 torch + 真 batch")
    print("  01e --full                      需 torch + mvp_cuda + gsplat")
    print("  mvp_pt_to_p8_op0.py --dry       需 torch + mvp.pt（真转换前的干跑）")
    print("  23  --verify                    需 480P zip（官方 fixture 对拍）")
    print("  23  --verify-cross-scale         需 960P zip（跨档自洽）")
    print("  23b --subset train/test          需 960P 全量（数据转换本体）")
    print("-" * 70)
    return 0 if n_ok == n_total else 1


if __name__ == "__main__":
    sys.exit(main())

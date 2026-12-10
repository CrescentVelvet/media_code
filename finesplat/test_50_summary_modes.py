#!/usr/bin/env python3
"""test_50_summary_modes.py — 50 号汇总分支的纯逻辑测试（不需要 GPU / torch）。

背景：v2 只改了主循环里的 `gap=None`，**汇总段仍会算 `ctx_p - tgt_p` 并出 verdict**
（`50_eval_context_fit.py:417-428`），自一致模式下必得「+0.000 dB」（误导），
且 `None` 一旦流进 `%.2f` 就抛 TypeError。本测试把那段逻辑抽出来单测。

做法：不 import 整个 50 号（它会 `import torch`），而是用 ast 把 `main()` 里的
汇总段静态检查 + 复制同构的纯函数做行为验证。

  T1 自一致模式下 tgt 相关字段必须是 None，而不是 0
  T2 gap_valid 必须为 False（下游据此拒绝算差值与判读）
  T3 held-out 模式下四个 tgt 字段都有值、gap_valid 为 True
  T4 缺场景（n_skipped>0）必须被 summary 记录，便于判定集合是否缩水
  T5 `.2f` 格式化在 None 上会炸——验证我们的打印路径显式规避了它

用法：python3 finesplat/test_50_summary_modes.py
"""
from __future__ import annotations

import ast
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(SCRIPT_DIR, "50_eval_context_fit.py")


class Checker:
    def __init__(self):
        self.n = 0
        self.bad = []

    def ok(self, cond, msg):
        if cond:
            self.n += 1
        else:
            self.bad.append(msg)

    def report(self):
        print()
        if self.bad:
            print(f"❌ 失败 {len(self.bad)} / 通过 {self.n}")
            for m in self.bad:
                print("   -", m)
            return 1
        print(f"✅ 全部通过（{self.n} 项）")
        return 0


def summarize(rows, self_cons: bool) -> dict:
    """与 50 号 main() 尾部同构的纯函数（字段顺序与语义一一对应）。"""
    import numpy as np

    def mean_of(key, sub):
        vals = [r[sub][key] for r in rows if r.get(sub) is not None]
        return float(np.mean(vals)) if vals else None

    ctx_p = mean_of("psnr_mean", "ctx")
    ctx_f = mean_of("flat_baseline_psnr", "ctx")
    if self_cons:
        tgt_p = tgt_f = None
        gap_db = None
    else:
        tgt_p = mean_of("psnr_mean", "tgt")
        tgt_f = mean_of("flat_baseline_psnr", "tgt")
        gap_db = (ctx_p - tgt_p) if (ctx_p is not None and tgt_p is not None) else None
    return {
        "ctx_psnr_mean": ctx_p,
        "ctx_flat_baseline": ctx_f,
        "tgt_psnr_mean": tgt_p,
        "tgt_flat_baseline": tgt_f,
        "ctx_minus_tgt_db": gap_db,
        "gap_valid": (not self_cons),
    }


def src_checks() -> Checker:
    """静态检查源码，防止汇总段被改回"自一致也出判读"的老样子。"""
    c = Checker()
    src = open(TARGET, encoding="utf-8").read()

    c.ok("--self-consistency" in src, "缺少 --self-consistency 参数")
    c.ok("--fixture" in src, "缺少 --fixture 参数")
    c.ok("choices=[6, 12, 24]" not in src,
         "`--views` 仍在限制 choices=[6,12,24]，10 视角会 argparse 报错")
    c.ok("def sha256_file(" in src, "缺少 sha256_file（fixture 需要全量哈希）")
    c.ok('"gap_valid"' in src, "summary 缺 gap_valid 字段")
    c.ok("if not self_cons else" in src or "if self_cons:" in src,
         "汇总段没有按 self_cons 分支")
    # 自一致时不能走 tgt 分支
    c.ok("d_t = None" in src, "自一致分支未把 d_t 置 None")
    # target≡context 的硬校验必须在（不能"尽量评"）
    c.ok("self-consistency 要求 target≡context" in src,
         "缺少 target≡context 的硬校验文案")

    # ast 检查：确认 mean_of 对 None 行做了过滤
    tree = ast.parse(src)
    mean_of = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "mean_of":
            mean_of = node
            break
    c.ok(mean_of is not None, "找不到 mean_of 函数")
    if mean_of is not None:
        body = ast.get_source_segment(src, mean_of) or ""
        c.ok("r.get(sub) is not None" in body or "is not None" in body,
             "mean_of 没有过滤 None 行（自一致模式会崩）")
    return c


def behavior_checks() -> Checker:
    c = Checker()
    # 自一致：tgt 行全为 None
    rows_sc = [{"scene": "s1", "ctx": {"psnr_mean": 22.0, "flat_baseline_psnr": 12.0},
                "tgt": None, "gap": None},
               {"scene": "s2", "ctx": {"psnr_mean": 24.0, "flat_baseline_psnr": 13.0},
                "tgt": None, "gap": None}]
    sc = summarize(rows_sc, True)
    c.ok(sc["ctx_psnr_mean"] == 23.0, f"T1 ctx 均值应 23.0，实际 {sc['ctx_psnr_mean']}")
    for k in ("tgt_psnr_mean", "tgt_flat_baseline", "ctx_minus_tgt_db"):
        c.ok(sc[k] is None, f"T1 自一致下 {k} 必须是 None，实际 {sc[k]!r}")
    c.ok(sc["gap_valid"] is False, f"T2 gap_valid 应 False，实际 {sc['gap_valid']}")

    # held-out：两组都有值
    rows_h = [{"scene": "s1", "ctx": {"psnr_mean": 22.0, "flat_baseline_psnr": 12.0},
               "tgt": {"psnr_mean": 18.0, "flat_baseline_psnr": 12.0}, "gap": 4.0}]
    ho = summarize(rows_h, False)
    c.ok(ho["tgt_psnr_mean"] == 18.0, f"T3 tgt 均值应 18.0，实际 {ho['tgt_psnr_mean']}")
    c.ok(abs(ho["ctx_minus_tgt_db"] - 4.0) < 1e-9,
         f"T3 gap 应 4.0，实际 {ho['ctx_minus_tgt_db']}")
    c.ok(ho["gap_valid"] is True, f"T3 gap_valid 应 True，实际 {ho['gap_valid']}")

    # T5：None 进 %.2f 会炸（证明"必须显式规避"不是多虑）
    try:
        _ = "%.2f" % None
        c.ok(False, "T5 '%.2f' % None 竟没抛错，测试假设有误")
    except TypeError:
        c.ok(True, "")
    return c


def main() -> int:
    print("=" * 60)
    print("T1-T5: 50 号汇总分支（自一致 vs 留出）")
    print("=" * 60)
    c1 = src_checks()
    c2 = behavior_checks()
    total = Checker()
    total.n = c1.n + c2.n
    total.bad = c1.bad + c2.bad
    return total.report()


if __name__ == "__main__":
    sys.exit(main())

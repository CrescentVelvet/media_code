#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fix_ema_resume.py —— 修复 2026-12-02 再审 P1-1：resume 后 EMA 被无条件覆盖。

两个 trainer（MVP train_stage3.py / 2Xplat src/commands/train.py）在
auto_resume_job() 恢复 EMA 之后，仍无条件执行 `update_ema(ema, model,
decay=0)`，把刚恢复的 EMA 用当前 model 覆盖（ema = 0*ema + 1*model）。
本脚本把该行条件化：cur_step > 0（= 真断点恢复，auto_resume_job 已恢复
model/EMA/optimizer/步数）时跳过同步并打印标记行；fresh/reset 交接（step=0）
仍执行同步——reset_training_state=True 的语义就是按 model 权重重建 EMA。

适用状态：已部署 EMA 恢复补丁（[stage1-repro]/[stage1c] 的 ema=ema 调用）的
服务器工作副本。前置缺失（ema=ema 调用 / training_utils EMA 恢复）时拒绝修补
并提示先跑对应 setup。幂等：已条件化则跳过。

用法：python fix_ema_resume.py --mvp-root /path/MVP --twoxplat-root /path/2Xplat
补丁完成后自动对两仓 trainer 执行 ast_check（decay=0 调用必须在 cur_step 条件
分支内）；--selftest 用沙盒临时副本验证 ast_check 对「未打补丁」文件必判失败。
"""
import argparse
import re
import sys

MVP_OLD = (
    "start_train_step = cur_train_step\n"
    "update_ema(ema, model.module, decay=0)\n"
)
MVP_NEW = (
    "start_train_step = cur_train_step\n"
    "# [stage1-repro] 再审 P1：resume 时 auto_resume_job 已从 ckpt 恢复 EMA，\n"
    "# 无条件 decay=0 同步会用当前 model 覆盖恢复值。cur_train_step>0 仅出现在\n"
    "# 真断点恢复（fresh=0；reset 交接收 step=0，按 model 重建 EMA 是预期语义）。\n"
    "if cur_train_step > 0:\n"
    '    print_rank0("[stage1-repro] resumed: keep EMA restored by auto_resume_job")\n'
    "else:\n"
    "    update_ema(ema, model.module, decay=0)\n"
)
XPL_OLD = (
    "    start_step = cur_step\n"
    "    update_ema(ema, model.module, decay=0)\n"
)
XPL_NEW = (
    "    start_step = cur_step\n"
    "    # [stage1c] 再审 P1：resume 时 EMA 已由 auto_resume_job 恢复，\n"
    "    # 无条件 decay=0 同步会覆盖恢复值（cur_step>0 即真断点恢复）。\n"
    "    if cur_step > 0:\n"
    '        print_rank0("[stage1c] resumed: keep EMA restored by auto_resume_job")\n'
    "    else:\n"
    "        update_ema(ema, model.module, decay=0)\n"
)

JOBS = [
    # (文件相对路径, 前置标记（EMA 恢复补丁已部署的证据）, old, new)
    ("train_stage3.py", "ema=ema,  # [stage1-repro]", MVP_OLD, MVP_NEW),
    ("src/commands/train.py", "ema=ema,  # [stage1c]", XPL_OLD, XPL_NEW),
]


def patch_file(root, rel, pre, old, new):
    path = f"{root.rstrip('/')}/{rel}"
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
    except OSError as e:
        print(f"❌ 无法读取 {path}: {e}")
        return False
    if "keep EMA restored by auto_resume_job" in content:
        print(f"⏭️  已条件化（幂等跳过）: {path}")
        return True
    if pre not in content:
        print(f"❌ 缺 EMA 恢复前置（{pre!r}）——请先跑 stage1ab_setup.py / "
              f"stage1c_setup.py 应用 resume 补丁: {path}")
        return False
    if old not in content:
        print(f"❌ 锚点缺失（上游代码漂移？拒绝盲目修补）: {rel}")
        return False
    if content.count(old) != 1:
        print(f"❌ 锚点不唯一（{content.count(old)} 处），拒绝修补: {rel}")
        return False
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content.replace(old, new, 1))
    print(f"✅ EMA 同步已条件化: {path}")
    return True


def ast_check(path: str) -> bool:
    """静态核验：任何 update_ema(..., decay=0) 调用必须位于 If 分支内，
    且同一 If 的 test 引用 cur_train_step/cur_step（即已按恢复状态条件化）。
    防止「补丁被回滚/被上游覆盖」后无声复发。"""
    import ast
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    n_dec0 = 0
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "update_ema"
                and any(kw.arg == "decay" and isinstance(kw.value, ast.Constant)
                        and kw.value.value == 0 for kw in node.keywords)):
            n_dec0 += 1
            p = parents.get(node)
            gp = parents.get(p) if p else None
            cond = p if isinstance(p, ast.If) else (gp if isinstance(gp, ast.If) else None)
            if cond is None or not re.search(r"cur_(train_)?step", ast.dump(cond.test)):
                print(f"❌ {path}: 发现无条件 decay=0 update_ema（覆盖风险仍在）"
                      f" 行 {getattr(node, 'lineno', '?')}")
                return False
    if n_dec0 == 0:
        print(f"⚠️  {path}: 未见 decay=0 update_ema（若 fresh 同步已删除则 ok）")
        return True
    print(f"✅ {path}: decay=0 同步 {n_dec0} 处均已条件化")
    return True


def selftest() -> bool:
    """错误分支自检：ast_check 必须对「未条件化」的假文件判 False，
    对已条件化的判 True。证明该检查本身有判别力（不是恒真）。"""
    import tempfile
    bad = (
        "def f(model, ema, cur_step):\n"
        "    start = cur_step\n"
        "    update_ema(ema, model, decay=0)\n"
    )
    good = (
        "def f(model, ema, cur_step):\n"
        "    if cur_step > 0:\n"
        "        pass\n"
        "    else:\n"
        "        update_ema(ema, model, decay=0)\n"
    )
    ok = True
    with tempfile.TemporaryDirectory() as td:
        for name, src, expect in (("bad", bad, False), ("good", good, True)):
            p = f"{td}/{name}.py"
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write(src)
            got = ast_check(p)
            hit = (got == expect)
            print(f"   selftest {name}: ast_check={got} 期望={expect} "
                  f"{'PASS' if hit else 'FAIL'}")
            ok &= hit
    print(f"== ast_check 自检{'通过' if ok else '失败'}（错误版本必被检出）==")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mvp-root", help="MVP 仓根（--selftest 时可省略）")
    ap.add_argument("--twoxplat-root", help="2Xplat 仓根（--selftest 时可省略）")
    ap.add_argument("--selftest", action="store_true",
                    help="只跑 ast_check 的正/反例自检，不改任何文件")
    ap.add_argument("--check", action="store_true",
                    help="只核验（标记 + AST），不写任何文件——审计/CI 用")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.mvp_root and not args.twoxplat_root:
        ap.error("至少提供 --mvp-root 或 --twoxplat-root（按 stage 只处理对应仓）")
    if args.check:
        # 只读路径：不再调用 patch_file（它会写盘），只做标记 + AST 核验。
        # 只核验实际给了 root 的仓（--stage ab 不该拿 MVP 目录去当 2Xplat 查）。
        ok = True
        for root, rel, tu, mark in (
            (args.mvp_root, JOBS[0][0], "training_utils.py", "[stage1-repro]"),
            (args.twoxplat_root, JOBS[1][0], "src/utils/training_utils.py", "[stage1c]"),
        ):
            if not root:
                continue
            p = f"{root.rstrip('/')}/{rel}"
            try:
                hit = "keep EMA restored by auto_resume_job" in open(p, encoding="utf-8").read()
            except OSError:
                hit = False
            print(f"{'✅' if hit else '❌'} EMA 同步已条件化: {p}")
            ok &= hit
            ok &= ast_check(p)
            tp = f"{root.rstrip('/')}/{tu}"
            try:
                hit2 = mark in open(tp, encoding="utf-8").read()
            except OSError:
                hit2 = False
            print(f"{'✅' if hit2 else '❌'} resume 补丁在位: {tp}")
            ok &= hit2
        print("== EMA 恢复修复 check 通过 ==" if ok else "== 存在未就绪项 ==")
        sys.exit(0 if ok else 1)
    ok = True
    if args.mvp_root:
        ok &= patch_file(args.mvp_root, JOBS[0][0], JOBS[0][1], JOBS[0][2], JOBS[0][3])
        ok &= ast_check(f"{args.mvp_root.rstrip('/')}/{JOBS[0][0]}")
    if args.twoxplat_root:
        ok &= patch_file(args.twoxplat_root, JOBS[1][0], JOBS[1][1], JOBS[1][2], JOBS[1][3])
        ok &= ast_check(f"{args.twoxplat_root.rstrip('/')}/{JOBS[1][0]}")
    # training_utils 前置核验（EMA 恢复能力所在，给了哪个仓就核哪个）
    for root, tu, marker in [
        (args.mvp_root, "training_utils.py", "[stage1-repro]"),
        (args.twoxplat_root, "src/utils/training_utils.py", "[stage1c]"),
    ]:
        if not root:
            continue
        p = f"{root.rstrip('/')}/{tu}"
        try:
            hit = marker in open(p, encoding="utf-8").read()
        except OSError:
            hit = False
        print(f"{'✅' if hit else '❌'} resume 补丁在位: {p}")
        ok &= hit
    print("== EMA 恢复修复完成 ==" if ok else "== 存在未就绪项 ==")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

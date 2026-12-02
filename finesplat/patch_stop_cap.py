# -*- coding: utf-8 -*-
"""patch_stop_cap.py —— W5：独立停止上限补丁（执行计划 §三段配置「不要把 1-b 的
train_steps 改成 85000 提前退出」）。

问题：1-b 官方发布衔接点是 85K 步，但 cosine 调度 horizon=120K。直接把
train_steps 改 85000 会改变 85K 之前的学习率轨迹，权重不再是官方口径。

方案：新增可选配置 `training.stop_steps`（forward 步口径）：
  - LR 调度 horizon 仍用原 train_steps（完全不动 create_lr_scheduler 入参）；
  - 停止判据 / 末步强制 optimizer 同步 / 末步保存 三处改用 min(train_steps, stop_steps)；
  - checkpoint_every 命中点照常保存；stop 步本身必存最终 ckpt；
  - wrapper 的完成判定同步改读 stop_steps（已有 ckpt >= stop_steps 即视为该段完成）。
不配置 stop_steps 时行为与现状逐字节等价（stop == total）。

适用状态：目标文件已含 [stage1-repro]/training_done 补丁（本会话 W5 前置）。
幂等：检测到 [stage1c-w5] 标记即跳过。锚点必须唯一，否则报错退出。

用法：
  python patch_stop_cap.py --mvp-root /data/00950754/repos/MVP \
                           --twoxplat-root /data/00950754/repos/2Xplat
  python patch_stop_cap.py ... --revert
"""
import argparse
import ast
import sys

MARK = "  # [stage1c-w5]"

# ---------- MVP: train_stage3.py ----------
MVP_DEF_OLD = (
    "total_train_steps = total_train_steps * grad_accum_steps "
    "# real train steps when using gradient accumulation\n")
MVP_DEF_NEW = MVP_DEF_OLD + (
    "stop_steps_cfg = config.training.get(\"stop_steps\", 0) or total_param_update_steps"
    + MARK + "\n"
    "total_forward_limit = (stop_steps_cfg * grad_accum_steps"
    " if stop_steps_cfg < total_param_update_steps else total_train_steps)" + MARK + "\n")
MVP_STOP_OLD = "        if cur_train_step == total_train_steps:\n"
MVP_STOP_NEW = "        if cur_train_step == total_forward_limit:\n"  # [stage1c-w5]
MVP_UPD_OLD = ("        update_grads = (cur_train_step + 1) % grad_accum_steps == 0 "
               "or cur_train_step == total_train_steps        \n")
MVP_UPD_NEW = ("        update_grads = (cur_train_step + 1) % grad_accum_steps == 0 "
               "or cur_train_step == total_forward_limit" + MARK + "\n")
MVP_CKPT_OLD = ("            if (cur_train_step % config.training.checkpoint_every == 0) "
                "or (cur_train_step == total_train_steps):\n")
MVP_CKPT_NEW = ("            if (cur_train_step % config.training.checkpoint_every == 0) "
                "or (cur_train_step == total_forward_limit):" + MARK + "\n")

# ---------- 2Xplat: src/commands/train.py ----------
XPL_DEF_OLD = ("    total_forward_steps = param_update_steps * grad_accum_steps\n")
XPL_DEF_NEW = XPL_DEF_OLD + (
    "    _stop_cfg = training_cfg_get_stop_steps(config)  # [stage1c-w5]\n"
    "    if 0 < _stop_cfg < param_update_steps:  # [stage1c-w5]\n"
    "        total_forward_steps = _stop_cfg * grad_accum_steps  # [stage1c-w5]\n"
    "    print_rank0(f\"[stage1c-w5] lr horizon(param)={param_update_steps}, "
    "stop(forward)={total_forward_steps}\")  # [stage1c-w5]\n")
XPL_HELPER = (
    "def training_cfg_get_stop_steps(config) -> int:  # [stage1c-w5]\n"
    "    \"\"\"W5 独立停止上限（param-update 步口径）；0/缺省 = 不早停。\"\"\"\n"
    "    return int(config.training.get(\"stop_steps\", 0) or 0)\n"
    "\n\n")
# helper 插在 training_loop 定义前
XPL_HELPER_ANCHOR = "# ---------------------------------------------------------------------------\n# Training loop\n"

MVP_JOBS = [
    ("train_stage3.py", MVP_DEF_OLD, MVP_DEF_NEW),
    ("train_stage3.py", MVP_STOP_OLD, MVP_STOP_NEW),
    ("train_stage3.py", MVP_UPD_OLD, MVP_UPD_NEW),
    ("train_stage3.py", MVP_CKPT_OLD, MVP_CKPT_NEW),
]
XPL_JOBS = [
    ("src/commands/train.py", XPL_DEF_OLD, XPL_DEF_NEW),
]


def patch_file(root: str, rel: str, old: str, new: str, revert: bool) -> bool:
    path = f"{root.rstrip('/')}/{rel}"
    src = open(path, encoding="utf-8").read()
    if not revert:
        if new in src:
            print(f"⏭️  已打过: {path}")
            return True
        if "[stage1c-w5]" in src and old not in src:
            print(f"⚠️  {path}: 有 w5 标记但锚点已被改写，人工核对")
            return False
        n = src.count(old)
        if n != 1:
            print(f"❌ {path}: 锚点出现 {n} 次（须恰好 1），中止")
            return False
        out = src.replace(old, new)
    else:
        if new not in src:
            print(f"⏭️  无需回滚: {path}")
            return True
        out = src.replace(new, old)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    print(f"{'↩️ 回滚' if revert else '✅ 打上'}: {path}")
    return True


def ast_check(path: str) -> bool:
    try:
        ast.parse(open(path, encoding="utf-8").read(), filename=path)
        print(f"✅ AST OK {path}")
        return True
    except SyntaxError as e:
        print(f"❌ AST 失败 {path}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mvp-root", required=True)
    ap.add_argument("--twoxplat-root", required=True)
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    ok = True
    if not args.revert:
        # helper 先插（幂等）
        tp = f"{args.twoxplat_root.rstrip('/')}/src/commands/train.py"
        src = open(tp, encoding="utf-8").read()
        if "def training_cfg_get_stop_steps" not in src:
            if src.count(XPL_HELPER_ANCHOR) != 1:
                print("❌ 2Xplat training_loop 锚点异常"); ok = False
            else:
                open(tp, "w", encoding="utf-8", newline="\n").write(
                    src.replace(XPL_HELPER_ANCHOR, XPL_HELPER + XPL_HELPER_ANCHOR))
                print("✅ helper 插入:", tp)
    else:
        tp = f"{args.twoxplat_root.rstrip('/')}/src/commands/train.py"
        src = open(tp, encoding="utf-8").read()
        if XPL_HELPER in src:
            open(tp, "w", encoding="utf-8", newline="\n").write(src.replace(XPL_HELPER, ""))
            print("↩️ helper 移除:", tp)
    for rel, old, new in XPL_JOBS:
        ok &= patch_file(args.twoxplat_root, rel, old, new, args.revert)
    for rel, old, new in MVP_JOBS:
        ok &= patch_file(args.mvp_root, rel, old, new, args.revert)
    if ok:
        ok &= ast_check(f"{args.mvp_root.rstrip('/')}/train_stage3.py")
        ok &= ast_check(f"{args.twoxplat_root.rstrip('/')}/src/commands/train.py")
    print("== W5 停止上限补丁完成 ==" if ok else "== 存在未就绪项 ==")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

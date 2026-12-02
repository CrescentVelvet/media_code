# -*- coding: utf-8 -*-
"""verify_ema_restore_instant.py —— W1：恢复**瞬间**的 EMA 逐张量核验。

## 为什么需要这个脚本（2026-12-02 再审 P1/W1）

旧判据 `compare_resume_ckpts.py:139-143` 只要求恢复后的 ckpt_40 满足
`lag(EMA, model) > 1e-6`。这个判据**没有判别力**：即便恢复时 EMA 被
`update_ema(decay=0)` 覆盖成 model，之后模型继续更新，EMA 仍会重新落后。
审查给出的 CPU 反例：覆盖后从 model=EMA=3 起步、每步 model+=0.01、
decay=0.999，20 步后相对滞后度就是 0.0618——远高于 1e-6，判据照过。

正确证据必须是「恢复后、首次参数更新前」的时刻：EMA 张量应当逐项等于
ckpt 内保存的 EMA，而不是等于当前 model。本脚本直接调用训练仓**真实的**
`auto_resume_job`（服务器已打 [stage1-repro]/[stage1c] EMA 补丁的版本），
用一份 model≠EMA 的人造 ckpt 做这项比较，因此不依赖采样序列、不依赖步速、
不需要 GPU，秒级完成。

## 判据

1. `ema_matches_ckpt`：恢复后 EMA 与 ckpt["ema"] 逐张量全等（容差 0）；
2. `ema_differs_from_model`：恢复后 EMA 与当前 model 明显不同（人造 ckpt 保证
   model=3.0、EMA=1.0，若 EMA 被覆盖则二者相等）；
3. `model_matches_ckpt`：model 权重也按 ckpt 恢复（排除只恢复 EMA 的假象）；
4. `steps_resumed`：步数从 ckpt 恢复（fwdbwd/param update step）。

## 错误版本必失败（--simulate-bug）

`--simulate-bug` 在恢复后**重现旧实现的无条件 decay=0 同步**，再跑同一套判据。
此时 `ema_matches_ckpt` 应为 False、`ema_differs_from_model` 应为 False，
脚本以非零退出。这把「判据能否检出错误版本」变成了可重复执行的证明，而不是
口头声明。

用法（服务器，训练 env python）：
  python verify_ema_restore_instant.py --repo /data/00950754/repos/MVP \
      --flavor mvp --out /path/restore_probe.json
  python verify_ema_restore_instant.py --repo ... --flavor mvp --simulate-bug
  2Xplat 用 --flavor 2xplat（导入 src.utils.training_utils）。

退出码：0 = 判据通过（正常模式）/ 检出错误版本（--simulate-bug 模式）；1 = 不符合预期。
"""
import argparse
import json
import os
import sys
import tempfile

import torch
import torch.nn as nn


def build_fake_ckpt(ckpt_dir: str):
    """人造 ckpt：model 全 3.0、EMA 全 1.0（明显不同，便于判定覆盖）。"""
    model = nn.Sequential(nn.Linear(4, 4, bias=True), nn.LayerNorm(4))
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(3.0)
    ema = nn.Sequential(nn.Linear(4, 4, bias=True), nn.LayerNorm(4))
    with torch.no_grad():
        for p in ema.parameters():
            p.fill_(1.0)

    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)
    # 触发一次 step 让 optimizer/scheduler state 非空（更贴近真实 ckpt）
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)

    ckpt = {
        "model": {k: v.clone() for k, v in model.state_dict().items()},
        "ema": {k: v.clone() for k, v in ema.state_dict().items()},
        "optimizer": opt.state_dict(),
        "lr_scheduler": sched.state_dict(),
        "fwdbwd_pass_step": 20,
        "param_update_step": 20,
    }
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, "ckpt_%016d.pt" % 20)
    torch.save(ckpt, path)
    return path, ckpt, model, ema, opt, sched


def fresh_pair():
    """恢复端使用的全新 model/ema（初值 0，确保恢复动作可观测）。"""
    model = nn.Sequential(nn.Linear(4, 4, bias=True), nn.LayerNorm(4))
    ema = nn.Sequential(nn.Linear(4, 4, bias=True), nn.LayerNorm(4))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        for p in ema.parameters():
            p.zero_()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)
    return model, ema, opt, sched


def sd_equal(a: dict, b: dict) -> tuple[bool, float]:
    """逐键比对 state_dict，返回 (是否全等, 最大绝对差)。"""
    if set(a) != set(b):
        return False, float("inf")
    worst = 0.0
    for k in a:
        if a[k].shape != b[k].shape:
            return False, float("inf")
        d = (a[k].float() - b[k].float()).abs().max().item()
        worst = max(worst, d)
    return worst == 0.0, worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="MVP 或 2Xplat 仓根（含已打补丁的 training_utils）")
    ap.add_argument("--flavor", choices=["mvp", "2xplat"], default="mvp")
    ap.add_argument("--out", default="", help="探针结果 JSON 路径（供判定段读取）")
    ap.add_argument("--simulate-bug", action="store_true",
                    help="重现旧实现的无条件 decay=0 同步：此时判据必须失败（错误版本必检出）")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    sys.path.insert(0, repo)
    if args.flavor == "mvp":
        from training_utils import auto_resume_job  # noqa: PLC0415
    else:
        from src.utils.training_utils import auto_resume_job  # noqa: PLC0415

    tmp = tempfile.mkdtemp(prefix="ema_probe_")
    ckpt_dir = os.path.join(tmp, "ckpt")
    path, ckpt, *_ = build_fake_ckpt(ckpt_dir)
    print(f"fake ckpt: {path}（model=3.0, ema=1.0, step=20）")

    model, ema, opt, sched = fresh_pair()
    model.train()
    ema.eval()

    # ---- 恢复：调用训练仓真实 auto_resume_job（带 ema 参数的补丁版）----
    try:
        opt, sched, fwd_step, param_step = auto_resume_job(
            ckpt_dir, model, opt, sched, False, ema=ema)
    except TypeError as e:
        print(f"❌ auto_resume_job 不接受 ema 参数——EMA 恢复补丁未部署: {e}")
        return 1

    # 记录恢复瞬间（首次参数更新前）的状态
    ema_eq_ckpt, d_ema = sd_equal(ema.state_dict(), ckpt["ema"])
    model_eq_ckpt, d_model = sd_equal(model.state_dict(), ckpt["model"])
    ema_vs_model, d_em = sd_equal(ema.state_dict(), model.state_dict())
    print(f"恢复后（首更新前）:")
    print(f"  EMA vs ckpt['ema']  : 全等={ema_eq_ckpt} max|diff|={d_ema:.3e}")
    print(f"  model vs ckpt[model]: 全等={model_eq_ckpt} max|diff|={d_model:.3e}")
    print(f"  EMA vs model        : 全等={ema_vs_model} max|diff|={d_em:.3e}")
    print(f"  steps: fwdbwd={fwd_step} param={param_step}（ckpt 内为 20）")

    # ---- 错误版本重现：旧实现的无条件 decay=0 同步 ----
    # update_ema 在 MVP 里定义于 train_stage3.py（import 会执行整个训练脚本），
    # 因此这里内联等价实现：ema <- 0*ema + 1*model，逐参数。
    bug_applied = False
    if args.simulate_bug:
        with torch.no_grad():
            ema_p = dict(ema.named_parameters())
            for name, p in model.named_parameters():
                ema_p[name].mul_(0.0).add_(p.data, alpha=1.0)
        bug_applied = True
        ema_eq_ckpt2, d_ema2 = sd_equal(ema.state_dict(), ckpt["ema"])
        same2, d_em2 = sd_equal(ema.state_dict(), model.state_dict())
        print("\n[simulate-bug] 已重现无条件 decay=0 同步：")
        print(f"  EMA vs ckpt['ema']  : 全等={ema_eq_ckpt2} max|diff|={d_ema2:.3e}")
        print(f"  EMA vs model        : 全等={same2} max|diff|={d_em2:.3e}")

    # ---- 判据 ----
    checks = {
        "ema_matches_ckpt": ema_eq_ckpt,
        "ema_differs_from_model": not ema_vs_model,
        "model_matches_ckpt": model_eq_ckpt,
        "steps_resumed": (fwd_step == 20 and param_step == 20),
    }
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'} {k}")
    passed = all(checks.values())

    result = {
        "repo": repo, "flavor": args.flavor, "ckpt": path,
        "simulate_bug": bug_applied,
        "ema_vs_ckpt_max_abs_diff": d_ema,
        "model_vs_ckpt_max_abs_diff": d_model,
        "ema_vs_model_max_abs_diff": d_em,
        "resumed_fwdbwd_step": fwd_step, "resumed_param_update_step": param_step,
        "checks": checks, "passed": passed,
    }
    if args.simulate_bug:
        result["bug_ema_vs_ckpt_max_abs_diff"] = d_ema2
        result["bug_ema_vs_model_max_abs_diff"] = d_em2
        # 错误版本下必须两条都判失败，否则判据没有判别力
        detected = (not ema_eq_ckpt2) and (d_em2 == 0.0)
        result["bug_detected"] = detected
        passed = detected
        print(f"\n== {'PASS' if detected else 'FAIL'} 错误版本（无条件 decay=0）"
              f"{'被检出，判据有判别力' if detected else '未被检出——判据无判别力'} ==")
    else:
        print(f"\n== EMA 恢复瞬间核验{'通过' if passed else '失败'} ==")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"probe -> {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

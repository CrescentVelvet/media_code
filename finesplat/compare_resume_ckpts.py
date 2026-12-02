# -*- coding: utf-8 -*-
"""compare_resume_ckpts.py —— 断点恢复等价性比对（stage1b_resume_equiv.sh 的判定段）。

V4（2026-12-02 再审 W1 修复）：
  W1 漏洞：V3 的 `lag(EMA,model)>1e-6` 判据没有判别力——恢复时 EMA 被
  `update_ema(decay=0)` 覆盖后，只要继续训练几步 EMA 仍会落后，判据照过
  （审查 CPU 反例：20 步后滞后度 0.0618 ≫ 1e-6）。事后产物证明不了恢复瞬间。
  V4 改为引用 **restore_probe.json**（verify_ema_restore_instant.py 直接调用
  训练仓真实 auto_resume_job，在首次参数更新前逐张量比对 ckpt["ema"]），
  并要求 **restore_probe_bug.json** 证明该判据能检出「无条件 decay=0」的错误
  版本；两者缺一即失败。ckpt_40 滞后度降级为 INFO。
  其余判定沿用 V3：ckpt_20 的 model/ema/optimizer 一致性、恢复日志、
  步号/LR、B2.exit 真实退出码、ckpt_40 到达。
采样/RNG 不恢复属上游行为，仍记录为非判定边界，不得宣称完全等价续训。

用法：python compare_resume_ckpts.py <workdir>
"""
import json
import re
import sys
import pathlib

import torch


def flat(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            yield from flat(v, key)
        elif torch.is_tensor(v):
            yield key, v
        else:
            yield key, None


def main():
    work = pathlib.Path(sys.argv[1])
    ok = True

    def ckpt(dirn, step):
        return torch.load(work / dirn / f"ckpt_{step:016d}.pt", map_location="cpu")

    a20, b20 = ckpt("ckpt_A", 20), ckpt("ckpt_B", 20)
    for key in ("fwdbwd_pass_step", "param_update_step"):
        same = a20[key] == b20[key]
        print(f"{'PASS' if same else 'FAIL'} ckpt_20 {key}: A={a20[key]} B={b20[key]}")
        ok &= same
    for name in ("model", "ema"):
        sa, sb = a20[name], b20[name]
        if set(sa.keys()) != set(sb.keys()):
            print(f"FAIL ckpt_20 {name}: key 集合不同")
            ok = False
            continue
        worst = max(((sa[k].float() - sb[k].float()).abs().max().item(), k) for k in sa)
        good = worst[0] <= 2e-4
        print(f"{'PASS' if good else 'FAIL'} ckpt_20 {name}: {len(sa)} 张量, "
              f"max|diff|={worst[0]:.3e} ({worst[1]})")
        ok &= good

    oa = dict(flat(a20["optimizer"]))
    ob = dict(flat(b20["optimizer"]))
    if set(oa) != set(ob):
        print("FAIL ckpt_20 optimizer: key 集合不同")
        ok = False
    else:
        worst = (0.0, "")
        for k in oa:
            x, y = oa[k], ob[k]
            if x is None or y is None:
                continue
            d = (x.float() - y.float()).abs().max().item()
            if d > worst[0]:
                worst = (d, k)
        good = worst[0] <= 2e-4
        print(f"{'PASS' if good else 'FAIL'} ckpt_20 optimizer: {len(oa)} 项, "
              f"max|diff|={worst[0]:.3e} ({worst[1]})")
        ok &= good

    logA = (work / "A.log").read_text(encoding="utf-8", errors="replace")
    logB = (work / "B2.log").read_text(encoding="utf-8", errors="replace")
    for pat, desc in [(r"Resumed optimizer and lr_scheduler", "optimizer/scheduler 恢复"),
                      (r"Resumed EMA", "EMA 恢复"),
                      # P1-1：resume 后必须跳过 model→EMA 的 decay=0 同步
                      (r"resumed: keep EMA restored", "恢复后保留 EMA（未被覆盖）")]:
        hit = re.search(pat, logB) is not None
        print(f"{'PASS' if hit else 'FAIL'} B2 日志含 {desc}")
        ok &= hit

    steps_b = [int(m) for m in re.findall(r"Forwad step:\s+(\d+)", logB)]
    first = steps_b[0] if steps_b else None
    good = first is not None and first > 20
    print(f"{'PASS' if good else 'FAIL'} B2 首个打印步号={first}（应 >20）")
    ok &= good

    def lr_at(log, step):
        # tqdm 换行把 "| LR:" 折到下一行，允许跨至多 300 字符匹配
        m = re.search(rf"Forwad step:\s+{step}\b[\s\S]{{0,300}}?\| LR: ([0-9.e-]+)", log)
        return float(m.group(1)) if m else None

    la, lb = lr_at(logA, 21), lr_at(logB, 21)
    good = la is not None and lb is not None and abs(la - lb) < 1e-12
    print(f"{'PASS' if good else 'FAIL'} step21 LR: A={la} B={lb}（scheduler 状态恢复）")
    ok &= good

    # P1-4：正常完成以子进程真实退出码判定（wrapper 写 B2.exit）。
    # ckpt_40 落盘只是辅助；EXIT=0 与文件存在不能互相替代。
    exitf = work / "B2.exit"
    if exitf.exists():
        try:
            rc_val = int(exitf.read_text().strip())
        except ValueError:
            rc_val = None
        good = rc_val == 0
        print(f"{'PASS' if good else 'FAIL'} B2 子进程真实退出码={rc_val}（须 0）")
        ok &= good
    else:
        print("FAIL B2.exit 缺失——无法证明自然退出（ckpt 存在不等价退出码 0）")
        ok = False

    reached = bool(steps_b) and max(steps_b) == 40
    print(f"{'PASS' if reached else 'FAIL'} B2 训练到 step40"
          f"（max_step={max(steps_b) if steps_b else None}）")
    ok &= reached

    # P1-1 核心：恢复**瞬间** EMA 是否被覆盖，由 verify_ema_restore_instant.py
    # 的直接探针判定（调用真实 auto_resume_job，逐张量比对 ckpt["ema"]）。
    #
    # V4 变更原因（2026-12-02 再审 W1）：V3 只看 ckpt_40 的 lag(EMA,model)>1e-6
    # 没有判别力——覆盖后模型继续更新，EMA 会重新落后；审查 CPU 反例 20 步后
    # 滞后度 0.0618 仍过阈。事后产物无法证明恢复瞬间的状态，故降级为 INFO。
    probe_f = work / "restore_probe.json"
    bug_f = work / "restore_probe_bug.json"
    if not probe_f.exists():
        print("FAIL restore_probe.json 缺失——恢复瞬间 EMA 未被直接核验"
              "（不得用 ckpt_40 滞后度代替）")
        ok = False
    else:
        pr = json.loads(probe_f.read_text(encoding="utf-8"))
        good = bool(pr.get("passed")) and bool(pr.get("checks", {}).get("ema_matches_ckpt"))
        print(f"{'PASS' if good else 'FAIL'} 恢复瞬间 EMA == ckpt['ema']"
              f"（max|diff|={pr.get('ema_vs_ckpt_max_abs_diff'):.3e}）")
        ok &= good
        good = bool(pr.get("checks", {}).get("ema_differs_from_model"))
        print(f"{'PASS' if good else 'FAIL'} 恢复后 EMA != model"
              f"（max|diff|={pr.get('ema_vs_model_max_abs_diff'):.3e}，覆盖则塌缩为 0）")
        ok &= good
    # 错误版本必失败：同一探针 --simulate-bug 重现旧实现的无条件 decay=0，
    # 必须被检出，否则说明判据恒真、不能放行。
    if not bug_f.exists():
        print("FAIL restore_probe_bug.json 缺失——未证明判据能检出错误版本")
        ok = False
    else:
        bp = json.loads(bug_f.read_text(encoding="utf-8"))
        good = bool(bp.get("bug_detected"))
        print(f"{'PASS' if good else 'FAIL'} 错误版本（无条件 decay=0）被检出"
              f"（bug_ema_vs_model={bp.get('bug_ema_vs_model_max_abs_diff')}）")
        ok &= good

    try:
        a40, b40 = ckpt("ckpt_A", 40), ckpt("ckpt_B", 40)

        def lag(ck):
            m, e = ck["model"], ck["ema"]
            num = den = 0.0
            for k in m:
                num += (m[k].float() - e[k].float()).abs().max().item()
                den += m[k].float().abs().max().item()
            return num / max(den, 1e-12)

        la40, lb40 = lag(a40), lag(b40)
        print(f"INFO ckpt_40 EMA 滞后度 A={la40:.3e} B={lb40:.3e}"
              "（仅参考：覆盖后也会重新变大，不作判据）")
        # 轨迹级参考（非判定）：model 差值仅 INFO
        d = max((a40["model"][k].float() - b40["model"][k].float()).abs().max().item()
                for k in a40["model"])
        print(f"INFO ckpt_40 model max|diff|={d:.3e}（采样序列不同属预期，非判定）")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL ckpt_40 读取/比较异常: {e}")
        ok = False

    print("== 断点恢复等价性（V4 含恢复瞬间 EMA 探针）: 通过 ==" if ok
          else "== 断点恢复等价性: 失败 ==")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

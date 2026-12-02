# -*- coding: utf-8 -*-
"""compare_resume_ckpts.py —— 断点恢复等价性比对（stage1b_resume_equiv.sh 的判定段）。

V3（2026-12-02 再审 P1-1/P1-4 修复）：
  1. 判定段从「只比恢复前 ckpt_20」扩展到**恢复后**：B2 日志必须出现
     "resumed: keep EMA restored"（EMA 同步被条件化跳过），且 ckpt_40 的
     EMA 滞后度 >0（若恢复后被 decay=0 覆盖，EMA@40≈model@40，滞后度塌缩）；
  2. B2 正常完成以**子进程真实退出码**（B2.exit 由 wrapper 写入）判定，
     ckpt_40 文件存在只作辅助信息，不再等价于退出码 0；
  3. ckpt_20 的 model/ema/optimizer 一致性、步号/LR 恢复判定不变。
采样/RNG 不恢复属上游行为，仍记录为非判定边界，不得宣称完全等价续训。

用法：python compare_resume_ckpts.py <workdir>
"""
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

    # P1-1 核心新增：恢复后 EMA 未被覆盖的直接证据（ckpt_20 层面看不出，
    # 覆盖发生在 ckpt_20 保存之后的 resume 加载点）。判据 = EMA 滞后度
    # ‖ema-model‖/‖model‖：连续组 A 的 EMA 持续滞后 model（decay 0.999）；
    # 若 B 恢复时 EMA 被 decay=0 同步覆盖成 model，之后仅 20 步更新，
    # 滞后度会塌缩到与 A 明显不同的量级（审用 CPU 实证：覆盖使 7→3 即完全相等）。
    # 判定容差按「数量级」设，不做逐 bit——采样序列不同本就发散。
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
        print(f"INFO ckpt_40 EMA 滞后度 A={la40:.3e} B={lb40:.3e}")
        good = lb40 > 1e-6
        print(f"{'PASS' if good else 'FAIL'} B ckpt_40 EMA 未被 model 覆盖"
              f"（滞后度 {lb40:.3e} 应显著 >0；覆盖则塌缩至 <1e-6）")
        ok &= good
        # 轨迹级参考（非判定）：model 差值仅 INFO
        d = max((a40["model"][k].float() - b40["model"][k].float()).abs().max().item()
                for k in a40["model"])
        print(f"INFO ckpt_40 model max|diff|={d:.3e}（采样序列不同属预期，非判定）")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL ckpt_40 EMA 滞后度核验异常: {e}")
        ok = False

    print("== 断点恢复等价性（V3 含恢复后 EMA 判定）: 通过 ==" if ok
          else "== 断点恢复等价性: 失败 ==")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

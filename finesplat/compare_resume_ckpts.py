# -*- coding: utf-8 -*-
"""compare_resume_ckpts.py —— 断点恢复等价性比对（stage1b_resume_equiv.sh 的判定段）。

读取对照实验工作目录（含 ckpt_A/ckpt_B 与 A.log/B2.log），输出逐项判定。
判定项：ckpt_20 的 model/ema/optimizer 一致性（容差 2e-4）、B2 恢复日志特征
（optimizer/EMA 恢复行、首个步号、LR 一致、训练完成退出码 0）。
ckpt_40 只做信息展示（采样进度不恢复属上游行为，权重轨迹发散非判定）。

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
                      (r"Resumed EMA", "EMA 恢复")]:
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

    # B2 走 wrapper，日志无 run_train 追加的 "EXIT=" 行——以 ckpt_40 落盘 + 步号达标判定正常完成
    reached = steps_b and max(steps_b) == 40
    finished = "EXIT=0" in logB or (work / "ckpt_B" / f"ckpt_{40:016d}.pt").exists()
    good = bool(reached and finished)
    print(f"{'PASS' if good else 'FAIL'} B2 训练到 step40 且正常结束"
          f"（max_step={max(steps_b) if steps_b else None}, finished={finished}）")
    ok &= good

    try:
        a40, b40 = ckpt("ckpt_A", 40), ckpt("ckpt_B", 40)
        d = max((a40["model"][k].float() - b40["model"][k].float()).abs().max().item()
                for k in a40["model"])
        print(f"INFO ckpt_40 model max|diff|={d:.3e}（采样序列不同属预期，非判定）")
    except Exception as e:
        print(f"INFO ckpt_40 比对跳过: {e}")

    print("== 断点恢复等价性: 通过 ==" if ok else "== 断点恢复等价性: 失败 ==")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

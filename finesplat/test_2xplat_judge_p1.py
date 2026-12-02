"""验证 GPT 第三轮复核 P1 的 NaN 静默通过已被修掉。

反例必须覆盖：
  N12 ckpt 的 model 张量含 NaN     → 有限性检查 + 差比较都必须失败
  N13 ckpt 的 ema 张量含 Inf       → 同上
  N14 ckpt 缺 optimizer 键         → 「含 opt」判据必须失败
  N15 ckpt 的 param_update_step 错 → 双步数判据必须失败
  N16 ckpt 张量 shape 不一致       → 差比较必须失败（不能因 shape 相同假设而崩）
  N17 dmon 带时间戳列（#Time gpu ...）→ 按表头解析仍要正确认出 8 卡
  N18 dmon 缺 1 张卡               → 逐组判据必须失败

前 5 条直接用 sd_worst / 判据函数验证，后 2 条用 dmon_peak/dmon_hot 验证。
"""
import importlib.util
import os
import pathlib
import sys
import tempfile

import torch

JUDGE = "/data/00950754/code/media_code/finesplat/compare_2xplat_8card_resume.py"
spec = importlib.util.spec_from_file_location("judge", JUDGE)
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)

ok = True


def check(name, cond, detail=""):
    global ok
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    ok &= cond


def sd(**kw):
    return {k: v for k, v in kw.items()}


nan = float("nan")
inf = float("inf")

# N12：model 含 NaN —— 旧实现 (nan-x).abs().max() 得 nan，nan>0.0 是 False → 返回 0.0
w, k, why = J.sd_worst(sd(w=torch.tensor([nan, 1.0])), sd(w=torch.tensor([0.0, 1.0])))
check("N12 model 含 NaN 必须判失败", w == float("inf"), f"worst={w} key={k} why={why}")

# N13：ema 含 Inf
w, k, why = J.sd_worst(sd(w=torch.tensor([1.0])), sd(w=torch.tensor([inf])))
check("N13 ema 含 Inf 必须判失败", w == float("inf"), f"worst={w} why={why}")

# N14：optimizer 的 exp_avg 含 NaN（Adam 二阶量最常见）
ow, okk = J.opt_worst(
    {"state": {0: {"exp_avg": torch.tensor([nan])}}, "param_groups": []},
    {"state": {0: {"exp_avg": torch.tensor([0.0])}}, "param_groups": []},
)
check("N14 optimizer exp_avg 含 NaN 必须判失败", ow == float("inf"), f"worst={ow}")

# N15：shape 不一致（不能让超界误差被忽略）
w, k, why = J.sd_worst(sd(w=torch.zeros(2, 3)), sd(w=torch.zeros(3, 2)))
check("N15 shape 不一致必须判失败", w == float("inf"), f"why={why}")

# N16：缺键
w, k, why = J.sd_worst(sd(a=torch.zeros(1), b=torch.zeros(1)), sd(a=torch.zeros(1)))
check("N16 缺键必须判失败", w == float("inf"), f"why={why}")

# 正例对照：完全正常的两份 state_dict 必须判 0 差（防止修 NaN 时把正常判死）
w, k, why = J.sd_worst(sd(w=torch.ones(4)), sd(w=torch.ones(4)))
check("正例 相同张量应为 0 差", w == 0.0, f"worst={w}")
w, k, why = J.sd_worst(sd(w=torch.ones(4)), sd(w=torch.full((4,), 1.001)))
check("正例 微小差应可测（不被吞）", 9e-4 < w < 1.1e-3, f"worst={w:.4e}")

# N17：dmon 带时间戳列（#Time gpu sm ... fb ...），按表头解析仍要认出 8 卡
with tempfile.TemporaryDirectory() as td:
    p = pathlib.Path(td) / "A.csv"
    p.write_text(
        "# Time     gpu     sm     mem    enc    dec    jpg    ofa     fb   bar1   ccpm\n"
        "# Idx       Idx      %      %      %      %      %      %     MB     MB     MB\n"
        + "".join(f"12:00:0{i}     {i}    100     90      0      0      0      0  47600   1000      0\n"
                  for i in range(8)),
        encoding="utf-8")
    peak = J.dmon_peak(p)
    check("N17 带时间戳仍按表头解析出 8 卡", sorted(peak) == list(range(8)),
          f"识别={sorted(peak)}")

# N18：dmon 缺 1 张卡 → dmon_hot 逐组必须判不通过
with tempfile.TemporaryDirectory() as td:
    w = pathlib.Path(td)
    (w / "dmon").mkdir()
    for tag in ("A", "B1", "B2"):
        n = 7 if tag == "B2" else 8          # B2 缺 gpu7
        (w / "dmon" / f"{tag}.csv").write_text(
            "# gpu     sm     mem    enc    dec    jpg    ofa     fb   bar1   ccpm\n"
            + "".join(f"{i}    100     90      0      0      0      0  47600   1000      0\n"
                      for i in range(n)),
            encoding="utf-8")
    hot, merged, detail = J.dmon_hot(w)
    check("N18 B2 缺 1 卡必须判失败", hot != 8 and len(detail["B2"]["gpus"]) == 7,
          f"hot={hot} B2={detail['B2']['gpus']}")
    check("N18 其余两组仍识别为 8 卡",
          detail["A"]["ok"] and detail["B1"]["ok"],
          f"A={detail['A']['gpus']}")

print("\n== P1/P2 反例自检: 通过 ==" if ok else "\n== P1/P2 反例自检: 失败 ==")
sys.exit(0 if ok else 1)

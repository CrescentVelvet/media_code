# -*- coding: utf-8 -*-
"""test_mvp_pt_to_p8_op0.py —— 验证 9 号转换脚本的切片位置（不需 GPU、不需 mvp.pt）。

## 为什么要单独测这个

转换错的**代价极高且不报错**：只要输出形状是 (1472, C)，`load_state_dict` 就通过，
训练照跑，只是每个像素的高斯用了错位数据。**没有任何运行时信号会提示。**
所以必须用「值可预测」的合成权重，把每一行的来源钉死。

## 合成权重的构造

令 `W[r, c] = r * ROWCODE + c`。这样任意一行的**行号**都能从值反解出来
（`r = value // ROWCODE`），于是可以断言「输出的第 j 行确实来自源的第 r 行」，
而不是只看形状对不对。

## 对照的三种错法（都应当被判出来）

| 错法 | 现象 | 本测试的判据 |
|---|---|---|
| `W[:1472]` 直接截断 | 形状正确、内容错位 | 与正确结果不相同 |
| 组内取 `[9:32]`（取后 23 行） | 丢的是 xyz 前几维 | 前缀不一致 |
| 组内取 `[22:31]` 却当成 23 维 | 维度数不符 | 形状/断言失败 |

用法（WSL，任一含 torch 的 env）：
    ~/miniconda3/envs/mvp/bin/python finesplat/test_mvp_pt_to_p8_op0.py
退出码 0 = 全部通过。
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mvp_pt_to_p8_op0 import (  # noqa: E402
    COLOR_DIM,
    DST_D,
    DST_OPACITY_DIM,
    HEAD_KEY,
    PATCH_SIDE,
    PREFIX,
    SRC_D,
    SRC_OPACITY_DIM,
    alpha_stats,
    convert_head,
    build_payload,
    decompose_rows,
    spot_check,
)

FAILS = []


def check(cond, msg):
    if cond:
        print(f"  ✅ {msg}")
    else:
        print(f"  ❌ {msg}")
        FAILS.append(msg)


ROWCODE = 2048   # 行编码步长（= 列数上限），保证 r*ROWCODE+c 在 float32 里精确可解


def synth(gpp=PATCH_SIDE ** 2, d=SRC_D, c=1024):
    """值可反解行号的合成权重：W[r,c] = r*ROWCODE + c。

    ⚠️ 编码步长必须 <= 1024 且 `max_value = (rows-1)*ROWCODE + c < 2**24`，
    否则 float32 无法精确表示整数，行号反解会错位（1984 行 × 10000 会超）。
    """
    assert (gpp * d - 1) * ROWCODE + c < 2 ** 24, "编码超出 float32 精确整数范围"
    r = torch.arange(gpp * d, dtype=torch.float64).unsqueeze(1)
    cols = torch.arange(c, dtype=torch.float64).unsqueeze(0)
    return (r * ROWCODE + cols).float()


def test_constants():
    print("\n[1] 常量与 1984/1472 的算术")
    check(SRC_D == 31, f"源头每高斯 {SRC_D} 维 = 3+12+3+4+9")
    check(DST_D == 23, f"目标每高斯 {DST_D} 维 = 3+12+3+4+1")
    check(PREFIX == 22, f"前缀 {PREFIX} 维 = xyz+颜色+scale+rot")
    check(PATCH_SIDE ** 2 * SRC_D == 1984, "8²×31 = 1984（mvp.pt 实测头行数）")
    check(PATCH_SIDE ** 2 * DST_D == 1472, "8²×23 = 1472（目标头行数）")
    check(SRC_OPACITY_DIM == 9 and DST_OPACITY_DIM == 1, "opacity 9 → 1")


def test_decompose():
    print("\n[2] decompose_rows 反推（含反例）")
    check(decompose_rows(1984) == (8, 9), "1984 → (patch_side=8, opacity_dim=9)")
    check(decompose_rows(1472) == (8, 1), "1472 → (8, 1)")
    # 1-a 是 224 行 = 16 高斯 × 14 通道（SH0 的 color_dim=3），不是 SH1
    check(decompose_rows(224, color_dim=3) == (4, 1),
          "224 行 + color_dim=3 → (4, 1)（1-a 的 patch4/SH0）")
    check(decompose_rows(92) == (2, 1), "92 → (2, 1)（1-b 的 gpp4/opd1）")
    # ⚠️ 用默认 color_dim=12 去解释 224 应当推不出：这正是「不能乱猜」的证明
    side, opd = decompose_rows(224)
    check(side is None, f"224 行 + color_dim=12 推不出（得 {side},{opd}）→ 默认值不会误判")
    # 反例：随便一个不能整开方的行数必须返回 (None, None)，不能乱猜
    side, opd = decompose_rows(1985)
    check(side is None and opd is None, f"1985 推不出组合（得到 {side},{opd}）")
    side, opd = decompose_rows(31 * 10)   # 10 不是完全平方
    check(side is None, f"31×10 推不出 patch_side（10 非平方数，得到 {side}）")


def test_slice_positions():
    """核心：逐像素核对输出行 ↔ 源行的对应关系。"""
    print("\n[3] 切片位置（逐行核对来源行号）")
    W = synth()
    out = convert_head(W, verbose=False)
    gpp = PATCH_SIDE ** 2
    check(tuple(out.shape) == (gpp * DST_D, W.shape[1]),
          f"形状 {tuple(out.shape)} == ({gpp * DST_D}, {W.shape[1]})")

    s3 = W.reshape(gpp, SRC_D, -1)
    d3 = out.reshape(gpp, DST_D, -1)

    # 3a 前缀 22 维逐像素逐元素相同
    check(bool(torch.equal(s3[:, :PREFIX], d3[:, :PREFIX])),
          "全部 64 个像素的前 22 维与源逐元素相同")

    # 3b opacity DC：新第 22 行 == 源第 22 行
    check(bool(torch.equal(s3[:, PREFIX], d3[:, PREFIX])),
          "全部 64 个像素的新第 22 行 == 源第 22 行（DC 在组内 offset 22）")

    # 3c 用行号反解验证：输出第 j 行来自源第 r 行，r 必须等于 (j//23)*31 + (j%23)
    bad = []
    for j in (0, 1, 21, 22, 23, 24, 45, 46, 1000, out.shape[0] - 1):
        want_r = (j // DST_D) * SRC_D + (j % DST_D)
        got_r = int(out[j, 0].item()) // ROWCODE
        if got_r != want_r:
            bad.append((j, got_r, want_r))
    check(not bad, f"抽样行号映射正确（j → (j//23)*31 + j%23）；异常 {bad[:3]}")

    # 3d 反例一：直接截断 W[:1472] 必须与正确结果不同
    naive = W[:gpp * DST_D]
    check(not torch.equal(naive, out),
          "反例 W[:1472]（直接截断）≠ 正确结果 —— 说明本脚本没走截断路径")
    # 具体差在哪：第 p 个像素开始就不对了（p=1 起，naive 取的是第 23 行原文）
    check(int(naive[DST_D, 0].item()) // ROWCODE == DST_D,
          f"截断法第 {DST_D} 行来自源第 {DST_D} 行（应为第 {SRC_D} 行）→ 已错位")

    # 3e 反例二：组内取后 23 行 [8:31] 会丢 xyz 前 8 维
    wrong = W.reshape(gpp, SRC_D, -1)[:, SRC_D - DST_D:, :].reshape(-1, W.shape[1])
    check(not torch.equal(wrong[:, :3], out[:, :3]),
          "反例组内取 [8:31] 的前 3 维（xyz）与正确结果不同 —— 能区分")

    # 3f 反例三：误把第 23 行（第一个高阶系数）当 DC
    wrong_dc = W.reshape(gpp, SRC_D, -1)[:, PREFIX + 1, :]
    check(not torch.equal(wrong_dc, out.reshape(gpp, DST_D, -1)[:, PREFIX]),
          "反例取 offset 23 当 DC 与正确结果不同 —— 能区分")


def test_spot_check():
    print("\n[4] spot_check 自证结果")
    W = synth()
    out = convert_head(W, verbose=False)
    sc = spot_check(W, out, n_probe=6)
    check(sc["prefix_identical_all"] is True, "spot_check: 前缀全量一致")
    check(all(sc["prefix_identical_probes"]), "spot_check: 抽检点前缀一致")
    check(all(sc["dc_identical_probes"]), "spot_check: 抽检点 DC 一致")
    check(sc["gpp"] == 64, f"spot_check 报 gpp={sc['gpp']}")
    # 丢掉的能量：合成权重里各列量级相近，DC 只占 1/9 左右 → 应 >0.5
    check((sc["dropped_frac_of_opacity"] or 0) > 0.5,
          f"丢弃高阶占 opacity L1 的 "
          f"{(sc['dropped_frac_of_opacity'] or 0) * 100:.1f}%（>50% 合理）")


def test_identical_across_pixels():
    """同一像素的 31 维必须真的被当成一个整体：构造像素内可区分的权重再验一次。"""
    print("\n[5] 像素内区分（防止把「维度」和「像素」两个轴搞混）")
    gpp, c = 4, 3
    # W[p*31 + i, col] = p*100 + i  → 值直接编出 (像素, 组内偏移)
    rows = torch.arange(gpp * SRC_D, dtype=torch.float32).unsqueeze(1)
    cols = torch.arange(c, dtype=torch.float32).unsqueeze(0) * 0  # 列无关
    W = (rows * 100 + cols)
    # 上面 rows 是连续行号，改写成 (p,i) 编码
    W = torch.empty(gpp * SRC_D, c)
    for p in range(gpp):
        for i in range(SRC_D):
            W[p * SRC_D + i, :] = p * 100 + i
    out = convert_head(W, verbose=False)
    bad = []
    for p in range(gpp):
        for i in range(DST_D):
            got = float(out[p * DST_D + i, 0])
            want = p * 100 + i
            if abs(got - want) > 1e-6:
                bad.append((p, i, got, want))
    check(not bad, f"4 个像素 × 23 维全部按 (像素, 偏移) 对齐；异常 {bad[:3]}")


def test_alpha_stats():
    print("\n[6] alpha_stats（bias 加在 DC 上，不是 sigmoid 前）")
    import math
    gpp = 2
    # DC 全 0 → α 应等于 sigmoid(0.2820948 * -2.0)
    W = torch.zeros(gpp * DST_D, 4)
    st = alpha_stats(W, opacity_bias=-2.0)
    want = 1.0 / (1.0 + math.exp(-0.28209479177387814 * -2.0))
    check(abs(st["alpha_mean"] - want) < 1e-6,
          f"DC=0 时 α={st['alpha_mean']:.6f} ≈ sigmoid(0.2821×-2)={want:.6f}")
    check(abs(st["alpha_mean"] - 0.363) < 0.01, "α≈0.363（不是 sigmoid(-2)=0.119）")
    naive = 1.0 / (1.0 + math.exp(2.0))
    check(abs(st["alpha_mean"] - naive) > 0.2,
          f"与错误算法 sigmoid(-2)={naive:.4f} 相差 >0.2（初稿曾算错 3 倍）")

    # DC 取很大 → 应趋近 1；很小 → 趋近 0
    W2 = torch.zeros(gpp * DST_D, 4)
    W2.reshape(gpp, DST_D, -1)[:, PREFIX, :] = 50.0
    check(alpha_stats(W2)["alpha_mean"] > 0.99, "DC=50 → α→1")
    W3 = torch.zeros(gpp * DST_D, 4)
    W3.reshape(gpp, DST_D, -1)[:, PREFIX, :] = -50.0
    check(alpha_stats(W3)["alpha_mean"] < 0.01, "DC=-50 → α→0")


def test_roundtrip_guard():
    """已是 opacity_degree=0 的权重再转必须被拒（防止把 1-b 的 92 行当 1984 转）。"""
    print("\n[7] 误用防护")
    W = synth(gpp=4, d=DST_D, c=8)   # 4 × 23
    gpp, opd = decompose_rows(int(W.shape[0]))
    check(opd == DST_OPACITY_DIM,
          f"92 行反推出 opacity_dim={opd}（=1，已无需转换）")
    # convert_head 对它必须抛错（维度不符）
    try:
        convert_head(W, verbose=False)
        check(False, "convert_head 应对已是 23 维的权重抛 ValueError")
    except ValueError as e:
        check("整除" in str(e) and "SH2" in str(e),
              f"convert_head 正确拒绝并说明原因（{type(e).__name__}: {e}）")


def test_build_payload():
    """落盘 payload 的容器组装。**这条用例是为了锁死一个真跑才暴露的 bug**。

    `mvp.pt` 顶层实测只有 `ema`（`list(ck) == ['ema']`），旧实现写
    `payload = {"model": new["model"], ...}` 会直接 KeyError。单测当时只覆盖
    转换逻辑、没覆盖写盘分支，所以本地 35 项全绿却在服务器上炸了。
    """
    print("\n[8] build_payload 容器组装（含只有 ema 的真实情形）")
    t = torch.zeros(4, 4)

    # 1) 只有 ema —— 这是 mvp.pt 的真实形状，必须能写出 model+ema
    p, copied = build_payload({"ema": {"w": t}})
    check(copied is True, "只有 ema 时 ema_copied_to_model=True（要留痕）")
    check(sorted(p) == ["ema", "model"], f"产出键为 model+ema（得到 {sorted(p)}）")

    # 2) 只有 model —— 反向也要能过，ema 由 model 复制
    p, copied = build_payload({"model": {"w": t}})
    check(copied is False, "只有 model 时 copied=False")
    check(sorted(p) == ["ema", "model"], f"产出键为 model+ema（得到 {sorted(p)}）")

    # 3) 两者都有 —— 不得互相覆盖，且不是复制
    a, b = torch.zeros(2, 2), torch.ones(2, 2)
    p, copied = build_payload({"model": {"w": a}, "ema": {"w": b}})
    check(copied is False, "model/ema 都有时 copied=False")
    check(p["model"]["w"] is a and p["ema"]["w"] is b,
          "model 与 ema 各自保持独立，未被对方覆盖（写错会用 EMA 污染训练起点）")

    # 4) 空 / 未知键 —— 必须报错而不是写出空壳
    for bad, why in ({}, "空 dict"), ({"foo": {}}, "未知键"):
        try:
            build_payload(bad)
            check(False, f"build_payload 应拒绝 {why}")
        except ValueError:
            check(True, f"build_payload 拒绝 {why}")


def main() -> int:
    print("=" * 74)
    print("mvp_pt_to_p8_op0 转换逻辑单测（合成权重，不需 GPU / mvp.pt）")
    print("=" * 74)
    test_constants()
    test_decompose()
    test_slice_positions()
    test_spot_check()
    test_identical_across_pixels()
    test_alpha_stats()
    test_roundtrip_guard()
    test_build_payload()
    print("\n" + "=" * 74)
    if FAILS:
        print(f"❌ {len(FAILS)} 项失败：")
        for f in FAILS:
            print(f"   - {f}")
        return 1
    print("✅ 全部通过")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())

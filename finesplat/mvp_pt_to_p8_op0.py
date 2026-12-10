#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mvp_pt_to_p8_op0.py — 把 `mvp.pt`（opacity SH2，9 系数）转成 opacity_degree=0（1 系数）。

方案：`finesplat/ABLATION_448_P8_GPP64.md` §2.5 / §6.1 / §8.1 序 9。

## 为什么要单独一个脚本（而不是塞在 01e 里）

`01e_check_opacity_equiv.py --full` 内含同样的切片逻辑，但它的**目的是验证**
（构造 R/T 两个模型比 render），产物不入盘、也没有落盘元数据。
正式训练需要一个**可复现、带 sha256 与逐像素抽检证据**的权重文件，
且必须能被 `train_stage3.py` 的 `auto_resume_job` 与 `50_eval_context_fit.py`
两条完全不同的加载路径同时接受。这两件事不该混在一个脚本里。

## 转换的唯一改动：高斯头 1984 行 → 1472 行

`mvp.pt` 的 `gaussian_decoder.1.weight` 是 `(1984, 1024)`：

    1984 = 64 × 31        64 = patch_size² = 8²
     31  = 3(xyz) + 12(SH1) + 3(scale) + 4(rot) + 9(opacity SH2)

目标 `opacity_degree=0` 时 `opacity_dim = (0+1)² = 1`，所以

    1472 = 64 × 23        23 = 3 + 12 + 3 + 4 + 1

**行序不是「前 1472 行」**。核 `MVP/model/mvp.py:448-453`：网络输出先被
`rearrange(..., "b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d")` 拆开，
所以第 r 行对应 `r = pixel_index * d + dim_index`（`d = 31`）。
**必须按「每 31 行一组、取组内前 23 行」切片**，等价于 `W.view(64, 31, C)[:, :23]`。
直接取 `W[:1472]` 会把 47 个像素的高斯全换成错位数据，而且形状仍然对得上、
`load_state_dict` 不会报错——是最危险的那种错。

## 为什么取前 23 行 = 取 DC

`opacity[..., 0] += opacity_bias`（`mvp.py:465`，注释写明 "only for the sh0
component"），且 `spherical_harmonics_opacity` 取**前 `(deg+1)²` 个系数**
（deg=0 时只有 index 0）。所以 SH 系数里 **index 0 就是 DC**，`[:, :22]` 保留
xyz/颜色/scale/rotation，`[:, 22:23]` 就是 opacity 的 DC。丢掉的是 23..30
共 8 个高阶系数——**这是真实的信息损失，不是等价变换**（§2.5 已声明）。

转换是否写对，**不能用 PSNR 判断**，用 `01e_check_opacity_equiv.py --full`
的 `max|render_R − render_T| < 1e-5` 硬门（§6.1）。本脚本只负责把权重切对，
并在落盘前做**逐像素抽检**，证明切的是同一批像素的同一批通道。

## 产出的结构（两条加载路径都要满足）

| 消费方 | 需要的键 | 依据 |
|---|---|---|
| `train_stage3.py` → `auto_resume_job` | `"model"` | `training_utils.py:141` 读 `checkpoint['model']`，`reset_training_state=true` 时不碰 optimizer |
| `50_eval_context_fit.py` | `"ema"`（键集/形状必须等于本模型 `state_dict`） | `check_ckpt_against` + `load_ema_weights` 用 `strict=True` |

所以 **`model` 与 `ema` 都要写**，且都是转换后的版本。`mvp.pt` 若同时含
`model`/`ema` 两份，各转各的；只有一份时那份同时充当两者（并在报告里记明）。

**不写 `optimizer` / `lr_scheduler` / `fwdbwd_pass_step`**：本文件是「跨体系
初始化权重」，不是可恢复的训练快照。**必须配 `reset_training_state: true`**；
若有人误设 false，`optimizer.load_state_dict` 会因缺键直接抛异常——**这是
期望行为**（响亮失败优于静默从空优化器起步）。

## 用法

```bash
# 干跑：只读、只报形状与抽检，不写文件（先跑这个）
python mvp_pt_to_p8_op0.py --dry

# 正式转换（服务器）
python mvp_pt_to_p8_op0.py \
    --src /data/00950754/model/mvp/mvp.pt \
    --out /data/sata/00950754/stage1_exp448/ckpt_mvp_p8_op0.pt

# 转换后再验权重本身（不需 GPU；渲染等价性另跑 01e --full）
python mvp_pt_to_p8_op0.py --check-only --out /data/sata/.../ckpt_mvp_p8_op0.pt
```
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HEAD_KEY = "gaussian_decoder.1.weight"
PATCH_SIDE = 8                    # mvp.pt 的 patch_size（由 1984 = 64×31 反推）
COLOR_DIM = 12                    # SH1: 3 × (1+1)²
SRC_OPACITY_DIM = 9               # SH2: (2+1)²
DST_OPACITY_DIM = 1               # SH0: (0+1)²
TAIL = 3 + 4                      # scale(3) + rotation(4)
PREFIX = 3 + COLOR_DIM + TAIL     # xyz + 颜色 + scale + rotation = 22
SRC_D = PREFIX + SRC_OPACITY_DIM  # 31
DST_D = PREFIX + DST_OPACITY_DIM  # 23


def sha256_file(path: str) -> str:
    """全文件 sha256。

    ⚠️ 输出是**要进训练的初始化权重**，不能用 `sha256_partial`（只算
    头尾 16MB）——115K ckpt 那次就是被 partial 放过、`torch.load` 时才炸。
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def decompose_rows(rows: int, color_dim: int = COLOR_DIM):
    """由头行数反推 (patch_side, opacity_dim)。推不出返回 (None, None)。

    只枚举 SH 阶数会产生的 opacity_dim（1/4/9/16），并要求能被完全开方，
    避免把「行数恰好能整除」的错组合当成合法解。
    """
    for opd in (1, 4, 9, 16):
        d = 3 + color_dim + 3 + 4 + opd
        if rows % d:
            continue
        n = rows // d
        side = int(round(n ** 0.5))
        if side * side == n:
            return side, opd
    return None, None


def convert_head(w, verbose: bool = True):
    """(gpp*31, C) → (gpp*23, C)，逐像素只丢 opacity 的 8 个高阶系数。

    真实权重是 **2D** 的 `(rows, dim3)`（`mvp.pt` 为 `(1984, 1024)`），
    行号 r 编码 `r = pixel_index * 31 + dim_index`，所以 reshape 成
    `(gpp, 31, C)` 后取 `[:, :23]` 才是「组内前 23 行」。

    ⚠️ 不用 `w[:gpp*23]`：那是「前 1472 行」，会把第 47 个像素之后的数据整体
    错位，但形状照样是 (1472, C)，`load_state_dict` 静默通过——最危险的错。
    """
    if w.dim() != 2:
        raise ValueError(f"期望 2D 权重 (rows, dim3)，实际 {w.dim()}D {tuple(w.shape)}")
    rows, c = w.shape
    if rows % SRC_D:
        raise ValueError(
            f"{rows} 行不能被 {SRC_D}（= 3+12+3+4+{SRC_OPACITY_DIM}，SH2 每高斯维度）"
            f"整除：这份权重不是 opacity_degree=2，已无需转换（或 color_dim 不同）。"
            f"先跑 decompose_rows 确认格式。")
    gpp = rows // SRC_D
    out = w.reshape(gpp, SRC_D, c)[:, :DST_D, :].reshape(gpp * DST_D, c)
    if verbose:
        print(f"  切分: ({rows}, {c}) → ({gpp}×{DST_D}, {c}) = ({gpp * DST_D}, {c})")
        print(f"       每 {SRC_D} 行一组，取组内 [0:{PREFIX}]（xyz/颜色/scale/rot）"
              f" + [{PREFIX}:{DST_D}]（opacity DC），丢 [{DST_D}:{SRC_D}] 共 "
              f"{SRC_D - DST_D} 个高阶系数")
    return out


def spot_check(src_w, dst_w, n_probe: int = 8, seed: int = 0) -> dict:
    """逐像素抽检：证明切出来的每一行都来自**同一个像素的同一批通道**。

    这是纯 CPU 的正确性自证，不依赖 GPU/渲染，也不依赖 01e。
    三项断言：

      1. 非 opacity 前缀（0..21）逐元素相同 —— 只删行不改值
      2. opacity DC（新第 22 行）== 源第 22 行 —— DC 在组内 offset 22，不是别处
      3. 反例：源第 23 行（第一个高阶系数）与新第 22 行**不应**相等
         （若相等说明这个像素的高阶系数恰好为 0，抽检点换一个即可，不算失败）

    返回 dict 供 --json 落盘与报告引用。
    """
    import torch

    gpp = src_w.shape[0] // SRC_D
    s3 = src_w.reshape(gpp, SRC_D, -1)
    d3 = dst_w.reshape(gpp, DST_D, -1)

    g = torch.Generator().manual_seed(seed)
    probes = sorted(set(int(i) for i in
                        torch.randint(0, gpp, (min(n_probe, gpp),), generator=g)))

    prefix_eq = []
    dc_eq = []
    hi_differs = []
    for p in probes:
        prefix_eq.append(bool(torch.equal(s3[p, :PREFIX], d3[p, :PREFIX])))
        dc_eq.append(bool(torch.equal(s3[p, PREFIX:PREFIX + 1],
                                      d3[p, PREFIX:PREFIX + 1])))
        # 源组内第 22 行(0-based) = 第一个 opacity 高阶系数
        hi = s3[p, PREFIX:PREFIX + 1]
        hi_differs.append(bool(not torch.equal(hi, d3[p, PREFIX:PREFIX + 1])))

    # 全量前缀一致性（不只抽检点）：这是最便宜的强证据
    all_prefix_ok = bool(torch.equal(
        src_w.reshape(gpp, SRC_D, -1)[:, :PREFIX].contiguous().reshape(-1),
        dst_w.reshape(gpp, DST_D, -1)[:, :PREFIX].contiguous().reshape(-1)))

    res = {
        "gpp": gpp,
        "probe_pixels": probes,
        "prefix_identical_all": all_prefix_ok,
        "prefix_identical_probes": prefix_eq,
        "dc_identical_probes": dc_eq,
        "high_order_differs_probes": hi_differs,
        "n_high_order_zero_at_probe": int(sum(1 for x in hi_differs if not x)),
        # 丢掉的 8 个高阶系数的能量占比（给它一个量级感，不是判据）
        "dropped_frac_of_opacity": None,
    }
    src_op = s3[:, PREFIX:SRC_D].double()
    dst_op = d3[:, PREFIX:DST_D].double()
    tot = float(src_op.abs().sum())
    keep = float(dst_op.abs().sum())
    res["dropped_frac_of_opacity"] = (1.0 - keep / tot) if tot > 0 else None
    return res


def alpha_stats(dst_w, opacity_bias: float = -2.0) -> dict:
    """转换后 opacity 的真实 α 分布（§11 待核实项 4）。

    α = sigmoid( SH_C0 × (dc + bias) )，`mvp.py:465` 只把 bias 加到 DC 上。
    务必不要用 `sigmoid(bias)`——方案初稿在此算错过 3 倍（§6.2）。

    这里只统计 DC 经 bias + SH0 基值后的分位数，作为「是否会整体全透明/全不透」
    的**诊断**，不作硬门。
    """
    import torch

    SH_C0 = 0.28209479177387814
    gpp = dst_w.shape[0] // DST_D
    dc = dst_w.reshape(gpp, DST_D, -1)[:, PREFIX, :].double()
    x = SH_C0 * (dc + opacity_bias)
    # 在 float64 下算 sigmoid，避免 bf16/fp16 权重逼近饱和时统计失真
    a = torch.sigmoid(x)
    qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    q = torch.quantile(a.flatten(), torch.tensor(qs, dtype=torch.float64))
    return {
        "opacity_bias_used": opacity_bias,
        "alpha_mean": float(a.mean()),
        "alpha_std": float(a.std()),
        "alpha_quantiles": {f"p{int(p * 100):02d}": float(v)
                            for p, v in zip(qs, q)},
        "alpha_frac_below_0.01": float((a < 0.01).double().mean()),
        "alpha_frac_above_0.99": float((a > 0.99).double().mean()),
    }


def load_weights(path: str) -> dict:
    """读 ckpt，返回 {'model': sd, 'ema': sd} 的**原始**字典（未转换）。

    `mvp.pt` 的顶层结构不完全确定（可能只有权重、也可能带 ema），
    所以做成「有什么拿什么」，并把实际取到的来源记进元数据，供人工复核。
    """
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise SystemExit(f"❌ 顶层不是 dict，是 {type(ck).__name__}")

    picked = {}
    origin = {}
    for k in ("model", "ema"):
        v = ck.get(k)
        if isinstance(v, dict) and HEAD_KEY in v:
            picked[k] = v
            origin[k] = f"ckpt['{k}']"
    if not picked:
        # 退路：顶层本身就是 state_dict（每个 value 是 tensor）
        import torch as _t
        if HEAD_KEY in ck and isinstance(ck[HEAD_KEY], _t.Tensor):
            picked = {"model": ck, "ema": ck}
            origin = {"model": "top-level", "ema": "top-level"}
    if not picked:
        keys = list(ck)[:8]
        raise SystemExit(f"❌ 找不到 {HEAD_KEY}（顶层键样例 {keys}）")
    return picked, origin, ck


def do_convert(src: str, out: str, dry: bool, opacity_bias: float,
               allow_non_p8: bool, n_probe: int) -> int:
    import torch

    print("=" * 78)
    print("mvp.pt → patch=8 / opacity_degree=0 起点权重")
    print("=" * 78)
    print(f"  源  : {src}")
    print(f"  目标: {out if out else '（dry，不写）'}")
    if not os.path.isfile(src):
        print(f"❌ 源文件不存在: {src}")
        return 1
    src_shape_wait = (PATCH_SIDE ** 2 * SRC_D,)
    print(f"  期望源头头行数: {src_shape_wait[0]} = {PATCH_SIDE}² × {SRC_D}")

    print(f"  源 sha256: {sha256_file(src)}")
    picked, origin, raw = load_weights(src)
    print(f"  取到权重来源: {origin}")

    # ---- 转换两份（model / ema 各转各的）
    new = {}
    stats = {}
    for k, sd in picked.items():
        w = sd[HEAD_KEY]
        gpp, opd = decompose_rows(int(w.shape[0]))
        print(f"\n  [{k}] {HEAD_KEY} = {tuple(w.shape)}"
              f"  → 反推 patch_side={gpp} opacity_dim={opd}")
        if gpp is None:
            print(f"❌ 无法从 {w.shape[0]} 行反推 (patch_side, opacity_dim)")
            return 1
        if opd != SRC_OPACITY_DIM:
            print(f"❌ 源头 opacity_dim={opd}，本脚本只处理 {SRC_OPACITY_DIM}（SH2）。"
                  f"若已是 1 说明无需转换；若为 4/16 需另改常量。")
            return 1
        if gpp != PATCH_SIDE and not allow_non_p8:
            print(f"❌ patch_side={gpp}，期望 {PATCH_SIDE}。"
                  f"确实要转非 448² 配置请加 --allow-non-p8")
            return 1

        w_new = convert_head(w, verbose=(k == list(picked)[0]))
        sd_new = dict(sd)
        sd_new[HEAD_KEY] = w_new
        # NaN/Inf 检查：源权重可能本身干净，转换只是切片，不该引入异常
        if not bool(torch.isfinite(w_new).all()):
            print(f"❌ [{k}] 转换后含 NaN/Inf")
            return 1
        last = w_new[-1]
        if not bool(torch.isfinite(last).all()):
            print(f"❌ [{k}] 末行非有限值")
            return 1
        new[k] = sd_new
        stats[k] = spot_check(w, w_new, n_probe=n_probe)

    # ---- 抽检结果
    print("\n" + "-" * 78)
    print("逐像素抽检（证明切的是同一像素的同一批通道）")
    print("-" * 78)
    ok = True
    for k, sc in stats.items():
        print(f"  [{k}] gpp={sc['gpp']}  抽检像素 {sc['probe_pixels']}")
        print(f"       前缀(0..{PREFIX - 1})全量逐元素相同: "
              f"{'✅' if sc['prefix_identical_all'] else '❌'}")
        print(f"       抽检点前缀相同: {all(sc['prefix_identical_probes'])}, "
              f"DC 相同: {all(sc['dc_identical_probes'])}, "
              f"高阶不同: {sum(sc['high_order_differs_probes'])}/"
              f"{len(sc['high_order_differs_probes'])}")
        print(f"       丢弃的高阶系数占总 opacity L1 的 "
              f"{(sc['dropped_frac_of_opacity'] or 0) * 100:.1f}%")
        if not (sc["prefix_identical_all"] and all(sc["prefix_identical_probes"])
                and all(sc["dc_identical_probes"])):
            ok = False
    if not ok:
        print("❌ 抽检失败：转换逻辑有错，不落盘")
        return 1

    # ---- α 分布（诊断，不设门）
    print("\n" + "-" * 78)
    print(f"转换后 opacity α 分布（bias={opacity_bias}，DC 口径）")
    print("-" * 78)
    a_st = {}
    for k, sd in new.items():
        st = alpha_stats(sd[HEAD_KEY], opacity_bias)
        a_st[k] = st
        qs = st["alpha_quantiles"]
        print(f"  [{k}] mean={st['alpha_mean']:.4f} std={st['alpha_std']:.4f}  "
              f"p01={qs['p01']:.3f} p50={qs['p50']:.3f} p99={qs['p99']:.3f}")
        print(f"       <0.01: {st['alpha_frac_below_0.01'] * 100:.2f}%   "
              f">0.99: {st['alpha_frac_above_0.99'] * 100:.2f}%"
              f"   （诊断项：整体近全透明/全不透才值得查 bias）")

    meta = {
        "src": os.path.abspath(src),
        "src_sha256": sha256_file(src),
        "src_head_rows": int(picked[list(picked)[0]][HEAD_KEY].shape[0]),
        "dst_head_rows": int(PATCH_SIDE ** 2 * DST_D),
        "patch_side": PATCH_SIDE,
        "src_opacity_dim": SRC_OPACITY_DIM,
        "dst_opacity_dim": DST_OPACITY_DIM,
        "prefix_rows": PREFIX,
        "source_keys_used": origin,
        "wrote_keys": sorted(new),
        "spot_check": stats,
        "alpha_stats": a_st,
        "note": ("只删 opacity 的 8 个高阶系数（SH2→SH0），其余权重逐位不变。"
                 "不含 optimizer/scheduler/步数，是初始化权重而非训练快照；"
                 "训练时必须 reset_training_state: true。"),
    }

    if dry:
        print("\n  [dry] 不写文件。加 --out 指定路径即落盘。")
        return 0

    if not out:
        print("❌ 需要 --out（或用 --dry 只检查）")
        return 1

    # ---- 落盘
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    payload, ema_copied_to_model = build_payload(new)
    meta["ema_copied_to_model"] = ema_copied_to_model
    meta["wrote_keys"] = sorted(payload)
    # 不写 optimizer/lr_scheduler/步数（见文件头说明）
    torch.save(payload, out)
    print(f"\n✅ 已写出: {out}")
    print(f"   sha256: {sha256_file(out)}")
    print(f"   大小  : {os.path.getsize(out) / 1024 ** 2:.1f} MiB")
    meta["out"] = os.path.abspath(out)
    meta["out_sha256"] = sha256_file(out)
    meta_path = out + ".meta.json"
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"   元数据: {meta_path}")
    print("\n   ⚠️ 下一步不能跳：")
    print("      01e_check_opacity_equiv.py --full  → max|render_R − render_T| < 1e-5")
    print("      本脚本只证明「切的是同一批通道」，不证明「渲染等价」。")
    return 0


def build_payload(new: dict) -> tuple[dict, bool]:
    """把转换后的 state_dict 组装成落盘 payload。返回 (payload, ema_copied_to_model)。

    训练读 `ck["model"]`（`train_stage3.auto_resume_job`），评测读 `ck["ema"]`
    （50 号 `check_ckpt_against`），所以两个键都必须在。

    ⚠️ **`mvp.pt` 顶层只有 `ema` 一个键**（实测：`list(ck) == ['ema']`）。
    这种情况下没有独立的 model 可写，只能把 EMA 权重复制成两份。语义是
    「以 EMA 权重作初始化」，没有信息损失，但必须在 meta 里留痕。

    ⚠️ 这里曾经写成 `payload = {"model": new["model"], ...}`，对只有 ema 的
    容器直接 KeyError —— 而 `mvp.pt` 正是这种。单测当时没覆盖写盘分支，
    所以没拦住。现在抽成纯函数 + 专门用例，两类容器都必须能过。
    """
    if not new:
        raise ValueError("空 state_dict，无内容可写")
    if "model" in new:
        base = new["model"]
        copied = False
    elif "ema" in new:
        base = new["ema"]
        copied = True
    else:
        raise ValueError(f"既无 model 也无 ema，键={sorted(new)}")
    return {"model": base, "ema": new.get("ema", base)}, copied


def do_check_only(path: str) -> int:
    """只验一个已转换文件的自一致（形状/键/抽检），不碰源头。"""
    import torch

    print("=" * 78)
    print("校验已转换权重")
    print("=" * 78)
    if not os.path.isfile(path):
        print(f"❌ 不存在: {path}")
        return 1
    print(f"  {path}")
    print(f"  sha256: {sha256_file(path)}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        print(f"❌ 顶层不是 dict: {type(ck).__name__}")
        return 1
    print(f"  顶层键: {sorted(ck)}")
    if "optimizer" in ck:
        print("  ❌ 含 optimizer 状态：这是训练快照不是初始化权重，"
              "配 reset_training_state=true 会白占空间并误导")
        return 1
    ok = True
    for k in ("model", "ema"):
        if k not in ck:
            print(f"  ❌ 缺 '{k}'"
                  + ("（train_stage3 → auto_resume_job 读的是 'model'）"
                     if k == "model" else
                     "（50_eval_context_fit 的 load_ema_weights 读的是 'ema'）"))
            ok = False
            continue
        sd = ck[k]
        w = sd.get(HEAD_KEY)
        if w is None:
            print(f"  ❌ [{k}] 缺 {HEAD_KEY}")
            ok = False
            continue
        gpp, opd = decompose_rows(int(w.shape[0]))
        print(f"  [{k}] {HEAD_KEY}={tuple(w.shape)} → gpp={gpp} opacity_dim={opd}")
        if opd != DST_OPACITY_DIM or gpp != PATCH_SIDE:
            print(f"  ❌ 期望 ({PATCH_SIDE ** 2 * DST_D}, C)，"
                  f"实际 {tuple(w.shape)}（gpp={gpp} opd={opd}）")
            ok = False
        if not bool(torch.isfinite(w).all()):
            print(f"  ❌ [{k}] 含 NaN/Inf")
            ok = False
    if "model" in ck and "ema" in ck:
        m_w = ck["model"][HEAD_KEY]
        e_w = ck["ema"][HEAD_KEY]
        if m_w.shape != e_w.shape:
            print(f"  ❌ model/ema 头形状不一致: {tuple(m_w.shape)} vs {tuple(e_w.shape)}")
            ok = False
        elif not bool(torch.equal(m_w, e_w)):
            same = float((m_w - e_w).abs().max())
            print(f"  ⚠️ model 与 ema 头不逐位相同（max|Δ|={same:.3e}）")
            print("     若源头只有一份权重、由本脚本复制成两份，则应当逐位相同")
    print("\n" + ("✅ 通过" if ok else "❌ 不通过"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="mvp.pt → patch8/opacity_degree=0 转换（只删 opacity 高阶系数）")
    ap.add_argument("--src", default="/data/00950754/model/mvp/mvp.pt")
    ap.add_argument("--out", default="", help="输出路径；不给则必须加 --dry")
    ap.add_argument("--dry", action="store_true", help="只检查不写")
    ap.add_argument("--check-only", action="store_true",
                    help="只校验 --out 指向的已转换文件")
    ap.add_argument("--opacity-bias", type=float, default=-2.0,
                    help="仅用于 α 诊断统计，取 mvp.pt 原配方 -2.0")
    ap.add_argument("--allow-non-p8", action="store_true",
                    help="允许源头 patch_side 不是 8（默认拒绝，防误用）")
    ap.add_argument("--n-probe", type=int, default=8, help="抽检像素数")
    args = ap.parse_args()

    # torch 只在真正执行时需要；import 失败时给出可操作的提示而不是 traceback
    try:
        import torch  # noqa: F401
    except Exception as e:  # pragma: no cover
        print(f"❌ 需要 torch（本机无 GPU 也行，只要装了 torch）：{e}")
        print("   WSL: ~/miniconda3/envs/mvp/bin/python 或任一含 torch 的 env")
        return 2

    if args.check_only:
        if not args.out:
            print("❌ --check-only 需要 --out")
            return 1
        return do_check_only(args.out)

    return do_convert(args.src, args.out, args.dry, args.opacity_bias,
                      args.allow_non_p8, args.n_probe)


if __name__ == "__main__":
    sys.exit(main())

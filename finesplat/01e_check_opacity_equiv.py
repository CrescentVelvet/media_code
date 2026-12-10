#!/usr/bin/env python3
"""01e_check_opacity_equiv.py — 证明 `opacity_degree 2 → 0` 转换是**等价**的（§6.1 硬门）。

## 为什么不能用 PSNR 判断转换对不对

初稿写「step-0 PSNR 低于 15/12 dB 就是转换错了」。**这个判据不可靠**：
分辨率 270→448、视角 32→10、`group_size` 4→2、`square_crop` false→true、
opacity 降阶——**五个因素同时让 PSNR 变化**，跌了也无法反推是哪一项。

## 可判定的判据：把高阶系数置零，两条路径必须逐位相同

`MVP/model/mvp.py:463-465` 只把 `opacity_bias` 加到 `opacity[...,0]`（DC），
然后把**未预计算**的 `opacity` 与 `opacity_degree` 一起交给 `GaussianRenderer`，
由 CUDA kernel 内部做 SH 求值。于是：

    参考模型 R（deg=2，权重原样，但把 op[...,1:9] 手动置零）
        α = sigmoid( C0·(dc+bias) + Σ_{i=1..8} C_i·0 )  = sigmoid(C0·(dc+bias))
    转换模型 T（deg=0，权重只取 dc）
        α = sigmoid( C0·(dc+bias) )
    ⇒ α_R ≡ α_T  （逐位，不是"近似"）

所以 `max|render_R − render_T| < 1e-5` 是**硬判据**。差异超出即说明转换写错
（取错行、bias 加错位置、layout 错位）。

## 本脚本的两种执行模式

  `--analytic`（默认，无需 GPU / torch）
      用 numpy 复算上面那个等式，验证「deg=0 与 deg=2+高阶置零」在数学上恒等。
      这能证明**判据本身成立**，但不碰真模型。
  `--full`（服务器，需要 torch + mvp_cuda + gsplat）
      真跑两个模型的前向，比 `max|render_R − render_T|`。这是真正的门禁。

## 一个必须写进报告的边界

**等价性通过 ≠ 降阶无损。** 它只证明「我们没把 SH2 的 DC 取错」，
不证明「丢掉 8 个高阶系数对画质无影响」。后者要靠 step-0 与 `mvp.pt` 原配方的
对照（那是质量差，不是正确性差）。两者不能混为一谈。

## 用法

```bash
python 01e_check_opacity_equiv.py                      # 数学恒等（本机可跑）
python 01e_check_opacity_equiv.py --full \
    --mvp-repo /data/00950754/repos/MVP \
    --ckpt /data/00950754/model/mvp/mvp.pt \
    --config <exp448.yaml>                             # 服务器上门禁
```
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# SH 的 DC 基值（real SH，l=0, m=0）：Y_0^0 = 1/(2√π) = 0.28209479177387814
# 依据：MVP/model/torch_impl.py 的 SH basis 常量；与 3DGS 官方实现一致。
SH_C0 = 0.28209479177387814


def analytic_check(n: int = 2000, seed: int = 0) -> dict:
    """验证 deg=0 与「deg=2 + 高阶置零」在 α 上恒等（numpy 复算）。"""
    rng = np.random.default_rng(seed)
    # 模拟网络输出：dc 与 8 个高阶系数都取真实量级（mean 0, std 1）
    dc = rng.normal(size=(n, 1)).astype(np.float64)
    hi = rng.normal(size=(n, 8)).astype(np.float64)
    bias = np.array([-2.0], dtype=np.float64)

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    # 参考：deg=2，高阶系数人为置零 → 只剩 DC 项贡献
    a_ref = sigmoid(SH_C0 * (dc + bias) + np.zeros_like(hi) @ np.ones(8))
    # 转换：deg=0，只用 dc
    a_conv = sigmoid(SH_C0 * (dc + bias))

    # 反例：若误把第 1 个高阶系数当 DC 用（错取行），差异应当很大
    a_wrong = sigmoid(SH_C0 * (hi[:, :1] + bias))

    d_ok = float(np.abs(a_ref - a_conv).max())
    d_bad = float(np.abs(a_ref - a_wrong).max())

    # 顺便给出 bias 的真实量级（纠正初稿 sigmoid(bias) 的错误算法）
    alpha_at_dc0 = float(sigmoid(np.array([SH_C0 * (0.0 - 2.0)]))[0])
    alpha_naive = float(sigmoid(np.array([-2.0]))[0])
    return {
        "n": n,
        "max_abs_diff_correct": d_ok,
        "max_abs_diff_if_wrong_row": d_bad,
        "alpha_dc0_bias_m2": alpha_at_dc0,
        "alpha_naive_sigmoid_bias": alpha_naive,
        "naive_overestimate_ratio": alpha_naive / alpha_at_dc0,
        "verdict": "PASS" if d_ok < 1e-12 else "FAIL",
    }


def full_check(mvp_repo: str, ckpt: str, config: str, tol: float) -> int:
    """真模型等价性：R（deg2+高阶置零） vs T（deg0），比 render 最大绝对差。"""
    mvp = os.path.abspath(os.path.expanduser(mvp_repo))
    if not os.path.isdir(mvp):
        print(f"❌ 无 MVP 仓 {mvp}")
        return 1
    sys.path.insert(0, mvp)

    import torch
    from omegaconf import OmegaConf

    from model.mvp import MVPModel  # type: ignore

    cfg = OmegaConf.load(config)
    print("=" * 74)
    print("opacity 降阶等价性（真模型）")
    print("=" * 74)
    print(f"  ckpt  : {ckpt}")
    print(f"  config: {config}")

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema") or ck.get("model") or ck
    if hasattr(sd, "state_dict"):
        sd = sd.state_dict()

    # 源头的 opacity 系数个数，决定源 degree
    op_key = None
    for k in sd:
        if k.endswith("gaussian_decoder.1.weight"):
            op_key = k
            break
    if op_key is None:
        print("❌ 找不到 gaussian_decoder.1.weight")
        return 1
    rows = sd[op_key].shape[0]
    print(f"  头行数: {rows}")

    # 由行数反推 (gpp, dim) 组合，确定源 opacity_dim
    def decompose(rows: int, color_dim: int):
        for opd in (1, 4, 9, 16):
            d = 3 + color_dim + 3 + 4 + opd
            if rows % d == 0:
                side = int(round((rows // d) ** 0.5))
                if side * side == rows // d:
                    return side, opd
        return None, None

    side, opd = decompose(rows, 12)
    if side is None:
        print(f"❌ 无法从 {rows} 行反推 gpp/opacity_dim")
        return 1
    print(f"  反推: gpp={side}²={side ** 2}  opacity_dim={opd}")

    # 构造参考模型（保持 deg=2）与转换模型（deg=0），除 opd 外全同
    def build(opacity_degree: int):
        c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        c.model.gaussians.opacity_degree = opacity_degree
        return MVPModel(c)

    m_ref = build(2 if opd >= 9 else opd)
    m_conv = build(0)

    # 参考模型载入原始权重，但手动把 8 个高阶 opacity 系数置零
    ref_sd = dict(sd)
    W = ref_sd[op_key].clone()
    d_full = 3 + 12 + 3 + 4 + 9
    W3 = W.reshape(-1, d_full, W.shape[-1])
    W3[:, 3 + 12 + 3 + 4 + 1:, :] = 0.0   # 只留 DC
    ref_sd[op_key] = W3.reshape(W.shape)
    o1 = m_ref.load_state_dict(ref_sd, strict=False)

    # 转换模型：取 DC 一行，拼成 deg=0 的 23 维
    conv_sd = {}
    for k, v in sd.items():
        if k == op_key:
            Wc = v.reshape(-1, d_full, v.shape[-1])
            keep = torch.cat([Wc[:, :3 + 12 + 3 + 4, :], Wc[:, 3 + 12 + 3 + 4:3 + 12 + 3 + 4 + 1, :]],
                             dim=1)
            conv_sd[k] = keep.reshape(-1, v.shape[-1])
        else:
            conv_sd[k] = v
    o2 = m_conv.load_state_dict(conv_sd, strict=False)

    print(f"  参考模型 load: missing={len(o1.missing_keys)} unexpected={len(o1.unexpected_keys)}")
    print(f"  转换模型 load: missing={len(o2.missing_keys)} unexpected={len(o2.unexpected_keys)}")
    if o2.unexpected_keys:
        print(f"    unexpected 前 5: {list(o2.unexpected_keys)[:5]}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    for m in (m_ref, m_conv):
        m = m.to(dev)
        m.eval()

    # 随机输入（真实前向需要正确形状；此处只为比两条路径的 α 与 render）
    B, V = 1, 6
    H = W_ = int(cfg.data.get("resize_h", 448))
    g = torch.Generator(device="cpu").manual_seed(0)
    inp = {
        "image": torch.rand(B, V, 3, H, W_, generator=g).to(dev),
        "fxfycxcy": torch.tensor([[440.0, 440.0, H / 2, W_ / 2]] * V).unsqueeze(0).to(dev),
        "c2w": torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(B, V, 1, 1).to(dev),
    }
    tgt = {"image": inp["image"], "fxfycxcy": inp["fxfycxcy"], "c2w": inp["c2w"]}
    with torch.no_grad():
        r_ref = m_ref(inp, tgt)["render"]
        r_conv = m_conv(inp, tgt)["render"]
    d = float((r_ref - r_conv).abs().max())
    print(f"\n  max|render_R - render_T| = {d:.3e}（容差 {tol:.0e}）")
    if d <= tol:
        print("  ✅ 等价性通过：DC 取对了，bias 位置对了，layout 对了")
        print("  ⚠️ 这只证明转换**无错**，不证明降阶**无损**（后者看 step-0 质量）")
        return 0
    print("  ❌ 等价性不成立：转换有错（取错行 / bias 错位 / layout 错位）")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="跑真模型（需 torch + mvp_cuda）")
    ap.add_argument("--mvp-repo", default=os.environ.get(
        "MVP_REPO", os.path.expanduser("~/repos/MVP")))
    ap.add_argument("--ckpt", default="/data/00950754/model/mvp/mvp.pt")
    ap.add_argument("--config", default="")
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.full:
        if not args.config:
            print("❌ --full 需要 --config")
            return 1
        return full_check(args.mvp_repo, args.ckpt, args.config, args.tol)

    print("=" * 74)
    print("opacity 降阶：数学恒等验证（不需 GPU）")
    print("=" * 74)
    r = analytic_check(args.n)
    print(f"  n = {r['n']}")
    print(f"  deg0 vs deg2+高阶置零   max|Δα| = {r['max_abs_diff_correct']:.3e}  ← 应为 0")
    print(f"  若误取第 1 个高阶当 DC  max|Δα| = {r['max_abs_diff_if_wrong_row']:.3e}  ← 应很大")
    print(f"\n  bias=-2 时的真实初始 α（DC 预测=0）: {r['alpha_dc0_bias_m2']:.4f}")
    print(f"  初稿错误算法 sigmoid(-2)          : {r['alpha_naive_sigmoid_bias']:.4f}"
          f"  → 初稿**低估**了 {1 / r['naive_overestimate_ratio']:.2f} 倍")
    print(f"\n  判定: {r['verdict']}")
    if args.out:
        import json
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        print(f"  结果 → {args.out}")
    return 0 if r["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

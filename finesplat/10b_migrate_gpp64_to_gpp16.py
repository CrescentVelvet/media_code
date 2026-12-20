#!/usr/bin/env python3
"""10b_migrate_gpp64_to_gpp16.py — 把 gpp64 的续训起点（E3 C80K）离线转成 gpp16 起点。

为什么需要（2026-12-19 审查发现，推翻方案 §2.2「load_ckpt 内置转换」的说法）：
  2Xplat 打了 `2xplat_exp448_loadckpt.patch` 之后，`_expand_gaussian_head` 的唯一调用点
  （构造期 `self.load_state_dict(self._expand_gaussian_head(sd))`）被删掉，`load_ckpt` 也只是
  直接 `load_state_dict`。E3 的 1472 行头装进 gpp16 模型（368 行）时，PyTorch 对 shape
  不匹配**无论 strict 与否都抛 RuntimeError** → 起训即崩，没有任何路径会做 64→16 转换。

做法：**转换一次，落盘复用**。从 H100 实际要跑的 2Xplat `src/model/model.py` 里用 ast 抽出
`TwoExpertModel._expand_gaussian_head` 的源码，绑定到一个带同形状高斯头的占位对象上执行
—— 保证与官方均值池化逐字相同（同 `finesplat/test_mvp_offset_conversion.py` 的做法），
又不必实例化整个模型。输出 `{"ema": <转换后>, "step": <原 step>, "_migration": {...}}`，
构造期与 `load_ckpt` 之后都是同形状加载，2Xplat 现有补丁一行不改。

用法（登录节点，训练 env 的 python，CPU）：
  python 10b_migrate_gpp64_to_gpp16.py --repo <2Xplat 仓根> --src <E3 C80K.pt> \
      --out <e3c80k_gpp16.pt> --gpp-new 16 --patch 8 --sh 1 --opacity-degree 0
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
import sys
import types
from collections import OrderedDict


def extract_method_source(model_py: str, cls: str, method: str) -> str:
    source = open(model_py, encoding="utf-8").read()
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name == method:
                    seg = ast.get_source_segment(source, f)
                    if seg is None:
                        raise SystemExit(f"❌ 取不到 {cls}.{method} 源码段")
                    # 去掉类体缩进，变成模块级 def
                    return "\n".join(l[4:] if l.startswith("    ") else l for l in seg.splitlines())
    raise SystemExit(f"❌ {model_py} 里找不到 {cls}.{method} —— 补丁未打？")


def main() -> int:
    ap = argparse.ArgumentParser(description="gpp64 续训起点 → gpp16（官方均值池化）")
    ap.add_argument("--repo", required=True, help="2Xplat 仓根（已打 stage1c 补丁）")
    ap.add_argument("--src", required=True, help="E3 C80K（含 ema 键）")
    ap.add_argument("--out", required=True, help="输出起点权重")
    ap.add_argument("--gpp-new", type=int, default=16)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--dim3", type=int, default=1024)
    ap.add_argument("--sh", type=int, default=1)
    ap.add_argument("--opacity-degree", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="覆盖已存在的输出")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    from einops import rearrange

    model_py = os.path.join(a.repo, "src", "model", "model.py")
    if os.path.exists(a.out) and not a.force:
        raise SystemExit(f"❌ {a.out} 已存在（--force 覆盖）")
    src = torch.load(a.src, map_location="cpu", weights_only=True)
    if "ema" not in src:
        raise SystemExit(f"❌ {a.src} 没有 'ema' 键")
    ema = src["ema"]
    if "_image_offset_version" not in ema:
        raise SystemExit("❌ 起点权重缺 _image_offset_version 标记 —— 不是 depth+image_offset 布局，拒绝转换")
    w_old = ema["gaussian_decoder.1.weight"]

    side_new = int(round(a.gpp_new ** 0.5))
    assert side_new ** 2 == a.gpp_new and a.patch % side_new == 0
    color_dim = 3 * (a.sh + 1) ** 2
    opacity_dim = (a.opacity_degree + 1) ** 2

    class _W(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(a.gpp_new * (1 + 2 + color_dim + 3 + 4 + opacity_dim), a.dim3))

    holder = types.SimpleNamespace(
        gaussians_per_patch=a.gpp_new, gaussian_side=side_new,
        color_dim=color_dim, opacity_dim=opacity_dim,
        _image_offset_version=torch.tensor(1),
        gaussian_decoder=nn.Sequential(nn.Identity(), _W()),
    )
    ns = {"torch": torch, "rearrange": rearrange, "OrderedDict": OrderedDict}
    exec(compile(extract_method_source(model_py, "TwoExpertModel", "_expand_gaussian_head"),
                 model_py, "exec"), ns)
    print(f"🚀 [10b] 起点 {tuple(w_old.shape)} → 目标 {tuple(holder.gaussian_decoder[1].weight.shape)}")
    converted = ns["_expand_gaussian_head"](holder, ema)
    w_new = converted["gaussian_decoder.1.weight"]
    if tuple(w_new.shape) != tuple(holder.gaussian_decoder[1].weight.shape):
        raise SystemExit(f"❌ 转换后形状 {tuple(w_new.shape)} 不对")
    n_bad = sum(1 for v in converted.values()
                if hasattr(v, "dtype") and v.dtype.is_floating_point and not torch.isfinite(v).all())
    if n_bad:
        raise SystemExit(f"❌ 转换后 {n_bad} 个张量含 NaN/Inf")
    # 均值池化的直接核验：每个新行 = 对应 k×k 子块 4 个旧行的均值（以 opacity 行为例）
    k = int(round((w_old.shape[0] // (1 + 2 + color_dim + 3 + 4 + opacity_dim)) ** 0.5)) // side_new
    per_g = 1 + 2 + color_dim + 3 + 4 + opacity_dim
    chk = rearrange(w_old.float(), "(ah kh aw kw d) D -> ah aw (kh kw) d D",
                    ah=side_new, kh=k, aw=side_new, kw=k, d=per_g).mean(dim=2)
    chk = rearrange(chk, "ah aw d D -> (ah aw d) D")
    if not torch.allclose(chk, w_new.float(), atol=1e-6):
        raise SystemExit("❌ 转换结果与独立复算的 k×k 均值不一致")
    # 除高斯头外，其余键必须逐键相同
    changed = [key for key in ema if key != "gaussian_decoder.1.weight"
               and (key not in converted or not torch.equal(ema[key], converted[key]))]
    if changed:
        raise SystemExit(f"❌ 除头以外有键被改动：{changed[:5]}")

    h = hashlib.sha256(w_new.detach().contiguous().numpy().tobytes()).hexdigest()[:16]
    out = {"ema": converted, "step": src.get("step", 0),
           "_migration": {"from": os.path.abspath(a.src), "gpp_old": w_old.shape[0] // per_g,
                          "gpp_new": a.gpp_new, "k": k, "head_sha256_16": h,
                          "source": "10b_migrate_gpp64_to_gpp16.py (official _expand_gaussian_head, mean-pool)"}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)
    print(f"✅ 已写 {a.out}  头 {tuple(w_new.shape)}  sha256[:16]={h}  其余 {len(converted) - 1} 键逐位相同")
    # 回读验证（weights_only 与 load_ckpt 同口径）
    back = torch.load(a.out, map_location="cpu", weights_only=True)
    assert torch.equal(back["ema"]["gaussian_decoder.1.weight"], w_new)
    print("🎉 10b 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())

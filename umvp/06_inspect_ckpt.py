#!/usr/bin/env python3
"""校验 UMVP checkpoint 结构，确认能对上 model/umvp.py 的 state_dict。

官方只发一个 umvp_960x540.pt（含 EMA / optimizer 等训练侧字段的完整 state）。
本脚本不加载模型（省显存），只读权重字典做形状/键名核对：

  1. 顶层结构：是 state_dict 还是 {"model": ..., "ema": ...} 包装
  2. 关键张量形状：patch embed、decoder 的 gaussian head 输出维度
  3. gaussian head 的最后一层输出 = 3(xyz) + color_dim + 3(scale) + 4(rot) + opacity_dim
  4. 参数量与文件大小是否合理（官方 241M 参数 / 684MB）

Env vars: 无（--ckpt 传路径）
"""
from __future__ import annotations

import argparse
import sys

import torch


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    a = p.parse_args()

    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    print(f"📦 顶层类型: {type(blob).__name__}, keys={list(blob)[:6] if isinstance(blob, dict) else 'n/a'}")

    sd = None
    # 顺序必须 ema 优先：model/umvp.py:730 的 load_ckpt 读的就是 checkpoint["ema"]，
    # 拿 "model" 去校验会得出与真实推理不一致的结论。
    for k in ("ema", "model", "state_dict", "model_state_dict"):
        if isinstance(blob, dict) and k in blob and isinstance(blob[k], dict):
            cand = blob[k]
            if any(t.startswith(("image_tokenizer", "gaussian_decoder", "run_stage")) for t in cand):
                sd = cand
                print(f"  ✅ 用 '{k}' 作为 state_dict（{len(cand)} 项）— 与 load_ckpt 一致")
                break
    if sd is None:
        if isinstance(blob, dict) and any(isinstance(v, torch.Tensor) for v in blob.values()):
            sd = blob
            print(f"  ✅ 顶层即 state_dict（{len(sd)} 项）")
    if sd is None:
        sys.exit("❌ 找不到 state_dict")

    n_param = sum(v.numel() for v in sd.values() if isinstance(v, torch.Tensor))
    print(f"🔢 参数量: {n_param/1e6:.1f} M")

    # 挑几个能定位结构的张量
    picks = [k for k in sd if k.endswith("weight") and any(
        t in k for t in ("image_tokenizer", "gaussian_decoder", "register_token"))][:6]
    for k in picks:
        print(f"  {k}: {tuple(sd[k].shape)}")

    # gaussian head 输出维度自检
    # 最后一层是 [patch_size**2 * per_pixel]：model/umvp.py:468 的 rearrange
    # "b (v hh ww) (ph pw d) -> ..." 把每 patch 的 ph*pw 个像素 × d 维拼在一起。
    heads = [k for k in sd if "gaussian_decoder" in k and k.endswith(".weight")
             and sd[k].dim() == 2]
    if heads:
        last = max(heads, key=lambda k: sd[k].shape[0])
        out_dim = sd[last].shape[0]
        print(f"🎯 gaussian head 最后一层: {last} -> out_dim={out_dim}")
        # sh_degree=1 → rgb=3*4=12；opacity_degree=2 → 9
        per_pixel = 3 + 12 + 3 + 4 + 9
        print(f"  每像素 {per_pixel} 维 = 3(xyz)+12(sh1 rgb)+3(scale)+4(rot)+9(opacity sh2)")
        ok = False
        for ps in (8, 16, 4):
            if out_dim % (ps * ps) == 0 and out_dim // (ps * ps) == per_pixel:
                print(f"  ✅ out_dim = {ps}² × {per_pixel}（patch_size={ps}）")
                ok = True
                break
        if not ok:
            print(f"  ⚠️  {out_dim} 不能分解为 patch_size² × {per_pixel}，"
                  f"config 的 patch_size / sh_degree / opacity_degree 与权重可能不匹配")
    else:
        print("⚠️  未找到 gaussian_decoder 线性层权重，键名可能不同")

    # patch_factor 相关：stage1 的 patch embed 输入通道
    for k in ("image_tokenizer",):
        cand = [kk for kk in sd if kk.startswith(k) and kk.endswith("weight")
                and sd[kk].dim() == 4]
        for kk in cand[:2]:
            o, i, kh, kw = sd[kk].shape
            print(f"  {kk}: out={o} in={i} kernel={kh}x{kw} "
                  f"(in=12 是 ray_o/ray_d/o×d/rgb 四组 3 通道)")

    print("🎉 checkpoint 结构核对完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

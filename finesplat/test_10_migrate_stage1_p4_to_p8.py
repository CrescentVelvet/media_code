#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""10 号迁移脚本的单测（纯 CPU，本机可跑）。

重点不是「形状对」，而是**语义对**：
  1. tokenizer 复制+除 4 后，p8 patch 的 token 应等于对应 4 个 p4 patch token 的均值
  2. 高斯头复制后不缩放，4 个子 cell 的 23 维参数应与源高斯**逐位相同**
  3. 行序 ph 外层 pw 内层（与 model.py:509-515 的 rearrange 一致）
  4. 其余 227 键形状不变
"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "mig", os.path.join(HERE, "10_migrate_stage1_p4_to_p8.py"))
mig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mig)

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        print(f"  ❌ {name} {extra}")


def t_constants():
    print("\n[1] 常量与官方配置一致")
    check("per_gaussian == 23", mig.PER_GAUSS == 23, f"得到 {mig.PER_GAUSS}")
    check("color_dim == 12 (sh_degree=1)", mig.COLOR_DIM == 12)
    check("opacity_dim == 1 (deg=0)", mig.OPACITY_DIM == 1)
    check("目标 head 行数 1472", mig.DST_GPP * mig.PER_GAUSS == 1472)
    check("目标 tokenizer 输入 768", mig.IN_CHANNELS * mig.DST_PATCH ** 2 == 768)
    check("源 head 行数 92", mig.SRC_GPP * mig.PER_GAUSS == 92)
    check("源 tokenizer 输入 192", mig.IN_CHANNELS * mig.SRC_PATCH ** 2 == 192)
    # 断言目标配置满足 TwoExpertModel 的两条 assert（model.py:722-726）
    side = int(mig.DST_GPP ** 0.5)
    stride = mig.DST_PATCH // side
    check("side² == gpp (64)", side ** 2 == mig.DST_GPP)
    check("side*stride == patch (8*1==8)", side * stride == mig.DST_PATCH,
          f"side={side} stride={stride}")


def t_tokenizer_semantics():
    print("\n[2] tokenizer 语义：p8 token == 覆盖范围内 4 个 p4 token 的均值")
    torch.manual_seed(0)
    dim = 256
    w = torch.randn(dim, mig.IN_CHANNELS * mig.SRC_PATCH ** 2)
    out = mig.migrate_tokenizer(w)
    check("形状 (256,768)", tuple(out.shape) == (dim, 768), f"{tuple(out.shape)}")

    src_v = w.reshape(dim, 4, 4, mig.IN_CHANNELS)
    dst_v = out.reshape(dim, 8, 8, mig.IN_CHANNELS)
    # tile 语义：dst[ph2,pw2] == src[ph2 % 4, pw2 % 4] / 4
    ok = True
    for ph2 in range(8):
        for pw2 in range(8):
            ok &= torch.equal(dst_v[:, ph2, pw2], src_v[:, ph2 % 4, pw2 % 4] / 4.0)
    check("tile 映射 dst[ph2,pw2] == src[ph2%4,pw2%4]/4", ok)

    # 语义验证：p8 token 应等于覆盖范围内 4 个 p4 token 的均值
    # 造一张 8×8×12 的 p8 输入；它被 p4 切成 2×2 个 patch
    torch.manual_seed(7)
    x8 = torch.randn(mig.IN_CHANNELS, 8, 8)
    # p8 的一个 patch = 整张 8×8 输入
    x8_flat = x8.permute(1, 2, 0).reshape(64, mig.IN_CHANNELS)   # (ph*pw, c)
    tok_p8 = (dst_v.reshape(dim, 64, mig.IN_CHANNELS)
              * x8_flat[None]).sum(dim=(1, 2))
    # p4 的 4 个 token：把 8×8 切成 2×2 个 4×4 patch
    toks_p4 = []
    for bi in range(2):
        for bj in range(2):
            sub = x8[:, bi * 4:(bi + 1) * 4, bj * 4:(bj + 1) * 4]
            sub_flat = sub.permute(1, 2, 0).reshape(16, mig.IN_CHANNELS)
            t = (src_v.reshape(dim, 16, mig.IN_CHANNELS) * sub_flat[None]).sum(dim=(1, 2))
            toks_p4.append(t)
    exp = sum(toks_p4) / 4.0
    check("p8 token == 4 个 p4 token 的均值",
          torch.allclose(tok_p8, exp, atol=1e-4),
          f"max|Δ|={(tok_p8 - exp).abs().max():.3e}")


def t_head_semantics():
    print("\n[3] 高斯头语义：复制后不缩放，23 维逐位不变")
    torch.manual_seed(1)
    dim = 1024
    w = torch.randn(mig.SRC_GPP * mig.PER_GAUSS, dim)
    out = mig.migrate_gaussian_head(w)
    check("形状 (1472,1024)", tuple(out.shape) == (1472, dim), f"{tuple(out.shape)}")

    v = out.reshape(8, 8, mig.PER_GAUSS, dim)          # (ph, pw, 23, dim)
    src = w.reshape(2, 2, mig.PER_GAUSS, dim)
    # repeat_interleave 语义：dst[ph,pw] == src[ph//4, pw//4]
    ok = True
    for ph in range(8):
        for pw in range(8):
            ok &= torch.equal(v[ph, pw], src[ph // 4, pw // 4])
    check("子网格映射 dst[ph,pw] == src[ph//4,pw//4]（逐位）", ok)
    check("未被缩放（数值范围不变）",
          torch.allclose(out.abs().max(), w.abs().max(), atol=0),
          f"dst_max={out.abs().max():.4f} src_max={w.abs().max():.4f}")

    # depth 段特别检查：除 16 会让几何错误
    check("depth 未被缩放（除 16 会是几何错误）",
          torch.equal(v[0, 0, mig.SEG_DEPTH], src[0, 0, mig.SEG_DEPTH]))
    check("feature 未被缩放（除 16 会让颜色暗 16 倍）",
          torch.equal(v[0, 0, mig.SEG_FEATURE], src[0, 0, mig.SEG_FEATURE]))
    check("offset 未被缩放（tanh 前 logit）",
          torch.equal(v[0, 0, mig.SEG_OFFSET], src[0, 0, mig.SEG_OFFSET]))
    check("scale/rot/opacity 未被缩放",
          torch.equal(v[0, 0, mig.SEG_SCALE], src[0, 0, mig.SEG_SCALE])
          and torch.equal(v[0, 0, mig.SEG_ROT], src[0, 0, mig.SEG_ROT])
          and torch.equal(v[0, 0, mig.SEG_OPACITY], src[0, 0, mig.SEG_OPACITY]))


def t_row_order():
    print("\n[4] 行序 ph 外层、pw 内层（与 model.py:509-515 rearrange 一致）")
    torch.manual_seed(2)
    dim = 8
    w = torch.zeros(mig.SRC_GPP * mig.PER_GAUSS, dim)
    # 用每行唯一值标记：row = ph*2 + pw
    v = w.reshape(2, 2, mig.PER_GAUSS, dim)
    for ph in range(2):
        for pw in range(2):
            v[ph, pw] = float(ph * 2 + pw)
    out = mig.migrate_gaussian_head(w.reshape(4 * mig.PER_GAUSS, dim))
    o = out.reshape(8, 8, mig.PER_GAUSS, dim)
    # 目标 side=8：每个 2×2 块取源 (ph//4, pw//4)
    ok = True
    for ph in range(8):
        for pw in range(8):
            exp = float((ph // 4) * 2 + (pw // 4))
            ok &= bool((o[ph, pw] == exp).all())
    check("目标行序正确（ph 外层 pw 内层）", ok)
    # 扁平化后：第 r 行的 (ph,pw) = (r//8, r%8)，映射回 src[(ph)//4, (pw)//4]
    flat = out.reshape(64, mig.PER_GAUSS, dim)
    # r=32 -> ph=4,pw=0 -> src[1,0] = 1*2+0 = 2.0
    check("扁平序 r = ph*8 + pw（r=32 → src[1,0]=2.0）",
          bool((flat[32] == 2.0).all()),
          f"flat[32]={flat[32][0,0]}")


def t_build_state_dict():
    print("\n[5] build_state_dict：四类计数加总 + 其余键不变")
    torch.manual_seed(3)
    sd = {
        mig.KEY_TOK: torch.randn(256, 192),
        mig.KEY_HEAD: torch.randn(92, 1024),
        "image_tokenizer.2.weight": torch.randn(256),
        "gaussian_decoder.0.weight": torch.randn(1024),
        "stage1.0.ln1.weight": torch.randn(256),
        "dpt_head.norm1.weight": torch.randn(256),
        "_image_offset_version": torch.tensor(1),
        "pose_regressor.a": torch.randn(4),
        "pose_regressor.b": torch.randn(4),
    }
    new, st = mig.build_state_dict(sd, keep_pose=False)
    check("copied == 5（除两个迁移键 + 2 个 pose）", st["copied"] == 5,
          f"{st['copied']}")
    check("rearranged == 2", st["rearranged"] == 2, f"{st['rearranged']}")
    check("dropped == 2（pose_regressor）", st["dropped"] == 2, f"{st['dropped']}")
    check("added == 0", st["added"] == 0)
    tot = st["copied"] + st["rearranged"] + st["dropped"] + st["added"]
    check("四类加总 == 源键数", tot == len(sd), f"{tot} != {len(sd)}")
    check("pose_regressor 已丢弃", not any(k.startswith("pose_regressor")
                                          for k in new))
    check("其余键逐位相同",
          torch.equal(new["stage1.0.ln1.weight"], sd["stage1.0.ln1.weight"])
          and torch.equal(new["dpt_head.norm1.weight"], sd["dpt_head.norm1.weight"]))
    check("_image_offset_version 保留",
          "_image_offset_version" in new)

    # keep_pose=True
    new2, st2 = mig.build_state_dict(sd, keep_pose=True)
    check("keep_pose 时 dropped == 0", st2["dropped"] == 0)
    check("keep_pose 时保留 pose_regressor",
          sum(1 for k in new2 if k.startswith("pose_regressor")) == 2)


def t_wrong_shape_rejected():
    print("\n[6] 错误形状必须报错（不能静默通过）")
    try:
        mig.migrate_tokenizer(torch.randn(256, 200))
        check("tokenizer 错形状应抛错", False)
    except AssertionError:
        check("tokenizer 错形状抛错", True)
    try:
        mig.migrate_gaussian_head(torch.randn(100, 1024))
        check("高斯头错形状应抛错", False)
    except AssertionError:
        check("高斯头错形状抛错", True)


def t_idempotent_shape():
    print("\n[7] 迁移产物可被目标模型 strict 加载（形状层面）")
    torch.manual_seed(4)
    sd = {mig.KEY_TOK: torch.randn(256, 192),
          mig.KEY_HEAD: torch.randn(92, 1024)}
    new, _ = mig.build_state_dict(sd, keep_pose=False)
    exp_tok = (256, 768)
    exp_head = (1472, 1024)
    check(f"tokenizer {exp_tok}", tuple(new[mig.KEY_TOK].shape) == exp_tok)
    check(f"head {exp_head}", tuple(new[mig.KEY_HEAD].shape) == exp_head)


if __name__ == "__main__":
    print("=" * 60)
    print("10 号迁移脚本单测")
    print("=" * 60)
    t_constants()
    t_tokenizer_semantics()
    t_head_semantics()
    t_row_order()
    t_build_state_dict()
    t_wrong_shape_rejected()
    t_idempotent_shape()
    print("\n" + "=" * 60)
    print(f"通过 {PASS} / 失败 {FAIL}")
    print("=" * 60)
    sys.exit(1 if FAIL else 0)

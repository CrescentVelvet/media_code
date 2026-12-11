#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""10 号：FineSplat Stage-1 权重 p4/gpp4 → p8/gpp64 迁移（纯 CPU，可本机验证）。

## 为什么需要它（2026-12-11 改线）

领导指示从 FineSplat 官方 `stage1_224res.pt` 续训，但本实验要 448²/patch=8/gpp=64。
官方权重是 patch=4 + gpp=4，**两个张量形状不兼容**：

| 张量 | 官方 (p4/gpp4) | 目标 (p8/gpp64) | 倍率 |
|---|---|---|---|
| `image_tokenizer.1.weight` | `(256, 192)` = 12×4² | `(256, 768)` = 12×8² | 4× |
| `gaussian_decoder.1.weight` | `(92, 1024)` = 4×23 | `(1472, 1024)` = 64×23 | 16× |

**其余 227 个外观键形状完全相同**（已逐键实测：stage1/2/3 transformer、merge_block1/2、
resize_block1/2、dpt_head 37 键、loss_computer 66 键、register_token_init、
_image_offset_version、image_tokenizer.2、gaussian_decoder.0）。

**`strict=False` 解决不了**：同名张量 shape 不一致时 `load_state_dict` 仍会抛
`size mismatch`，不是静默跳过。所以必须离线重排后再加载。

## 高斯头行布局（不得改，源自 2Xplat/src/model/model.py:787-789）

    decoder_out_dim = gpp × (1 + 2 + color_dim + 3 + 4 + opacity_dim)
    1 = depth, 2 = image_offset, color_dim=12 (sh_degree=1), 3=scale, 4=rot, 1=opacity(deg 0)
    per_gaussian = 23

前向 `model.py:509-515` 用 `rearrange("b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d")`
展开，**行序是 `ph` 外层、`pw` 内层**（`ph=pw=gaussian_side`）。迁移必须保持这个次序，
否则高斯会落在错误的像素格子里。

## 两个张量的迁移方式

**tokenizer `(256,192) → (256,768)`**：192 维是 `Rearrange` 出来的 `(ph pw c)`，
`ph=pw=4, c=12`，**通道在最后**。目标是 `(8,8,12)` = 768 维。
p8 的一个 patch 覆盖原来 4 个 p4 patch 的范围，所以按 `(ph,pw)` 2×2 分块，
每个子块取原来的 1/4 权重 → `weight.repeat(1,4) / 4`（等价「子块内重复并求平均」）。
这是**唯一保持预训练语义的选择**——0.25 倍正好抵消 4 倍重复，使该 patch 的
token 输出与 p4 时 4 个 token 的均值一致。

**高斯头 `(92,1024) → (1472,1024)`**：92 行 = 4 个高斯 × 23 维，
目标 64 个高斯。p4/gpp4 的 `side=2, stride=2`，p8/gpp64 的 `side=8, stride=1`。
8×8 子网格里每个 2×2 块对应原来的 1 个高斯 → 按 4×4 复制。

**⚠️ 复制后不缩放**（第一版写成除以 16 是错的，已改）：tokenizer 是 `nn.Linear`，
对输入通道**求和**，复制会让输出放大 → 必须除以复制倍数；高斯头每行是**独立高斯
的参数**，行间**不求和**。源 1 个高斯覆盖 stride=2 的 2×2 cell，复制出的 4 个高斯
同参数、各覆盖 stride=1 的 1 像素 cell = 「把一个 cell 拆成 4 个同参数小 cell」。
若把 depth 除 16 → 4 个高斯深度都变 1/16，**几何完全错误**；feature 除 16 → 颜色暗
16 倍。**23 维全部保持原值。**

## 必须知道的副作用（写进报告，不许省略）

1. **这是有损迁移，不是等价变换**。tokenizer 权重被 4 倍复制后，4 个子块共享
   同一组权重 → p8 内部失去 p4 时的空间区分度。**B 点（迁移未训练）必须实测损失**。
2. **高斯头同样被复制**，64 个高斯里只有 16 种独立取值。
3. 迁移后**必须重新训练**才能让这些复制出的权重分化出空间差异。

## 用法

    python 10_migrate_stage1_p4_to_p8.py \\
        --src /path/stage1_224res.pt --dst /path/stage1_448_p8_gpp64.pt

    # 只验证不写盘
    python 10_migrate_stage1_p4_to_p8.py --src ... --dst ... --dry

    # 迁移后自检（逐键形状 + 数值一致性 + 加总）
    python 10_migrate_stage1_p4_to_p8.py --verify /path/stage1_448_p8_gpp64.pt
"""
from __future__ import annotations

import argparse
import sys

import torch

# ---- 源/目标配置 -------------------------------------------------------
SRC_PATCH, SRC_GPP = 4, 4
DST_PATCH, DST_GPP = 8, 64
IN_CHANNELS = 12          # raymap 9 + image 3（stage1.yaml: in_channels）
COLOR_DIM = 12            # 3 * (sh_degree+1)^2, sh_degree=1
OPACITY_DIM = 1           # (opacity_degree+1)^2, opacity_degree=0
PER_GAUSS = 1 + 2 + COLOR_DIM + 3 + 4 + OPACITY_DIM   # = 23

# 高斯 23 维内各段的切片（与 model.py:518 split 顺序严格一致）
SEG_DEPTH = slice(0, 1)
SEG_OFFSET = slice(1, 3)
SEG_FEATURE = slice(3, 3 + COLOR_DIM)
SEG_SCALE = slice(3 + COLOR_DIM, 6 + COLOR_DIM)
SEG_ROT = slice(6 + COLOR_DIM, 10 + COLOR_DIM)
SEG_OPACITY = slice(10 + COLOR_DIM, PER_GAUSS)

KEY_TOK = "image_tokenizer.1.weight"
KEY_HEAD = "gaussian_decoder.1.weight"


def migrate_tokenizer(w: torch.Tensor) -> torch.Tensor:
    """`(dim, 12*4²) → (dim, 12*8²)`，整块重复（tile）并除以复制倍数。

    源 `(ph=4, pw=4, c=12)` 通道在最后（`Rearrange` 的 `(ph pw c)`）。
    目标 `(8,8,12)`。

    **选 tile 而非 repeat_interleave**（两者都合法但语义不同，必须选一个并写明）：

    | 方式 | 映射 | p8 token 等于什么 |
    |---|---|---|
    | **tile（本实现）** | `w_dst[ph2,pw2] = w_src[ph2 % 4, pw2 % 4] / 4` | 4 个 p4 token 的**均值** |
    | repeat_interleave | `w_dst[ph2,pw2] = w_src[ph2 // 2, pw2 // 2] / 4` | p4 tokenizer 作用于 2×2 池化后的 patch |

    **选 tile 的理由**：p8 的一个 patch 恰好覆盖 p4 的 2×2 个 patch 范围，
    tile 让 p8 内部保住与 p4 相同的相对位置结构（`ph2 % 4` 即原 patch 内位置），
    是**对预训练函数更忠实的延拓**；repeat_interleave 会把 p4 的每个像素位置
    放大成 2×2 块，改变预训练时的相对位置语义。

    **除以 4 是必需的**：`nn.Linear` 对输入通道**求和**，4 倍复制使输出放大 4 倍。
    除以 4 后 `token_p8 = (tok_0 + tok_1 + tok_2 + tok_3) / 4`，
    即「这个 p8 patch = 覆盖范围内 4 个 p4 token 的平均」。
    """
    dim = w.shape[0]
    assert w.shape == (dim, IN_CHANNELS * SRC_PATCH ** 2), \
        f"源 tokenizer 形状 {tuple(w.shape)} 不符 (dim,{IN_CHANNELS*SRC_PATCH**2})"
    ratio = DST_PATCH // SRC_PATCH                      # 2
    assert ratio * SRC_PATCH == DST_PATCH, "patch 必须整数倍"
    # (dim, 192) -> (dim, ph=4, pw=4, c=12)
    v = w.reshape(dim, SRC_PATCH, SRC_PATCH, IN_CHANNELS)
    # 整块 tile：(dim, 8, 8, c)，满足 dst[ph2,pw2] = src[ph2 % 4, pw2 % 4]
    v = v.tile(1, ratio, ratio, 1)
    out = v.reshape(dim, -1)
    return out / (ratio * ratio)


def migrate_gaussian_head(w: torch.Tensor) -> torch.Tensor:
    """`(4*23, dim) → (64*23, dim)`，4×4 复制子网格，**不缩放**。

    源 side=2（gpp=4），目标 side=8（gpp=64）。目标 8×8 子网格里每个 2×2 块
    对应源 2×2 网格的一个高斯 → `repeat_interleave` 沿 (ph, pw) 各放大 4 倍。

    **⚠️ 不能缩放**（我第一版写了除以 16，是错的，已改）：
    tokenizer 是 `nn.Linear`，对输入通道**求和**，复制会让输出放大 → 必须除以复制倍数；
    但高斯头的**每一行是独立高斯的参数**，行与行之间**不求和**。
    源 1 个高斯覆盖 `stride=2` 的 2×2 像素 cell；复制出的 4 个高斯同参数、
    各覆盖 `stride=1` 的 1 像素 cell，是「把一个 cell 拆成 4 个同参数的小 cell」。
    若把 depth 除 16 → 4 个高斯深度都变 1/16，**几何完全错误**；
    feature 除 16 → 颜色暗 16 倍，同样错误。

    所以 23 维全部保持原值（depth / offset / feature / scale / rot / opacity）。
    """
    dim = w.shape[1]
    assert w.shape == (SRC_GPP * PER_GAUSS, dim), \
        f"源高斯头形状 {tuple(w.shape)} 不符 ({SRC_GPP*PER_GAUSS},{dim})"
    src_side = int(SRC_GPP ** 0.5)                     # 2
    dst_side = int(DST_GPP ** 0.5)                     # 8
    ratio = dst_side // src_side                       # 4
    assert ratio * src_side == dst_side, "side 必须整数倍"

    # (4*23, dim) -> (ph=2, pw=2, 23, dim)；行序 ph 外层 pw 内层
    v = w.reshape(src_side, src_side, PER_GAUSS, dim)
    v = v.repeat_interleave(ratio, dim=0).repeat_interleave(ratio, dim=1)
    return v.reshape(dst_side * dst_side * PER_GAUSS, dim).clone()


def build_state_dict(src_sd: dict, keep_pose: bool) -> tuple[dict, dict]:
    """返回 (新 state_dict, 四类计数)。"""
    out: dict = {}
    stats = {"copied": 0, "rearranged": 0, "dropped": 0}
    for k, v in src_sd.items():
        if k.startswith("pose_regressor.") and not keep_pose:
            stats["dropped"] += 1
            continue
        if k == KEY_TOK:
            out[k] = migrate_tokenizer(v)
            stats["rearranged"] += 1
        elif k == KEY_HEAD:
            out[k] = migrate_gaussian_head(v)
            stats["rearranged"] += 1
        else:
            out[k] = v.clone()
            stats["copied"] += 1
    stats["added"] = 0        # 本迁移不新增键（布局不变，只改两处形状）
    return out, stats


def verify(path: str, src: str = "") -> int:
    """逐键核验迁移产物。

    🔴 **2026-12-11 审查指出并实测确认的缺陷（已修）**：
      旧版用「隔行隔列取样」（`v[:, 0::2, 0::2]`）判 tokenizer 子块一致，
      但实际迁移是 **tile**（`dst[ph2,pw2] = src[ph2 % 4, pw2 % 4] / 4`）——
      `0::2` 取到的是 `src[0,0] src[2,0] src[0,2] src[2,2]` **四个不同的值**，
      于是**正确的 tile 产物必然被拒绝**（numpy 复现：tile 失败、repeat_interleave
      才通过 —— 旧核验器检查的是另一种复制方式）。
      高斯头同理：旧版只比「首块」，失败仅打 ⚠️ 不置 `ok=False`。

    新版核验三件事（任一不过即失败，**不再有静默警告**）：
      ① 形状：tokenizer / 高斯头必须是目标形状。
      ② **与源重算的期望值逐位相等**：把源张量再走一遍 `migrate_*`，
         与产物 `torch.equal` 比 —— 这是「由源权重重新计算的期望值」，
         不依赖任何采样假设，tile 与 repeat_interleave 都能正确区分。
      ③ 其余外观键逐键核对，**禁止静默缺失**（缺一个就失败）。
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck))
    if not isinstance(sd, dict):
        print(f"❌ 产物里没有 ema/model 字典（顶层键 "
              f"{list(ck.keys()) if isinstance(ck, dict) else type(ck)}）")
        return 1
    print(f"🔍 核验 {path}")
    print(f"  顶层键: {list(ck.keys()) if isinstance(ck, dict) else type(ck)}")
    print(f"  张量数: {len(sd)}")

    ok = True
    exp_tok = (256, IN_CHANNELS * DST_PATCH ** 2)
    exp_head = (DST_GPP * PER_GAUSS, 1024)

    # ── ① 形状 ──
    for key, exp in ((KEY_TOK, exp_tok), (KEY_HEAD, exp_head)):
        if key not in sd:
            print(f"  ❌ 缺 {key}")
            ok = False
        elif tuple(sd[key].shape) != exp:
            print(f"  ❌ {key}: {tuple(sd[key].shape)} != 期望 {exp}")
            ok = False
        else:
            print(f"  ✅ {key} 形状 {tuple(sd[key].shape)}")

    # ── ② 与源重算的期望值逐位比（核心）──
    if not src:
        print("  ❌ **未给 --src，无法做「与源重算期望值」的核验**")
        print("     → 旧版只查形状与采样自洽，会放过错误的复制方式（2026-12-11 实测）")
        print("     → 必须：python 10_migrate_stage1_p4_to_p8.py --verify <产物> --src <源>")
        return 1
    src_ck = torch.load(src, map_location="cpu", weights_only=False)
    src_sd = src_ck.get("ema", src_ck.get("model"))
    if not isinstance(src_sd, dict):
        print(f"  ❌ 源 {src} 里没有 ema/model 字典")
        return 1
    print(f"  源张量数: {len(src_sd)}")

    for key, fn, exp in ((KEY_TOK, migrate_tokenizer, exp_tok),
                         (KEY_HEAD, migrate_gaussian_head, exp_head)):
        if key not in sd or key not in src_sd:
            print(f"  ❌ {key} 缺失（产物 {key in sd} / 源 {key in src_sd}）")
            ok = False
            continue
        try:
            want = fn(src_sd[key])
        except Exception as e:
            print(f"  ❌ {key} 由源重算期望值失败: {type(e).__name__}: {e}")
            ok = False
            continue
        got = sd[key]
        if tuple(got.shape) != tuple(want.shape):
            print(f"  ❌ {key}: 产物 {tuple(got.shape)} != 源重算 {tuple(want.shape)}")
            ok = False
            continue
        if torch.equal(got, want):
            print(f"  ✅ {key} 与源重算期望值**逐位相等**（{tuple(got.shape)}）")
        else:
            d = (got.float() - want.float()).abs()
            print(f"  ❌ {key} 与源重算期望值**不符**：max|Δ|={d.max().item():.3e} "
                  f"mean|Δ|={d.mean().item():.3e}")
            # 给出「像是哪种复制方式」的诊断，帮定位是 tile 还是 repeat_interleave
            try:
                ratio = DST_PATCH // SRC_PATCH
                src_v = src_sd[key].reshape(src_sd[key].shape[0], SRC_PATCH, SRC_PATCH, -1)
                ri = src_v.repeat_interleave(ratio, dim=1).repeat_interleave(ratio, dim=2)
                ri = ri.reshape(ri.shape[0], -1)
                if key == KEY_TOK:
                    ri = ri / (ratio * ratio)
                if ri.shape == got.shape and torch.equal(got, ri):
                    print("     → 产物像是 **repeat_interleave**（本实现用的是 **tile**）")
            except Exception:
                pass
            ok = False

    # ── ③ 其余外观键逐键核对，禁止静默缺失 ──
    if KEY_TOK in src_sd and KEY_HEAD in src_sd:
        src_other = {k for k in src_sd if not k.startswith("pose_regressor.")}
        want_other = src_other - {KEY_TOK, KEY_HEAD}
        # 产物里除两个迁移键之外的键集合（排除它们，否则会被误报成「多出」）
        got_other = set(sd.keys()) - {KEY_TOK, KEY_HEAD}
        missing = sorted(want_other - got_other)
        extra = sorted(got_other - want_other)
        if missing:
            print(f"  ❌ **缺失 {len(missing)} 个外观键**（禁止静默缺失），前 5：")
            for k in missing[:5]:
                print(f"       {k}")
            ok = False
        else:
            print(f"  ✅ 其余 {len(want_other)} 个外观键齐全")
        if extra:
            print(f"  ⚠️ 多出 {len(extra)} 个键（前 5）：{extra[:5]}")
        # 形状逐键核对
        shape_bad = [k for k in want_other & got_other
                     if tuple(sd[k].shape) != tuple(src_sd[k].shape)]
        if shape_bad:
            print(f"  ❌ {len(shape_bad)} 个外观键形状与源不符（前 5）：")
            for k in shape_bad[:5]:
                print(f"       {k}: {tuple(sd[k].shape)} != 源 {tuple(src_sd[k].shape)}")
            ok = False
        else:
            print(f"  ✅ 其余外观键形状与源一致")
        # 数值逐位比（copied 键应与源完全相同）
        val_bad = []
        for k in sorted(want_other & got_other):
            if tuple(sd[k].shape) != tuple(src_sd[k].shape):
                continue
            a, b = sd[k], src_sd[k]
            if a.dtype.is_floating_point or b.dtype.is_floating_point:
                if not torch.equal(a, b):
                    val_bad.append(k)
            else:
                if not torch.equal(a, b):
                    val_bad.append(k)
        if val_bad:
            print(f"  ❌ {len(val_bad)} 个拷贝键数值与源**不相等**（前 5）：")
            for k in val_bad[:5]:
                print(f"       {k}")
            ok = False
        else:
            print(f"  ✅ 其余外观键数值与源逐位相等")

    print("  🎉 核验通过" if ok else "  ❌ 核验失败")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-1 权重 p4/gpp4 → p8/gpp64 迁移")
    ap.add_argument("--src", help="源 ckpt（官方 stage1_224res.pt）")
    ap.add_argument("--dst", help="输出路径")
    ap.add_argument("--dry", action="store_true", help="只打印计划不写盘")
    ap.add_argument("--verify", help="核验已迁移的文件")
    ap.add_argument("--verify-src", default="",
                    help="核验时的源 ckpt（**必须给**：要与源重算的期望值逐位比，"
                         "否则只能查形状，会放过错误的复制方式）")
    ap.add_argument("--keep-pose", action="store_true",
                    help="保留 pose_regressor.*（默认丢弃，外观分支不需要）")
    args = ap.parse_args()

    if args.verify:
        # 兼容旧写法 `--verify X --src Y`（--src 同时用作核验源）
        _vsrc = args.verify_src or (args.src if args.src else "")
        return verify(args.verify, _vsrc)
    if not (args.src and args.dst):
        ap.error("需要 --src 与 --dst，或 --verify")

    print(f"🚀 迁移 {args.src}")
    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model"))
    if sd is None:
        print("❌ 找不到 ema/model 字典", file=sys.stderr)
        return 1
    print(f"  源张量数: {len(sd)}")

    new_sd, stats = build_state_dict(sd, args.keep_pose)
    total = stats["copied"] + stats["rearranged"] + stats["dropped"] + stats["added"]
    print(f"  拷贝 {stats['copied']} / 重排 {stats['rearranged']} / "
          f"丢弃 {stats['dropped']} / 新增 {stats['added']}  = {total}")
    if total != len(sd):
        print(f"❌ 四类计数加总 {total} != 源张量数 {len(sd)}", file=sys.stderr)
        return 1

    print(f"  {KEY_TOK}: {tuple(sd[KEY_TOK].shape)} → {tuple(new_sd[KEY_TOK].shape)}")
    print(f"  {KEY_HEAD}: {tuple(sd[KEY_HEAD].shape)} → {tuple(new_sd[KEY_HEAD].shape)}")

    if args.dry:
        print("  (--dry，未写盘)")
        return 0

    out = {"ema": new_sd, "step": 0,
           "_src_ref": args.src,          # 供 --verify 做「与源重算」核验
           "_migration": {
               "src": args.src, "src_patch": SRC_PATCH, "src_gpp": SRC_GPP,
               "dst_patch": DST_PATCH, "dst_gpp": DST_GPP,
               "per_gaussian": PER_GAUSS, "stats": stats,
               "method_tokenizer": "tile(1,2,2,1) / 4  —— dst[ph2,pw2]=src[ph2%4,pw2%4]/4",
               "method_head": "repeat_interleave(4,dim=0/1) 不缩放 —— 4x4 复制子网格",
               "note": "tokenizer 4x 复制并除 4（Linear 求和）；高斯头 4x4 复制不缩放（行间不求和）",
           }}
    torch.save(out, args.dst)
    print(f"✅ 已写入 {args.dst}")
    print("⚠️ 这是有损迁移：B 点（迁移未训练）必须实测损失，"
          "64 个高斯里只有 16 种独立取值。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

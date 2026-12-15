#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""81_cascade_init_ckpt.py — E5 级联（cascade）初始 ckpt 生成器（三段部分载）。

方案 `finesplat/ABLATION_448_P8_GPP64_CASCADE.md` §4.4。E5（三个 MVP 特征级联，
P3 注入）的训练起点：CascadeTwoExpert 的 state_dict =

  m1.*   = E3 C80K 全部键（MVP₁ 冻结，已评定的好权重）
  m2.*   = 迁移产物 stage1_448_p8_gpp64.pt 全部键（MVP₂ 训练起点）
  m3.*   = 同一份迁移产物全部键（MVP₃ 与 MVP₂ 同起点——§3 分支 4 焊死）
  proj12.weight / proj23.weight = nn.Linear(dim3→dim3, bias=False) 随机初始化
    ⚠️ 输出维度是 dim3=1024 不是 dim2=512（2026-12-15 黄区冒烟实测 bug）：注入目标
    x₂（stage3 输入）的 patch token 已被 resize_block2=Linear(dim2,dim3)
    （2Xplat model.py:831）+ merge_block2 升维到 dim3；s2 的 dim2 是 resize 之前取的。

与 80 号的差异：本脚本**纯键拼接，不构造模型、不 import 2Xplat 仓、不读 VGG**——
两个源 ckpt 本身就是完整的 14 层 state_dict（键集合即模型结构），拼接语义即
CascadeTwoExpert 的键布局（nn.Module 组合类：子模块名前缀 m1./m2./m3./proj12./proj23.）。
键前缀约定与 12b_cascade_entry.py 焊死同一套，训练时 load_state_dict 命中。

═══════════════════════════════════════════════════════════════════
三项自检硬门（不过不落盘、非零退出）
═══════════════════════════════════════════════════════════════════
  ① 拼接后键集合 == {m1.*} ∪ {m2.*} ∪ {m3.*} ∪ {proj12.weight, proj23.weight}
     精确匹配；两个源键集合必须完全一致（同款 14 层结构）；不含 pose_regressor.*。
  ② 源键逐位一致：m1.* 与 E3 C80K torch.equal、m2.*/m3.* 与迁移产物 torch.equal
     （MVP₂/MVP₃ 主体 100% 全载的证据）。
  ③ proj 非零、非单位阵（防退化成 identity 直通）、全部有限、
     proj12.weight ≠ proj23.weight（随机独立初始化，撞了就是 bug）。

═══════════════════════════════════════════════════════════════════
保存格式（与 80 号产物同款）
═══════════════════════════════════════════════════════════════════
  {"ema": state_dict, "step": 0, "_src_ref": {"m1": ..., "m23": ...},
   "_migration": {"method": "cascade_partial_load", "dim3": D3,
                  "seed": N, "head": "<git>"}}
  train.py 经 model.py `load_ckpt` 读顶层 "ema"（strict=False），
  EMA 由 train.py `deepcopy(model)` 重建——与 80 号产物同款消费路径。

═══════════════════════════════════════════════════════════════════
用法（黄区，finesplat env，CPU 即可）
═══════════════════════════════════════════════════════════════════
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate finesplat

  python finesplat/81_cascade_init_ckpt.py \
      --m1-src ~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/step_0000000000080000.pt \
      --m23-src ~/w00950754/model/exp448/stage1_448_p8_gpp64.pt \
      --dst ~/w00950754/model/exp448/stage1_448_p8_gpp64_cascade.pt \
      --seed 777 --verify

  --verify：保存后重读 dst，全部键 torch.equal（落盘无损验证）。
"""

from __future__ import annotations

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg: str) -> None:
    print(msg, flush=True)


def die(msg: str) -> int:
    print("\n❌ 终止: " + msg, file=sys.stderr)
    print("   把上面整段贴回给 AI", file=sys.stderr)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="E5 级联初始 ckpt 生成器（三段部分载 + proj 随机，方案 §4.4）")
    ap.add_argument("--m1-src", required=True,
                    help="MVP₁ 冻结权重（E3 C80K ckpt）路径")
    ap.add_argument("--m23-src", required=True,
                    help="MVP₂/MVP₃ 起点（14 层迁移产物）路径")
    ap.add_argument("--dst", default="",
                    help="输出路径（默认 m23-src 同目录 stage1_448_p8_gpp64_cascade.pt）")
    ap.add_argument("--dim3", type=int, default=1024,
                    help="proj 输入/输出维度（= s3 的 dim = stage3 输入 x₂ 的 dim；"
                         "⚠️ 不是 dim2——x₂ 已被 resize_block2 升维到 dim3，"
                         "2Xplat model.py:831）")
    ap.add_argument("--seed", type=int, default=777, help="proj 随机初始化 seed")
    ap.add_argument("--verify", action="store_true",
                    help="保存后重读 dst 验证落盘无损")
    args = ap.parse_args()

    args.m1_src = os.path.abspath(args.m1_src)
    args.m23_src = os.path.abspath(args.m23_src)
    if args.dst:
        args.dst = os.path.abspath(args.dst)

    log("🚀 81_cascade_init_ckpt — E5 级联初始 ckpt 生成器（三段部分载）")
    try:
        head = os.popen(
            "git -C " + SCRIPT_DIR + " rev-parse --short HEAD").read().strip()
    except Exception:
        head = "?"
    log(f"  HEAD: {head}")
    log(f"  m1-src (E3 C80K): {args.m1_src}")
    log(f"  m23-src (迁移产物): {args.m23_src}")
    log(f"  proj: Linear({args.dim3}→{args.dim3}, bias=False) ×2, seed={args.seed}")

    for p, name in ((args.m1_src, "m1-src"), (args.m23_src, "m23-src")):
        if not os.path.isfile(p):
            return die(f"{name} 不存在: {p}")

    dst = args.dst
    if not dst:
        dst = os.path.join(
            os.path.dirname(os.path.abspath(args.m23_src)),
            "stage1_448_p8_gpp64_cascade.pt")
    log(f"  dst: {dst}")

    import torch

    # ── 1. 读两个源 ──
    log("\n## 1. 读源 ckpt")
    m1_ck = torch.load(args.m1_src, map_location="cpu", weights_only=True)
    m1_sd = m1_ck.get("ema", m1_ck.get("model", m1_ck))
    m23_ck = torch.load(args.m23_src, map_location="cpu", weights_only=True)
    m23_sd = m23_ck.get("ema", m23_ck.get("model", m23_ck))
    log(f"  m1-src 键数: {len(m1_sd)}（顶层键: {sorted(m1_ck.keys())}）")
    log(f"  m23-src 键数: {len(m23_sd)}")

    # 两源键集合必须完全一致（同款 14 层结构）
    if set(m1_sd.keys()) != set(m23_sd.keys()):
        only1 = sorted(set(m1_sd) - set(m23_sd))[:10]
        only23 = sorted(set(m23_sd) - set(m1_sd))[:10]
        return die(f"两源键集合不一致（结构错位）:\n"
                   f"  只在 m1-src: {only1}\n  只在 m23-src: {only23}")
    n_pose = sum(1 for k in m1_sd if k.startswith("pose_regressor"))
    if n_pose != 0:
        return die(f"源含 pose_regressor.* {n_pose} 键 —— 不是薄壳产物")
    log(f"  ✅ 两源键集合一致（{len(m1_sd)} 键），pose_regressor=0（薄壳产物）")

    # ── 2. proj 随机初始化（seed 先设，构造顺序固定可复现）──
    log("\n## 2. proj 随机初始化")
    torch.manual_seed(args.seed)
    proj12 = torch.nn.Linear(args.dim3, args.dim3, bias=False)
    proj23 = torch.nn.Linear(args.dim3, args.dim3, bias=False)
    log(f"  proj12.weight {tuple(proj12.weight.shape)}, "
        f"proj23.weight {tuple(proj23.weight.shape)}")

    # ── 3. 拼接 ──
    log("\n## 3. 拼接 state_dict（前缀 m1./m2./m3./proj12./proj23.）")
    out_sd = {}
    for k, v in m1_sd.items():
        out_sd["m1." + k] = v
    for k, v in m23_sd.items():
        out_sd["m2." + k] = v
        out_sd["m3." + k] = v
    # detach+clone：nn.Linear 的 weight 是叶子 Parameter，直接放进 dict 后续
    # 自检的 pow/equal 会触发 autograd 警告；clone 成普通 tensor 再存
    out_sd["proj12.weight"] = proj12.weight.detach().clone()
    out_sd["proj23.weight"] = proj23.weight.detach().clone()
    log(f"  拼接后键数: {len(out_sd)}"
        f"（m1/m2/m3 各 {len(m1_sd)} + proj 2）")

    # ── 自检①：键集合精确匹配 ──
    log("\n## 自检①：键集合精确匹配")
    expected = ({"m1." + k for k in m1_sd}
                | {"m2." + k for k in m23_sd}
                | {"m3." + k for k in m23_sd}
                | {"proj12.weight", "proj23.weight"})
    if set(out_sd.keys()) != expected:
        return die("自检①失败: 拼接键集合与预期不一致（逻辑 bug）")
    if len(out_sd) != len(expected):
        return die("自检①失败: 键数重复（前缀冲突）")
    log(f"  ✅ 键集合精确匹配（{len(expected)} 键）")

    # ── 自检②：源键逐位一致 ──
    log("\n## 自检②：源键逐位一致（主体 100% 全载的证据）")
    bad = [k for k, v in m1_sd.items() if not torch.equal(out_sd["m1." + k], v)]
    bad += [k for k, v in m23_sd.items()
            if not torch.equal(out_sd["m2." + k], v)
            or not torch.equal(out_sd["m3." + k], v)]
    if bad:
        return die(f"自检②失败: {len(bad)} 键不一致（前 10）:\n  " +
                   "\n  ".join(bad[:10]))
    log(f"  ✅ m1 对 E3 C80K、m2/m3 对迁移产物，共 {len(m1_sd) * 3} 组键逐位一致")

    # ── 自检③：proj 非零、非单位阵、有限、独立 ──
    log("\n## 自检③：proj 非零、非单位阵、有限、独立")
    for name, w in (("proj12", out_sd["proj12.weight"]),
                    ("proj23", out_sd["proj23.weight"])):
        if not torch.isfinite(w).all():
            return die(f"自检③失败: {name}.weight 含非有限值")
        if float(w.pow(2).sum()) == 0.0:
            return die(f"自检③失败: {name}.weight 全零")
        # 非单位阵：方阵且对角 1 其余 0 才算 identity；这里只查「形状是方阵
        # 且与单位阵逐位一致」，非方阵（512≠1024）天然不可能是单位阵
        if w.shape[0] == w.shape[1] and torch.equal(
                w, torch.eye(w.shape[0], dtype=w.dtype)):
            return die(f"自检③失败: {name}.weight 是单位阵（退化成 identity 直通）")
    if torch.equal(proj12.weight, proj23.weight):
        return die("自检③失败: proj12 == proj23（随机独立初始化失效）")
    log("  ✅ proj12/proj23 非零、非单位阵、有限、互相独立")

    # ── 4. 保存 ──
    log("\n## 4. 保存初始 ckpt")
    out = {"ema": out_sd,
           "step": 0,
           "_src_ref": {"m1": args.m1_src, "m23": args.m23_src},
           "_migration": {
               "method": "cascade_partial_load",
               "dim3": args.dim3,
               "seed": args.seed,
               "head": head,
           }}
    torch.save(out, dst)
    sz = os.path.getsize(dst)
    log(f"  💾 已保存: {dst}（{sz / 1e9:.2f} GB）")

    # ── 5. --verify：重读 dst 验证落盘无损 ──
    if args.verify:
        log("\n## 5. --verify：重读 dst 验证落盘无损")
        saved_sd = torch.load(dst, map_location="cpu",
                              weights_only=True)["ema"]
        if set(saved_sd.keys()) != set(out_sd.keys()):
            return die("verify 失败: 重读键集合不一致")
        bad2 = [k for k in out_sd if not torch.equal(saved_sd[k], out_sd[k])]
        if bad2:
            return die(f"verify 失败: {len(bad2)} 键不一致（前 10）:\n  " +
                       "\n  ".join(bad2[:10]))
        log(f"  ✅ verify: {len(saved_sd)} 键重读后逐位一致，落盘无损")

    log("\n🎉 Done. 15 号训练时设 HISI_B200_MIGRATED_CKPT=" + dst)
    log("   yaml class_name 用 src.commands.exp448_entry.CascadeTwoExpert（12b 注册）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

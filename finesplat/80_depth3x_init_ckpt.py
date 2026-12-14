#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""80_depth3x_init_ckpt.py — 42 层初始 ckpt 生成器（迁移产物部分载）。

方案 `finesplat/ABLATION_448_P8_GPP64_DEPTH3X.md` §3.2。E4（MVP 加深×3）的
训练起点：层数 2/4/8 → 6/12/24 后旧 ckpt 形状不兼容，**不能整载**，本脚本
产出 42 层初始 ckpt。

═══════════════════════════════════════════════════════════════════
机制（回源码核过）
═══════════════════════════════════════════════════════════════════
  · 构造 42 层模型：复用 `11_known_camera_two_expert.py::_make_class` 拿到
    **与训练同款动态类** KnownCameraTwoExpert（DA3 关闭、pose_regressor=None
    不进 state_dict，15 号 heredoc 的 class_name 同款来源）。键对齐有保证。
  · 源 = 10 号迁移产物 `stage1_448_p8_gpp64.pt`（14 层），
    `torch.load(weights_only=True)` → `ck.get("ema", ck.get("model", ck))`
    （与 model.py:840 同款语义）。
  · `model.load_state_dict(src_sd, strict=False)`：
    nn.ModuleList 键名按索引（stage1.0/1…），前 14 层与新模型**同名同形命中**，
    新增 28 层 missing → 保持构造时的随机初始化（seed 固定可复现）。
  · 非层模块（image_tokenizer / merge / resize / attention / dpt_head /
    gaussian_decoder / register_token_init / loss_computer 的 VGG）全部命中——
    自检②逐位一致即「全载」证据。

═══════════════════════════════════════════════════════════════════
三项自检硬门（不过不落盘、非零退出）
═══════════════════════════════════════════════════════════════════
  ① missing 的 stage.* 部分 == 预期新增层集合（stage1.[2..5]、stage2.[4..11]、
     stage3.[8..23] 的全部参数键）；missing 的非 stage 部分 == 空；
     unexpected == 空（源有新模型没有的键 = 版本错位，必须拦）。
  ② 源 sd 全部键与新模型 `torch.equal` 逐位一致（前 14 层 + 非层模块全载）。
  ③ 新增 28 层全部非零、层间非复制（同 stage 任意两新增层逐键比对
     `torch.equal` 全等才算复制——随机初始化下不可能，撞了就是 bug）。

═══════════════════════════════════════════════════════════════════
保存格式（与 10 号迁移产物同款）
═══════════════════════════════════════════════════════════════════
  {"ema": state_dict, "step": 0, "_src_ref": <源路径>,
   "_migration": {"method": "depth3x_partial_load", "old_layers": [2,4,8],
                  "new_layers": [6,12,24], "seed": N, "head": "<git>"}}
  train.py 经 model.py:1241 `load_ckpt` 读顶层 "ema"（strict=False），
  EMA 由 train.py:42 `deepcopy(model)` 重建——与 10 号产物同款消费路径。

═══════════════════════════════════════════════════════════════════
用法（黄区，finesplat env，CPU 即可；VGG 用 MatConvNet 权重读本地缓存）
═══════════════════════════════════════════════════════════════════
  # env 激活（峰哥 2026-12-14 实测写法；别用 source _conda.sh——它只定义
  # hq_* 函数不执行 ensure，conda activate 这个 shell 函数还不存在）：
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate finesplat

  # ⚠️ --repo 是 code 子目录（CODE_ROOT=$_HISI_ROOT/code），不是 ~/w00950754/2Xplat
  python finesplat/80_depth3x_init_ckpt.py \
      --repo ~/w00950754/code/2Xplat \
      --cfg finesplat/configs/stage1/exp448_p8_gpp64_depth3x.yaml \
      --src ~/w00950754/model/exp448/stage1_448_p8_gpp64.pt \
      --dst ~/w00950754/model/exp448/stage1_448_p8_gpp64_depth3x.pt \
      --seed 777 --verify

  --verify：保存后重新构造 fresh 模型 + 重载 dst，全部键 torch.equal
           （落盘无损验证；fresh 的新增层随机初始化不同不影响——全被 dst 覆盖）。

⚠️ cwd 必须是 2Xplat 仓根：LossComputer 的 VGG 用相对路径
  `pretrained_weights/imagenet-vgg-verydeep-19.mat`（loss.py:107），
  本脚本自动 `os.chdir(repo)`，与训练时 cwd 一致，不触发 wget。
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STAGES = ("stage1", "stage2", "stage3")


def log(msg: str) -> None:
    print(msg, flush=True)


def _import_file(name: str, path: str):
    """数字开头的文件名不能普通 import，用 importlib 加载。"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage_nlayer(keys, stage: str) -> int:
    """从键集合推断 stage 的层数（最大索引+1）。"""
    pat = re.compile("^" + stage + r"\.(\d+)\.")
    idxs = set()
    for k in keys:
        m = pat.match(k)
        if m:
            idxs.add(int(m.group(1)))
    return max(idxs) + 1 if idxs else 0


def expected_new_keys(model_keys, stage: str, lo: int, hi: int):
    """模型键集合里 stage[lo..hi) 层的全部键。"""
    prefixes = tuple(stage + "." + str(i) + "." for i in range(lo, hi))
    return {k for k in model_keys if k.startswith(prefixes)}


def rel_key(stage: str, idx: int, key: str) -> str:
    """stage.idx.xxx → xxx（层间相对键对齐用）。"""
    prefix = stage + "." + str(idx) + "."
    return key[len(prefix):]


def die(msg: str) -> int:
    print("\n❌ 终止: " + msg, file=sys.stderr)
    print("   把上面整段贴回给 AI", file=sys.stderr)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="42 层初始 ckpt 生成器（迁移产物部分载，方案 §3.2）")
    ap.add_argument("--repo", required=True, help="2Xplat 仓路径")
    ap.add_argument("--cfg", required=True, help="depth3x yaml 路径")
    ap.add_argument("--src", required=True, help="迁移产物（14 层）路径")
    ap.add_argument("--dst", default="",
                    help="输出路径（默认 src 同目录 stage1_448_p8_gpp64_depth3x.pt）")
    ap.add_argument("--seed", type=int, default=777, help="随机初始化 seed")
    ap.add_argument("--verify", action="store_true",
                    help="保存后 fresh 模型重载验证落盘无损")
    args = ap.parse_args()

    # ⚠️ chdir 前把输入路径全部转绝对：下面 os.chdir(repo) 之后，
    #   相对路径会相对 repo 根解析而失效（src/cfg 读不到、dst 写错目录）。
    args.src = os.path.abspath(args.src)
    args.cfg = os.path.abspath(args.cfg)
    if args.dst:
        args.dst = os.path.abspath(args.dst)

    log("🚀 80_depth3x_init_ckpt — 42 层初始 ckpt 生成器（迁移产物部分载）")
    try:
        head = os.popen(
            "git -C " + SCRIPT_DIR + " rev-parse --short HEAD").read().strip()
    except Exception:
        head = "?"
    log(f"  HEAD: {head}")
    log(f"  repo : {args.repo}")
    log(f"  cfg  : {args.cfg}")
    log(f"  src  : {args.src}")
    log(f"  seed : {args.seed}")

    if not os.path.isfile(args.src):
        return die("迁移产物不存在: " + args.src + "（先跑 13 号迁移）")
    if not os.path.isfile(args.cfg):
        return die("cfg 不存在: " + args.cfg)

    dst = args.dst
    if not dst:
        dst = os.path.join(
            os.path.dirname(os.path.abspath(args.src)),
            "stage1_448_p8_gpp64_depth3x.pt")
    log(f"  dst  : {dst}")

    import torch
    from omegaconf import OmegaConf

    # ⚠️ seed 必须在构造前设：新增层的随机初始化才可复现
    torch.manual_seed(args.seed)

    # ⚠️ cwd 切到 2Xplat 仓根：LossComputer 的 VGG 用相对路径
    #   pretrained_weights/imagenet-vgg-verydeep-19.mat（loss.py:107），
    #   与训练时 cwd 一致，不触发 wget 下载。
    os.chdir(args.repo)

    # ── 1. 构造 42 层模型（KnownCameraTwoExpert，与训练同款动态类）──
    log("\n## 1. 构造模型")
    kc = _import_file("_kc80", os.path.join(
        SCRIPT_DIR, "11_known_camera_two_expert.py"))
    ModelClass = kc._make_class(args.repo)
    cfg = OmegaConf.load(args.cfg)
    log("  构造 KnownCameraTwoExpert（训练模式，无 inference 键）…")
    model = ModelClass(cfg)
    model_sd = model.state_dict()
    model_keys = set(model_sd.keys())

    new_layers = {}
    for st in STAGES:
        new_layers[st] = stage_nlayer(model_keys, st)
    log(f"  新模型层数: stage1={new_layers['stage1']} "
        f"stage2={new_layers['stage2']} stage3={new_layers['stage3']}")

    # 薄壳确认：pose_regressor 必须为 0（防拿错类）
    n_pose = sum(1 for k in model_keys if k.startswith("pose_regressor"))
    if n_pose != 0:
        return die(f"模型含 pose_regressor.* {n_pose} 键 —— 薄壳未生效，拿错类")
    log("  ✅ pose_regressor 键数 = 0（薄壳生效，与训练一致）")

    # ── 2. 读迁移产物 ──
    log("\n## 2. 读迁移产物")
    src_ck = torch.load(args.src, map_location="cpu", weights_only=True)
    src_sd = src_ck.get("ema", src_ck.get("model", src_ck))
    src_keys = set(src_sd.keys())
    old_layers = {}
    for st in STAGES:
        old_layers[st] = stage_nlayer(src_keys, st)
        if old_layers[st] == 0:
            return die(f"源里找不到 {st}.* 键 —— 不是预期的迁移产物")
    log(f"  源层数: stage1={old_layers['stage1']} "
        f"stage2={old_layers['stage2']} stage3={old_layers['stage3']}")
    for st in STAGES:
        if old_layers[st] >= new_layers[st]:
            return die(f"{st} 源层数 {old_layers[st]} ≥ 新 {new_layers[st]}，"
                       "没有新增层（源/配置拿错？）")
    log(f"  层映射: " + "  ".join(
        f"{st} {old_layers[st]}→{new_layers[st]}"
        f"（载 {old_layers[st]} 随机 {new_layers[st] - old_layers[st]}）"
        for st in STAGES))

    # ── 3. 部分载 ──
    log("\n## 3. load_state_dict(strict=False) 部分载")
    result = model.load_state_dict(src_sd, strict=False)
    missing = set(result.missing_keys)
    unexpected = set(result.unexpected_keys)

    # ── 自检①：missing 的 stage 部分 == 预期新增集合；其余 missing/unexpected == 空 ──
    log("\n## 自检①：missing/unexpected 精确匹配")
    expected = set()
    for st in STAGES:
        expected |= expected_new_keys(
            model_keys, st, old_layers[st], new_layers[st])
    missing_stage = {k for k in missing if k.startswith(STAGES)}
    missing_other = missing - missing_stage
    if missing_stage != expected:
        only_in_missing = sorted(missing_stage - expected)[:10]
        only_in_expected = sorted(expected - missing_stage)[:10]
        return die(
            f"自检①失败: stage missing 与预期新增集合不一致\n"
            f"  多出 missing（不该缺却缺）{len(missing_stage - expected)} 键: {only_in_missing}\n"
            f"  预期 missing 却命中 {len(expected - missing_stage)} 键: {only_in_expected}")
    if missing_other:
        return die("自检①失败: 非 stage missing " + str(len(missing_other)) +
                   " 键（源/模型结构错位，前 10）:\n  " +
                   "\n  ".join(sorted(missing_other)[:10]))
    if unexpected:
        return die("自检①失败: unexpected " + str(len(unexpected)) +
                   " 键（源有新模型没有的键 = 版本错位，前 10）:\n  " +
                   "\n  ".join(sorted(unexpected)[:10]))
    log(f"  ✅ missing stage={len(missing_stage)} 键正好=预期新增集合，"
        f"其余 missing=0，unexpected=0")

    # ── 自检②：源全部键与新模型逐位一致（load 后重新取 state_dict）──
    log("\n## 自检②：源全部键逐位一致（前 14 层 + 非层模块全载）")
    after_sd = model.state_dict()
    bad = [k for k, v in src_sd.items() if not torch.equal(after_sd[k], v)]
    if bad:
        return die(f"自检②失败: {len(bad)} 键不一致（前 10）:\n  " +
                   "\n  ".join(bad[:10]))
    log(f"  ✅ 源 {len(src_sd)} 键全部逐位一致")

    # ── 自检③：新增层非全零、层间非复制 ──
    log("\n## 自检③：新增 28 层非零、层间非复制")
    zero_layers = []
    for st in STAGES:
        for idx in range(old_layers[st], new_layers[st]):
            keys_i = sorted(k for k in after_sd
                            if k.startswith(st + "." + str(idx) + "."))
            sq = 0.0
            for k in keys_i:
                sq += float(after_sd[k].float().pow(2).sum())
            if sq == 0.0:
                zero_layers.append(st + "." + str(idx))
    if zero_layers:
        return die("自检③失败: 新增层全零: " + str(zero_layers))

    copied = []
    for st in STAGES:
        idxs = list(range(old_layers[st], new_layers[st]))
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ia, ib = idxs[a], idxs[b]
                keys_a = sorted(k for k in after_sd
                                if k.startswith(st + "." + str(ia) + "."))
                keys_b = sorted(k for k in after_sd
                                if k.startswith(st + "." + str(ib) + "."))
                rel_a = [rel_key(st, ia, k) for k in keys_a]
                rel_b = [rel_key(st, ib, k) for k in keys_b]
                if rel_a != rel_b:
                    return die(f"自检③异常: {st}.{ia} 与 {st}.{ib} 层结构不一致"
                               "（键集合不同，模型结构有变）")
                all_eq = True
                for ka, kb in zip(keys_a, keys_b):
                    if not torch.equal(after_sd[ka], after_sd[kb]):
                        all_eq = False
                        break
                if all_eq:
                    copied.append(f"{st}.{ia}=={st}.{ib}")
    if copied:
        return die("自检③失败: 新增层互相复制（随机初始化失效）: " + str(copied))
    n_new = sum(new_layers[st] - old_layers[st] for st in STAGES)
    log(f"  ✅ 新增 {n_new} 层全部非零、层间非复制（随机初始化）")

    # ── 4. 保存 ──
    log("\n## 4. 保存初始 ckpt")
    out = {"ema": after_sd,
           "step": 0,
           "_src_ref": args.src,
           "_migration": {
               "method": "depth3x_partial_load",
               "old_layers": [old_layers[st] for st in STAGES],
               "new_layers": [new_layers[st] for st in STAGES],
               "seed": args.seed,
               "head": head,
           }}
    torch.save(out, dst)
    sz = os.path.getsize(dst)
    log(f"  💾 已保存: {dst}（{sz / 1e6:.1f} MB）")

    # ── 5. --verify：fresh 模型重载验证落盘无损 ──
    if args.verify:
        log("\n## 5. --verify：fresh 模型重载验证")
        fresh = ModelClass(cfg)
        saved_sd = torch.load(dst, map_location="cpu",
                              weights_only=True)["ema"]
        res2 = fresh.load_state_dict(saved_sd, strict=False)
        if res2.missing_keys or res2.unexpected_keys:
            return die(f"verify 失败: missing={len(res2.missing_keys)} "
                       f"unexpected={len(res2.unexpected_keys)}")
        fresh_sd = fresh.state_dict()
        bad2 = [k for k in saved_sd if not torch.equal(fresh_sd[k], saved_sd[k])]
        if bad2:
            return die(f"verify 失败: {len(bad2)} 键不一致（前 10）:\n  " +
                       "\n  ".join(bad2[:10]))
        log(f"  ✅ verify: {len(saved_sd)} 键重载后逐位一致，落盘无损")

    log("\n🎉 Done. 15 号训练时设 HISI_B200_MIGRATED_CKPT=" + dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())

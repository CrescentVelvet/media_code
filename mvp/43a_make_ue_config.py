#!/usr/bin/env python3
"""43a: 由官方 train_stage3.yaml 生成 A1/A2 配置，并做逐项语义断言。

核心纪律
--------
本实验只增训人像数据，训练逻辑必须与原代码一致。因此：
  1) 不复制/改写 train_stage3.py、model/、loss/ 任何代码；
  2) 只从官方 yaml 出发做"配置值覆盖"，所有改动收敛到 WANT 白名单；
  3) 生成后整体读回，逐项断言；WANT 之外的键若偏离官方值 -> 直接失败。

用法
----
  python 43a_make_ue_config.py --arm a1 --mode first --out DIR --data-path P
  python 43a_make_ue_config.py --arm a2 --mode smoke --out DIR --data-path P --stop-steps 100

产出
----
  <out>/yaml/<arm>_<mode>.yaml   已展开完整配置（非模板）
  <out>/yaml/<arm>_<mode>.json   关键字段摘要 + 断言记录
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from omegaconf import OmegaConf


# ---------------------------------------------------------------------------
# 官方 yaml 中**必须保持原样**的键（改动即失败）。这些是与"训练逻辑"直接相关的
# 结构性字段：模型结构、损失权重、优化器超参、采样策略、AMP 精度。
# ---------------------------------------------------------------------------
FROZEN = {
    "model.class_name": "model.mvp.MVPModel",
    "model.patch_factor": 2,
    "model.dim1": 256,
    "model.dim2": 512,
    "model.dim3": 1024,
    "model.num_register_tokens": 4,
    "model.head_dim": 64,
    "model.inter_multi": 4,
    "model.qk_norm": True,
    "model.stage1_nlayer": 2,
    "model.stage2_nlayer": 4,
    "model.stage3_nlayer": 8,
    "model.group_size": 4,
    "model.patch_size": 8,
    "model.in_channels": 12,
    "model.freeze_prev": True,
    "model.gaussians.sh_degree": 1,
    "model.gaussians.opacity_degree": 2,
    "model.gaussians.near_plane": 0.01,
    "model.gaussians.far_plane": 1000000.0,
    "model.gaussians.scale_bias": -6.9,
    "model.gaussians.scale_max": -1.2,
    "model.gaussians.opacity_bias": -2.0,
    "model.gaussians.align_to_pixel": True,
    "model.gaussians.max_dist": 500.0,
    "data.resize_h": 544,
    "data.square_crop": False,
    "data.input_frame_select_type": "uniform",
    "data.target_frame_select_type": "random",
    "data.min_frame_dist": "all",
    "data.max_frame_dist": 128,
    "data.shuffle_input_prob": 0.0,
    "data.reverse_input_prob": 0.5,
    "data.seed": 777,
    "training.use_amp": True,
    "training.use_tf32": True,
    "training.amp_dtype": "bf16",
    "training.chunk_size": 4,
    "training.warmup": 3000,
    "training.weight_decay": 0.05,
    "training.beta1": 0.9,
    "training.beta2": 0.95,
    "training.grad_accum_steps": 1,
    "training.l2_loss_weight": 1.0,
    "training.lpips_loss_weight": 0.0,
    "training.perceptual_loss_weight": 0.2,
    "training.num_threads": 8,
    "training.num_workers": 4,
    "training.prefetch_factor": 8,
    "training.print_every": 20,
    "training.wandb_log_every": 50,
    "training.train_stage": 2,
    "training.dataset_name": "dataset.Dataset",
    "training.grad_checkpoint_every": 1,
}

# 官方 yaml 里 num_views/target_views/batch_size_per_gpu/res_dict 是 4 桶；
# 本实验收成单桶 16v（见 §5）。这是显式配方变更，不是"逻辑变更"。
BUCKETS = {
    "training.num_views": [16],
    "training.target_views": [6],
    "training.batch_size_per_gpu": [4],
    "training.res_dict": [[544, 960]],
}


def build_overrides(arm: str, mode: str, data_path: str, ckpt_dir: str,
                    init_ckpt: str, stop_steps: int, api_key_path: str) -> list:
    """按 arm/mode 生成覆盖列表。只覆盖 WANT 白名单内的键。"""
    ov = []
    # --- 单桶 16v（显式配方变更）---
    ov += [
        "training.num_views=[16]",
        "training.target_views=[6]",
        "training.batch_size_per_gpu=[4]",
        "training.res_dict=[[544,960]]",
    ]
    # --- 训练预算：20000 次成功 optimizer 更新，每 1000 保存 ---
    ov += [
        "training.train_steps=20000",
        "training.checkpoint_every=1000",
        "training.lr=0.000005",
        "training.scheduler_type=cosine",
        "training.warmup=3000",
    ]
    # --- 数据：显式关随机裁剪；input/target 不重叠 ---
    ov += [
        "data.data_path=" + data_path,
        "data.random_crop=1.0",
        "data.square_crop=false",
        "data.target_has_input=false",
        "data.num_input_frames=16",
        "data.num_target_frames=6",
    ]
    # --- 初始化与恢复（§4.1：三模式互斥，绝不复用错误语义）---
    # stop_steps 语义统一：>0 表示"跑到该步数停"（与 train_steps 同量纲，全局步数），
    # =0 表示不提前停（跑满 train_steps=20000）。
    # 用途：smoke 用它做工程冒烟；first/resume 用它做长训分段（先跑 N 步、之后续）。
    # 注意 stop_steps **不改 cosine 日程**（train_steps 恒为 20000），所以提前停不会
    # 让 lr 提前触底，这与官方"跑满 horizon 再取用"的口径一致。
    if stop_steps < 0 or stop_steps > 20000:
        raise SystemExit(f"stop_steps={stop_steps} 非法（0=跑满，其余须在 1..20000）")
    stop_ov = [f"training.stop_steps={stop_steps}"] if stop_steps > 0 else ["training.stop_steps=0"]

    if mode in ("first", "smoke"):
        # 首次增训 / 冒烟：只取权重，重置 optimizer/scheduler/步数/EMA。
        # reset_training_state=true 时 auto_resume_job 不读 optimizer 等字段，
        # 因此 43b 生成的 init ckpt 不需要 optimizer（也不是训练 ckpt）。
        ov += [
            "training.resume_ckpt=" + init_ckpt,
            "training.reset_training_state=true",
        ] + stop_ov
    else:
        # 断点恢复：**不设 resume_ckpt**（留空 -> auto_resume_job 读 checkpoint_dir 里最新 ckpt），
        # **不重置**训练状态 -> 恢复 model/EMA/optimizer/scheduler/步数。
        # 若此处误设 resume_ckpt=init，会把训练拽回第 0 步并覆盖 EMA，等价于重跑。
        ov += [
            "training.reset_training_state=false",
        ] + stop_ov
    ov += [
        "training.api_key_path=" + api_key_path,
        "training.checkpoint_dir=" + ckpt_dir,
        "training.wandb_exp_name=" + f"mvp_ue_{arm}_{mode}",
    ]
    return ov


def deep_get(cfg, dotted: str, default=None):
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def flatten(cfg, prefix="") -> dict:
    """把嵌套 dict 展开成 'a.b.c' -> 叶子值，用于逐键对比。列表当作叶子。"""
    out = {}
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
            if isinstance(v, dict):
                out.update(flatten(v, key))
            else:
                out[key] = v
    else:
        out[prefix] = cfg
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["a1", "a2"])
    ap.add_argument("--mode", required=True, choices=["first", "resume", "smoke"])
    ap.add_argument("--out", required=True, help="输出根目录")
    ap.add_argument("--base-yaml", default=None, help="官方 yaml 路径（默认 <repo>/configs/train_stage3.yaml）")
    ap.add_argument("--repo", default=os.environ.get("MVP_REPO", ""))
    ap.add_argument("--data-path", required=True, help="训练清单 txt（A1=DL3DV, A2=UE 86）")
    ap.add_argument("--ckpt-dir", default=None, help="checkpoint 目录（默认 <out>/ckpt/<arm>_<mode>）")
    ap.add_argument("--init-ckpt", default=None, help="初始化 ckpt（默认 <out>/init/mvp_init.pt）")
    ap.add_argument("--stop-steps", type=int, default=100)
    ap.add_argument("--api-key-path", default=None)
    args = ap.parse_args()

    repo = args.repo or os.environ.get("MVP_REPO", "")
    if not repo:
        print("❌ 需要 --repo 或环境变量 MVP_REPO", file=sys.stderr)
        return 2
    base_yaml = args.base_yaml or os.path.join(repo, "configs", "train_stage3.yaml")
    if not os.path.isfile(base_yaml):
        print(f"❌ 官方 yaml 不存在: {base_yaml}", file=sys.stderr)
        return 2

    out = os.path.abspath(args.out)
    yaml_dir = os.path.join(out, "yaml")
    os.makedirs(yaml_dir, exist_ok=True)
    ckpt_dir = args.ckpt_dir or os.path.join(out, "ckpt", f"{args.arm}_{args.mode}")
    init_ckpt = args.init_ckpt or os.path.join(out, "init", "mvp_init.pt")
    api_key_path = args.api_key_path or os.path.join(repo, "configs", "api_keys.yaml")

    if not os.path.isfile(api_key_path):
        print(f"❌ api_key 文件不存在: {api_key_path}", file=sys.stderr)
        return 2
    if not os.path.isfile(init_ckpt):
        print(f"❌ 初始化 ckpt 不存在: {init_ckpt}（先跑 43b）", file=sys.stderr)
        return 2
    if not os.path.isfile(args.data_path):
        print(f"❌ 数据清单不存在: {args.data_path}", file=sys.stderr)
        return 2

    # ---- 1) 加载官方 yaml ----
    cfg = OmegaConf.load(base_yaml)
    official = OmegaConf.to_container(cfg, resolve=True)

    # ---- 2) 应用白名单覆盖 ----
    ov = build_overrides(args.arm, args.mode, args.data_path, ckpt_dir,
                         init_ckpt, args.stop_steps, api_key_path)
    cli = OmegaConf.from_dotlist(ov)
    merged = OmegaConf.merge(cfg, cli)
    merged = OmegaConf.to_container(merged, resolve=True)

    # ---- 3) 读回断言 ----
    problems = []

    # 3a) FROZEN 键必须与官方值逐项相同
    for k, want in FROZEN.items():
        got = deep_get(merged, k, "<MISSING>")
        if got != want:
            problems.append(f"FROZEN 键被改动: {k} 官方={want!r} 生成={got!r}")

    # 3b) 单桶断言
    for k, want in BUCKETS.items():
        got = deep_get(merged, k, "<MISSING>")
        if got != want:
            problems.append(f"桶配置不符: {k} 期望={want!r} 实际={got!r}")

    # 3c) 本实验显式设定的关键值
    expects = {
        "training.train_steps": 20000,
        "training.checkpoint_every": 1000,
        "training.lr": 5e-6,
        "training.scheduler_type": "cosine",
        "training.checkpoint_dir": ckpt_dir,
        "data.data_path": args.data_path,
        "data.random_crop": 1.0,
        "data.square_crop": False,
        "data.target_has_input": False,
        "data.num_input_frames": 16,
        "data.num_target_frames": 6,
        "training.train_stage": 2,
        "model.in_channels": 12,
        "model.freeze_prev": True,
        "model.group_size": 4,
    }
    if args.mode == "resume":
        # 断点恢复：必须重置=false，且 resume_ckpt 为空（否则回到第 0 步）
        expects["training.reset_training_state"] = False
        got_rc = deep_get(merged, "training.resume_ckpt", "")
        if got_rc not in ("", None):
            problems.append(f"resume 模式 resume_ckpt 必须为空（实际 {got_rc!r}），否则会从初值重跑")
    else:
        # 首次/冒烟：只取权重，重置训练状态
        expects["training.reset_training_state"] = True
        expects["training.resume_ckpt"] = init_ckpt
    expects["training.stop_steps"] = args.stop_steps if args.stop_steps > 0 else 0
    for k, want in expects.items():
        got = deep_get(merged, k, "<MISSING>")
        if isinstance(want, float):
            ok = isinstance(got, (int, float)) and abs(float(got) - want) < 1e-12
        else:
            ok = got == want
        if not ok:
            problems.append(f"显式设定不符: {k} 期望={want!r} 实际={got!r}")

    # 3d) 分组自检：group_size 必须整除输入视角数
    gs = deep_get(merged, "model.group_size")
    nv = deep_get(merged, "training.num_views")[0]
    if nv % gs != 0:
        problems.append(f"输入视角 {nv} 不能被 group_size {gs} 整除")

    # 3e) 分辨率 16 倍数（PROPE 网格约束）
    rh, rw = deep_get(merged, "training.res_dict")[0]
    if rh % 16 or rw % 16:
        problems.append(f"分辨率 {rh}x{rw} 不是 16 的倍数")

    # 3f) 差异白名单：生成配置与官方 yaml 的每一处差异都必须在此列表内。
    #     这是"训练逻辑与原代码一致"的最强保证——漏一个未预期的差异就失败。
    allowed = {
        "training.num_views", "training.target_views", "training.batch_size_per_gpu",
        "training.res_dict", "training.train_steps", "training.checkpoint_every",
        "training.lr", "training.scheduler_type", "training.warmup",
        "training.resume_ckpt", "training.reset_training_state", "training.stop_steps",
        "training.api_key_path", "training.checkpoint_dir", "training.wandb_exp_name",
        "data.data_path", "data.random_crop", "data.square_crop",
        "data.target_has_input", "data.num_input_frames", "data.num_target_frames",
    }
    unexpected = []
    for k in sorted(set(flatten(official)) | set(flatten(merged))):
        if k in allowed:
            continue
        if deep_get(official, k, "<MISSING>") != deep_get(merged, k, "<MISSING>"):
            unexpected.append(
                f"{k}: 官方={deep_get(official, k, '<MISSING>')!r} "
                f"生成={deep_get(merged, k, '<MISSING>')!r}")
    if unexpected:
        problems.append("发现白名单外的配置差异（训练逻辑可能被改动）：")
        problems.extend("    " + u for u in unexpected)

    if problems:
        print("❌ 配置断言失败：", file=sys.stderr)
        for p in problems:
            print("   - " + p, file=sys.stderr)
        return 4

    # ---- 4) 落盘 ----
    tag = f"{args.arm}_{args.mode}"
    yaml_path = os.path.join(yaml_dir, tag + ".yaml")
    OmegaConf.save(OmegaConf.create(merged), yaml_path)

    summary = {
        "arm": args.arm,
        "mode": args.mode,
        "base_yaml": base_yaml,
        "generated_yaml": yaml_path,
        "data_path": args.data_path,
        "init_ckpt": init_ckpt,
        "ckpt_dir": ckpt_dir,
        "key_values": {k: deep_get(merged, k) for k in sorted(expects)},
        "buckets": {k: deep_get(merged, k) for k in BUCKETS},
        "frozen_checked": len(FROZEN),
        "problems": [],
    }
    json_path = os.path.join(yaml_dir, tag + ".json")
    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print(f"✅ 生成 {yaml_path}")
    print(f"   摘要 {json_path}")
    print(f"   arm={args.arm} mode={args.mode} 冻结键核对 {len(FROZEN)} 项全部一致")
    print(f"   num_views=[{nv}] gs={gs} res={rh}x{rw} lr={deep_get(merged, 'training.lr')}")
    print(f"   train_steps={deep_get(merged, 'training.train_steps')} "
          f"stop_steps={deep_get(merged, 'training.stop_steps')} "
          f"ckpt_every={deep_get(merged, 'training.checkpoint_every')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

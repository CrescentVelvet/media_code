"""检查 FineSplat checkpoint 是否自洽：EMA/full_state、Stage-2 参数量、高斯头维度。

不依赖官方仓（纯 torch），可以先于环境搭建跑通。判据全部来自源码：
  · 每高斯 23 维 = depth 1 + offset 2 + SH(deg1, 3×(1+1)²=12) + scale 3 + quat 4 + opacity 1
    （src/model/stage1.py:809-811 `gaussians_per_patch * (1+2+color_dim+3+4+opacity_dim)`，
    `color_dim = 3 * (sh_degree + 1) ** 2`）。调研笔记写的 16 维 / 27 维是错的。
  · Stage 2 可训练参数 13.2M（论文 A.1；4 步共享权重，只存一份）
  · 权重内含 DA3 位姿分支（`model.pose_regressor.*`），否则位姿-free 模式无法工作
"""
from __future__ import annotations

import argparse
import sys

import torch

GAUSS_DIM_PER_UNIT = 1 + 2 + 3 * (1 + 1) ** 2 + 3 + 4 + 1  # = 23（SH degree 1 / opacity degree 0）


def _pick_state(ckpt: dict) -> tuple[str, dict]:
    """权重字典的位置：官方 `checkpoint_state` 读 `ema`，否则 `state` / `refiner` / 顶层。"""
    for key in ("ema", "state", "model_ema", "state_dict", "refiner", "model"):
        if isinstance(ckpt.get(key), dict):
            return key, ckpt[key]
    return "<top-level>", ckpt


def _count(prefix_groups: dict[str, int], key: str, numel: int) -> None:
    for name in prefix_groups:
        if key.startswith(name):
            prefix_groups[name] += numel
            return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stage2-width", type=int, default=512, help="Stage 2 隐层宽度（源码 512）")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    print(f"📦 {args.ckpt}")
    if not isinstance(ckpt, dict):
        print(f"❌ 期望 dict，实际 {type(ckpt)}")
        return 1

    scalars = {k: v for k, v in ckpt.items() if isinstance(v, (int, float, str))}
    if scalars:
        print("  顶层标量:", {k: scalars[k] for k in list(scalars)[:6]})
    state_kind, state = _pick_state(ckpt)
    print(f"  权重键: {state_kind}（{len(state)} tensor）")

    groups = {
        "model.pose_regressor": 0,     # DA3 位姿分支
        "model.image_tokenizer": 0,
        "model.stage1": 0,
        "model.stage2": 0,
        "model.stage3": 0,
        "model.dpt_head": 0,
        "model.gaussian_decoder": 0,
        "stage2": 0,                   # FineSplat Stage 2（PTv3 blocks）
        "model": 0,
    }
    total = 0
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        numel = value.numel()
        total += numel
        _count(groups, key, numel)
    print(f"  张量总量: {total/1e6:.1f}M")
    for name, numel in groups.items():
        if numel:
            print(f"    {name:28s} {numel/1e6:8.2f}M")
    print("    （stage2 = FineSplat 的 Stage 2，论文 A.1 报 13.2M；"
          "model.stage2 = Stage 1 金字塔中层）")

    ok = True
    # gaussian_decoder = LayerNorm(1-D weight) + Linear(2-D weight)：只认 2 维的那个
    head = [k for k in state
            if "gaussian_decoder" in k and torch.is_tensor(state[k]) and state[k].dim() == 2]
    if head:
        weight = state[max(head, key=lambda k: state[k].numel())]
        out_dim, in_dim = weight.shape[0], weight.shape[1]
        per_patch = out_dim / 4 if out_dim % 4 == 0 else out_dim
        print(f"  高斯头: {tuple(weight.shape)} → 每 patch {per_patch:g} 维")
        if per_patch != GAUSS_DIM_PER_UNIT:
            print(f"❌ 每高斯维度应为 {GAUSS_DIM_PER_UNIT}（SH1 + opacity0）")
            ok = False
        if in_dim not in (512, 1024):
            print(f"⚠️  高斯头输入维 {in_dim} 不在 512/1024 内，确认是否非官方权重")
    else:
        print("⚠️  未找到 gaussian_decoder 权重，跳过维度校验")

    if not any(k.startswith("model.pose_regressor") for k in state):
        print("❌ 缺 DA3 位姿分支权重（model.pose_regressor.*）：位姿-free 无法工作")
        ok = False
    if not any(k.startswith("stage2") for k in state):
        print("❌ 缺 Stage 2 权重：只剩 Stage 1 高斯，误差反馈链路不可用")
        ok = False

    if version := state.get("_image_offset_version"):
        print(f"  _image_offset_version = {int(version)}（1 = depth+image_offset 新布局）")

    print("🎉 checkpoint 结构自洽" if ok else "❌ checkpoint 校验未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""训练/推理归一化等价性对拍（静态审计，不建模型、不占显存）。

背景（2026-11-30 教训）：`PosedDataset` 曾因漏掉官方场景归一化，把训练分布外的
绝对相机系喂给模型，凭空掉 4～6 dB。修复方式是直接调用官方
`GeometryBackbone._shared_scene_normalization`。

但训练侧数据集走的其实是**另一个函数** `_normalize_poses_to_input_frame`
（src/utils/dataset_utils.py:163）。本脚本验证：对同一组相机，两条路径产出**同一个
规范系**。这是"PosedDataset 补的那步 == 训练时数据集做的那步"的硬证据；若两者不等价，
训练复现的口径就站不住。

用法：
    FINESPLAT_REPO=~/repos/FineSplat python finesplat/06b_audit_train_norm.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_REPO = os.environ.get("FINESPLAT_REPO")
if _REPO and _REPO not in sys.path:
    sys.path.insert(0, _REPO)

try:
    from src.utils.dataset_utils import _normalize_poses_to_input_frame
    from src.model.stage1 import GeometryBackbone
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(f"❌ 需要官方仓在 sys.path 上（FINESPLAT_REPO）：{exc}")


def _random_poses(rng: np.random.Generator, n: int) -> np.ndarray:
    """n 个合法 c2w：随机 SO(3) + 随机平移（量级贴近归一化前的真实相机阵）。"""
    out = np.zeros((n, 4, 4), dtype=np.float32)
    out[:, 3, 3] = 1.0
    for i in range(n):
        a = rng.normal(size=(3, 3))
        q, _ = np.linalg.qr(a)
        if np.linalg.det(q) < 0:  # 保证是旋转（det=+1），不是反射
            q[:, -1] *= -1
        out[i, :3, :3] = q
        out[i, :3, 3] = rng.normal(scale=2.0, size=3)
    return out


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max())


def main() -> None:
    torch.manual_seed(0)
    worst = 0.0
    worst_ctx = None
    for trial in range(200):
        rng = np.random.default_rng(trial)
        n_ctx = int(rng.choice([2, 6, 12, 24, 32]))
        n_tgt = int(rng.choice([1, 6, 8, 16]))
        ctx = _random_poses(rng, n_ctx)
        tgt = _random_poses(rng, n_tgt)

        # 路径 A：训练数据集用的归一化
        a_ctx, a_tgt = _normalize_poses_to_input_frame(
            torch.from_numpy(ctx.copy()), torch.from_numpy(tgt.copy()), 1.0)
        # 路径 B：PosedDataset / Stage1 内部用的归一化
        b_ctx, b_tgt = GeometryBackbone._shared_scene_normalization(
            torch.from_numpy(ctx.copy()), torch.from_numpy(tgt.copy()), scene_scale=1.0)

        dc = _max_abs(a_ctx.numpy(), b_ctx.numpy())
        dt = _max_abs(a_tgt.numpy(), b_tgt.numpy())
        d = max(dc, dt)
        if d > worst:
            worst, worst_ctx = d, (trial, n_ctx, n_tgt, dc, dt)

        # 两条路径都应把 context 平移到 max|t| == 1（scene_scale=1）
        scale_a = a_ctx[:, :3, 3].abs().max().item()
        scale_b = b_ctx[:, :3, 3].abs().max().item()
        if abs(scale_a - 1.0) > 1e-4 or abs(scale_b - 1.0) > 1e-4:
            sys.exit(f"❌ trial {trial}: max|t| 未归一到 1（A={scale_a:.6f} B={scale_b:.6f}）")

        # 刚体性：det(R)==1，两路都不得破坏
        for name, m in (("A", a_ctx), ("B", b_ctx), ("B", b_tgt)):
            dets = torch.det(m[:, :3, :3])
            if not torch.allclose(dets, torch.ones_like(dets), atol=1e-3):
                sys.exit(f"❌ trial {trial}: 路径 {name} 旋转 det 偏离 1（min={dets.min():.4f}）")

    print(f"🔍 200 组随机相机对拍完成")
    print(f"   两函数最大逐元素差 = {worst:.3e}")
    print(f"   最差组 (trial,n_ctx,n_tgt,ctx差,tgt差) = {worst_ctx}")
    if worst < 1e-5:
        print("✅ 训练数据集归一化(_normalize_poses_to_input_frame) 与 "
              "PosedDataset/Stage1 内部归一化(_shared_scene_normalization) 等价——"
              "给定位姿补的那步正是训练时做的那步，口径一致。")
    else:
        sys.exit("❌ 两条归一化路径不等价，PosedDataset 修复口径与训练分布不一致，须查实现差异。")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""test_stage1c_intrinsic_grad.py —— 1-c 渲染对内参梯度检查（2026-12-02 复审 P1-1 验收）。

背景：2Xplat README 要求 QitaoZhao 的 intrinsic-gradient gsplat fork；若安装的 gsplat
_FullyFusedProjection.backward 对 Ks 返回 None，渲染损失到 target 内参
（fx/fy/cx/cy）的梯度路径断裂，DA3 几何网络收不到内参监督信号。

本检查只使用 photometric loss（l2），用非对称合成高斯场景 + 非对称目标图：
  1. autograd：K 各分量 grad 存在、有限、非零；
  2. 有限差分核对：中心差分 vs autograd，量级/符号一致（光栅化有 tile 量化，
     容差放宽到相对 30% 或绝对 1e-6）。

走 2Xplat 实际渲染路径 GaussianRenderer.apply（src/model/gaussians.py，
packed=False / rasterize_mode='classic'，与 _render_and_compute_loss 完全一致）。

用法（在 twoxplat env、有 GPU 的节点、2Xplat 仓根外任意 cwd）：
  python /path/to/finesplat/test_stage1c_intrinsic_grad.py --xplat-root /data/00950754/repos/2Xplat
退出码 0 = 通过；2 = 梯度缺失/非有限；3 = 有限差分对不上。
"""
import argparse
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xplat-root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fd-eps", type=float, default=0.05, help="有限差分步长（像素）")
    ap.add_argument("--fd-rtol", type=float, default=0.30)
    args = ap.parse_args()

    sys.path.insert(0, args.xplat_root)
    from src.model.gaussians import GaussianRenderer  # noqa: E402

    torch.manual_seed(args.seed)
    dev = args.device
    B, V, N = 1, 2, 300
    H = W = 224
    SH_DEG = 1          # 1-c 配置 sh_degree=1
    SH_COEF = (SH_DEG + 1) ** 2  # 4

    # 非对称合成场景：偏置分布 + 随机扰动，避免对称导致梯度相消
    xyz = torch.randn(B * V * N, 3, device=dev) * torch.tensor([1.0, 0.6, 0.8], device=dev)
    xyz[:, 0] += 0.8
    xyz[:, 2] -= 0.4
    feature = torch.randn(B * V * N, SH_COEF, 3, device=dev) * 0.4
    scale = torch.log(torch.rand(B * V * N, 3, device=dev) * 0.08 + 0.01)
    rot = torch.nn.functional.normalize(torch.randn(B * V * N, 4, device=dev), dim=-1)
    opacity = torch.randn(B * V * N, SH_COEF, 1, device=dev)  # pre-sigmoid SH 系数

    # 非对称目标图（随机纹理）
    g = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    target = torch.rand(B, V, 3, H, W, generator=g).to(dev)

    # 相机：非对称视差
    def make_c2w(dx, dy):
        c2w = torch.eye(4, device=dev)
        c2w[0, 3] = dx
        c2w[1, 3] = dy
        return c2w
    t_c2w = torch.stack([make_c2w(0.15, 0.05), make_c2w(-0.10, -0.02)], dim=0)  # (V,4,4)
    t_c2w = t_c2w.unsqueeze(0).repeat(B, 1, 1, 1).contiguous()                    # (B,V,4,4)

    base_intr = torch.tensor([210.0, 211.5, 111.0, 113.0], device=dev)  # 非对称主点
    results = {}
    for name, idx in [("fx", 0), ("fy", 1), ("cx", 2), ("cy", 3)]:
        intr = base_intr.clone()
        intr.requires_grad_(True)

        rendering = GaussianRenderer.apply(
            xyz, feature, scale, rot, opacity,
            t_c2w, intr, W, H, SH_DEG, 0.01, 100.0,
        )  # (B,V,H,W,3)
        rendering = rendering.permute(0, 1, 4, 2, 3).contiguous()  # (B,V,3,H,W)
        loss = ((rendering - target) ** 2).mean()
        loss.backward()

        grad = intr.grad[idx].item() if intr.grad is not None else None
        results[name] = {"grad": grad, "loss": loss.item()}

        if grad is None:
            print(f"❌ {name}: grad 为 None（Ks 梯度路径断裂，gsplat fork 未生效）")
            sys.exit(2)
        if not (abs(grad) < float("inf")):
            print(f"❌ {name}: grad 非有限: {grad}")
            sys.exit(2)
        if abs(grad) < 1e-12:
            print(f"❌ {name}: grad 为零（非对称场景下不应相消）")
            sys.exit(2)
        print(f"✅ {name}: autograd grad={grad:+.6e}  loss={loss.item():.6e}")

    # 有限差分核对（每个分量独立重算，避免梯度累积）
    print("-- 有限差分核对 --")
    fd_ok = True
    for name, idx in [("fx", 0), ("fy", 1), ("cx", 2), ("cy", 3)]:
        grads_fd = []
        for sign in (1.0, -1.0):
            intr = base_intr.clone()
            intr[idx] += sign * args.fd_eps
            rendering = GaussianRenderer.apply(
                xyz.detach(), feature.detach(), scale.detach(), rot.detach(),
                opacity.detach(), t_c2w.detach(), intr, W, H, SH_DEG, 0.01, 100.0,
            ).permute(0, 1, 4, 2, 3).contiguous()
            loss = ((rendering - target) ** 2).mean()
            grads_fd.append(loss.item())
        fd = (grads_fd[0] - grads_fd[1]) / (2 * args.fd_eps)
        ag = results[name]["grad"]
        denom = max(abs(fd), abs(ag), 1e-12)
        rel = abs(fd - ag) / denom
        good = rel <= args.fd_rtol or abs(fd - ag) <= 1e-6
        print(f"{'✅' if good else '❌'} {name}: fd={fd:+.6e} autograd={ag:+.6e} rel_err={rel:.3f}")
        fd_ok &= good

    if not fd_ok:
        print("== 有限差分核对失败 ==")
        sys.exit(3)
    print("== 内参梯度检查通过（存在、有限、非零、有限差分一致）==")
    sys.exit(0)


if __name__ == "__main__":
    main()

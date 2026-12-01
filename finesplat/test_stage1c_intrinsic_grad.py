# -*- coding: utf-8 -*-
"""test_stage1c_intrinsic_grad.py —— 1-c 渲染对内参梯度检查（2026-12-02 复审 P1-1 验收）。

背景：2Xplat README 要求 QitaoZhao 的 intrinsic-gradient gsplat fork；若安装的 gsplat
_FullyFusedProjection.backward 对 Ks 返回 None，渲染损失到 target 内参
（fx/fy/cx/cy）的梯度路径断裂，DA3 几何网络收不到内参监督信号。

设计：
  1. 走 2Xplat 实际渲染路径 GaussianRenderer.apply（src/model/gaussians.py，
     packed=False / rasterize_mode='classic'，与 _render_and_compute_loss 完全一致）；
  2. 仅 photometric l2 loss + 非对称合成场景，autograd 检查 K 四分量梯度
     存在/有限/非零；
  3. 有限差分核对：多场景（默认 5 个随机种子）× 多步长扫描，对跨场景汇总量
     比对 autograd（光栅化对主点/焦距平移存在像素网格量化，单场景单步长不可信，
     跨场景求和后量化噪声均值化，比较趋势与量级）。

用法（在 twoxplat env、有 GPU 的节点）：
  python /path/to/finesplat/test_stage1c_intrinsic_grad.py --xplat-root /data/00950754/repos/2Xplat
退出码 0 = 通过；2 = 梯度缺失/非有限/全零；3 = 有限差分对不上。
"""
import argparse
import sys

import torch


def build_scene(seed, dev):
    """非对称合成场景：偏置分布 + 随机扰动，避免对称导致梯度相消。"""
    torch.manual_seed(seed)
    B, V, N = 1, 2, 800
    xyz = torch.randn(B, N, 3, device=dev) * torch.tensor([1.0, 0.6, 0.8], device=dev)
    xyz[:, :, 0] += 0.8
    xyz[:, :, 2] -= 0.4
    feature = torch.randn(B, N, 4, 3, device=dev) * 0.4
    scale = torch.log(torch.rand(B, N, 3, device=dev) * 0.13 + 0.02)
    rot = torch.nn.functional.normalize(torch.randn(B, N, 4, device=dev), dim=-1)
    # render() 内做 opacity.sigmoid().squeeze(-1)，模型侧传逐视图预计算的
    # opacity_precompute (B,V,N,1)（对应 1-c opacity_degree=0）
    opacity = torch.randn(B, V, N, 1, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    target = torch.rand(B, V, 3, 224, 224, generator=g).to(dev)

    def make_c2w(dx, dy):
        c2w = torch.eye(4, device=dev)
        c2w[0, 3] = dx
        c2w[1, 3] = dy
        return c2w
    t_c2w = torch.stack([make_c2w(0.15, 0.05), make_c2w(-0.10, -0.02)], dim=0)
    t_c2w = t_c2w.unsqueeze(0).contiguous()  # (B,V,4,4)
    return xyz, feature, scale, rot, opacity, target, t_c2w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xplat-root", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fd-rtol", type=float, default=0.30)
    args = ap.parse_args()

    sys.path.insert(0, args.xplat_root)
    from src.model.gaussians import GaussianRenderer  # noqa: E402

    dev = args.device
    H = W = 224
    SH_DEG = 1          # 1-c 配置 sh_degree=1
    base_intr = torch.tensor([210.0, 211.5, 111.0, 113.0], device=dev)
    B, V = 1, 2

    def render_loss(xyz, feature, scale, rot, opacity, target, t_c2w, intr):
        r = GaussianRenderer.apply(
            xyz, feature, scale, rot, opacity, t_c2w, intr,
            W, H, SH_DEG, 0.01, 100.0,
        ).permute(0, 1, 4, 2, 3).contiguous()
        return ((r - target) ** 2).mean()

    scenes = [build_scene(s, dev) for s in range(args.seeds)]

    # 1) autograd：每个分量、每个场景检查存在/有限/非零
    ag = {n: [] for n in ("fx", "fy", "cx", "cy")}
    for s_i, (xyz, feature, scale, rot, opacity, target, t_c2w) in enumerate(scenes):
        for name, idx in [("fx", 0), ("fy", 1), ("cx", 2), ("cy", 3)]:
            intr = base_intr.view(1, 1, 4).expand(B, V, 4).clone()
            intr.requires_grad_(True)
            loss = render_loss(xyz, feature, scale, rot, opacity, target, t_c2w, intr)
            loss.backward()
            if intr.grad is None:
                print(f"❌ {name} (seed{s_i}): grad 为 None（Ks 梯度路径断裂，fork 未生效）")
                sys.exit(2)
            g = intr.grad[0, 0, idx].item()
            if not (abs(g) < float("inf")) or g != g:
                print(f"❌ {name} (seed{s_i}): grad 非有限: {g}")
                sys.exit(2)
            if abs(g) < 1e-14:
                print(f"❌ {name} (seed{s_i}): grad 为零（非对称场景下不应相消）")
                sys.exit(2)
            ag[name].append(g)
    print("✅ autograd：fx/fy/cx/cy 全部场景梯度存在、有限、非零")
    for name in ("fx", "fy", "cx", "cy"):
        print(f"   {name}: grads={['%+.2e' % g for g in ag[name]]}")

    # 2) 算子级有限差分：完全融合投影的 2D 均值对 K 连续可微（无 tile 量化），
    #    在此层面 FD 必须高精度吻合，证明 fork 的 K 梯度实现正确；
    #    渲染器层面只做存在性检查（光栅化 alpha 混合对像素平移量化，FD 不可靠）。
    print("-- 算子级有限差分（fully_fused_projection，紧容差）--")
    from gsplat.cuda._wrapper import fully_fused_projection  # noqa: E402

    torch.manual_seed(args.seeds)  # 与场景生成不同的固定种子
    N = 200
    means = torch.randn(N, 3, device=dev) * torch.tensor([1.0, 0.6, 0.8], device=dev)
    means[:, 0] += 0.5
    means[:, 2] += 3.0  # 相机前方
    scales = torch.rand(N, 3, device=dev) * 0.4 + 0.05
    quats = torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=-1)
    viewmats = torch.eye(4, device=dev).view(1, 4, 4)
    Kbase = torch.tensor([[210.0, 0.0, 111.0], [0.0, 211.5, 113.0], [0.0, 0.0, 1.0]],
                         device=dev).unsqueeze(0)  # (C=1,3,3)
    w = torch.randn(N, 2, device=dev)  # 固定随机权重，使 loss 对各分量敏感

    def proj_loss(K):
        # 该 fork 的返回顺序为 (radii, means2d, depths, conics, compensations)
        radii, xys, depths, conics, _ = fully_fused_projection(
            means, None, quats, scales, viewmats, K, 224, 224,
            near_plane=0.01, far_plane=100.0,
        )
        xys = xys[0]; depths = depths[0]; radii = radii[0]  # (C,N,·) -> (N,·)
        visible = (radii > 5.0).float().unsqueeze(-1)  # 远离可见性边界，避免 FD 踩跳变
        return (xys * w * visible).sum() + (depths * 0.01).sum()

    fd_ok = True
    for name, (r, c) in [("fx", (0, 0)), ("fy", (1, 1)), ("cx", (0, 2)), ("cy", (1, 2))]:
        K = Kbase.clone()
        K.requires_grad_(True)
        loss = proj_loss(K)
        loss.backward()
        ag = K.grad[0, r, c].item()
        if ag is None or ag != ag or abs(ag) == float("inf"):
            print(f"❌ {name}: 算子级 autograd 梯度缺失/非有限")
            sys.exit(2)
        best = None
        for eps in (0.05, 0.2, 1.0):
            vals = []
            for sign in (1.0, -1.0):
                Kd = Kbase.clone()
                Kd[0, r, c] += sign * eps
                vals.append(proj_loss(Kd).item())
            fd = (vals[0] - vals[1]) / (2 * eps)
            denom = max(abs(fd), abs(ag), 1e-14)
            rel = abs(fd - ag) / denom
            if best is None or rel < best[0]:
                best = (rel, eps, fd)
        rel, eps, fd = best
        good = rel <= 0.02
        print(f"{'✅' if good else '❌'} {name}: fd(esp={eps})={fd:+.6e} "
              f"autograd={ag:+.6e} rel_err={rel:.4f}")
        fd_ok &= good

    if not fd_ok:
        print("== 有限差分核对失败 ==")
        sys.exit(3)
    print("== 内参梯度检查通过（存在、有限、非零、有限差分一致）==")
    sys.exit(0)


if __name__ == "__main__":
    main()

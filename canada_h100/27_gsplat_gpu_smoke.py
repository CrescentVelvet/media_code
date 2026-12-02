# -*- coding: utf-8 -*-
"""gsplat_gpu_smoke.py —— fork gsplat 在 GPU 上的实际 render + backward 冒烟。

2026-12-02 再审 P2：符号探针只证明 .so 能加载、符号存在，不证明
rasterization 前反向数值可用。本脚本用与 FineSplat gaussians.py 相同的调用
形态（classic 模式、packed=False、sh_degree 走 colours 维），跑一次小规模
渲染并 backward，逐参数核验梯度有限且非零。

退出码 0 = 冒烟通过；非 0 = 失败（由作业薄壳传播）。
"""
import sys

import torch

from gsplat import rasterization

assert torch.cuda.is_available(), "no GPU visible"
dev = "cuda"
N, V, H, W = 512, 2, 64, 64

torch.manual_seed(0)
means = torch.randn(N, 3, device=dev) * 0.5
quats = torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=-1)
scales = (torch.rand(N, 3, device=dev) * -5).exp()
opacities = torch.rand(N, device=dev)
shs = torch.randn(N, 4, 3, device=dev)  # sh_degree=1
viewmats = torch.eye(4, device=dev)[None].repeat(V, 1, 1).contiguous()
viewmats[:, 1, 2] = -0.3  # 轻微俯视，避免退化
Ks = torch.zeros(V, 3, 3, device=dev)
Ks[:, 0, 0] = Ks[:, 1, 1] = 50.0
Ks[:, 0, 2] = Ks[:, 1, 2] = W / 2.0
Ks[:, 2, 2] = 1.0

params = dict(means=means.requires_grad_(), quats=quats.requires_grad_(),
              scales=scales.requires_grad_(), opacities=opacities.requires_grad_(),
              colours=shs.requires_grad_())

img, alpha, meta = rasterization(
    means=params["means"], quats=params["quats"], scales=params["scales"],
    opacities=params["opacities"], colors=params["colours"],
    viewmats=viewmats, Ks=Ks, width=W, height=H,
    sh_degree=1, packed=False, render_mode="RGB", rasterize_mode="classic",
)
assert img.shape == (V, H, W, 3), f"unexpected render shape {tuple(img.shape)}"
assert torch.isfinite(img).all(), "render output has NaN/Inf"
print(f"render ok: {tuple(img.shape)} mean={img.mean().item():.4f} "
      f"alpha_mean={alpha.mean().item():.4f}")

loss = img.square().mean() + alpha.square().mean()
loss.backward()

bad = []
for name in ("means", "quats", "scales", "opacities", "colours"):
    g = params[name].grad
    if g is None:
        bad.append(f"{name}: grad None")
    elif not torch.isfinite(g).all():
        bad.append(f"{name}: grad NaN/Inf")
    elif g.abs().max().item() <= 0.0:
        bad.append(f"{name}: grad all zero")
    else:
        print(f"grad ok: {name} max|g|={g.abs().max().item():.3e}")

if bad:
    print("GS_SMOKE_FAIL " + "; ".join(bad))
    sys.exit(1)
print("GS_SMOKE_OK")

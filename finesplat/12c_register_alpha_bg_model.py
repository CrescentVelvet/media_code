#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12c_register_alpha_bg_model.py —— E7 随机背景 + alpha_dense_loss 的模型注册器。

方案 `finesplat/ABLATION_448_P8_GPP64_ALPHA_BG.md`（2026-12-16 立项，独立消融，
基座 E3 与 E5 平行）。模型类 = AlphaBgTwoExpert（继承 KnownCameraTwoExpert 薄壳，
只改训练渲染路径：随机背景 + 返回 alphas + alpha_dense_loss）。

═══════════════════════════════════════════════════════════════════
与官方仓的关系：**一行不改**（与 12/12b 同款纪律）
═══════════════════════════════════════════════════════════════════
  · 渲染器：新增独立 `GaussianRendererAlphaBg(torch.autograd.Function)`，
    **不 patch 官方 `GaussianRenderer`**（无 monkey-patch 副作用）；
    eval 路径（`_render_target_views`/EPA/stage2）直调官方 render 不受影响。
  · 模型类：override `_render_and_compute_loss`——训练独占路径（仅
    `stage1.py:980` `_training_forward` 调用），eval 天然隔离，无需
    self.training 门控（二轮审查确认）。
  · loss：官方 `loss.py` 不改——alpha_dense_loss 在薄壳内自算后加进
    loss_metrics.loss。
  · ckpt 兼容性：薄壳新增的只是非参数属性（`_train_background`/
    `_alpha_dense_w`），state_dict 与 KC 完全同构 → **E3 存档 ckpt（KC 训的）
    可直接载入 AlphaBg 模型**（E7 微调范式的 init 依赖这一点：21:57 拍板，
    E3 C80K ckpt weights-only init 后训 120K 全程，见方案 §7.1/§12）。

═══════════════════════════════════════════════════════════════════
🔴 头号坑防线（方案 §3，落地自检首项）
═══════════════════════════════════════════════════════════════════
  `GaussianRendererAlphaBg` 是自定义 autograd.Function：forward 在 no_grad
  下渲染、backward 逐视角**重放** render 拿梯度。合成公式
  C = Σ wᵢ·cᵢ + (1−α)·bg，opacity 梯度含 bg 项——**backward 必须复用与
  forward 同一份 bg_colors**（存 ctx），否则梯度对应另一个函数：系统性错误、
  无报错、loss 照常下降（只是错），最难查。自检用「rand→ones 强制白」等价
  验证该链路（见 _selfcheck）。

## 用法

    # 自检（构造冒烟 + rand→ones 等价自检 + 形状/梯度冒烟，不训练）
    python 12c_register_alpha_bg_model.py --repo /path/2Xplat --cfg <alpha_bg.yaml>

    # 在训练入口里（13 号 HISI_B200_ENTRY=alpha_bg 时装本模块）
    register(repo)  # 之后 class_name 即可指向 AlphaBgTwoExpert
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import torch

ENTRY_MODULE = "src.commands.exp448_entry"
ENTRY_CLASS = "AlphaBgTwoExpert"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_KC_PATH = os.path.join(SCRIPT_DIR, "11_known_camera_two_expert.py")
_12_PATH = os.path.join(SCRIPT_DIR, "12_register_known_camera_model.py")


def _load_file(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# E7 渲染器（独立 autograd.Function；镜像官方 gaussians.py 的实现 + E7 改动）
# ---------------------------------------------------------------------------


class GaussianRendererAlphaBg(torch.autograd.Function):
    """官方 GaussianRenderer 的 E7 版：随机背景 + 返回 alphas。

    与官方实现的差异（官方 `src/model/gaussians.py` 一行未动，逐项对照）：
      · render  加可选参 `background`（None→白，与官方 `torch.ones(1,3)` 一致）
                与 `return_alpha`（True 时返回 (rendering, alpha)——alpha 取
                `rasterization` 第二返回值，gsplat 本就返回，无 return_alpha 参数）。
      · forward 加参 `background: str = "white"`；"random"/"rand" 时逐 (b,v)
                采样 torch.rand(B,V,3) 存 `ctx.bg_colors`；**恒定**返回两路
                (renderings, alphas)（类型稳定，与 background 无关；白背景时
                alphas 免费——rasterization 本就返回）。
      · backward 读 `ctx.bg_colors` 逐视角**复用同一 bg 重放**（🔴 头号坑防线）；
                `grad_alphas is None`（alphas 未参与 loss，如 E3 权重 0）只
                backward rendering 单路，否则 [rendering, alpha] 两路。
    """

    @staticmethod
    def render(
        xyz: torch.Tensor,
        feature: torch.Tensor,
        scale: torch.Tensor,
        rotation: torch.Tensor,
        opacity: torch.Tensor,
        test_c2w: torch.Tensor,
        test_intr: torch.Tensor,
        W: int,
        H: int,
        sh_degree: int,
        near_plane: float,
        far_plane: float,
        render_mode: str = "RGB",
        background: torch.Tensor | None = None,
        return_alpha: bool = False,
    ) -> torch.Tensor:
        """单视角渲染（镜像官方 gaussians.py:36-91 + E7 两参）。

        background: None → 白背景 `torch.ones(1,3)`（与官方一致）；
                    (3,) tensor → view(1,3) 用作 gsplat `backgrounds`。
        return_alpha: False → 返回 rendering（与官方一致）；
                      True  → 返回 (rendering, alpha)，alpha (1,H,W,1)。
        """
        from gsplat import rasterization
        from src.utils.camera_utils import fxfycxcy_to_K

        opacity = opacity.sigmoid().squeeze(-1)
        # gsplat 版本兼容（2026-12-16 本机实测）：本机 gsplat 1.5.3 断言
        # opacities == batch_dims+(N,)（rendering.py:285），不接受官方同款的
        # (N,1)；黄区 1.4 fork 两者都接受（E3 已实证跑通）。D=1 时统一 squeeze
        # 到 (N,)——数学恒等变形（只变形不改值），与官方 (N,1) 数值等价
        # 【理论等价，黄区对拍待核实；标准 (N,) 两个版本都接受】。
        if opacity.dim() == 2 and opacity.shape[-1] == 1:
            opacity = opacity.squeeze(-1)
        scale = scale.exp()
        test_w2c = test_c2w.float().inverse().unsqueeze(0)
        test_intr_i = fxfycxcy_to_K(test_intr).unsqueeze(0)
        if background is None:
            bg = torch.ones(1, 3).to(test_intr.device)
        else:
            bg = background.view(1, 3).to(test_intr.device)
        # backgrounds stays RGB-only: gsplat appends the depth channel itself.
        rendering, alpha, _ = rasterization(
            xyz, rotation, scale, opacity, feature,
            test_w2c, test_intr_i, W, H,
            sh_degree=sh_degree,
            near_plane=near_plane,
            far_plane=far_plane,
            packed=False,
            absgrad=False,
            sparse_grad=False,
            render_mode=render_mode,
            backgrounds=bg,
            rasterize_mode="classic",
        )
        if return_alpha:
            return rendering, alpha
        return rendering

    @staticmethod
    def forward(
        ctx,
        xyz: torch.Tensor,
        feature: torch.Tensor,
        scale: torch.Tensor,
        rotation: torch.Tensor,
        opacity: torch.Tensor,
        test_c2ws: torch.Tensor,
        test_intr: torch.Tensor,
        W: int,
        H: int,
        sh_degree: int,
        near_plane: float,
        far_plane: float,
        background: str = "white",
    ):
        """渲染全部 target 视角，返回 (renderings (B,V,H,W,3), alphas (B,V,H,W,1))。"""
        ctx.save_for_backward(xyz, feature, scale, rotation, opacity, test_c2ws, test_intr)
        ctx.W = W
        ctx.H = H
        ctx.sh_degree = sh_degree
        ctx.near_plane = near_plane
        ctx.far_plane = far_plane
        B, V, _ = test_intr.shape
        if isinstance(background, str) and background.lower() in ("random", "rand"):
            bg_colors = torch.rand(B, V, 3, device=xyz.device)
        else:
            bg_colors = torch.ones(B, V, 3, device=xyz.device)
        # 🔴 头号坑防线：backward 必须复用与 forward 同一份 bg（不透明梯度含 bg 项）
        ctx.bg_colors = bg_colors
        with torch.no_grad():
            renderings = torch.zeros(B, V, H, W, 3, device=xyz.device)
            alphas = torch.zeros(B, V, H, W, 1, device=xyz.device)
            for ib in range(B):
                for iv in range(V):
                    rendering, alpha = GaussianRendererAlphaBg.render(
                        xyz[ib], feature[ib], scale[ib], rotation[ib], opacity[ib, iv],
                        test_c2ws[ib, iv], test_intr[ib, iv],
                        W, H, sh_degree, near_plane, far_plane,
                        background=bg_colors[ib, iv], return_alpha=True,
                    )
                    renderings[ib, iv:iv + 1] = rendering
                    alphas[ib, iv:iv + 1] = alpha
        renderings = renderings.requires_grad_()
        alphas = alphas.requires_grad_()
        return renderings, alphas

    @staticmethod
    def backward(ctx, grad_renderings: torch.Tensor, grad_alphas: torch.Tensor | None):
        """逐视角重放 render 累积参数梯度（镜像官方 backward + bg 复用 + 两路梯度）。"""
        xyz, feature, scale, rotation, opacity, test_c2ws, test_intr = ctx.saved_tensors
        xyz = xyz.detach().requires_grad_()
        feature = feature.detach().requires_grad_()
        scale = scale.detach().requires_grad_()
        rotation = rotation.detach().requires_grad_()
        opacity = opacity.detach().requires_grad_()
        test_c2ws = test_c2ws.detach().requires_grad_()
        test_intr = test_intr.detach().requires_grad_()
        bg_colors = ctx.bg_colors  # 🔴 与 forward 同一份（头号坑防线）
        with torch.enable_grad():
            B, V, _ = test_intr.shape
            for ib in range(B):
                for iv in range(V):
                    rendering, alpha = GaussianRendererAlphaBg.render(
                        xyz[ib], feature[ib], scale[ib], rotation[ib], opacity[ib, iv],
                        test_c2ws[ib, iv], test_intr[ib, iv],
                        ctx.W, ctx.H, ctx.sh_degree, ctx.near_plane, ctx.far_plane,
                        background=bg_colors[ib, iv], return_alpha=True,
                    )
                    if grad_alphas is None:
                        # alphas 未参与 loss（E3 语义，alpha_dense_loss_weight=0）
                        rendering.backward(grad_renderings[ib, iv:iv + 1])
                    else:
                        torch.autograd.backward(
                            [rendering, alpha],
                            [grad_renderings[ib, iv:iv + 1], grad_alphas[ib, iv:iv + 1]],
                        )
        return (
            xyz.grad, feature.grad, scale.grad, rotation.grad, opacity.grad,
            test_c2ws.grad, test_intr.grad,
            None, None, None, None, None, None,  # W/H/sh_degree/near/far/background
        )


# ---------------------------------------------------------------------------
# AlphaBgTwoExpert 薄壳（以 KC 为基类动态生成，与 11/12b 同款机制）
# ---------------------------------------------------------------------------


def _make_alpha_bg_class(KC):
    """生成 AlphaBgTwoExpert 类：KC 薄壳 + E7 训练渲染路径。

    只 override `_render_and_compute_loss`（训练独占路径，stage1.py:980）：
      · GaussianRenderer.apply → GaussianRendererAlphaBg.apply（解包两路）
      · background 参数 = config.training.train_background（缺键回退 "white"）
      · alpha_dense_loss 自算后加进 loss_metrics.loss（官方 loss.py 不改）
      · 监控键 alpha_mean / alpha_sat（判据「alpha 向 0/1 集中」的落点）

    新增属性 `_train_background`/`_alpha_dense_w` 是普通 Python 属性，
    **不进 state_dict** → AlphaBg 与 KC 参数同构，E3 ckpt 可直接 resume。
    """
    import torch.nn  # noqa: F401  （KC 已 import torch；这里仅提示依赖一致性）

    class AlphaBgTwoExpert(KC):
        """KnownCameraTwoExpert + E7 随机背景/alpha loss（官方仓一行不改）。"""

        def __init__(self, config):
            super().__init__(config)
            # ⚠️ OmegaConf DictConfig 缺键的 getattr 行为做防御性回退：
            #    老 yaml（E3 基线）没有这两键时，行为与 KC 完全一致（白背景/无 alpha loss）
            try:
                self._train_background = config.training.train_background
            except Exception:
                self._train_background = "white"
            try:
                self._alpha_dense_w = float(config.training.alpha_dense_loss_weight)
            except Exception:
                self._alpha_dense_w = 0.0

        def _render_and_compute_loss(self, gaussians, cameras, target_images):
            """覆盖官方 stage1.py:914-939：解包两路 + background + alpha loss。"""
            h, w = target_images.shape[-2:]
            with torch.autocast(device_type="cuda", enabled=False):
                renderings, alphas = GaussianRendererAlphaBg.apply(
                    gaussians.xyz, gaussians.feature, gaussians.scale,
                    gaussians.rotation, gaussians.opacity_precompute,
                    cameras.pred_t_c2w, cameras.pred_t_fxfycxcy, w, h,
                    self.sh_degree, self.near_plane, self.far_plane,
                    self._train_background,
                )
            renderings = renderings.permute(0, 1, 4, 2, 3).contiguous()  # (B,V,3,H,W)

            cam_info = {
                "pred_fxfycxcy": torch.cat(
                    [cameras.pred_i_fxfycxcy, cameras.pred_t_fxfycxcy], dim=1),
                "pred_c2w": torch.cat(
                    [cameras.pred_i_c2w, cameras.pred_t_c2w], dim=1),
                "gt_fxfycxcy": torch.cat(
                    [cameras.gt_i_fxfycxcy, cameras.gt_t_fxfycxcy], dim=1),
                "gt_c2w": torch.cat(
                    [cameras.gt_i_c2w, cameras.gt_t_c2w], dim=1),
            }
            loss_metrics = self.loss_computer(renderings, target_images, cam_info)

            # 🔴 配方一致性（本机代码审查补，2026-12-16）：2Xplat model.py:968-976
            #    的随机方向 opacity 正则必须保留——E3 配方含此项，缺了 E7 与 E3
            #    的变量就不干净（FineSplat 仓 stage1.py 无此项，易漏）。
            #    ⚠️ 张力注意：本项压 opacity（稀疏化），与 alpha_dense_loss
            #    （推 α→1）方向相反——保留是配方一致性要求，标注见方案文档 §9。
            import torch.nn.functional as F
            from src.model.sh_eval import _spherical_harmonics
            with torch.autocast(device_type="cuda", enabled=False):
                rand_dirs = F.normalize(torch.randn_like(gaussians.xyz), p=2, dim=-1)
                opacity_random = _spherical_harmonics(
                    self.opacity_degree, rand_dirs, gaussians.opacity,
                )
                opacity_random = opacity_random.sigmoid().mean()
            loss_metrics["opacity_loss"] = opacity_random * 0.001
            loss_metrics["loss"] = loss_metrics["loss"] + loss_metrics["opacity_loss"]

            if self._alpha_dense_w > 0.0:
                # |1−α|.mean() 结构先验（方案 §3）；alphas 是 apply 第二输出，
                # 梯度经 GaussianRendererAlphaBg.backward 的 grad_alphas 通路回流
                alpha_loss = (1.0 - alphas).abs().mean()
                loss_metrics.loss = loss_metrics.loss + self._alpha_dense_w * alpha_loss
                loss_metrics.alpha_dense_loss = alpha_loss
            # 监控键（判据「alpha 向 0/1 集中」的落点；detach 不参与梯度）
            loss_metrics.alpha_mean = alphas.detach().mean()
            loss_metrics.alpha_sat = (alphas.detach() - 0.5).abs().mean()

            return renderings, loss_metrics

    return AlphaBgTwoExpert


# ---------------------------------------------------------------------------
# 注册（与 12/12b 同款：共存于同一 ENTRY_MODULE）
# ---------------------------------------------------------------------------


def register(repo: str, verbose: bool = True) -> str:
    """注册 AlphaBgTwoExpert 到 src.commands.exp448_entry（与 KC 共存）。"""
    repo = os.path.abspath(repo)
    if not os.path.isfile(os.path.join(repo, "src", "model", "model.py")):
        raise FileNotFoundError(f"{repo} 不像 2Xplat 仓（缺 src/model/model.py）")
    if repo not in sys.path:
        sys.path.insert(0, repo)

    mod12 = _load_file("_reg12", _12_PATH)
    mod12.register(repo, verbose=False)   # KC 先注册进同一 ENTRY_MODULE

    # 复用已注册的 KC 类对象（同一对象，AlphaBg 是它的真子类）。
    # ⚠️ 不再二次 _make_class——每次调用都生成独立动态类对象，AlphaBg 会继承
    #    另一个 KC 实例而非 ENTRY_MODULE 里那个（issubclass 不成立；无害但不干净）。
    KC = sys.modules[ENTRY_MODULE].KnownCameraTwoExpert
    AlphaBgClass = _make_alpha_bg_class(KC)

    sys.modules[ENTRY_MODULE].AlphaBgTwoExpert = AlphaBgClass

    dotted = f"{ENTRY_MODULE}.{ENTRY_CLASS}"
    if verbose:
        print(f"✅ 已注册 {dotted}（与 KnownCameraTwoExpert 共存于 {ENTRY_MODULE}）")
        print(f"   class_name 请写: {dotted}")
    return dotted


# ---------------------------------------------------------------------------
# 自检（构造冒烟 + rand→ones 等价自检 + 形状/梯度冒烟）
# ---------------------------------------------------------------------------

def _make_mock_scene(device: str, B: int = 1, V: int = 2, N: int = 50):
    """构造可过 gsplat rasterization 的最小场景（B=1/V=2/N=50/16×16）。"""
    torch.manual_seed(777)
    H = W = 16
    sh_degree = 1
    D_color = (sh_degree + 1) ** 2  # 4
    xyz = (torch.rand(B, N, 3, device=device) - 0.5)
    xyz[..., 2] = xyz[..., 2] * 0.5 + 3.0  # 相机前方 +z（OpenCV 惯例）
    feature = torch.randn(B, N, D_color, 3, device=device) * 0.1
    scale = torch.full((B, N, 3), -2.0, device=device)
    rotation = torch.zeros(B, N, 4, device=device)
    rotation[..., 0] = 1.0
    opacity = (torch.randn(B, N, 1, 1, device=device) * 0.5
               ).unsqueeze(1).expand(B, V, N, 1, 1).contiguous()  # (B,V,N,D,1)
    c2ws = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(B, V, 1, 1)
    intr = torch.tensor([40.0, 40.0, 8.0, 8.0], device=device).view(1, 1, 4).repeat(B, V, 1)
    return dict(xyz=xyz, feature=feature, scale=scale, rotation=rotation,
                opacity=opacity, c2ws=c2ws, intr=intr, H=H, W=W, sh_degree=sh_degree)


def _run_once(scene: dict, background: str):
    """跑一次 apply + loss.backward()，返回 (renderings, alphas, opacity.grad)。

    leaf 化在内部做（每次调用独立），loss = MSE(rendering) + 0.03·|1−α|.mean()。
    """
    xyz = scene["xyz"].detach().requires_grad_()
    feature = scene["feature"].detach().requires_grad_()
    scale = scene["scale"].detach().requires_grad_()
    rotation = scene["rotation"].detach().requires_grad_()
    opacity = scene["opacity"].detach().requires_grad_()
    renderings, alphas = GaussianRendererAlphaBg.apply(
        xyz, feature, scale, rotation, opacity,
        scene["c2ws"], scene["intr"],
        scene["W"], scene["H"], scene["sh_degree"], 0.01, 1000000.0, background)
    loss = (renderings ** 2).mean() + 0.03 * (1.0 - alphas).mean()
    loss.backward()
    assert opacity.grad is not None, "opacity 没拿到梯度"
    return renderings.detach(), alphas.detach(), opacity.grad.detach()


def _selfcheck_render(device: str) -> int:
    """🔴 头号硬门：rand→ones 等价自检（验证 bg 传递链路，含 backward 复用 ctx）。

    gsplat CUDA 扩展探测：本机 env 的扩展可能未编译（`_C=None`，JIT 失败/无
    toolchain——本机是 eval 环境非训练环境），此时渲染自检降级跳过；**黄区
    gsplat 1.4 fork 扩展已编好（训练同款环境），14b 冒烟的同款自检是全量硬门**。

    判据：max|Δ| ≤ 1e-6（非逐位 torch.equal）——backward atomicAdd 累加顺序非
    确定，float32 梯度固有噪声 ≈1e-11（黄区实测 5.82e-11），逐位判定会偶发假
    失败；真分支差异 Δ=O(0.1)，容差区分度 5 个数量级。
    """
    scene = _make_mock_scene(device)
    try:
        GaussianRendererAlphaBg.render(
            scene["xyz"][0], scene["feature"][0], scene["scale"][0],
            scene["rotation"][0], scene["opacity"][0, 0],
            scene["c2ws"][0, 0], scene["intr"][0, 0],
            scene["W"], scene["H"], scene["sh_degree"], 0.01, 1000000.0,
        )
    except AttributeError as e:
        if "NoneType" in str(e):
            print("  ⚠️ 本机 gsplat CUDA 扩展不可用（_C=None，JIT 未编译）——"
                  "渲染自检降级跳过；**必须在黄区（14b 冒烟）跑同款自检再开训**")
            return 0
        raise

    print("  [1/3] 等价自检：white 分支 vs random 分支（rand 强制成 ones）…")
    r_w, a_w, g_w = _run_once(scene, "white")
    _orig_rand = torch.rand
    torch.rand = lambda *args, **kwargs: torch.ones(*args, **kwargs)
    try:
        r_r, a_r, g_r = _run_once(scene, "random")
    finally:
        torch.rand = _orig_rand
    # ⚠️ 判据 = max|Δ| ≤ TOL，不是 torch.equal 逐位一致（黄区实测 2026-12-16 修正）：
    # backward 的 atomicAdd 累加顺序非确定 → float32 梯度有固有噪声 eps·|grad|
    # ≈ 1e-11 量级（实测 5.82e-11），torch.equal 必然偶发假失败。真正的 bg 链路
    # 分支差异（头号坑）的 Δ 是 O(0.1)（bg 项完全不同），与噪声差 9 个数量级——
    # TOL=1e-6 比噪声大 1000 倍稳定放行、比真分歧小 5 个数量级可靠拦截。
    TOL = 1e-6
    for name, x, y in (("renderings", r_w, r_r), ("alphas", a_w, a_r),
                       ("opacity.grad", g_w, g_r)):
        delta = float((x - y).abs().max())
        if delta > TOL:
            print(f"  ❌ {name} 不一致（max|Δ|={delta:.3e} > {TOL}）——"
                  f"bg 传递链路有分支差异，backward 复用 ctx 疑似失效")
            return 1
        print(f"  ✅ {name} 一致（max|Δ|={delta:.3e} ≤ {TOL}，atomic 噪声容差内）")

    print("  [2/3] 形状冒烟：random 分支真实 rand（恢复后）…")
    renderings, alphas = GaussianRendererAlphaBg.apply(
        scene["xyz"].detach().requires_grad_(), scene["feature"].detach().requires_grad_(),
        scene["scale"].detach().requires_grad_(), scene["rotation"].detach().requires_grad_(),
        scene["opacity"].detach().requires_grad_(),
        scene["c2ws"], scene["intr"],
        scene["W"], scene["H"], scene["sh_degree"], 0.01, 1000000.0, "random")
    assert renderings.shape == (1, 2, 16, 16, 3), f"renderings 形状错: {renderings.shape}"
    assert alphas.shape == (1, 2, 16, 16, 1), f"alphas 形状错: {alphas.shape}"
    alphas_d = alphas.detach()  # 先 detach 再转 scalar，避免 UserWarning（黄区实测 447 行）
    assert float(alphas_d.min()) >= 0.0 and float(alphas_d.max()) <= 1.0, "alphas 超 [0,1]"
    print(f"  ✅ 形状 (1,2,16,16,3)+(1,2,16,16,1)，alphas∈[{float(alphas_d.min()):.3f},"
          f"{float(alphas_d.max()):.3f}]")

    print("  [3/3] alpha 梯度通路：loss 只用 |1−α| 项，opacity.grad 应非零有限…")
    opacity = scene["opacity"].detach().requires_grad_()
    renderings, alphas = GaussianRendererAlphaBg.apply(
        scene["xyz"].detach().requires_grad_(), scene["feature"].detach().requires_grad_(),
        scene["scale"].detach().requires_grad_(), scene["rotation"].detach().requires_grad_(),
        opacity, scene["c2ws"], scene["intr"],
        scene["W"], scene["H"], scene["sh_degree"], 0.01, 1000000.0, "random")
    alpha_only = (1.0 - alphas).abs().mean()
    alpha_only.backward()
    if opacity.grad is None or not torch.isfinite(opacity.grad).all():
        print("  ❌ opacity.grad 为 None 或非有限——alpha 梯度通路断")
        return 1
    if float(opacity.grad.abs().max()) == 0.0:
        print("  ❌ opacity.grad 全零——alpha loss 对 opacity 无梯度，两路通路断")
        return 1
    print(f"  ✅ opacity.grad 非零有限（max|grad|={float(opacity.grad.abs().max()):.3e}）")
    return 0


def _selfcheck(repo: str, cfg_path: str) -> int:
    """构造冒烟 + 渲染自检（不跑训练）。"""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(cfg_path)
    # ⚠️ chdir 到 repo 根：LossComputer 的 VGG 用相对路径
    #   pretrained_weights/imagenet-vgg-verydeep-19.mat（与 12b 同款处理）
    os.chdir(repo)
    # ⚠️ 本机 2Xplat clone 无 pretrained_weights/（VGG .mat）——自检构造绕开
    #   PerceptualLoss；黄区有权重（14b/15b 已检查），正式训练不受此 override
    #   影响（只改内存值，不回写 yaml）。
    if float(getattr(cfg.training, "perceptual_loss_weight", 0.0)) > 0.0:
        cfg.training.perceptual_loss_weight = 0.0
        print("  ⚠️ 自检构造绕开 perceptual_loss（本机无 VGG 权重；黄区不受影响）")
    kc = _load_file("_kc11_s", _KC_PATH)
    KC = kc._make_class(repo)
    AlphaBgClass = _make_alpha_bg_class(KC)

    print("🚀 12c 自检：构造 AlphaBgTwoExpert…")
    m = AlphaBgClass(cfg)

    # ── 参数同构（E3 ckpt 可直接 resume 的前置）──
    # 硬判据 = 与 KC 参考实例键集一致（同一 cfg 构造，含本自检的 VGG override）；
    # 「229」是 11 号的绝对口径（含 VGG 66 键），绕开 VGG 时本自检期望 = KC 参考值。
    n_all = len(m.state_dict())
    n_pose = sum(1 for k in m.state_dict() if k.startswith("pose_regressor"))
    kc_ref = KC(cfg)
    n_ref = len(kc_ref.state_dict())
    print(f"  参数张量总数 {n_all}（KC 参考实例 {n_ref}；11 号绝对口径 229 含 VGG 66 键，"
          f"本自检绕开 VGG 时期望 = KC 参考值）")
    if n_pose != 0:
        print(f"❌ pose_regressor 未被排除，实得 {n_pose} 键")
        return 1
    if set(kc_ref.state_dict().keys()) != set(m.state_dict().keys()):
        only_kc = set(kc_ref.state_dict().keys()) - set(m.state_dict().keys())
        only_ab = set(m.state_dict().keys()) - set(kc_ref.state_dict().keys())
        print(f"❌ state_dict 键集与 KC 不同构（KC 独有 {len(only_kc)} / AlphaBg 独有 {len(only_ab)}）")
        return 1
    if any("train_background" in k or "alpha_dense" in k for k in m.state_dict()):
        print("❌ 非参数属性混进了 state_dict——ckpt 同构被破坏")
        return 1
    print("  ✅ state_dict 与 KC 完全同构（E3 ckpt 可 resume）；非参数属性未进 state_dict")

    # ── config 读取（防御性回退的验证）──
    print(f"  config 读取：train_background={m._train_background!r}  "
          f"alpha_dense_loss_weight={m._alpha_dense_w}")
    if m._train_background not in ("white", "random", "rand"):
        print(f"❌ train_background 非法值 {m._train_background!r}")
        return 1
    if m._alpha_dense_w < 0.0:
        print(f"❌ alpha_dense_loss_weight 负数 {m._alpha_dense_w}")
        return 1
    print("  ✅ config 两键读取正常（缺键回退路径见 __init__ 的 try/except）")

    # ── 渲染自检（需 CUDA；CPU 环境跳过并提示）──
    if not torch.cuda.is_available():
        print("  ⚠️ 无 CUDA——跳过渲染自检（rand→ones 等价/形状/梯度通路）")
        print("     → 必须在有 GPU 的环境（WSL/黄区）重跑一次本自检再开训")
        return 0
    rc = _selfcheck_render("cuda")
    if rc != 0:
        return rc

    print(f"🎉 12c 自检全过。class_name: {ENTRY_MODULE}.{ENTRY_CLASS}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaBgTwoExpert 注册器自检")
    ap.add_argument("--repo", required=True, help="2Xplat 仓路径")
    ap.add_argument("--cfg", required=True, help="alpha_bg yaml 路径")
    args = ap.parse_args()
    return _selfcheck(os.path.abspath(args.repo), os.path.abspath(args.cfg))


if __name__ == "__main__":
    sys.exit(main())

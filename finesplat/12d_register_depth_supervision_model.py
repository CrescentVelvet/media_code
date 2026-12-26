#!/usr/bin/env python3
"""12d_register_depth_supervision_model.py —— E6 深度监督（GT depth supervision）的模型注册器。

方案：finesplat/ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md §3。模型类 = DepthSupervisedTwoExpert
（继承 KnownCameraTwoExpert 薄壳，E3 C80K state_dict 同构、可直接暖启）。官方仓 model.py 一行不改：

  · dist 暴露：不修改 predict_gaussians / GaussianField，而是在 loss 处从 xyz 反推
    `dist = ‖xyz − 光心‖`。依据：xyz = ray_o + dist·ray_d，ray_d 单位向量（model.py:618-621），
    所以 ‖xyz − ray_o‖ ≡ dist，梯度链与直接取 dist 完全相同。
  · depth loss：方案 §3.2 —— 归一化 L1（÷max_dist）、GT 先 nan_to_num、按有深度像素平均；
    报告指标 depth_mae_m（米制，÷scale_f）与 depth_delta1（δ<1.25）。
  · 冒烟梯度日志：HISI_B200_DEPTH_GRAD_LOG=N 时每 N 步打印 l2_loss / depth_loss 以及两者
    对 dist 的梯度范数（weight=1 口径），用于按方案 §8 步骤 3 定 depth_loss_weight。
  · 退化：data.depth_mode≠on 或 training.depth_loss_weight=0 或输入无深度键 → 与 KC 路径逐位相同。
    ⚠️ depth_mode 在 **data** 段（与数据侧补丁、01g 12.6 同一个键，单一事实源）；
    depth_loss_weight 在 training 段。2026-12-17 审查修：原先误读 training.depth_mode，
    E6 yaml 下会静默回退 off → 深度 loss 永不生效。

数据侧（dynamic_dataset.py 深度加载 + train.py 三键透传）走补丁
`patches/2xplat_exp448_depth_supervision.patch`（11 号打，标记 [exp448-depth]）。

用法：
    python 12d_register_depth_supervision_model.py --repo /path/2Xplat --cfg <depth_supervision.yaml>
    register(repo)  # 之后 class_name 即可指向 DepthSupervisedTwoExpert
"""
import argparse
import importlib.util
import os
import sys

import torch

ENTRY_MODULE = "src.commands.exp448_entry"
ENTRY_CLASS = "DepthSupervisedTwoExpert"
DEPTH_KEYS = ("depth", "depth_valid", "depth_scale_f")
GRAD_LOG_ENV = "HISI_B200_DEPTH_GRAD_LOG"
# E6-2-A2 对照臂（2026-12-23）：=1 时 RGB / perceptual / opacity 正则全部不进总损失，只保留 depth loss。
# 仍渲染并跑 loss_computer，是为了保留日志里的 psnr / l2 等键（训练循环按 .items() 全量写 tb）。
DEPTH_ONLY_ENV = "HISI_B200_DEPTH_ONLY"
# V1（E6-2 §1.6，B1 / B2 都开）：渲染器拿到的 xyz 是 detach 副本，RGB / perceptual / opacity 正则对位置零梯度；
# 深度监督仍走原 xyz（recover_dist_map 用的是 gaussians.xyz，不是渲染副本）。
RENDER_DETACH_ENV = "HISI_B200_RENDER_XYZ_DETACH"
# B2 专属（E6-2 §1.3）：load_ckpt 之后把 gaussian_decoder 里颜色 SH 各列的权重行清零（解码器 bias=False，无偏置可清）。
# 必须在 load_ckpt 之后做——train.py 顺序是 Model(config) → load_ckpt → deepcopy(ema)，写在 __init__ 会被权重覆盖。
COLOR_ZERO_INIT_ENV = "HISI_B200_COLOR_ZERO_INIT"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_12_PATH = os.path.join(SCRIPT_DIR, "12_register_known_camera_model.py")


def _load_file(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 纯函数（可独立自检）
# ---------------------------------------------------------------------------


def recover_dist_map(xyz: torch.Tensor, i_c2w: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """从高斯中心反推逐输入 cell 的沿射线距离 dist，返回 (B, V, H, W)。

    xyz 形状 (B, V·H·W, 3)，N 维排列为 (v, y, x)（model.py:508-514 的 rearrange 顺序）。
    这里的 H/W 是**高斯网格**的尺寸 = 图像尺寸 ÷ gaussian_stride（gpp64/stride 1 时等于图像尺寸；
    gpp16/stride 2 时是 H/2 × W/2，一个高斯管 2×2 像素）。调用方负责把 GT 按 stride 降采样到同一网格。
    """
    b, n, _ = xyz.shape
    v = i_c2w.shape[1]
    if n != v * h * w:
        raise ValueError(f"xyz N={n} 与 V·H·W={v * h * w}（V={v}, H={h}, W={w}）不符")
    cam = i_c2w[:, :, :3, 3].to(xyz.dtype)                      # (B, V, 3) 光心
    rel = xyz.view(b, v, h, w, 3) - cam[:, :, None, None, :]
    return rel.norm(dim=-1)


def downsample_gt_to_cells(gt: torch.Tensor, valid: torch.Tensor, stride: int):
    """把逐像素 GT / valid 降到高斯网格：取每个 stride×stride cell 的**中心像素**（NEAREST）。

    高斯 j 的射线起点在连续坐标 (j+0.5)·stride（model.py `_compute_offset_rays`，可学习偏移限制在 cell 内），
    对应像素索引 j·stride + stride//2。stride=1 时原样返回（E6 全系口径不变）。
    """
    s = int(stride)
    if s <= 1:
        return gt, valid
    o = s // 2
    return gt[..., o::s, o::s], valid[..., o::s, o::s]


def depth_supervision(dist_map, gt_depth, valid, max_dist):
    """方案 §3.2：归一化 L1。返回 (loss_norm, mae_per_sample, delta1, n_valid_per_sample)。

    · gt_depth 为归一化场景单位（米 × scale_f）；loss = mean(|dist−gt|) / max_dist。
    · NaN/Inf/≤0 像素一律无效；先 nan_to_num —— NaN×0 仍是 NaN，掩码挡不住。
    · mae_per_sample / delta1 为逐样本（B,），正式评测再按 scale_f 换回米。
    """
    # GT 落在 dist 可表示区间之外（≥0.95·max_dist）的像素判无效：dist=500·σ(logit) 上限 500，
    # 这类像素若参与 L1，会把 logit 推向顶部饱和区且永远差一截（2026-12-17 黄区 82 号实测：
    # 近静止窗口 p95 可达 1280；默认窗口最坏 493.5 已贴上限）。
    valid = valid.to(torch.bool) & torch.isfinite(gt_depth) & (gt_depth > 0) & (gt_depth < 0.95 * max_dist)
    gt_depth = torch.nan_to_num(gt_depth, nan=0.0, posinf=0.0, neginf=0.0)
    abs_err = (dist_map - gt_depth).abs()
    n_valid = valid.sum(dim=tuple(range(1, valid.dim())))              # (B,)
    denom = n_valid.clamp(min=1)
    err_sum = (abs_err * valid).sum(dim=tuple(range(1, valid.dim())))  # (B,)
    ratio = dist_map.clamp(min=1e-6) / gt_depth.clamp(min=1e-6)
    hit = ((torch.maximum(ratio, 1.0 / ratio) < 1.25) & valid).sum(dim=tuple(range(1, valid.dim())))
    loss = err_sum.sum() / n_valid.sum().clamp(min=1) / max_dist
    return loss, err_sum / denom, hit / denom, n_valid


def _make_depth_class(KC):
    """生成 DepthSupervisedTwoExpert：KC 薄壳 + E6 depth loss（官方仓 model.py 不改）。"""

    class DepthSupervisedTwoExpert(KC):
        """KnownCameraTwoExpert + E6 GT 深度监督。新增属性均为普通 Python 属性，不进 state_dict。"""

        def __init__(self, config):
            super().__init__(config)
            try:
                self._depth_mode = str(config.data.depth_mode).lower()
            except Exception:
                self._depth_mode = "off"
            try:
                self._depth_w = float(config.training.depth_loss_weight)
            except Exception:
                self._depth_w = 0.0
            self._depth_input = {}
            # 冒烟梯度日志：每 N 步一次（weight=1 口径），0=关
            self._grad_log_every = int(os.environ.get(GRAD_LOG_ENV, "0") or 0)
            self._depth_only = os.environ.get(DEPTH_ONLY_ENV, "0") == "1"
            self._render_detach = os.environ.get(RENDER_DETACH_ENV, "0") == "1"
            self._color_zero_init = os.environ.get(COLOR_ZERO_INIT_ENV, "0") == "1"
            self._depth_step = 0
            if self._render_detach:
                print(f"🧪 [E6-2 V1] 渲染侧 xyz detach 已开（{RENDER_DETACH_ENV}=1）：RGB 对位置零梯度，深度仍训几何")
            if self._color_zero_init:
                print(f"🧪 [E6-2-B2] 颜色列零初始化已开（{COLOR_ZERO_INIT_ENV}=1）：load_ckpt 之后清零 gaussian_decoder 颜色行")
            if self._depth_only:
                # A2 的总损失只有深度项：depth_mode 没开或 w=0 时 loss 恒为 xyz.sum()*0，训练会静默空转，
                # 所以在构造期就拒绝，而不是等 60K 步后从日志发现。
                if self._depth_mode != "on" or self._depth_w <= 0.0:
                    raise SystemExit(
                        f"❌ [E6-2-A2] {DEPTH_ONLY_ENV}=1 但 depth_mode={self._depth_mode!r} / "
                        f"depth_loss_weight={self._depth_w}：总损失将为 0，拒绝启动"
                    )
                print(f"🧪 [E6-2-A2] depth-only 模式：RGB / perceptual / opacity 正则不进总损失（{DEPTH_ONLY_ENV}=1）")
            self._warned_no_depth = False

        def load_ckpt(self, load_path: str):
            """B2：super().load_ckpt 载入 A2 权重后再清颜色行（顺序见 train.py:38-42，ema 在此之后 deepcopy）。"""
            rc = super().load_ckpt(load_path)
            if rc == 0 and self._color_zero_init:
                self._zero_color_rows()
            return rc

        def _zero_color_rows(self) -> int:
            """把 gaussian_decoder 输出里 feature（颜色 SH）各列对应的权重行清零，返回清零行数。

            解码器输出按 (ph pw d) 排布、每高斯 23 行 = depth 1 + offset 2 + feature 12 + scale 3 + rot 4 + opacity 1
            （feature 列数由 shape 反推，不写死 12）。行号 = (ph·side + pw)·23 + d，d ∈ [3, 3+feature)。
            """
            import torch as _t
            w = None
            for n, p in self.named_parameters():
                if n.endswith("gaussian_decoder.1.weight"):
                    w = p
            if w is None:
                raise SystemExit("❌ [E6-2-B2] 找不到 gaussian_decoder.1.weight，无法零初始化")
            side = int(self.appearance_expert.gaussian_side)
            per = w.shape[0] // (side * side)
            if w.shape[0] != side * side * per or per <= 11:
                raise SystemExit(f"❌ [E6-2-B2] 解码器行数 {w.shape[0]} 与 side={side} 不符")
            feat = per - 11
            rows = [(ph * side + pw) * per + d for ph in range(side) for pw in range(side) for d in range(3, 3 + feat)]
            with _t.no_grad():
                w[rows, :] = 0.0
            print(f"🧪 [E6-2-B2] 颜色列零初始化：清零 {len(rows)} 行（side={side}, feature={feat} 列/高斯），"
                  f"其余 {w.shape[0] - len(rows)} 行保留 A2 权重")
            return len(rows)

        def _render_field(self, gaussians):
            """V1：返回交给光栅化器的 GaussianField——xyz 为 detach 副本，其余字段原样。"""
            if not self._render_detach:
                return gaussians
            from dataclasses import replace
            return replace(gaussians, xyz=gaussians.xyz.detach())

        def forward(self, input_data_dict: dict, target_data_dict: dict):
            # 官方 forward 不接收深度；这里旁路暂存，供 _render_and_compute_loss 取用
            self._depth_input = {k: input_data_dict[k] for k in DEPTH_KEYS if k in input_data_dict}
            return super().forward(input_data_dict, target_data_dict)

        def _render_and_compute_loss(self, gaussians, cameras, target_images):
            """与官方 model.py:943-978 同款，仅当深度监督开启时在末尾追加 depth loss。"""
            import torch.nn.functional as F
            from src.model.gaussians import GaussianRenderer
            from src.model.sh_eval import _spherical_harmonics

            h, w = target_images.shape[-2:]
            with torch.autocast(device_type="cuda", enabled=False):
                _g = self._render_field(gaussians)
                renderings = GaussianRenderer.apply(
                    _g.xyz, _g.feature, _g.scale,
                    _g.rotation, _g.opacity_precompute,
                    cameras.pred_t_c2w, cameras.pred_t_fxfycxcy, w, h,
                    self.sh_degree, self.near_plane, self.far_plane,
                )
            renderings = renderings.permute(0, 1, 4, 2, 3).contiguous()

            cam_info = {
                "pred_fxfycxcy": torch.cat([cameras.pred_i_fxfycxcy, cameras.pred_t_fxfycxcy], dim=1),
                "pred_c2w": torch.cat([cameras.pred_i_c2w, cameras.pred_t_c2w], dim=1),
                "gt_fxfycxcy": torch.cat([cameras.gt_i_fxfycxcy, cameras.gt_t_fxfycxcy], dim=1),
                "gt_c2w": torch.cat([cameras.gt_i_c2w, cameras.gt_t_c2w], dim=1),
            }
            loss_metrics = self.loss_computer(renderings, target_images, cam_info)

            if not self._depth_only:
                with torch.autocast(device_type="cuda", enabled=False):
                    rand_dirs = F.normalize(torch.randn_like(gaussians.xyz), p=2, dim=-1)
                    opacity_random = _spherical_harmonics(
                        self.opacity_degree, rand_dirs, gaussians.opacity,
                    )
                    opacity_random = opacity_random.sigmoid().mean()

                loss_metrics["opacity_loss"] = opacity_random * 0.001
                loss_metrics["loss"] = loss_metrics["loss"] + loss_metrics["opacity_loss"]
            else:
                # A2：RGB 各项只留作日志，不进总损失。总损失先置为与 xyz 相连的 0，保证无深度样本的
                # batch（DL3DV 20%） backward 仍有计算图；随后由 _add_depth_loss 加上深度项。
                loss_metrics["rgb_excluded"] = loss_metrics["loss"].detach()
                loss_metrics["loss"] = gaussians.xyz.sum() * 0.0
                if not self._depth_input and not self._warned_no_depth:
                    self._warned_no_depth = True
                    print("⚠️ [E6-2-A2] 本 batch 输入里没有 depth 三键（不是 valid=0，是键缺失）——"
                          "若持续出现，说明数据补丁/清单有误，A2 会在零损失上空转")

            if self._depth_mode == "on" and self._depth_w > 0.0 and self._depth_input:
                loss_metrics = self._add_depth_loss(loss_metrics, gaussians, cameras)
            return renderings, loss_metrics

        def _add_depth_loss(self, loss_metrics, gaussians, cameras):
            """方案 §3.2：dist 来自 xyz 反推；GT 归一化场景单位；报告指标换回米制。"""
            di = self._depth_input
            # 与官方渲染/SH 同款：深度链路强制 fp32（外层若是 bf16 autocast，norm/abs 会被提升，这里显式关掉更稳）
            with torch.autocast(device_type="cuda", enabled=False):
                gt = di["depth"].float()
                valid = di["depth_valid"].float()
                h, w = gt.shape[-2:]
                # stride 感知（2026-12-23，E6-2 r0 从 E8-1 768²/gpp16 续训）：gpp16 下一个高斯管 2×2 像素，
                # N = V·(H/2)·(W/2)，dist_map 与 GT 都要落到高斯网格上；gpp64 时 stride=1，行为与此前逐位相同。
                _stride = int(getattr(self.appearance_expert, "gaussian_stride", 1) or 1)
                gt, valid = downsample_gt_to_cells(gt, valid, _stride)
                h, w = gt.shape[-2:]
                dist_map = recover_dist_map(gaussians.xyz, cameras.pred_i_c2w, h, w)
                loss, mae, delta1, n_valid = depth_supervision(
                    dist_map, gt.squeeze(2), valid.squeeze(2), self.max_dist,
                )
                # 数据集按视角返回 scale_f（同一窗口内各视角同值）→ collate 后 (B,V)；取每样本第一个
                sf = di["depth_scale_f"].float()
                sf = sf[:, 0] if sf.dim() > 1 else sf                      # (B,)
                has = n_valid > 0
                # 日志口径：batch 内有深度样本的平均；正式评测按样本换回米再聚合（方案 §3.2）
                loss_metrics["depth_loss"] = loss.detach()
                loss_metrics["depth_mae_m"] = (
                    ((mae / sf.clamp(min=1e-12)) * has).sum() / has.sum().clamp(min=1)
                ).detach()
                loss_metrics["depth_delta1"] = ((delta1 * has).sum() / has.sum().clamp(min=1)).detach()
                loss_metrics["depth_valid_frac"] = (
                    n_valid / max(1, h * w * gt.shape[1])
                ).mean().detach()

                # 冒烟：l2_loss / depth_loss 的梯度范数（weight=1 口径），**在 xyz 节点测**。
                # 🔴 2026-12-17 黄区首跑踩坑：原先对 dist_map 测 l2 梯度，但 dist_map 是 xyz 的
                #    下游（反推量），渲染路径不经过它 → l2 对 dist_map 无依赖 → 恒为 0，ratio 无意义。
                #    depth loss 仍算在 dist_map 上，但梯度按链式法则也在 xyz 处取：‖∂depth/∂xyz‖。
                #    dist→xyz 是单位向量映射（保范），两路在 xyz 上比较公平。
                self._depth_step += 1
                if (
                    self._grad_log_every > 0
                    and self._depth_step % self._grad_log_every == 0
                    and gaussians.xyz.requires_grad
                ):
                    try:
                        _xyz = gaussians.xyz
                        g_d = torch.autograd.grad(loss, _xyz, retain_graph=True, allow_unused=True)[0]
                        g_r = torch.autograd.grad(
                            loss_metrics["l2_loss"], _xyz, retain_graph=True, allow_unused=True)[0]
                        gn_d = g_d.norm().detach() if g_d is not None else _xyz.new_zeros(())
                        gn_r = g_r.norm().detach() if g_r is not None else _xyz.new_zeros(())
                        loss_metrics["depth_grad_norm"] = gn_d
                        loss_metrics["l2_grad_norm_at_xyz"] = gn_r
                        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                            if self._render_detach:
                                # V1 下 l2 与 xyz 断开：g_r 为 None 或 0 是「V1 已生效」的证据，不再打 ratio
                                v1_ok = (g_r is None) or float(gn_r) == 0.0
                                print(f"🧪 [E6 grad] step={self._depth_step} l2_loss={float(loss_metrics['l2_loss']):.5f} "
                                      f"depth_loss(w=1)={float(loss):.6f} ‖∂depth/∂xyz‖={float(gn_d):.4e} "
                                      f"V1={'OK' if v1_ok else 'NOT_OK'}（‖∂l2/∂xyz‖={float(gn_r):.3e}，应为 0）")
                            else:
                                print(f"🧪 [E6 grad] step={self._depth_step} l2_loss={float(loss_metrics['l2_loss']):.5f} "
                                      f"depth_loss(w=1)={float(loss):.6f} "
                                      f"‖∂l2/∂xyz‖={float(gn_r):.4e} ‖∂depth/∂xyz‖={float(gn_d):.4e} "
                                      f"ratio={float(gn_d) / max(float(gn_r), 1e-12):.4f}")
                    except Exception as _e:  # noqa: BLE001
                        print(f"⚠️ [E6 grad] 梯度日志失败（{_e.__class__.__name__}: {_e}），已自动关闭")
                        self._grad_log_every = 0

            loss_metrics["loss"] = loss_metrics["loss"] + self._depth_w * loss
            return loss_metrics

    return DepthSupervisedTwoExpert


def register(repo: str, verbose: bool = True) -> str:
    """注册 DepthSupervisedTwoExpert 到 src.commands.exp448_entry（与 KC 共存）。"""
    repo = os.path.abspath(repo)
    if not os.path.isfile(os.path.join(repo, "src", "model", "model.py")):
        raise FileNotFoundError(f"{repo} 不像 2Xplat 仓（缺 src/model/model.py）")
    if repo not in sys.path:
        sys.path.insert(0, repo)

    mod12 = _load_file("_reg12d", _12_PATH)
    mod12.register(repo, verbose=False)   # KC 先注册进同一 ENTRY_MODULE
    KC = sys.modules[ENTRY_MODULE].KnownCameraTwoExpert
    sys.modules[ENTRY_MODULE].DepthSupervisedTwoExpert = _make_depth_class(KC)
    dotted = f"{ENTRY_MODULE}.{ENTRY_CLASS}"
    if verbose:
        print(f"✅ 已注册 {dotted}（与 KnownCameraTwoExpert 共存于 {ENTRY_MODULE}）")
        print(f"   class_name 请写: {dotted}")
    return dotted


# ---------------------------------------------------------------------------
# 自检（CPU 即可）：① dist 反推与 ray 数学一致 ② depth loss 的 NaN/掩码/米制口径
# ③ _add_depth_loss 端到端（假 gaussians/cameras，不走渲染器）
# ---------------------------------------------------------------------------


def _selfcheck(repo: str, cfg_path: str) -> int:
    from omegaconf import OmegaConf
    from types import SimpleNamespace

    # 官方 PerceptualLoss 按相对路径 pretrained_weights/… 读 VGG19（loss.py:107），cwd 必须是仓根；
    # 否则会触发隐式 wget 留下半截文件（2026-12-17 黄区 15 号踩坑）。
    os.chdir(repo)
    cfg = OmegaConf.load(cfg_path)
    cfg.data.resize_h = cfg.data.resize_w = 448
    cfg.model.patch_size = 8
    # 2026-12-23：不再把 gpp 强制成 64——那会让 stride 2（gpp16，E8-1 / E6-2 r0）的整合路径永远走不到。
    # 自检用配置里的 gpp 构造，整合用例按真实 stride 跑；448² 下 gpp16 比 gpp64 更省。
    dotted = register(repo, verbose=True)
    Model = sys.modules[ENTRY_MODULE].DepthSupervisedTwoExpert
    m = Model(cfg)
    n_pose = sum(1 for k in m.state_dict() if k.startswith("pose_regressor"))
    if n_pose:
        print("❌ pose_regressor 未被排除")
        return 1
    _n_sd = len(m.state_dict())
    print(f"✅ 构造成功：外观分支 {_n_sd} 键（perceptual=0.2 时 229；自检若 override 为 0 则 163，少的是 VGG19）")
    # ⚠️ 开关必须真的从 yaml 读到（2026-12-17 审查：曾误读 training.depth_mode → 静默 off，实验白跑）
    _dm_cfg = str(cfg.data.get("depth_mode", "off")).lower()
    _dw_cfg = float(cfg.training.get("depth_loss_weight", 0.0))
    if _dm_cfg == "on" and (m._depth_mode != "on" or m._depth_w <= 0.0):
        print(f"❌ yaml data.depth_mode=on 但模型侧读到 mode={m._depth_mode!r} w={m._depth_w}——深度 loss 不会生效")
        return 1
    print(f"✅ 开关一致：data.depth_mode={m._depth_mode!r} training.depth_loss_weight={m._depth_w}")

    # ⓪ 静态等价：weight=0 时走的是「官方 _render_and_compute_loss 原文 + 末尾可选 depth 块」。
    #    把官方函数源码（去注释/空白、统一 F. 别名）作为子序列在覆盖版里逐行核对——
    #    官方仓升级导致两边漂移时立刻报，比「文档里写 sanity check 必做」可靠。
    import inspect
    import re as _re
    from src.model.model import TwoExpertModel

    def _norm_src(fn):
        out = []
        _started = False   # 跳过多行 def 签名与 docstring，从函数体第一行开始比
        for _line in inspect.getsource(fn).splitlines():
            if not _started:
                if _line.lstrip().startswith('"""'):
                    _started = True
                continue
            # V1 把渲染入参改成 `_g.xxx`（V1 关时 _g is gaussians，语义与官方逐位相同），比对时还原成官方写法
            _line = _re.sub(r"\s+#.*$", "", _line).replace("torch.nn.functional.", "F.").replace("_g.", "gaussians.").strip()
            if _line:
                out.append(_line)
        return out

    _off, _sub = _norm_src(TwoExpertModel._render_and_compute_loss), _norm_src(Model._render_and_compute_loss)
    _it = iter(_sub)
    _missing = None
    for _l in _off:
        if not any(_l == _s for _s in _it):
            _missing = _l
            break
    _is_subseq = _missing is None
    if not _is_subseq:
        print(f"❌ 覆盖版 _render_and_compute_loss 与官方原文不一致（weight=0 的逐位等价前提被破坏）")
        print(f"   首个未匹配的官方行：{_missing!r}")
        return 1
    print(f"✅ 静态等价：官方 _render_and_compute_loss 函数体 {len(_off)} 行均为覆盖版子序列"
          f"（覆盖版 {len(_sub)} 行，多出的 {len(_sub) - len(_off)} 行 = import + depth 块）")

    # ① ray 数学：xyz = rayo + 2.5·rayd → recover == 2.5
    h = w = 448
    stride = m.appearance_expert.gaussian_stride
    gh, gw = h // stride, w // stride
    fx = torch.tensor([[[400.0, 400.0, 224.0, 224.0]]])
    c2w = torch.eye(4)[None, None].clone()
    offset = torch.zeros(1, gh * gw, 2)
    rayo, rayd = m.appearance_expert._compute_offset_rays(fx, c2w, h, w, offset)
    xyz = rayo + 2.5 * rayd
    dist = recover_dist_map(xyz, c2w, gh, gw)
    err = (dist - 2.5).abs().max().item()
    print(f"  dist 反推误差 = {err:.2e}（应 ~1e-6）")
    if err > 1e-4:
        print("❌ dist 反推与 ray 数学不一致")
        return 1

    # ①b stride 降采样：gpp16（stride 2）时取 cell 中心像素；用像素索引当值，核对取到的是 2g+1
    _gt = torch.arange(8).float()[None, None, None, :].expand(1, 1, 1, 8, 8).contiguous()
    _vd = torch.ones_like(_gt)
    _g2, _v2 = downsample_gt_to_cells(_gt, _vd, 2)
    _ok = _g2.shape[-2:] == (4, 4) and bool((_g2[..., 0, :] == torch.tensor([1., 3., 5., 7.])).all())
    _ok = _ok and _v2.shape == _g2.shape
    _g1, _ = downsample_gt_to_cells(_gt, _vd, 1)
    _ok = _ok and _g1.shape == _gt.shape and bool((_g1 == _gt).all())
    print(f"  GT→cell 降采样（stride 2 取中心像素 2g+1；stride 1 原样）：{'✅' if _ok else '❌'}（当前模型 stride={stride}）")
    if not _ok:
        return 1

    # ①c 整合用例（2026-12-23）：用真实模型的 stride 走一遍 _add_depth_loss 的路径
    #     （downsample_gt_to_cells → recover_dist_map → depth_supervision），GT 由已知 dist 按 cell 复制到像素级，
    #     loss 应 ≈0；再挖掉一个 cell，n_valid 应少 1。①只验 ray 数学，①b 只验纯函数，这里验三者接起来。
    _h = _w = 32 * stride
    _gh, _gw = _h // stride, _w // stride
    _rayo, _rayd = m.appearance_expert._compute_offset_rays(
        fx, c2w, _h, _w, torch.zeros(1, _gh * _gw, 2))
    _d = 1.0 + 2.0 * torch.rand(1, _gh * _gw, 1)                  # (1, N, 1) ∈ (1,3)
    _xyz = _rayo + _d * _rayd                                       # (1, N, 3)
    _gt_pix = _d.view(1, 1, _gh, _gw).repeat_interleave(stride, -2).repeat_interleave(stride, -1)  # (1,1,H,W)
    _gt_pix = _gt_pix[:, :, None]                                   # (1,1,1,H,W)
    _va_pix = torch.ones_like(_gt_pix)
    _va_pix[..., :stride, :stride] = 0.0                            # 挖掉左上角一个 cell
    _g, _v = downsample_gt_to_cells(_gt_pix, _va_pix, stride)
    _dm = recover_dist_map(_xyz, c2w, _h // stride, _w // stride)
    _loss, _mae, _d1, _nv = depth_supervision(_dm, _g.squeeze(2), _v.squeeze(2), 500.0)
    _ok = bool((_dm - _d.view(1, 1, _gh, _gw)).abs().max() < 1e-4) and abs(float(_loss)) < 1e-5 \
        and int(_nv) == _gh * _gw - 1
    print(f"  整合用例（stride={stride}, {_h}²）：dist 最大误差 {float((_dm - _d.view(1, 1, _gh, _gw)).abs().max()):.2e}，"
          f"loss={float(_loss):.2e}，n_valid={int(_nv)}/{_gh * _gw}：{'✅' if _ok else '❌'}")
    if not _ok:
        return 1

    # ①d V1：渲染副本的 xyz 不带梯度，深度路径仍用原 xyz（recover_dist_map 的输入）
    from src.model.gaussians import GaussianField as _GF
    _gauss = _GF(xyz=torch.randn(1, 8, 3, requires_grad=True), feature=torch.zeros(1, 8, 12, 3),
                 scale=torch.zeros(1, 8, 3), rotation=torch.zeros(1, 8, 4), opacity=torch.zeros(1, 8, 1, 1),
                 opacity_precompute=None)
    m._render_detach = True
    _rf = m._render_field(_gauss)
    # detach() 与原 xyz 共享存储（data_ptr 相同）是正常的；判据是「渲染副本无梯度、原 xyz 有梯度、其余字段原对象」
    _ok = (not _rf.xyz.requires_grad) and _gauss.xyz.requires_grad and _rf.feature is _gauss.feature
    m._render_detach = False
    _ok = _ok and m._render_field(_gauss) is _gauss
    print(f"  V1 渲染副本：xyz 无梯度 / 原 xyz 有梯度 / V1 关时原样返回：{'✅' if _ok else '❌'}")
    if not _ok:
        return 1

    # ①e B2 颜色列零初始化：在全新模型上清行，颜色行全 0、其余行不全 0、行数 = side²·feature
    _w = next(p for n, p in m.named_parameters() if n.endswith("gaussian_decoder.1.weight"))
    _side = int(m.appearance_expert.gaussian_side)
    _per = _w.shape[0] // (_side * _side)
    _feat = _per - 11
    _before = _w.detach().clone()
    m._color_zero_init = True
    _n = m._zero_color_rows()
    _rows = [(ph * _side + pw) * _per + d for ph in range(_side) for pw in range(_side) for d in range(3, 3 + _feat)]
    _other = [i for i in range(_w.shape[0]) if i not in set(_rows)]
    _ok = (_n == _side * _side * _feat) and bool((_w[_rows] == 0).all()) \
        and bool((_w[_other] - _before[_other]).abs().max() == 0) and bool((_before[_rows].abs().sum()) > 0)
    m._color_zero_init = False
    with torch.no_grad():
        _w.copy_(_before)
    print(f"  B2 颜色列零初始化：清零 {_n} 行 = side²·feature（{_side}²·{_feat}），其余行未动：{'✅' if _ok else '❌'}")
    if not _ok:
        return 1

    # ② depth loss：NaN / ≤0 像素无效，边缘外 1 个像素错 1.0
    dist_map = torch.full((1, 2, 4, 4), 3.0, requires_grad=True)
    gt = torch.full((1, 2, 1, 4, 4), 3.0)
    valid = torch.ones(1, 2, 1, 4, 4)
    gt[0, 0, 0, 0, 0] = float("nan")
    gt[0, 0, 0, 0, 1] = 0.0
    gt[0, 1, 0, 3, 3] = 4.0
    gt[0, 1, 0, 2, 2] = 600.0                                                   # ≥0.95·max_dist → 无效
    loss, mae, d1, n_valid = depth_supervision(dist_map, gt.squeeze(2), valid.squeeze(2), 500.0)
    exp_loss = (1.0 / 29) / 500.0          # B=1：29 个有效像素（32−3：NaN、0、超上限），1 个像素错 1.0
    ok2 = torch.isfinite(loss) and abs(loss.item() - exp_loss) < 1e-9 and n_valid.tolist() == [29]
    print(f"  depth_loss={loss.item():.8f}（期望 {exp_loss:.8f}） n_valid={n_valid.tolist()} "
          f"mae={mae.tolist()} delta1={d1.tolist()}")
    # float32 精度 ~1e-7，容差放 1e-5
    ok2 = ok2 and abs(mae[0].item() - 1.0 / 29) < 1e-5 and abs(d1[0].item() - 28.0 / 29) < 1e-5
    if not ok2:
        print("❌ depth loss 数值/掩码口径不对")
        return 1
    loss.backward()
    if dist_map.grad is None or not torch.isfinite(dist_map.grad).all():
        print("❌ depth loss 梯度异常")
        return 1

    # ③ _add_depth_loss 端到端（假 gaussians：dist 恒 3.0；假 cameras）
    m._depth_mode, m._depth_w = "on", 1.0
    # 输入深度是**像素级**（与输入图同尺寸），_add_depth_loss 内部按 stride 降到高斯网格 (gh, gw)；
    # GT 恒 2.0，降采样不改变期望值。stride 1 时与原用例逐位相同。
    m._depth_input = {
        "depth": torch.full((1, 1, 1, gh * stride, gw * stride), 2.0),
        "depth_valid": torch.ones(1, 1, 1, gh * stride, gw * stride),
        "depth_scale_f": torch.tensor([0.5]),
    }
    xyz2 = (rayo + 3.0 * rayd).detach().requires_grad_(True)
    cams = SimpleNamespace(pred_i_c2w=c2w)
    lm = {"loss": torch.tensor(0.0, requires_grad=True), "l2_loss": torch.tensor(0.0)}
    lm = m._add_depth_loss(lm, SimpleNamespace(xyz=xyz2), cams)
    ok3 = (
        torch.isfinite(lm["loss"])
        and abs(lm["depth_loss"].item() - 1.0 / 500.0) < 1e-9
        and abs(lm["depth_mae_m"].item() - 2.0) < 1e-6      # (1.0 场景单位)/0.5 = 2 m
        and lm["depth_delta1"].item() == 0.0
    )
    print(f"  端到端：depth_loss={lm['depth_loss'].item():.6f} mae_m={lm['depth_mae_m'].item():.3f} "
          f"delta1={lm['depth_delta1'].item():.2f}")
    if not ok3:
        print("❌ _add_depth_loss 端到端口径不对")
        return 1
    lm["loss"].backward()
    if xyz2.grad is None or not torch.isfinite(xyz2.grad).all():
        print("❌ depth loss 未回传到 xyz")
        return 1

    print(f"🎉 12d 自检全过。class_name: {dotted}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="DepthSupervisedTwoExpert 注册器自检")
    ap.add_argument("--repo", required=True, help="2Xplat 仓路径")
    ap.add_argument("--cfg", required=True, help="depth_supervision yaml 路径")
    args = ap.parse_args()
    return _selfcheck(os.path.abspath(args.repo), os.path.abspath(args.cfg))


if __name__ == "__main__":
    sys.exit(main())

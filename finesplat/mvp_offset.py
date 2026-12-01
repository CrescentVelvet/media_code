# -*- coding: utf-8 -*-
# model.mvp_offset.MVPModel —— FineSplat Stage-1 1-b 段缺失模型的重建实现。
#
# 背景（见 finesplat/STAGE1_REPRO_AUDIT.md 阻塞#2）：
#   FineSplat 官方 app_backbone_finetune.yaml 指定 model.class_name =
#   "model.mvp_offset.MVPModel"，但公开 MVP 仓（a2030d4）没有 model/mvp_offset.py。
#   本文件按 FineSplat 公开源码中可核验的口径重建，逐行出处见下。
#
# 对齐依据（全部来自公开仓，未自由发挥）：
#   1. 头部行布局 [depth 1 | image_offset 2 | feature C | scale 3 | rotation 4 | opacity O]、
#      gaussians_per_patch=4（patch_size=4 的 2x2 子网格、stride=2px）：
#      FineSplat src/model/stage1.py:798-815（_build_appearance_modules 的 decoder 定义）
#      与 stage1.yaml:21-23 配置注释 "2x2 sub-grid per 4x4 patch; stride 2 px"。
#   2. offset -> 光线参数化（offset 经 tanh 压到 +-0.5 cell、子格中心投影、深度 sigmoid*max_dist）：
#      FineSplat src/model/stage1.py:505-545（_compute_offset_rays）与 604-656
#      （gaussians_from_raw），本文件 _compute_offset_rays 为逐行移植。
#   3. 1-a -> 1-b 权重转换（2x2 子块 mean-pool、xyz 三行 -> depth 均值 + offset 零行、
#      SH0 -> SH1 零填充、_image_offset_version 标记）：
#      FineSplat src/model/stage1.py:1094-1162（_expand_gaussian_head），本文件同名
#      方法为逐行移植（仅 self.* 属性名按 MVP 侧口径取值）。
#   4. 主干/分阶段 transformer/DPT head/渲染/损失：完全继承公开 MVP 的 model.mvp.MVPModel
#      （本文件不重写，保证 1-a 与 1-b 共享同一份官方主干代码）。
#
# 与 1-a（model.mvp.MVPModel）的唯一差异：
#   - 高斯头：每像素 16 高斯（xyz 布局，decoder 输出 16*14=224 行，SH0）
#     变为每补丁 4 高斯（depth+offset 布局，decoder 输出 4*23=92 行，SH1）。
#   - 加载 1-a ckpt 时自动做上述头部转换（官方 yaml 注释："The pretrained head is
#     converted to the patch layout on load."）。
#
# 部署：由 finesplat/stage1ab_setup.py 复制到 MVP 仓工作副本的 model/mvp_offset.py
# （新增文件，不修改官方任何已有文件）。
import os
from collections import OrderedDict
from contextlib import nullcontext

import torch
from torch import nn
from einops import rearrange
from easydict import EasyDict as edict

from model.mvp import GaussianRenderer, spherical_harmonics_opacity
from model.mvp import MVPModel as _MVPParent
from model.utils import compute_plucmap


class MVPModel(_MVPParent):
    """MVPModel with the FineSplat 4x4-patch offset head (1-b 段)。"""

    def __init__(self, config):
        # gaussians_per_patch / gaussian_side / gaussian_stride 必须在
        # super().__init__ 之前不可用——它们在 _init_tokenizers 覆写里从 config 现算
        # （super().__init__ 会动态分发到本类的 _init_tokenizers）。
        super().__init__(config)
        # 标记本 state_dict 使用 depth + image_offset 布局（FineSplat stage1.py:802）。
        # 1-b 自己保存的 ckpt 带此 buffer，1-c 侧据此识别布局直通；
        # 加载 1-a 老 ckpt（无标记、224 行）时触发 _expand_gaussian_head 转换。
        self.register_buffer("_image_offset_version", torch.tensor(1))

    # ------------------------------------------------------------------ #
    # 1) 高斯头：depth + image_offset 布局（FineSplat stage1.py:798-815 口径）
    # ------------------------------------------------------------------ #
    def _init_tokenizers(self):
        # 与父类相同的图像 tokenizer（父类 helper 原样复用）
        self.image_tokenizer = self._create_tokenizer(
            in_channels=self.config.model.in_channels,
            patch_size=self.config.model.patch_size,
            d_model=self.config.model.dim1,
        )
        # 子网格参数（FineSplat stage1.py:744-751 口径，默认 4 = stage1 yaml 配置值）
        self.gaussians_per_patch = getattr(
            self.config.model, "gaussians_per_patch", self.config.model.patch_size ** 2,
        )
        self.gaussian_side = int(round(self.gaussians_per_patch ** 0.5))
        assert self.gaussian_side ** 2 == self.gaussians_per_patch, \
            "gaussians_per_patch must be a perfect square"
        assert self.config.model.patch_size % self.gaussian_side == 0, \
            "patch_size must be divisible by sqrt(gaussians_per_patch)"
        self.gaussian_stride = self.config.model.patch_size // self.gaussian_side
        # 高斯头：行布局 [depth 1 | image_offset 2 | feature C | scale 3 | rotation 4 | opacity O]
        # （FineSplat stage1.py:806-812；color_dim/opacity_dim 已在父类 __init__ 开头按
        #   config.model.gaussians 的 sh_degree/opacity_degree 算好，本类不重算）
        self.gaussian_decoder = nn.Sequential(
            nn.LayerNorm(self.dim3, bias=False),
            nn.Linear(
                self.dim3,
                self.gaussians_per_patch * (1 + 2 + self.color_dim + 3 + 4 + self.opacity_dim),
                bias=False,
            ),
        )

    # ------------------------------------------------------------------ #
    # 2) 1-a -> 1-b 头部权重转换（FineSplat stage1.py:1094-1162 逐行移植）
    # ------------------------------------------------------------------ #
    def _expand_gaussian_head(self, state_dict: dict) -> dict:
        """Convert a pretrained ``gaussian_decoder`` head to this model's layout: mean-pool a
        denser patch grid to this sub-grid, replace the xyz rows by depth (mean of xyz) + zero
        image_offset rows, and zero-pad SH0 to SH1. Converted checkpoints pass through."""
        key = "gaussian_decoder.1.weight"
        w = state_dict.get(key, None)
        if w is None:
            return state_dict
        # Pixel xyz and depth + image_offset both use three rows; the marker tells them apart.
        image_offset = "_image_offset_version" in state_dict
        if image_offset and w.shape == self.gaussian_decoder[1].weight.shape:
            return state_dict
        rows = w.shape[0]
        # Accept the target color layout or an SH0 head when upgrading to SH1.
        color_dims = (self.color_dim, 3) if self.color_dim == 12 else (self.color_dim,)
        for color_dim_old in color_dims:
            d_old = 3 + color_dim_old + 3 + 4 + self.opacity_dim
            p_old = rows // d_old
            side_old = int(round(p_old ** 0.5))
            if (rows % d_old == 0 and side_old > 0
                    and side_old ** 2 == p_old
                    and side_old % self.gaussian_side == 0):
                break
        else:
            raise ValueError(
                "Expected a pixel-aligned MVP checkpoint or a marked image-offset "
                "checkpoint with matching SH degree or SH0 for SH1 conversion; "
                "legacy world-space offsets require explicit migration."
            )
        k = side_old // self.gaussian_side

        # Rows are (ph, pw, d) over the pretrained grid; pool each k x k sub-block (k == 1: no-op).
        w = rearrange(
            w, "(ah kh aw kw d) D -> ah aw (kh kw) d D",
            ah=self.gaussian_side, kh=k,
            aw=self.gaussian_side, kw=k, d=d_old,
        ).mean(dim=2)
        position_w, color_w, rest_w = torch.split(
            w, [3, color_dim_old, 3 + 4 + self.opacity_dim], dim=-2,
        )
        if not image_offset:
            position_w = torch.cat(
                [position_w.mean(dim=-2, keepdim=True),
                 torch.zeros_like(position_w[..., :2, :])], dim=-2,
            )
        if color_dim_old != self.color_dim:
            # Forward stores coefficients per RGB channel: R[SH], G[SH], B[SH].
            color_w = rearrange(color_w, "ah aw (c d) D -> ah aw c d D", c=3)
            color_w = torch.cat(
                [color_w,
                 color_w.new_zeros(*color_w.shape[:-2],
                                   (self.color_dim - color_dim_old) // 3,
                                   color_w.shape[-1])], dim=-2,
            )
            color_w = rearrange(color_w, "ah aw c d D -> ah aw (c d) D")
        w = torch.cat([position_w, color_w, rest_w], dim=-2)
        # Copy, keeping the _metadata that nn.Module.load_state_dict reads.
        converted = OrderedDict(state_dict)
        converted._metadata = getattr(state_dict, "_metadata", OrderedDict())
        state_dict = converted
        state_dict[key] = rearrange(w, "ah aw d D -> (ah aw d) D")
        state_dict["_image_offset_version"] = self._image_offset_version.clone()
        print(f"Converted pretrained {key}: {p_old} -> {self.gaussians_per_patch} "
              f"gaussians/patch, depth + image_offset layout, "
              f"{color_dim_old} -> {self.color_dim} color channels")
        return state_dict

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Convert pixel-aligned checkpoints on the fly, then load normally."""
        return super().load_state_dict(
            self._expand_gaussian_head(state_dict), strict=strict, assign=assign,
        )

    # ------------------------------------------------------------------ #
    # 3) offset -> 光线（FineSplat stage1.py:505-545 逐行移植）
    # ------------------------------------------------------------------ #
    def _compute_offset_rays(
        self,
        fxfycxcy: torch.Tensor,     # (B, V, 4)
        c2w: torch.Tensor,          # (B, V, 4, 4)
        h: int,
        w: int,
        image_offset: torch.Tensor,  # (B, V*gh*gw, 2)
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Rays through sub-cell centers displaced by the (pre-tanh, xy) offset; returns
        ``ray_o, ray_d`` of shape (B, V*gh*gw, 3). The offset is squashed to +-0.5 cell so a
        Gaussian never leaves its cell; intrinsics are in input-image pixels like the grid."""
        b, v = fxfycxcy.size(0), fxfycxcy.size(1)
        stride = self.gaussian_stride
        gh, gw = h // stride, w // stride

        offset_px = 0.5 * stride * image_offset.tanh()
        offset_px = offset_px.reshape(b * v, gh * gw, 2)

        fxfycxcy = fxfycxcy.reshape(b * v, 4)
        c2w = c2w.reshape(b * v, 4, 4)

        idx_x = torch.arange(gw, device=c2w.device)[None, :].expand(gh, -1)
        idx_y = torch.arange(gh, device=c2w.device)[:, None].expand(-1, gw)

        x = ((idx_x.flatten() + 0.5) * stride + offset_px[..., 0]
             - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]
        y = ((idx_y.flatten() + 0.5) * stride + offset_px[..., 1]
             - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]
        z = torch.ones_like(x)

        ray_d = torch.stack([x, y, z], dim=1)
        ray_d = torch.bmm(c2w[:, :3, :3], ray_d)
        ray_d = ray_d / torch.norm(ray_d, dim=1, keepdim=True)

        ray_o = c2w[:, :3, 3:4].expand(b * v, -1, gh * gw)

        ray_o = rearrange(ray_o, "(b v) c n -> b (v n) c", b=b, v=v)
        ray_d = rearrange(ray_d, "(b v) c n -> b (v n) c", b=b, v=v)

        return ray_o, ray_d

    # ------------------------------------------------------------------ #
    # 4) forward：与父类逐行一致，仅解码段按 offset 布局替换
    #    （父类 = 公开 model/mvp.py MVPModel.forward；差异区已用注释标出）
    # ------------------------------------------------------------------ #
    def forward(self, input_data_dict, target_data_dict):
        # Do not autocast during the data processing stage
        with torch.autocast(device_type="cuda", enabled=False), torch.no_grad():
            b, v, _, h, w = input_data_dict["image"].size()
            print(f"Input image size: {b} x {v} x {h} x {w}")
            t = target_data_dict["image"].size(1)
            i_fxfycxcy = input_data_dict["fxfycxcy"]
            i_c2w = input_data_dict["c2w"]
            t_fxfycxcy = target_data_dict["fxfycxcy"]
            t_c2w = target_data_dict["c2w"]

            ray_o, ray_d = compute_plucmap(i_fxfycxcy, i_c2w, h, w)
            o_cross_d = torch.cross(ray_o, ray_d, dim=2)
            i_normalized_image = input_data_dict["image"] * 2.0 - 1.0
            i_raymap_images = torch.concat([ray_o, ray_d, o_cross_d, i_normalized_image], dim=2)

            Ks = torch.eye(3, dtype=i_c2w.dtype, device=i_c2w.device).unsqueeze(0).unsqueeze(0)
            Ks = Ks.repeat(b, v, 1, 1).clone()
            Ks[:, :, 0, 0] = i_fxfycxcy[:, :, 0]
            Ks[:, :, 1, 1] = i_fxfycxcy[:, :, 1]
            Ks[:, :, 0, 2] = i_fxfycxcy[:, :, 2]
            Ks[:, :, 1, 2] = i_fxfycxcy[:, :, 3]
            Ks[:, :, 2, 2] = 1.0

            i_w2c = torch.inverse(i_c2w)

        context = torch.no_grad() if self.freeze_prev else nullcontext()

        with context:
            register_tokens = self.register_token_init.repeat(b, v, 1, 1)
            x = self.image_tokenizer(i_raymap_images)
            x = rearrange(x, "b (v l) d -> b v l d", v=v)
            x = torch.cat([register_tokens, x], dim=2)  # Add register tokens
            x = rearrange(x, "b v l d -> (b v) l d")
            x = self.run_stage1(x, None)
            r_tokens1, i_tokens1_prev = x[:, :self.num_register_tokens], x[:, self.num_register_tokens:]
            r_tokens1 = self.resize_block1(r_tokens1)
            hh1 = h // self.patch_size
            ww1 = w // self.patch_size
            i_tokens1 = rearrange(
                i_tokens1_prev, "b (hh ww) d -> b d hh ww",
                hh=hh1, ww=ww1)
            i_tokens1 = self.merge_block1(i_tokens1)
            i_tokens1 = rearrange(
                i_tokens1, "b d hh ww -> b (hh ww) d",
                hh=hh1//2, ww=ww1//2)
            x = torch.cat([r_tokens1, i_tokens1], dim=1)
            x = rearrange(x, "(b g v) l d -> (b g) (v l) d", g=v // self.group_size, v=self.group_size)
            info_stage2 = {
                "num_input_views": v,
                "w2c": rearrange(
                    i_w2c, "b (g v) ... -> (b g) v ...",
                    g=v // self.group_size, v=self.group_size),
                "Ks": rearrange(
                    Ks, "b (g v) ... -> (b g) v ...",
                    g=v // self.group_size, v=self.group_size),
                "attn2": self.attention2,
            }
            x = self.run_stage2(x, info_stage2)
            r_tokens2, i_tokens2_prev = x[:, :self.num_register_tokens], x[:, self.num_register_tokens:]
            r_tokens2 = self.resize_block2(r_tokens2)
            hh2 = hh1 // 2
            ww2 = ww1 // 2
            i_tokens2 = rearrange(
                i_tokens2_prev, "b (hh ww) d -> b d hh ww",
                hh=hh2, ww=ww2)
            i_tokens2 = self.merge_block2(i_tokens2)
            i_tokens2 = rearrange(
                i_tokens2, "b d hh ww -> b (hh ww) d",
                hh=hh2//2, ww=ww2//2)
            x = torch.cat([r_tokens2, i_tokens2], dim=1)
            x = rearrange(x, "(b v) l d -> b (v l) d", v=v)

        info_stage3 = {
            "num_input_views": v,
            "attn3": self.attention3,
            "w2c": i_w2c,
            "Ks": Ks,
        }
        x = self.run_stage3(x, info_stage3)
        i_tokens3_prev = x[:, self.num_register_tokens:]

        output_tokens = self.dpt_head(
            [i_tokens1_prev, i_tokens2_prev, i_tokens3_prev], [h, w], self.patch_size
        )
        output_tokens = rearrange(output_tokens, "(b v) l d -> b (v l) d", v=v)
        gaussians = self.gaussian_decoder(output_tokens)

        # ===================== 差异区开始（offset 布局解码） =====================
        # 父类此处为 per-pixel 展开 ph=pw=patch_size(4) 并按 [3 xyz, C color, 3 scale,
        # 4 rot, O opacity] 切分；本类按 FineSplat stage1.py raw_from_tokens
        # 展开 2x2 子网格并按 [1 depth, 2 offset, C color, 3 scale, 4 rot, O opacity] 切分。
        gaussians = rearrange(
            gaussians, "b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d", v=v,
            hh=h // self.patch_size,
            ww=w // self.patch_size,
            ph=self.gaussian_side,
            pw=self.gaussian_side)
        depth, image_offset, feature, scale, rotation, opacity = torch.split(
            gaussians, [1, 2, self.color_dim, 3, 4, self.opacity_dim], dim=-1)
        depth = depth.float()
        image_offset = image_offset.float()
        # ===================== 差异区结束 =====================

        feature = feature.float() # (B, V*gh*gw, 3 * (sh_degree + 1) ** 2)
        scale = scale.float() # (B, V*gh*gw, 3)
        rotation = rotation.float() # (B, V*gh*gw, 4)
        opacity = opacity.float() # (B, V*gh*gw, 1 * (opacity_degree + 1) ** 2)
        with torch.autocast(device_type="cuda", enabled=False):
            # 差异点：父类用 compute_rays 的 per-pixel 光线 + xyz 三通道均值 sigmoid；
            # 本类用 _compute_offset_rays（子格中心 + 2D offset）+ depth 单通道
            # （FineSplat stage1.py gaussians_from_raw 口径）。
            rayo_gs, rayd_gs = self._compute_offset_rays(
                i_fxfycxcy, i_c2w, h, w, image_offset)
            scale = (scale + self.config.model.gaussians.scale_bias).clamp(max=self.config.model.gaussians.scale_max)
            # Bias the (view-independent) opacity coefficient. Out-of-place: `opacity` is a
            # torch.split view, and in-place writes into it fail once tokens require grad.
            # （写法出处：FineSplat stage1.py gaussians_from_raw；行为与父类一致）
            dc_bias = torch.zeros_like(opacity)
            dc_bias[..., 0] = self.config.model.gaussians.opacity_bias
            opacity = opacity + dc_bias
            feature = rearrange(feature, "b n (c d) -> b n d c", c=3).contiguous()
            opacity = rearrange(opacity, "b n (c d) -> b n d c", c=1).contiguous()

            dist = depth.sigmoid() * self.config.model.gaussians.max_dist # (B, V*gh*gw, 1)
            xyz = dist * rayd_gs + rayo_gs

        if not self.inference_mode:
            gaussians = {
                "xyz": xyz,
                "feature": feature,
                "scale": scale,
                "rotation": rotation,
                "opacity": opacity,
            }

            with torch.autocast(device_type="cuda", enabled=False):
                # Rasterization（与父类一致：MVP GaussianRenderer = gsplat rasterization）
                renderings = GaussianRenderer.apply(
                    gaussians["xyz"], gaussians["feature"], gaussians["scale"],
                    gaussians["rotation"], gaussians["opacity"],
                    t_c2w, t_fxfycxcy, w, h,
                    self.config.model.gaussians.sh_degree,
                    self.config.model.gaussians.near_plane,
                    self.config.model.gaussians.far_plane,
                    self.config.model.gaussians.opacity_degree
                ) # (B, V, H, W, 3)

            renderings = renderings.permute(0, 1, 4, 2, 3).contiguous() # (B, V, 3, H, W)

            loss_metrics = self.loss_computer(
                renderings,
                target_data_dict["image"],
            )

            with torch.autocast(device_type="cuda", enabled=False):
                rand_dirs = torch.randn_like(xyz, requires_grad=False)
                opacity_random = spherical_harmonics_opacity(
                    self.config.model.gaussians.opacity_degree,
                    rand_dirs, opacity).mean()

            loss_metrics["opacity_loss"] = opacity_random * 0.001
            loss_metrics["loss"] = loss_metrics["loss"] + loss_metrics["opacity_loss"]

            result = edict(
                input=input_data_dict,
                target=target_data_dict,
                loss_metrics=loss_metrics,
                render=renderings,
                )

            return result

        else:  # inference mode（与父类一致）
            gaussians = {
                "xyz": xyz,
                "feature": feature,
                "scale": scale,
                "rotation": rotation,
                "opacity": opacity,
            }

            renderings = []

            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                for t_i in range(t):
                    rendering = GaussianRenderer.render(
                        gaussians["xyz"], gaussians["feature"], gaussians["scale"],
                        gaussians["rotation"], gaussians["opacity"],
                        t_c2w[:, t_i:t_i+1], t_fxfycxcy[:, t_i:t_i+1], w, h,
                        self.config.model.gaussians.sh_degree,
                        self.config.model.gaussians.near_plane,
                        self.config.model.gaussians.far_plane,
                        self.config.model.gaussians.opacity_degree
                    )
                    renderings.append(rendering)

                renderings = torch.cat(renderings, dim=1)  # (1, T, H, W, 3)

            renderings = renderings.permute(0, 1, 4, 2, 3).contiguous()  # (B, V, 3, H, W)

            result = edict(
                input=input_data_dict,
                target=target_data_dict,
                render=renderings,
                )

            return result

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU 单元测试：E6-5-2 的共享 refinenet1、独立 C 分支和参数计数。

不依赖 GPU / 真实数据；用 32x32 / 2-view 的极小 2Xplat 模型，验证：
  - 可训练参数 = 9,634,816，C conv 与 G conv 存储独立；
  - 共享 refinenet1 路径与原始 A1 单前向几何逐位一致；
  - 初始 C feature 与原始 G feature 逐位一致；
  - B4 仅颜色行路径与双路径冻结卷积控制组逐位一致；
  - RGB-like feature loss 对 conv weight/bias 与 192 行 rgb 都有非零梯度；
  - 12K 调度第 1 / 200 / 300 / 12000 步的 lr factor 与预期一致。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
REPO = (HERE.parent.parent / "2Xplat").resolve()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m141 = _load("_e652_141", HERE / "141_train_dual_forward.py")
kc = _load("_e652_kc", HERE / "11_known_camera_two_expert.py")


def main():
    assert abs(m141.lr_factor(1, 12000) - 1.0 / 300) < 1e-12
    assert abs(m141.lr_factor(200, 12000) - 2.0 / 3.0) < 1e-12
    assert abs(m141.lr_factor(300, 12000) - 1.0) < 1e-12
    assert m141.lr_factor(12000, 12000) == 0.0

    cfg = OmegaConf.create({
        "model": {
            "class_name": "x", "dim1": 256, "dim2": 512, "dim3": 1024,
            "num_register_tokens": 1, "head_dim": 64, "inter_multi": 4, "qk_norm": True,
            "stage1_nlayer": 1, "stage2_nlayer": 1, "stage3_nlayer": 1,
            "group_size": 2, "patch_size": 8, "gaussians_per_patch": 16,
            "in_channels": 12,
            "gaussians": {
                "sh_degree": 1, "opacity_degree": 0, "near_plane": 0.01,
                "far_plane": 1000000.0, "scale_bias": -6.9, "scale_max": -1.2,
                "opacity_bias": -2.0, "align_to_pixel": True, "max_dist": 500.0,
            },
            "da_model_name": "da3-giant", "da_model_weights_path": "", "mvp_weights_path": "",
        },
        "data": {"resize_h": 32, "resize_w": 32, "scene_scale": 1.0, "square_crop": True},
        "training": {
            "num_views": [2], "target_views": [2], "batch_size_per_gpu": [1],
            "l2_loss_weight": 1.0, "lpips_loss_weight": 0.0, "perceptual_loss_weight": 0.0,
            "trans_loss_weight": 0.0, "rot_loss_weight": 0.0, "intrinsics_loss_weight": 0.0,
            "depth_loss_weight": 0.0, "grad_clip_norm": 1.0, "depth_mode": "off",
        },
    })
    model = kc._make_class(str(REPO))(cfg)
    model.eval()
    model.requires_grad_(False)

    b, v, h, w = 1, 2, 32, 32
    base_c2w = torch.eye(4).repeat(1, v, 1, 1)
    base_intr = torch.tensor([[[20.0, 20.0, 16.0, 16.0]] * v])
    inp = {"image": torch.rand(b, v, 3, h, w), "fxfycxcy": base_intr, "c2w": base_c2w}
    tgt_c2w = base_c2w.clone()
    tgt_c2w[0, :, 0, 3] = torch.linspace(0.1, 0.2, v)
    tgt = {"image": torch.rand(b, v, 3, h, w), "fxfycxcy": base_intr.clone(), "c2w": tgt_c2w}

    branch = m141.ColorBranch(model)
    manifest = m141.trainable_manifest(branch, model)
    assert manifest["total"] == 9_634_816
    assert branch.output_conv1.weight.untyped_storage().data_ptr() != model.dpt_head.scratch.output_conv1.weight.untyped_storage().data_ptr()
    assert torch.equal(branch.effective_weight(), model.gaussian_decoder[1].weight)

    with torch.no_grad():
        cameras, rays, ks, w2c = m141._rgb_cameras(model, inp, tgt)
        full = model.appearance_expert.predict_gaussians(
            rays, w2c, ks, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w, cameras.pred_t_c2w,
        )
        meta = m141.shared_prefix_and_g_field(model, inp, tgt)
        g = meta["g_field"]
        for k in m141.GEOM_FIELDS:
            assert torch.equal(getattr(full, k), getattr(g, k)), k
        if full.opacity_precompute is not None:
            assert torch.equal(full.opacity_precompute, g.opacity_precompute)
        feat_shared = branch.decode_feature_from_shared(
            meta["shared"], model.dpt_head, model.gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
        )
        feat_b4 = branch.decode_feature_from_decoder_input(
            meta["g_decoder_in"], model.gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
        )
    assert torch.equal(feat_shared, full.feature)
    assert torch.equal(feat_b4, full.feature)

    branch.zero_grad(set_to_none=True)
    feat_grad = branch.decode_feature_from_shared(
        meta["shared"], model.dpt_head, model.gaussian_decoder[0],
        h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
    )
    feat_grad.square().mean().backward()
    for name, p in (
        ("conv.weight", branch.output_conv1.weight),
        ("conv.bias", branch.output_conv1.bias),
        ("rgb", branch.rgb),
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    print("✅ CPU 核心单元测试通过：trainable=9,634,816；共享前段几何/feature 逐位一致；两组梯度有效")


if __name__ == "__main__":
    sys.exit(main())

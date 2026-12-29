#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU 单元测试：E6-5-3 的共享 refinenet1 输入克隆、三组可训练分支与参数计数。

不依赖 GPU / 真实数据；用 32x32 / 2-view 的极小 2Xplat 模型，验证：
  - 可训练参数 = 48,437,248、13 个张量、3 个优化器分组；C 与 G 存储隔离；
  - 共享 refinenet1 之前捕获的 (X, Y) 未被 inplace ReLU 改写；重复解码逐位一致；
  - 初始 C feature 与原始 G feature 逐位一致（第 0 步复现 A1）；
  - 冻结 refinenet1 时与 141（E6-5-2 双路径）逐位一致（退化对照）；
  - 13 个参数都有有限非零梯度；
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


m153 = _load("_e653_153", HERE / "153_train_e6_5_3.py")
m141 = _load("_e652_141", HERE / "141_train_dual_forward.py")
kc = _load("_e653_kc", HERE / "11_known_camera_two_expert.py")


def main():
    assert abs(m153.lr_factor(1, 12000) - 1.0 / 300) < 1e-12
    assert abs(m153.lr_factor(200, 12000) - 2.0 / 3.0) < 1e-12
    assert abs(m153.lr_factor(300, 12000) - 1.0) < 1e-12
    assert m153.lr_factor(12000, 12000) == 0.0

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
    torch.manual_seed(0)
    inp = {"image": torch.rand(b, v, 3, h, w), "fxfycxcv": None, "fxfycxcy": base_intr, "c2w": base_c2w}
    del inp["fxfycxcv"]
    tgt_c2w = base_c2w.clone()
    tgt_c2w[0, :, 0, 3] = torch.linspace(0.1, 0.2, v)
    tgt = {"image": torch.rand(b, v, 3, h, w), "fxfycxcy": base_intr.clone(), "c2w": tgt_c2w}

    branch = m153.ColorBranch(model)
    manifest = m153.trainable_manifest(branch, model)
    assert manifest["total"] == 48_437_248, manifest["total"]
    assert manifest["fusion_params"] == 38_802_432
    assert manifest["conv_params"] == 9_438_208
    assert manifest["color_row_params"] == 196_608
    assert len(manifest["params"]) == 13
    # 存储隔离
    assert branch.output_conv1.weight.untyped_storage().data_ptr() != model.dpt_head.scratch.output_conv1.weight.untyped_storage().data_ptr()
    g_ref = dict(model.dpt_head.scratch.refinenet1.named_parameters())
    for n, p in branch.refinenet1.named_parameters():
        assert p.untyped_storage().data_ptr() != g_ref[n].untyped_storage().data_ptr(), n
    assert torch.equal(branch.effective_weight(), model.gaussian_decoder[1].weight)

    with torch.no_grad():
        cameras, rays, ks, w2c = m153._rgb_cameras(model, inp, tgt)
        full = model.appearance_expert.predict_gaussians(
            rays, w2c, ks, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w, cameras.pred_t_c2w,
        )
        meta = m153.shared_prefix_and_g_field(model, inp, tgt)
        g = meta["g_field"]
        for k in m153.GEOM_FIELDS:
            assert torch.equal(getattr(full, k), getattr(g, k)), k
        if full.opacity_precompute is not None:
            assert torch.equal(full.opacity_precompute, g.opacity_precompute)

        pre_x = meta["refine_x"].clone()
        pre_y = meta["refine_y"].clone()
        feat1 = branch.decode_feature_from_shared(
            meta["refine_x"], meta["refine_y"], model.dpt_head, model.gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
        )
        # 解码不得改写捕获的共享输入
        assert torch.equal(meta["refine_x"], pre_x) and torch.equal(meta["refine_y"], pre_y)
        feat2 = branch.decode_feature_from_shared(
            meta["refine_x"], meta["refine_y"], model.dpt_head, model.gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
        )
        assert torch.equal(feat1, feat2)
        assert torch.equal(feat1, full.feature)

        # 退化对照：冻结 refinenet1 == 141 的 E6-5-2 双路径逐位一致
        b141 = m141.ColorBranch(model)
        meta141 = m141.shared_prefix_and_g_field(model, inp, tgt)
        f141 = b141.decode_feature_from_shared(
            meta141["shared"], model.dpt_head, model.gaussian_decoder[0],
            h=meta141["h"], w=meta141["w"], patch=model.patch_size, v=meta141["v"],
        )
        f153_frozen = branch.decode_feature_from_shared(
            meta["refine_x"], meta["refine_y"], model.dpt_head, model.gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"], fusion_frozen=True,
        )
        assert torch.equal(f153_frozen, f141), "冻结融合模块未复现 141 路径"
        assert torch.equal(f141, full.feature)

    # 三组 13 个张量都有有限非零梯度
    branch.zero_grad(set_to_none=True)
    feat_grad = branch.decode_feature_from_shared(
        meta["refine_x"], meta["refine_y"], model.dpt_head, model.gaussian_decoder[0],
        h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
    )
    feat_grad.square().mean().backward()
    for name, p in branch.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert float(p.grad.abs().sum()) > 0.0, name

    # optimizer 分组与 set_lrs
    opt = m153.make_optimizer(branch, 2e-6, 5e-6, 1e-4)
    assert len(opt.param_groups) == 3
    m153.set_lrs(opt, 0.5, 2e-6, 5e-6, 1e-4)
    assert abs(opt.param_groups[0]["lr"] - 1e-6) < 1e-15
    assert abs(opt.param_groups[1]["lr"] - 2.5e-6) < 1e-15
    assert abs(opt.param_groups[2]["lr"] - 5e-5) < 1e-15
    print("✅ CPU 核心单元测试通过：trainable=48,437,248（13 张量 / 3 组）；共享输入克隆隔离；"
          "第 0 步复现 A1；冻结融合 == 141 双路径；13 个参数梯度有效")
    return 0


if __name__ == "__main__":
    sys.exit(main())

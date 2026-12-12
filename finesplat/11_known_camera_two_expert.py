#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""11 号：已知相机注入的 TwoExpertModel 薄壳（不改官方 2Xplat 仓）。

## 为什么需要它（2026-12-11）

本实验要「输入已知相机内外参」，但官方 `TwoExpertModel` 有**三重耦合**：

| 耦合点 | 位置 | 事实 |
|---|---|---|
| 构造时强依赖 | `model.py:853` | `DepthAnything3(model_name=da_model_name)`，缺权重即 `FileNotFoundError` |
| 前向无条件调用 | `model.py:1065` | `forward()` 第一句就是 `geometry_expert.predict_cameras(...)` |
| 相机损失非零权重 | `stage1.yaml` | `trans_loss_weight=10` / `rot_loss_weight=0.1` / `intrinsics_loss_weight=0.5` |

**为什么必须彻底关掉 DA3，而不是「保留但不用输出」**：
若把 `pred_*` 换成 GT，`compute_relative_camera_loss`（`loss.py:40-67`）比较的
`pred_c2w` 与 `gt_c2w` **恒等** → loss 恒 0 → **梯度为零**，DA3 完全不更新。
于是每次前向白跑一遍 ViT-Giant 级别的推理、占 5.1G 权重内存，
且留下「DA3 输出与 GT 尺度不一致」这类不可预测误差的入口。

**结论**：DA3 不是可选项。要么用它（就不是已知相机），要么彻底不构造。

## 改动范围（刻意最小化）

**官方仓一行不改。** 本模块只做两件事：

1. **重写 `_build_geometry_modules`**：不构造 `DepthAnything3`、不加载 5.1G 权重、
   不注册 `pose_regressor.*` 的 685 个参数。
2. **重写 `forward`**：跳过 `geometry_expert.predict_cameras`，用 GT 直接构造
   `CameraBundle`，其余（raymap / 高斯 / 渲染 / 损失）全部走官方实现。

## ⚠️ 归一化只做一次（最容易出错的地方）

- **数据集侧已归一化**：`dataset.py:241` 调 `_normalize_poses_to_input_frame`
  （`dataset_utils.py:115-140`），把位姿表达在平均输入相机坐标系 + 单位尺度。
- **官方模型侧会再归一化一次**：`_run_da3_and_normalize`（`model.py:189-193`）对
  **DA3 预测值**做同样的 `_shared_scene_normalization`。

官方之所以要归一化两次，是因为 DA3 预测的位姿是**任意尺度**的，必须对齐到
数据集的坐标系。而**注入 GT 时 GT 已经归一化过了，再归一化一次会改变尺度**
——这个错误**不会报错**，只会让 PSNR 莫名偏低。

**所以本壳直接透传 GT，不做任何归一化。**

## 相机损失必须置零

`stage1.yaml` 的三项权重都非零。注入 GT 后它们恒为 0，但**仍会执行
`compute_relative_camera_loss`（含 `invert_SE3` 与 V×V 矩阵乘）**，白耗算力。
壳里把 `pred_*` 与 `gt_*` 都填 GT，故损失为 0；**配置侧仍应把三项权重设 0**
（`--zero-camera-loss` 会打印提醒，不代改配置）。

## 用法

    from importlib import util
    spec = util.spec_from_file_location("kc", "finesplat/11_known_camera_two_expert.py")
    kc = util.module_from_spec(spec); spec.loader.exec_module(kc)

    Model = kc._make_class("/data/00950754/repos/2Xplat")
    model = Model(config)                      # 不会构造 DA3
    out = model(input_data_dict, target_data_dict)

CLI（自检，打印参数数与是否含 pose_regressor）：

    python 11_known_camera_two_expert.py --cfg <stage1.yaml> --repo <2Xplat>
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import torch
from torch import nn


def _import_two_expert(repo: str):
    """从 2Xplat 仓导入 TwoExpertModel 与 CameraBundle（不改仓）。"""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.model.model import CameraBundle, TwoExpertModel  # noqa: E402
    return TwoExpertModel, CameraBundle


def _make_class(repo: str):
    """**动态生成**继承自官方 TwoExpertModel 的子类。

    为什么不用 `class KnownCameraTwoExpert(TwoExpertModel)` 的静态写法：
    官方 `TwoExpertModel.__init__` 第一句是零参 `super().__init__()`，
    它依赖 `__class__` 单元（Python 3 的隐式闭包），而静态子类若在 import 期
    才拿到父类，零参 super 会因 `obj must be an instance or subtype of type` 失败。
    动态生成让 `__class__` 正确绑定，且官方仓一行不改。
    """
    TwoExpertModel, CameraBundle = _import_two_expert(repo)

    class KnownCameraTwoExpert(TwoExpertModel):
        """TwoExpertModel 的已知相机薄壳：位姿来自输入，不预测、不优化。

        继承官方全部外观分支实现（tokenizer / stage1-3 / merge / resize /
        dpt_head / gaussian_decoder / loss_computer），只替换几何分支。
        """

        def _build_geometry_modules(self):
            """**覆盖官方实现**：不构造 DepthAnything3、不加载 5.1G 权重。

            官方版（`model.py:852-860`）会 `DepthAnything3(model_name=...)` +
            `load_file(da_weights_path)` + `prune_layers()`。

            本版只置 `None`（不注册为 nn.Module，故不进 state_dict）。
            """
            self.pose_regressor = None

        def _gt_cameras(self, input_data_dict: dict, target_data_dict: dict):
            """GT 直接透传 → CameraBundle。

            **不做归一化**：数据集侧 `dataset.py:241` 已调
            `_normalize_poses_to_input_frame`，位姿已在平均输入相机系 + 单位尺度。
            官方对 DA3 预测值会再归一化一次（`model.py:189-193`），本壳不重复。
            """
            gi_f = input_data_dict["fxfycxcy"].float()
            gi_c = input_data_dict["c2w"].float()
            gt_f = target_data_dict["fxfycxcy"].float()
            gt_c = target_data_dict["c2w"].float()
            return CameraBundle(
                pred_i_fxfycxcy=gi_f, pred_i_c2w=gi_c,
                pred_t_fxfycxcy=gt_f, pred_t_c2w=gt_c,
                gt_i_fxfycxcy=gi_f, gt_i_c2w=gi_c,
                gt_t_fxfycxcy=gt_f, gt_t_c2w=gt_c,
            )

        def forward(self, input_data_dict: dict, target_data_dict: dict):
            """与官方 `forward`（`model.py:1054-1076`）唯一差异：不调 `predict_cameras`。

            🔴 2026-12-12 峰哥要求导出点云（PLY）查看：
            官方 `_inference_forward`（`model.py:1047-1051`）只返回
            `{input, target, render}` —— **不含 gaussians**，所以默认拿不到点云。
            这里在**默认关闭**的前提下把 gaussians 挂到返回 dict 上：
              · `self._want_gaussians = True` 才挂（由 70 号按需设置）
              · 默认 False → **返回值与官方完全一致，不影响已有评测**
            """
            cameras = self._gt_cameras(input_data_dict, target_data_dict)
            raymap_images, Ks, i_w2c = self._build_raymap_input(
                input_data_dict, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w,
            )
            gaussians = self.appearance_expert.predict_gaussians(
                raymap_images, i_w2c, Ks,
                cameras.pred_i_fxfycxcy, cameras.pred_i_c2w, cameras.pred_t_c2w,
            )
            if not self.inference_mode:
                return self._training_forward(
                    gaussians, cameras, target_data_dict, input_data_dict)
            out = self._inference_forward(
                gaussians, cameras, target_data_dict, input_data_dict)
            if getattr(self, "_want_gaussians", False):
                # 挂上去（不影响 render/input/target 三个既有键）
                out["gaussians"] = gaussians
            return out

    return KnownCameraTwoExpert


# ---------------------------------------------------------------------- #
# 自检 CLI
# ---------------------------------------------------------------------- #

def _selfcheck(cfg_path: str, repo: str) -> int:
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(cfg_path)
    cfg.data.resize_h = 448
    cfg.data.resize_w = 448
    cfg.model.patch_size = 8
    cfg.model.gaussians_per_patch = 64

    KnownCameraTwoExpert = _make_class(repo)
    m = KnownCameraTwoExpert(cfg)
    n_all = len(m.state_dict())
    n_pose = sum(1 for k in m.state_dict() if k.startswith("pose_regressor"))
    n_app = n_all - n_pose
    print(f"✅ 构造成功")
    print(f"  参数张量总数 {n_all}")
    print(f"  pose_regressor.* {n_pose}  ← 必须为 0")
    print(f"  外观分支 {n_app}  ← 应为 229")
    print(f"  patch={m.patch_size} gpp={m.gaussians_per_patch} "
          f"side={m.gaussian_side} stride={m.gaussian_stride}")
    print(f"  pose_regressor 属性 = {m.pose_regressor}")

    if n_pose != 0:
        print("❌ pose_regressor 未被彻底排除")
        return 1
    if n_app != 229:
        print(f"❌ 外观分支应为 229 键，实得 {n_app}")
        return 1
    print("🎉 自检通过：DA3 已彻底排除，外观分支完整")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="已知相机薄壳自检")
    ap.add_argument("--cfg",
                    default="/data/00950754/repos/FineSplat/src/configs/DL3DV/train/stage1/stage1.yaml")
    ap.add_argument("--repo", default="/data/00950754/repos/2Xplat")
    args = ap.parse_args()
    os.chdir(args.repo)
    return _selfcheck(args.cfg, args.repo)


if __name__ == "__main__":
    sys.exit(main())

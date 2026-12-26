#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""13_train_full_init.py — InstantGS 训练，但用一份外部高斯做**完整参数**初始化。

为什么要它（2026-12-26 实测）：官方 Scene 固定走 `create_from_pcd`（只按点位置初始化，尺度取点间距、
不透明度固定、旋转随机）+ `add_initial_gaussians`。用它灌 B005 的点，初始化后渲染只有 10–11 dB，
B005 的面片几何完全没进优化器，三个变体的留出视角全部回落到纯 InstantGS 的水平。
官方的 `create_training_storage` 本身接收完整 `GaussianParameters`（xyz/opacity/scaling/rotation/dc/sh_rest），
`GaussianModel.load_ply` 又能把 InstantGS 自家格式的 PLY 读成这个对象——所以不改 C++，
只在本脚本里替换 `create_from_pcd` / `setup_training` 两个方法：前者读 `--init_ply`，后者跳过 add_initial_gaussians。

--init_ply 由 `10_hybrid_prepare.py full` 生成（建在 B005 自己的坐标系：cameras_mvp 位姿 + 无旋转均匀缩放，
按 InstantGS 列序写出）。
其余流程（Scene、调度、train_step、保存、评测）全部沿用官方 train.py。

用法（在 instantgs env 下、官方仓为 cwd）：
    python <media_code>/instantgs/13_train_full_init.py -s <场景> -m <输出> --eval -w --init_ply <x.ply> \
        --iterations 1000 -i images --compact_box_mult 0.25 --lambda_dssim 0.65
"""
import os
import sys

INSTANTGS_DIR = os.environ.get("INSTANTGS_DIR", os.path.expanduser("~/repos/InstantGS"))
sys.path.insert(0, INSTANTGS_DIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from argparse import ArgumentParser  # noqa: E402

from arguments import add_scene_arguments, add_training_arguments, check_arguments, parse_scene_jobs  # noqa: E402
from instantgs import ActiveShDegree, gaussian_model  # noqa: E402
from scene.gaussian_model import GaussianModel, get_expon_lr_func  # noqa: E402
from utils.scene_manager import SceneManager  # noqa: E402
from utils.system_utils import exit_process  # noqa: E402
import train as official_train  # noqa: E402  官方 train.py，主流程原样复用

INIT_PLY = None


def create_from_pcd(self, pcd, spatial_lr_scale, pcd_init_opacity):
    """替换官方按点初始化：直接读入完整高斯。"""
    self.spatial_lr_scale = spatial_lr_scale
    self.load_ply(INIT_PLY)
    # load_ply 会把活跃球谐阶数设成最大值；训练日程从 0 阶开始逐级放开，这里改回 0
    self.active_sh_degree_ref = ActiveShDegree(0)
    n = self.gaussian_parameters.xyz.shape[0]
    print(f"[full-init] loaded {n} Gaussians with all parameters from {INIT_PLY}")


def setup_training(self, training_args, schedule, initial_points, initial_capacity):
    """与官方 setup_training 相同，只是不追加按点初始化的高斯。"""
    steps = np.arange(training_args.iterations + 1, dtype=np.float64)

    def lr_steps(lr_init, lr_final):
        lr = get_expon_lr_func(lr_init, lr_final, training_args.iterations)
        return np.broadcast_to(lr(steps), steps.shape).tolist()

    events = schedule.density_iterations.values()
    structure = any(event.structure_densify for event in events)
    densification = structure or any(event.long_axis_split for event in events)
    self.training_storage = gaussian_model.create_training_storage(
        self.gaussian_parameters, training_args, structure=structure, densification=densification,
        initial_capacity=initial_capacity,
        xyz_lr=lr_steps(training_args.position_lr_init * self.spatial_lr_scale,
                        training_args.position_lr_final * self.spatial_lr_scale),
        scaling_lr=lr_steps(training_args.scaling_lr_init, training_args.scaling_lr_final),
        rotation_lr=lr_steps(training_args.rotation_lr_init, training_args.rotation_lr_final))


if __name__ == "__main__":
    parser = ArgumentParser(description="InstantGS training with full-parameter initialization",
                            allow_abbrev=False)
    add_scene_arguments(parser, training=True)
    add_training_arguments(parser)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--init_ply", required=True, help="10_hybrid_prepare.py full 生成的 InstantGS 格式 PLY")
    jobs = parse_scene_jobs(parser, sys.argv[1:], parse=ArgumentParser.parse_args, check=check_arguments)
    scene_manager = SceneManager(jobs, training=True)
    for args in scene_manager:
        INIT_PLY = os.path.abspath(args.init_ply)
        GaussianModel.create_from_pcd = create_from_pcd
        GaussianModel.setup_training = setup_training
        official_train.train(args, scene_manager)
        print("\nTraining complete.")
    exit_process()

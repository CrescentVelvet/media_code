"""把官方 6v/posed.yaml 改写成「自有图片目录 + 位姿-free」的推理配置。

改动只落在 data.* 与 inference.*：`model.*` 必须与权重同构（patch 4 / 每 patch 4 高斯 /
dim 256-512-1024），所以一律继承官方配置，不在这里重写架构参数。

环境变量：
  FINESPLAT_REPO  官方仓根
  BASE_CONFIG     基线 yaml（默认 <repo>/src/configs/DL3DV/eval/6v/posed.yaml）
  CFG_OUT         输出 yaml 路径
  IMAGES_DIR      必填，context 图片目录
  TARGET_DIR      可选，留出视角目录；缺省用 context 图自身做 target（自一致）
  NUM_VIEWS       context 视角数（默认 6）
  NUM_TARGET      留出视角数（0 = 全取）
  SCENE_NAME      场景名（默认取目录名）
  OUT_DIR         结果目录
  WEIGHT_PATH     权重绝对路径
  POSE_OPT        1 = 启用 EPA（200 步 Adam 对齐 target 位姿）
  RESIZE          推理分辨率（默认 224，官方口径）
  CAMERA_MODE     gt_pose_gt_intr | pred_pose_gt_intr | pred_pose_pred_intr
                  （默认 pred_pose_pred_intr；只有 gt_pose_gt_intr 会跳过 DA3）
  POSES_JSON      给了就走 PosedDataset（位姿由该 cameras.json 提供，需配 CAMERA_MODE=gt_pose_gt_intr）
  POSE_NOISE_DEG  给 context 相机加的旋转扰动（度，默认 0）
  POSE_NOISE_SEED 扰动种子（默认 0）
  STAGE2_STEPS    覆盖 stage2.num_steps（官方默认 4；1/2 是消融点）
  STAGE1_ONLY     1 = 空 Stage-2 头（零初始化）+ STAGE1_CKPT，等价于只用 Stage 1
  STAGE1_CKPT     Stage-1-only 权重（09_make_stage1_ckpt.py 产出）
"""
from __future__ import annotations

import os
import sys

from omegaconf import OmegaConf

POSE_FREE = "ext_dataset.PoseFreeDataset"
POSED = "ext_dataset.PosedDataset"


def env(name: str, default: str | None = None, required: bool = False) -> str:
    value = os.environ.get(name, default)
    if required and not value:
        sys.exit(f"❌ 缺少环境变量 {name}")
    return value or ""


def main() -> None:
    repo = env("FINESPLAT_REPO", required=True)
    base = env("BASE_CONFIG", os.path.join(repo, "src/configs/DL3DV/eval/6v/posed.yaml"))
    out = env("CFG_OUT", required=True)
    images_dir = os.path.abspath(env("IMAGES_DIR", required=True))
    target_dir = env("TARGET_DIR")
    weights = os.path.abspath(env("WEIGHT_PATH", required=True))
    out_dir = os.path.abspath(env("OUT_DIR", required=True))
    resize = int(env("RESIZE", "224"))
    num_views = int(env("NUM_VIEWS", "6"))
    num_target = int(env("NUM_TARGET", "0"))
    scene = env("SCENE_NAME") or os.path.basename(os.path.normpath(images_dir))
    pose_opt = env("POSE_OPT", "0") == "1"
    camera_mode = env("CAMERA_MODE", "pred_pose_pred_intr")
    poses_json = env("POSES_JSON")
    stage2_steps = env("STAGE2_STEPS")
    stage1_only = env("STAGE1_ONLY", "0") == "1"
    stage1_ckpt = env("STAGE1_CKPT")
    noise_deg = env("POSE_NOISE_DEG", "0")

    if camera_mode not in ("gt_pose_gt_intr", "pred_pose_gt_intr", "pred_pose_pred_intr"):
        sys.exit(f"❌ CAMERA_MODE 取值非法：{camera_mode}")
    if poses_json and camera_mode == "pred_pose_pred_intr":
        # 给了位姿却仍让模型自己预测，等于白给；这几乎总是写错
        sys.exit("❌ POSES_JSON 需要配 CAMERA_MODE=gt_pose_gt_intr（或 pred_pose_gt_intr）")
    if stage1_only and not stage1_ckpt:
        sys.exit("❌ STAGE1_ONLY=1 需要 STAGE1_CKPT（先跑 09_make_stage1_ckpt.py）")

    cfg = OmegaConf.load(base)

    data = {
        "image_dir": images_dir,
        "scene_name": scene,
        "num_input_frames": num_views,
        "num_target_frames": num_target,
        "resize_h": resize,
        "resize_w": resize,
        "square_crop": True,
        "resize_mode": "lanczos",
        "scene_scale": 1.0,
    }
    if target_dir:
        data["target_dir"] = os.path.abspath(target_dir)
    if poses_json:
        data["poses_json"] = os.path.abspath(poses_json)
        data["pose_noise_deg"] = float(noise_deg)
        data["pose_noise_seed"] = int(env("POSE_NOISE_SEED", "0") or 0)
    cfg.data = OmegaConf.create(data)

    cfg.inference.dataset_name = POSED if poses_json else POSE_FREE
    cfg.inference.dataset = "custom"        # out_dir 已显式给出，仅用于日志
    cfg.inference.out_dir = out_dir
    cfg.inference.camera_mode = camera_mode
    cfg.inference.pose_optimization = pose_opt
    cfg.inference.compute_metrics = True
    cfg.inference.visualize = True
    cfg.inference.visualize_first_n = 1
    cfg.inference.save_gaussians = True
    # 官方 dataloader 用 persistent_workers=True，num_workers=0 会直接 ValueError；
    # 单场景单 batch 用 2 个 worker 足够，prefetch 保持官方的 4。
    cfg.inference.num_workers = 2
    cfg.inference.checkpoint.ckpt_path = "" if stage1_only else weights
    # 完整 ckpt 的 full_state 已含 Stage 1；只有 Stage-1-only 才需要单独给 Stage 1 权重
    cfg.inference.ckpt_path = os.path.abspath(stage1_ckpt) if stage1_only else ""
    if stage2_steps:
        # 只能改这一项：官方 eval yaml 的 stage2 段还有 network.patch_size / error.image_embed
        # 等与权重形状绑定的键，整段替换会在 load_state_dict 时炸（img_proj 256→48）。
        if cfg.get("stage2") is None:
            cfg.stage2 = OmegaConf.create({"num_steps": int(stage2_steps)})
        else:
            cfg.stage2.num_steps = int(stage2_steps)

    OmegaConf.save(cfg, out)
    print(f"✅ 配置写入 {out}")
    print(f"   context={images_dir} ({num_views}v)")
    print(f"   target={target_dir or images_dir + ' (自一致)'}")
    print(f"   camera_mode={camera_mode}  EPA={pose_opt}  resize={resize}")
    print(f"   stage1_only={stage1_only}  stage2.num_steps={stage2_steps or '官方默认(4)'}"
          + (f"  pose_noise={noise_deg}°" if poses_json else ""))


if __name__ == "__main__":
    main()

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
"""
from __future__ import annotations

import os
import sys

from omegaconf import OmegaConf

DATASET_CLASS = "ext_dataset.PoseFreeDataset"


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
    cfg.data = OmegaConf.create(data)

    cfg.inference.dataset_name = DATASET_CLASS
    cfg.inference.dataset = "custom"        # out_dir 已显式给出，仅用于日志
    cfg.inference.out_dir = out_dir
    cfg.inference.camera_mode = "pred_pose_pred_intr"
    cfg.inference.pose_optimization = pose_opt
    cfg.inference.compute_metrics = True
    cfg.inference.visualize = True
    cfg.inference.visualize_first_n = 1
    cfg.inference.save_gaussians = True
    # 官方 dataloader 用 persistent_workers=True，num_workers=0 会直接 ValueError；
    # 单场景单 batch 用 2 个 worker 足够，prefetch 保持官方的 4。
    cfg.inference.num_workers = 2
    cfg.inference.checkpoint.ckpt_path = weights
    cfg.inference.ckpt_path = ""             # Stage 1 权重已在 full_state 里

    OmegaConf.save(cfg, out)
    print(f"✅ 配置写入 {out}")
    print(f"   context={images_dir} ({num_views}v)")
    print(f"   target={target_dir or images_dir + ' (自一致)'}")
    print(f"   EPA={pose_opt}  resize={resize}")


if __name__ == "__main__":
    main()

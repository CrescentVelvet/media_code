"""自定义数据集的官方 Dataset 替换实现（无位姿 / 纯图片目录输入）。

官方 `InferenceDataset` 要求每个场景带 GT 位姿与内参，并在载入时按输入相机做
Sim(3) 归一化（`_normalize_poses_to_input_frame`，除以 `max|t|`）。位姿-free 的
自有采集没有 GT，占位单位矩阵会让该除法除零。这里绕过归一化，只提供形状正确的
占位量：`camera_mode=pred_pose_pred_intr` 下 Stage 1 的相机全部来自 DA3
（`src/model/stage1.py:313-314`），占位位姿/内参不会被使用。

预处理直接复用官方的 `src.utils.dataset_utils._prepare_image_and_intrinsics`
（Lanczos 缩放 + 中心方形裁剪，内参同步缩放），与论文 224² 评测口径一致——
自己再写一套 resize 会让 PSNR 与官方数字不可比（`resize_mode` 在输出目录规则里也算口径的一部分）。

Config (`data.*`)：
  image_dir          必填，context 图片目录
  target_dir         可选，留出视角目录；缺省时用 context 图自身做 target（自一致检查）
  num_input_frames   context 视角数 V（默认 6；图更多时按 linspace 等间隔取）
  num_target_frames  target 取多少张（默认 0 = 全取）
  resize_h/resize_w  默认 224/224
  square_crop        默认 true
  resize_mode        默认 lanczos
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import PIL.Image as Image
import torch
from torch.utils.data import Dataset

# 生产路径下脚本先 cd 到官方仓根，`src` 自然可导入；单跑自检脚本时不会 cd，
# 所以先按 FINESPLAT_REPO 兜底插一次 sys.path。
_REPO = os.environ.get("FINESPLAT_REPO")
if _REPO and _REPO not in sys.path:
    sys.path.insert(0, _REPO)
try:
    from src.utils.dataset_utils import _prepare_image_and_intrinsics
except ModuleNotFoundError as exc:  # pragma: no cover - 环境没准备好时的明确报错
    raise ModuleNotFoundError(
        "需要官方仓在 sys.path 上：设置 FINESPLAT_REPO=<官方仓根>，或先 cd 到官方仓根再运行"
    ) from exc

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def _natural_key(name: str) -> list:
    """`frame2` 排在 `frame10` 前面。"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def list_images(directory: str) -> list[str]:
    """目录内按自然序排列的图片文件名（不含路径）。"""
    names = [n for n in os.listdir(directory) if n.lower().endswith(_IMAGE_EXTS)]
    return sorted(names, key=_natural_key)


def _evenly_spaced(n: int, k: int) -> list[int]:
    """从 [0, n) 等间隔取 k 个不重复下标（k > n 时取全部）。"""
    if k >= n:
        return list(range(n))
    return sorted({int(round(i)) for i in np.linspace(0, n - 1, k)})


class PoseFreeDataset(Dataset):
    """单个场景的位姿-free 数据集；等价于官方 `InferenceDataset` 的一个 batch。"""

    def __init__(self, config):
        data_cfg = config.data
        self.image_dir = str(data_cfg.image_dir)
        self.target_dir = str(data_cfg.get("target_dir") or self.image_dir)
        self.num_input = int(data_cfg.num_input_frames)
        self.num_target = int(data_cfg.get("num_target_frames", 0) or 0)
        self.resize_h = int(data_cfg.get("resize_h", 224))
        self.resize_w = int(data_cfg.get("resize_w", 224))
        self.square_crop = bool(data_cfg.get("square_crop", True))
        self.resize_mode = str(data_cfg.get("resize_mode", "lanczos"))

        if not os.path.isdir(self.image_dir):
            raise FileNotFoundError(f"image_dir 不存在: {self.image_dir}")
        names = list_images(self.image_dir)
        if len(names) < self.num_input:
            raise ValueError(
                f"{self.image_dir} 只有 {len(names)} 张图，少于 num_input_frames={self.num_input}"
            )
        input_names = [names[i] for i in _evenly_spaced(len(names), self.num_input)]

        if self.target_dir == self.image_dir:
            target_paths = [os.path.join(self.image_dir, n) for n in input_names]
        else:
            if not os.path.isdir(self.target_dir):
                raise FileNotFoundError(f"target_dir 不存在: {self.target_dir}")
            tnames = list_images(self.target_dir)
            if self.num_target and self.num_target < len(tnames):
                tnames = [tnames[i] for i in _evenly_spaced(len(tnames), self.num_target)]
            target_paths = [os.path.join(self.target_dir, n) for n in tnames]

        self.input_paths = [os.path.join(self.image_dir, n) for n in input_names]
        self.target_paths = target_paths
        self.scene_name = str(data_cfg.get("scene_name") or os.path.basename(
            os.path.normpath(self.image_dir)))

    def __len__(self) -> int:
        return 1

    def _load(self, path: str) -> tuple[torch.Tensor, np.ndarray]:
        """读图并按官方协议 resize + 中心裁剪；内参同步缩放（DA3 模式下不参与计算）。"""
        with Image.open(path) as img:
            img = img.convert("RGB")
            w, h = img.size
            raw_intr = np.array([max(h, w), max(h, w), w / 2.0, h / 2.0], dtype=np.float32)
            return _prepare_image_and_intrinsics(
                img, raw_intr, self.resize_h, self.resize_w,
                self.square_crop, self.resize_mode,
            )

    def __getitem__(self, idx: int) -> dict:
        images, intrinsics = [], []
        for path in self.input_paths + self.target_paths:
            image, intr = self._load(path)
            images.append(image)
            intrinsics.append(intr)
        n = len(images)
        return {
            "image": torch.stack(images, dim=0),
            "fxfycxcy": torch.from_numpy(np.asarray(intrinsics, dtype=np.float32)),
            # 占位单位位姿：pred_pose_pred_intr 下不会参与渲染
            "c2w": torch.eye(4, dtype=torch.float32).expand(n, 4, 4).clone(),
            "index": torch.arange(n, dtype=torch.long).unsqueeze(-1),
            "scene_name": self.scene_name,
        }

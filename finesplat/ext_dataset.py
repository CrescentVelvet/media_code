"""自定义数据集的官方 Dataset 替换实现（无位姿 / 纯图片目录输入，以及位姿已知的版本）。

官方 `InferenceDataset` 要求每个场景带 GT 位姿与内参，并在载入时按输入相机做
Sim(3) 归一化（`_normalize_poses_to_input_frame`，除以 `max|t|`）。位姿-free 的
自有采集没有 GT，占位单位矩阵会让该除法除零。这里绕过归一化，只提供形状正确的
占位量：`camera_mode=pred_pose_pred_intr` 下 Stage 1 的相机全部来自 DA3
（`src/model/stage1.py:313-314`），占位位姿/内参不会被使用。

**位姿已知分支（`PosedDataset`）反过来必须做归一化**：`gt_pose_*` 在 stage1 里早退，
官方那套 `_shared_scene_normalization`（均值平移 + 平均相机系 + max|t|）一步都不会执行，
不补就会把训练分布外的绝对相机系喂给模型（2026-11-30 实测掉 4～6 dB，见 `NOTES.md` 第 17 条）。
所以这里直接调用官方静态方法，不自己重写。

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

`PosedDataset` 在此之上多读三档：`poses_json`（必填）、`pose_noise_deg`、`pose_noise_targets`，
见类文档。
"""
from __future__ import annotations

import json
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


def _jitter_rotation(c2w: np.ndarray, rng: np.random.Generator, sigma_rad: float) -> np.ndarray:
    """给每个相机的朝向加独立小角度扰动（Rodrigues 精确式，轴随机、角服从 N(0, σ)）。"""
    out = c2w.copy()
    n = out.shape[0]
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    ang = rng.normal(scale=sigma_rad, size=(n,))
    K = np.zeros((n, 3, 3), dtype=np.float32)
    K[:, 0, 1], K[:, 0, 2] = -axis[:, 2], axis[:, 1]
    K[:, 1, 0], K[:, 1, 2] = axis[:, 2], -axis[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -axis[:, 1], axis[:, 0]
    ident = np.eye(3, dtype=np.float32)[None]
    s, c = np.sin(ang)[:, None, None], (1.0 - np.cos(ang))[:, None, None]
    out[:, :3, :3] = out[:, :3, :3] @ (ident + s * K + c * (K @ K))
    return out


class PosedDataset(PoseFreeDataset):
    """位姿已知的数据集：相机取自 `data.poses_json`（`save_scene_cameras` 导出的 cameras.json）。

    `camera_mode=gt_pose_gt_intr` 下 Stage 1 **跳过 DA3、也跳过归一化**，直接拿 `c2w` /
    `fxfycxcy` 用（`src/model/stage1.py:131-138`），所以这里提供的相机必须已经在归一化
    场景坐标系里。上一次位姿-free 运行导出的 cameras.json 正满足这一点（context 的
    `max|t|` 恰为 1），内参按 `image_size`（导出时的 resize_h）等比缩放到当前分辨率。

    `data.pose_noise_deg`（默认 0）给 **context** 相机加独立旋转扰动，用来测「给定的位姿
    要多准才比预测位姿值得」；`data.pose_noise_targets=1` 时 target 一起扰动（默认不动，
    这样掉分只归因于输入的位姿误差）。
    """

    def __init__(self, config):
        super().__init__(config)
        poses_json = str(config.data.get("poses_json") or "")
        if not poses_json or not os.path.isfile(poses_json):
            raise FileNotFoundError(f"poses_json 不存在: {poses_json!r}")
        with open(poses_json, "r", encoding="utf-8") as f:
            blob = json.load(f)

        # 导出时的分辨率可能不是当前 resize，内参要跟着缩放（cx/cy 也在里面）
        scale = self.resize_h / float(blob.get("image_size", self.resize_h))
        self.ctx_c2w, self.ctx_intr = self._stack(blob["context"], scale)
        self.tgt_c2w, self.tgt_intr = self._stack(blob["target"], scale)
        self._check(self.ctx_c2w.shape[0], len(self.input_paths), "context", poses_json)
        self._check(self.tgt_c2w.shape[0], len(self.target_paths), "target", poses_json)

        # 与官方 `GeometryBackbone._shared_scene_normalization` 完全一致地重建规范系。
        # 位姿-free 分支在 stage1 里对 DA3 预测位姿做三步（按 context 均值位置平移 →
        # 转到平均相机朝向 → 除以 max|t|）；`gt_pose_*` 分支直接吃给定位姿、**不做**。
        # 少了这一步，两条分支的相机系不同（原点在物体中心 vs 相机阵均值，世界朝向也不同），
        # 模型收到的是训练分布外的绝对相机位置 → 输出被过度平滑，PSNR 掉 4～6 dB。
        self.ctx_c2w, self.tgt_c2w = self._shared_scene_normalization(
            self.ctx_c2w, self.tgt_c2w, float(config.data.get("scene_scale", 1.0) or 1.0))

        deg = float(config.data.get("pose_noise_deg", 0) or 0)
        if deg:
            rng = np.random.default_rng(int(config.data.get("pose_noise_seed", 0) or 0))
            sigma = np.deg2rad(deg)
            self.ctx_c2w = _jitter_rotation(self.ctx_c2w, rng, sigma)
            if bool(config.data.get("pose_noise_targets", False)):
                self.tgt_c2w = _jitter_rotation(self.tgt_c2w, rng, sigma)

    @staticmethod
    def _shared_scene_normalization(ctx_c2w: np.ndarray, tgt_c2w: np.ndarray,
                                    scene_scale: float = 1.0):
        """直接调用官方实现，避免自己重写一份再走样。

        官方对 DA3 预测位姿做的是「均值位置平移 + 平均相机朝向 + max|t| 归一」，
        这是模型唯一见过的相机系；给定位姿若跳过它，自一致 PSNR 的对比就不是同一口径。
        """
        from src.model.stage1 import GeometryBackbone

        ctx = torch.from_numpy(np.ascontiguousarray(ctx_c2w, dtype=np.float32))
        tgt = torch.from_numpy(np.ascontiguousarray(tgt_c2w, dtype=np.float32))
        with torch.no_grad():
            c, t = GeometryBackbone._shared_scene_normalization(
                ctx, tgt, scene_scale=scene_scale)
        return c.numpy(), t.numpy()

    @staticmethod
    def _stack(block: dict, scale: float) -> tuple[np.ndarray, np.ndarray]:
        c2w = np.asarray(block["c2w"], dtype=np.float32)
        intr = np.asarray(block["fxfycxcy"], dtype=np.float32).copy()
        intr[:, :4] *= scale
        return c2w, intr

    @staticmethod
    def _check(got: int, want: int, tag: str, path: str) -> None:
        if got != want:
            raise ValueError(
                f"poses_json 的 {tag} 相机有 {got} 个，但图片有 {want} 张（{path}）；"
                "要确认 poses_json 与当前目录是同一次划分导出的"
            )

    def __getitem__(self, idx: int) -> dict:
        images = [self._load(p)[0] for p in self.input_paths + self.target_paths]
        n = len(images)
        return {
            "image": torch.stack(images, dim=0),
            "fxfycxcy": torch.from_numpy(np.concatenate([self.ctx_intr, self.tgt_intr], axis=0)),
            "c2w": torch.from_numpy(np.concatenate([self.ctx_c2w, self.tgt_c2w], axis=0)),
            "index": torch.arange(n, dtype=torch.long).unsqueeze(-1),
            "scene_name": self.scene_name,
        }

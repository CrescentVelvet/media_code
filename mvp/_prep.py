#!/usr/bin/env python3
"""UE/FineSplat 统一图像预处理（参考实现）。

========================= 为什么需要这个文件 =========================
B001（FineSplat Stage-1）的评测走 FineSplat 的 `_prepare_image_and_intrinsics`：
  `_resize_to_cover`（等比缩放到**覆盖**目标框）→ `_center_square_crop`（中心裁方形）
  → 主点 cx/cy 减去裁切偏移。**全程保持宽高比，不形变。**

而 MVP 的 `data/dataset.py`（`[stage1-repro]` 补丁版）是**先拉伸、后裁切**：
  `cv2.resize(image, (resize_w, resize_h))` → 中心裁 `min(rw, rh)`。
  在 `square_crop=true` 时 `resize_w = resize_h/540*960`（16:9 硬编码），于是
  UE 的 2048² 会被 `cv2.resize(800,448)` 横向拉伸 **78.6%**，再裁掉 44% —— 人脸直接变形。

若 F0 走 cover、F2 走拉伸，两臂差值里就混进了预处理差异，**结论不可用**。
所以：训练侧与评测侧必须调用**同一套**几何变换。

========================= 口径（2026-12-11 定，不可随意改）=========================
- `resize_mode="lanczos"`：在 **uint8 PIL 图**上重采样（FineSplat 默认）。不用
  `cv2.resize`（默认双线性 + 无抗锯齿），也不用 torch 的 `bilinear_antialias`——
  后两者的核与量化时机都不同，会与 B001 的评测口径出现系统性偏差。
- `square_crop=True`：变化如下（数值已实测，见 §4.0b）

  | 数据 | 原图 | cover 尺寸 | 裁切 | 是否形变 |
  |---|---|---|---|---|
  | UE 2048² | 2048×2048 | 448×448 | 0 | 无 |
  | DL3DV 960×540 | 960×540 | 796×448 | 352（左右） | 无 |

- 内参缩放：`fx,fy,cx,cy` 分别乘 `scaled_w/orig_w`、`scaled_h/orig_h`，
  裁切后再减去 `start_w/start_h`。**f 与 c 用同一个缩放因子**（像素坐标同尺度）。
"""
from __future__ import annotations

import numpy as np
import PIL.Image as Image

__all__ = [
    "resize_to_cover",
    "center_square_crop",
    "prepare_image_and_intrinsics",
    "load_and_prepare",
    "describe",
]


def _to_chw_float(img: Image.Image) -> np.ndarray:
    """PIL RGB → CHW float32，值域 [0,1]。"""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return (arr.astype(np.float32) / 255.0).transpose(2, 0, 1)


def resize_to_cover(image: Image.Image, target_h: int, target_w: int,
                    resize_mode: str = "lanczos"):
    """等比缩放到**覆盖** (target_h, target_w)，返回 (chw, ow, oh, sw, sh)。"""
    orig_w, orig_h = image.size
    scale = max(target_h / orig_h, target_w / orig_w)
    scaled_h = int(round(orig_h * scale))
    scaled_w = int(round(orig_w * scale))

    if resize_mode == "lanczos":
        out = _to_chw_float(image.resize((scaled_w, scaled_h), Image.LANCZOS))
    elif resize_mode == "bilinear_antialias":
        import torch
        import torch.nn.functional as F
        t = torch.from_numpy(_to_chw_float(image)).unsqueeze(0)
        out = F.interpolate(t, size=(scaled_h, scaled_w), mode="bilinear",
                            antialias=True, align_corners=False).squeeze(0).numpy()
    else:
        raise NotImplementedError(f"未知 resize_mode: {resize_mode}")

    return out, orig_w, orig_h, scaled_w, scaled_h


def center_square_crop(chw: np.ndarray, intrinsics: np.ndarray, crop_size: int):
    """中心裁 crop_size² 并平移主点。intrinsics = [fx, fy, cx, cy]。"""
    h, w = chw.shape[-2:]
    start_h = (h - crop_size) // 2
    start_w = (w - crop_size) // 2
    out = chw[..., start_h:start_h + crop_size, start_w:start_w + crop_size]
    adj = np.asarray(intrinsics, dtype=np.float64).copy()
    adj[2] -= start_w
    adj[3] -= start_h
    return out, adj


def prepare_image_and_intrinsics(image: Image.Image, raw_intrinsics, target_h: int,
                                 target_w: int, square_crop: bool,
                                 resize_mode: str = "lanczos"):
    """等比 cover 缩放 + 可选中心裁方形 + 内参同步缩放/平移。

    Args:
        image: 已打开的 PIL 图。
        raw_intrinsics: [fx, fy, cx, cy]，**相对原图**像素坐标。
    Returns:
        (chw float32 [3,H,W] 值域 [0,1], 调整后内参 np.float64[4], info dict)
    """
    raw = np.asarray(raw_intrinsics, dtype=np.float64).reshape(4)
    chw, ow, oh, sw, sh = resize_to_cover(image, target_h, target_w, resize_mode)

    sx, sy = sw / ow, sh / oh
    intr = raw * np.array([sx, sy, sx, sy], dtype=np.float64)

    start_w = start_h = 0
    if square_crop:
        crop = min(target_h, target_w)
        start_w = (sw - crop) // 2
        start_h = (sh - crop) // 2
        chw, intr = center_square_crop(chw, intr, crop)

    info = {"orig_wh": (ow, oh), "scaled_wh": (sw, sh),
            "start_wh": (start_w, start_h),
            "out_wh": (chw.shape[-1], chw.shape[-2]),
            "scale_xy": (sx, sy), "anisotropy": sx / sy}
    return chw, intr, info


def load_and_prepare(image_path: str, raw_intrinsics, target_h: int, target_w: int,
                     square_crop: bool, resize_mode: str = "lanczos"):
    """打开文件并预处理。"""
    with Image.open(image_path) as im:
        return prepare_image_and_intrinsics(im, raw_intrinsics, target_h, target_w,
                                            square_crop, resize_mode)


def describe(info: dict) -> str:
    """一行摘要，用于日志/清单自查。"""
    ow, oh = info["orig_wh"]
    sw, sh = info["scaled_wh"]
    ow_, oh_ = info["out_wh"]
    return (f"{ow}x{oh} ->cover {sw}x{sh} ->crop@({info['start_wh'][0]},"
            f"{info['start_wh'][1]}) {ow_}x{oh_} | sx={info['scale_xy'][0]:.4f} "
            f"sy={info['scale_xy'][1]:.4f} 各向异性={info['anisotropy']:.4f}")

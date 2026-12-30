import os
import json
import torch
import numpy as np
import PIL.Image as Image

from src.datasets.base_dataset import BaseDataset
from src.utils.dataset_utils import (
    _build_avg_camera_frame,
    _load_frame_image_and_intrinsics,
    _w2c_stack_to_c2w,
    _validate_poses,
    _normalize_poses_to_input_frame,
    _pick_frame_window,
    _select_input_frames,
    _select_target_frames,
    _apply_input_ordering,
)


# ---------------------------------------------------------------------------
# Frame distance bounds (training-specific, keyed by input view count)
# ---------------------------------------------------------------------------

# Empirically determined bounds that ensure sufficient visual overlap per view count.
_FRAME_DIST_BY_NUM_INPUTS: dict[int, tuple[int, int]] = {
    6:  (30,  50),
    12: (50,  100),
    24: (100, 150),
    32: (150, 200),
    # [exp448-v10] 448²/10 视角自重建实验用。区间按相邻两档线性内插
    # （6→(30,50)、12→(50,100)），**不是官方实测值**。
    # ⚠️ 后续若要比较不同视角数的窗口效应，这里必须标为「内插设定」。
    10: (40,  75),
}


def _frame_dist_bounds(num_input_views: int) -> tuple[int, int]:
    """Return (min_dist, max_dist) frame window bounds for the given input view count.

    Args:
        num_input_views: The number of input views to be sampled.

    Returns:
        A (min_dist, max_dist) tuple of frame index distance bounds.

    Raises:
        NotImplementedError: If no bounds are defined for num_input_views.
    """
    if num_input_views not in _FRAME_DIST_BY_NUM_INPUTS:
        raise NotImplementedError(
            f"No frame distance bounds defined for num_input_views={num_input_views}. "
            "Add an entry to _FRAME_DIST_BY_NUM_INPUTS."
        )
    return _FRAME_DIST_BY_NUM_INPUTS[num_input_views]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DynamicInputDataset(BaseDataset):
    """Training dataset that supports dynamic multi-resolution batching."""

    def __init__(self, config):
        """
        Args:
            config: OmegaConf config containing training and data settings.
        """
        super().__init__(config)
        self.config = config
        self.evaluation = config.get("evaluation", False)
        self.data_path = self._load_scene_paths(config.data.data_path)
        self._scene_len()

    def _scene_len(self):
        """Set num_of_scenes from the loaded data_path list."""
        self.num_of_scenes = len(self.data_path)

    @staticmethod
    def _load_scene_paths(data_list_file: str) -> list[str]:
        """Resolve scene JSON paths; relative paths are anchored to the list file's directory.

        Args:
            data_list_file: Path to a text file listing scene JSON paths, one per line.

        Returns:
            A list of absolute paths to scene JSON files.
        """
        data_folder = data_list_file.rsplit('/', 1)[0]
        with open(data_list_file, 'r') as f:
            paths = [line.strip() for line in f if line.strip()]
        return [p if p.startswith("/") else os.path.join(data_folder, p) for p in paths]

    def _load_depth_stack(self, frames, image_base_dir, target_h, target_w):
        """[exp448-depth] E6 深度监督：按 RGB 同一几何（cover-resize + 中心方形裁切）加载 GT 深度。

        返回 (depth_m (N,1,h,w) 米制, valid (N,1,h,w) 0/1)。深度用 NEAREST（不插值出不存在
        的深度）；valid = 有限且 >0，再在深度不连续处腐蚀 2 px（前景/背景混合像素不监督）。
        无 depth_path 或文件缺失的帧：depth=0、valid=0（loss 按有深度像素归一化，自动跳过）。
        """
        square_crop = self.config.data.square_crop
        crop_size = min(target_h, target_w)
        depths, valids = [], []
        for frame in frames:
            rel = frame.get("depth_path", "") or ""
            path = os.path.join(image_base_dir, rel) if rel else ""
            if not rel or not os.path.isfile(path):
                depths.append(torch.zeros(1, target_h, target_w))
                valids.append(torch.zeros(1, target_h, target_w))
                continue
            arr = np.load(path).astype(np.float32)
            if arr.ndim == 3:
                arr = arr[..., 0]
            ok = np.isfinite(arr) & (arr > 0)
            arr = np.where(ok, arr, 0.0).astype(np.float32)
            # 与 dataset_utils._resize_to_cover 同款取整：scale=max(target/orig)，round
            orig_h, orig_w = arr.shape
            scale = max(target_h / orig_h, target_w / orig_w)
            scaled_h, scaled_w = round(orig_h * scale), round(orig_w * scale)
            d = np.array(
                Image.fromarray(arr, mode="F").resize((scaled_w, scaled_h), Image.NEAREST),
                dtype=np.float32,
            )
            v = np.array(
                Image.fromarray((ok * 255).astype(np.uint8), mode="L").resize(
                    (scaled_w, scaled_h), Image.NEAREST
                )
            ) > 127
            if square_crop:
                # 与 _center_square_crop 同款：中心方形裁切
                start_h = (scaled_h - crop_size) // 2
                start_w = (scaled_w - crop_size) // 2
                d = d[start_h:start_h + crop_size, start_w:start_w + crop_size]
                v = v[start_h:start_h + crop_size, start_w:start_w + crop_size]
            d_t = torch.from_numpy(np.ascontiguousarray(d))
            v_t = torch.from_numpy(np.ascontiguousarray(v))
            # 深度不连续处腐蚀 2 px：邻差 > max(0.1 m, 2% 深度) 视为边缘。
            # [exp448-depth-erosion2] E6 §3.2 第 4 条修订（2026-12-18）：**单侧腐蚀**——只腐蚀边缘的
            #   远侧（背景侧）并向背景方向扩 2 px，近侧（物体侧）一律保留。
            #   原双侧腐蚀会把 448² 下宽度 ≤4 px 的细长物体（灯管/椅腿/手指/镜框）整条排除出深度监督，
            #   预测深度里这些物体直接消失（黄区可视化实测）。标签噪声主要来自背景侧的混合像素
            #   （NEAREST 可能取到前景深度），物体侧像素 RGB 以前景为主、标签基本一致，无需腐蚀。
            if v_t.any():
                dd = torch.where(v_t, d_t, torch.zeros_like(d_t))
                both_x = v_t[..., 1:] & v_t[..., :-1]
                both_y = v_t[..., 1:, :] & v_t[..., :-1, :]
                thr_x = torch.clamp(0.02 * torch.minimum(dd[..., 1:], dd[..., :-1]), min=0.1)
                thr_y = torch.clamp(0.02 * torch.minimum(dd[..., 1:, :], dd[..., :-1, :]), min=0.1)
                edge_x = ((dd[..., 1:] - dd[..., :-1]).abs() > thr_x) & both_x
                edge_y = ((dd[..., 1:, :] - dd[..., :-1, :]).abs() > thr_y) & both_y
                # 远侧判定：x 方向相邻对 (i, i+1)，深的一侧为背景侧
                far_r = edge_x & (dd[..., 1:] > dd[..., :-1])   # i+1 侧远
                far_l = edge_x & (dd[..., :-1] > dd[..., 1:])   # i   侧远
                far_d = edge_y & (dd[..., 1:, :] > dd[..., :-1, :])   # j+1 侧远
                far_u = edge_y & (dd[..., :-1, :] > dd[..., 1:, :])   # j   侧远
                big = torch.zeros_like(v_t)
                # 向背景方向扩 n px（不对称膨胀：不回头腐蚀物体侧）。
                # n = data.depth_erode_px，默认 1（2026-12-18 峰哥定）：单侧后噪声只在背景侧，
                # 1 px 已覆盖 NEAREST 的取值抖动；边缘旁背景像素对 floater/鬼影更重要。
                # 若差异图在背景边缘出现高频误差，改回 2 重跑即可，不必改补丁。
                _n_px = int(self.config.data.get("depth_erode_px", 1))
                for _s in range(1 + max(0, _n_px)):                   # 位移 0..n
                    if _s == 0:
                        big[..., 1:] |= far_r
                        big[..., :-1] |= far_l
                        big[..., 1:, :] |= far_d
                        big[..., :-1, :] |= far_u
                    else:
                        big[..., 1 + _s:] |= far_r[..., :far_r.shape[-1] - _s]
                        big[..., :-(1 + _s)] |= far_l[..., _s:]
                        big[..., 1 + _s:, :] |= far_d[:far_d.shape[-2] - _s, :]
                        big[..., :-(1 + _s), :] |= far_u[_s:, :]
                v_t = v_t & ~big
            depths.append(d_t.unsqueeze(0))
            valids.append(v_t.unsqueeze(0).float())
        return torch.stack(depths), torch.stack(valids)

    def process_frames(
        self,
        frames: list[dict],
        image_base_dir: str,
        target_h: int,
        target_w: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load images and camera data for a list of frames, applying configured resize/crop.

        Args:
            frames: List of frame dicts from the scene JSON, each containing image path
                and camera parameters.
            image_base_dir: Directory used to resolve relative image paths.
            target_h: Target image height after resizing.
            target_w: Target image width after resizing.

        Returns:
            A tuple of (images, intrinsics, c2ws) where images is (N, C, H, W),
            intrinsics is (N, 4), and c2ws is (N, 4, 4).
        """
        square_crop = self.config.data.square_crop

        image_tensors, intrinsics_list = [], []
        for frame in frames:
            image_tensor, intrinsics = _load_frame_image_and_intrinsics(
                frame, image_base_dir, target_h, target_w, square_crop
            )
            image_tensors.append(image_tensor)
            intrinsics_list.append(torch.from_numpy(intrinsics).float())

        images = torch.stack(image_tensors, dim=0)
        intrinsics = torch.stack(intrinsics_list, dim=0)
        c2ws = _w2c_stack_to_c2w(frames)
        return images, intrinsics, c2ws

    def _get_views(
        self,
        sampled_idx: int,
        resolution: tuple[int, int],
        num_views_to_input: int,
        num_views_to_target: int,
    ) -> dict:
        """Load a scene and select input/target frames at the specified resolution.

        Args:
            sampled_idx: Index into data_path for the scene to load.
            resolution: (height, width) tuple for image loading.
            num_views_to_input: Number of input frames to select.
            num_views_to_target: Number of target frames to select.

        Returns:
            A dict with separate input/target image, intrinsic, pose, and index tensors,
            plus the scene_name string.

        Raises:
            ValueError: If poses contain NaN or Inf after normalization.
        """
        scene_path = self.data_path[sampled_idx]
        with open(scene_path, 'r') as f:
            data_json = json.load(f)

        scene_name = data_json['scene_name']
        frames = data_json['frames']
        image_base_dir = scene_path.rsplit('/', 1)[0]
        target_h, target_w = int(resolution[0]), int(resolution[1])

        input_select_type = self.config.data.input_frame_select_type
        target_select_type = self.config.data.target_frame_select_type
        target_has_input = self.config.data.target_has_input
        scene_scale_factor = self.config.data.get("scene_scale", 1.0)
        uniform_every = self.config.data.get("target_uniform_every", 8)

        min_dist, max_dist = _frame_dist_bounds(num_views_to_input)
        # [exp448-window] E6 §3.3 退路（2026-12-17）：允许 yaml 覆盖窗口帧距
        # （data.window_min_dist / data.window_max_dist）。缺键 = 原表，E3/E5/E7 行为不变。
        # 动机：Hypersim 相机约 0.15 m/帧，40–75 帧窗口基线 ≈ 9 m，归一化深度 d_n = 深度/基线
        # 落到 0.05–1（sigmoid 低斜率区，σ′ 只有中段的 1/50–1/1000）；缩短窗口可直接抬高 d_n。
        _wmin = self.config.data.get("window_min_dist", None)
        _wmax = self.config.data.get("window_max_dist", None)
        if _wmin is not None or _wmax is not None:
            min_dist = int(_wmin) if _wmin is not None else min_dist
            max_dist = int(_wmax) if _wmax is not None else max_dist
        # [exp448-random-view] E6-2 §1.4 ⑤（2026-12-23）：无序视角数据（BlendedMVS 等 COLMAP 场景）
        # 没有「帧距」概念，按视频窗口取候选会取空或被窗口长度断言拦下（场景常只有 20–60 张图）。
        # **场景级开关**：opencv_cameras.json 顶层 "frame_window_mode": "random"（转换器写入），
        # 同一清单里可与视频场景混训；缺键 = video（原行为，E3/E5/E7/E8 不受影响）。
        # random 时：把窗口参数设成「刚好够选」以通过下面的断言，候选在 _pick_frame_window 之后
        # 整体替换为全部帧，其余（target/input 选择、排序、深度）不变。
        _window_mode = str(data_json.get("frame_window_mode", "video")).lower()
        if _window_mode == "random":
            _need = (max(num_views_to_input, num_views_to_target) if target_has_input
                     else num_views_to_input + num_views_to_target)
            min_dist = max_dist = _need
        min_dist = min(min_dist, len(frames) - 1)
        max_dist = min(max_dist, len(frames) - 1)
        assert min_dist <= max_dist
        min_required = (
            max(num_views_to_input, num_views_to_target) - 1
            if target_has_input
            else num_views_to_input + num_views_to_target - 1
        )
        assert min_dist >= min_required

        candidate_indices = _pick_frame_window(len(frames), min_dist, max_dist)

        if _window_mode == "random":
            # 候选 = 全部帧；下方 _select_target_frames / _select_input_frames 按既有类型（random / uniform）选。
            candidate_indices = list(range(len(frames)))

        target_frame_idx = sorted(_select_target_frames(
            candidate_indices, target_select_type, num_views_to_target, uniform_every,
        ))

        if not target_has_input:
            candidate_indices = [x for x in candidate_indices if x not in target_frame_idx]

        input_frame_idx = sorted(_select_input_frames(
            candidate_indices, input_select_type, num_views_to_input,
        ))
        input_frame_idx = _apply_input_ordering(
            input_frame_idx,
            reverse=np.random.rand() < self.config.data.get("reverse_input_prob", 0.0),
            shuffle=np.random.rand() < self.config.data.get("shuffle_input_prob", 0.0),
        )

        target_images, target_intr, target_c2ws = self.process_frames(
            [frames[i] for i in target_frame_idx], image_base_dir, target_h, target_w
        )
        input_images, input_intr, input_c2ws = self.process_frames(
            [frames[i] for i in input_frame_idx], image_base_dir, target_h, target_w
        )

        # [exp448-depth] E6 深度监督：仅 data.depth_mode=on 时生效，否则 dict 与原版逐键相同。
        # scale_f 必须在 _normalize_poses_to_input_frame 之前按同一口径算（输入相机中心化后
        # |t| 分量最大值），GT 深度（米）× scale_f 后才与 dist（归一化场景单位）同尺度。
        _depth_on = str(self.config.data.get("depth_mode", "off")).lower() == "on"
        _depth_extra = {}
        if _depth_on:
            _avg = _build_avg_camera_frame(input_c2ws)
            _t = torch.matmul(torch.inverse(_avg).unsqueeze(0), input_c2ws)[:, :3, 3]
            _sf = 1.0 / (scene_scale_factor * _t.abs().max().clamp(min=1e-12))
            input_depth_m, input_depth_valid = self._load_depth_stack(
                [frames[i] for i in input_frame_idx], image_base_dir, target_h, target_w
            )
            _depth_extra = {
                "input_depth": input_depth_m * _sf,
                "input_depth_valid": input_depth_valid,
                "input_depth_scale_f": torch.full((input_depth_m.shape[0],), float(_sf)),
            }

        _validate_poses(target_c2ws, "target")
        _validate_poses(input_c2ws, "input")

        input_c2ws, target_c2ws = _normalize_poses_to_input_frame(
            input_c2ws, target_c2ws, scene_scale_factor
        )

        for label, c2ws in [("input", input_c2ws), ("target", target_c2ws)]:
            if torch.isnan(c2ws).any() or torch.isinf(c2ws).any():
                raise ValueError(f"NaN or Inf in {label} poses after normalization")

        return {
            "input_image": input_images,
            "input_fxfycxcy": input_intr,
            "input_c2w": input_c2ws,
            "target_image": target_images,
            "target_fxfycxcy": target_intr,
            "target_c2w": target_c2ws,
            "input_indices": torch.tensor(input_frame_idx).long().unsqueeze(-1),
            "target_indices": torch.tensor(target_frame_idx).long().unsqueeze(-1),
            "scene_name": scene_name,
            **_depth_extra,
        }

"""CPU 自检：`ext_dataset` 两个数据集的接口契约（不进模型、不占 GPU）。

官方 `src/commands/inference_finesplat.py` 按 `num_input` 把 batch 切成 input/target，
再假定存在 `image / fxfycxcy / c2w / index / scene_name` 五个字段。这个测试把这些约定钉死：
形状、拼接顺序（先 context 后 target）、占位位姿是单位阵、自然序（frame2 在 frame10 前）；
`PosedDataset` 则额外钉死「相机原样透传、内参按 image_size 缩放、扰动只作用于 context」。

改 `ext_dataset.py` 之后先跑它，比在 GPU 上跑两分钟才发现 `scene_name` 是 list 划算。

    python 06_selftest_dataset.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from ext_dataset import PoseFreeDataset, PosedDataset, _jitter_rotation, list_images


def _make_images(directory: Path, names: list[str], seed: int,
                 size: tuple[int, int] = (48, 64)) -> None:
    """不同目录必须给不同 seed：同一个 rng 种子会让两边的首图内容一模一样，
    「target 与 context 不同图」这条断言就会误报。"""
    rng = np.random.default_rng(seed)
    for name in names:
        arr = (rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)
        Image.fromarray(arr).save(directory / name)


def _cfg(image_dir: Path, target_dir: Path | None, num_input: int, num_target: int = 0):
    data = {
        "image_dir": str(image_dir),
        "num_input_frames": num_input,
        "num_target_frames": num_target,
        "resize_h": 32,
        "resize_w": 32,
        "square_crop": True,
        "resize_mode": "lanczos",
        "scene_name": "selftest",
    }
    if target_dir is not None:
        data["target_dir"] = str(target_dir)
    return OmegaConf.create({"data": data})


def _write_cams(path: Path, n_ctx: int, n_tgt: int, image_size: int) -> None:
    """造一个和 `ply_io.save_scene_cameras` 同构的 cameras.json（c2w 的 t 只放 x 便于辨认）。"""
    def block(n: int, base: float) -> dict:
        c2w = []
        for i in range(n):
            m = np.eye(4, dtype=np.float32)
            m[0, 3] = base + i
            c2w.append(m.tolist())
        return {"frame_index": list(range(n)), "c2w": c2w,
                "fxfycxcy": [[100.0, 100.0, 16.0, 16.0]] * n}

    blob = {"convention": "opencv", "image_size": image_size,
            "context": block(n_ctx, 0.0), "target": block(n_tgt, 1.0)}
    path.write_text(json.dumps(blob), encoding="utf-8")


def main() -> int:
    failures = []

    def expect(cond: bool, msg: str) -> None:
        print(("✅ " if cond else "❌ ") + msg)
        if not cond:
            failures.append(msg)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ctx, tgt = root / "ctx", root / "holdout"
        ctx.mkdir()
        tgt.mkdir()
        # 故意让字典序与自然序不一致
        _make_images(ctx, ["frame1.png", "frame2.png", "frame10.png", "frame11.png"], seed=0)
        _make_images(tgt, ["t1.png", "t2.png"], seed=1)

        expect(list_images(str(ctx)) == ["frame1.png", "frame2.png", "frame10.png", "frame11.png"],
               "自然序：frame2 排在 frame10 之前")

        # ① 自一致模式：target = context
        ds = PoseFreeDataset(_cfg(ctx, None, 4))
        sample = ds[0]
        expect(len(ds) == 1, "单场景数据集长度 = 1")
        expect(sample["image"].shape == (8, 3, 32, 32), f"自一致 image 形状 {tuple(sample['image'].shape)}")
        expect(torch.equal(sample["image"][:4], sample["image"][4:]), "自一致时 target 与 context 同图")
        expect(sample["c2w"].shape == (8, 4, 4) and torch.allclose(sample["c2w"], torch.eye(4).expand(8, 4, 4)),
               "占位位姿为单位阵")
        expect(torch.equal(sample["index"].flatten(), torch.arange(8)), "index 是 0..N-1")
        expect(isinstance(sample["scene_name"], str), "scene_name 是 str（collate 后才是 list）")
        expect(sample["fxfycxcy"].shape == (8, 4) and bool(torch.isfinite(sample["fxfycxcy"]).all()),
               "占位内参有限")

        # ② 留出视角：先 context 后 target
        ds = PoseFreeDataset(_cfg(ctx, tgt, 4, num_target=1))
        sample = ds[0]
        expect(sample["image"].shape == (5, 3, 32, 32), f"留出 image 形状 {tuple(sample['image'].shape)}")
        expect(not torch.equal(sample["image"][0], sample["image"][4]), "target 与 context 不同图")

        # ③ 视角数多于图片数时按等间隔取，不许重复
        ds = PoseFreeDataset(_cfg(ctx, None, 2))
        expect(ds.input_paths[0].endswith("frame1.png") and ds.input_paths[1].endswith("frame11.png"),
               "取 2 视角时按 linspace 取首尾")

        # ④ 图片不够时报错而不是静默少取
        try:
            PoseFreeDataset(_cfg(ctx, None, 9))
            expect(False, "num_input 超过图片数时应报错")
        except ValueError:
            expect(True, "num_input 超过图片数时报错")

        # ⑤ PosedDataset：相机原样透传、内参按 image_size 缩放
        cams = root / "cams.json"
        _write_cams(cams, 4, 2, image_size=64)      # 当前 resize 是 32 → 缩放 0.5
        cfg = _cfg(ctx, tgt, 4, num_target=2)
        cfg.data.poses_json = str(cams)
        sample = PosedDataset(cfg)[0]
        expect(sample["c2w"].shape == (6, 4, 4), f"posed c2w 形状 {tuple(sample['c2w'].shape)}")
        expect(float(sample["c2w"][0, 0, 3]) == 0.0 and float(sample["c2w"][4, 0, 3]) == 1.0,
               "posed 同样先 context 后 target")
        expect(bool(torch.allclose(sample["c2w"][:, 3, :], torch.tensor([0.0, 0.0, 0.0, 1.0]))),
               "posed c2w 底行保持 [0,0,0,1]")
        expect(bool(np.allclose(sample["fxfycxcy"][0].numpy(), [50.0, 50.0, 8.0, 8.0])),
               "内参随 32/64 缩放到 [50,50,8,8]")

        # ⑥ 位姿扰动：只动 context，旋转仍正交
        expect(bool(np.array_equal(_jitter_rotation(np.tile(np.eye(4, dtype=np.float32), (3, 1, 1)),
                                                   np.random.default_rng(0), 0.0),
                                   np.tile(np.eye(4, dtype=np.float32), (3, 1, 1)))),
               "σ=0 时扰动是恒等")
        cfg = _cfg(ctx, tgt, 4, num_target=2)
        cfg.data.poses_json = str(cams)
        cfg.data.pose_noise_deg = 1.0
        cfg.data.pose_noise_seed = 0
        sample = PosedDataset(cfg)[0]
        R = sample["c2w"][:, :3, :3]
        expect(float((R @ R.transpose(1, 2) - torch.eye(3)).abs().max()) < 1e-5,
               "扰动后旋转矩阵仍正交")
        target_t = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        expect(bool(torch.allclose(sample["c2w"][4:, :3, 3], target_t)),
               "默认只扰动 context，target 位姿不动")

    print("\n🎉 全部通过" if not failures else f"\n❌ {len(failures)} 项失败")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

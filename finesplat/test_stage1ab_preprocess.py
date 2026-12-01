# -*- coding: utf-8 -*-
"""test_stage1ab_preprocess.py —— 1-a/1-b 预处理对齐探针（2026-12-02 复审 P1-2 验收）。

对同一场景同一帧序列，分别走两条数据管线并逐元素对拍：
  A. 官方 train.py 入口：MVP/dataset.py（根目录版，保纵横比缩放+中心 square crop）
  B. 当前入口 train_stage3.py：MVP/data/dataset.py（部署了 stage1ab_setup.py 的
     [stage1-repro] crop 补丁后，应与 A 一致）

对拍内容：输出图像 (V,3,H,W)、内参 (V,4)、c2w (V,4,4)。任何一项不一致即失败。

用法（在 MVP 仓根内运行，CPU 即可）：
  cd /data/00950754/repos/MVP
  python /data/00950754/code/media_code/finesplat/test_stage1ab_preprocess.py \
      --scene-json <某 scene 的 opencv_cameras.json> [--n-frames 8]

无真实数据时可用 --make-synth 生成合成场景（960x540 随机图 + 随机相机）验证管线等价性。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch


def build_config(scene_json, repo_root):
    from easydict import EasyDict
    cfg = EasyDict({
        "data": {
            "data_path": os.path.join(repo_root, "_probe_scene_list.txt"),
            "input_frame_select_type": "uniform",
            "target_frame_select_type": "random",
            "num_input_frames": 6,
            "num_target_frames": 2,
            "max_frame_dist": 16,
            "min_frame_dist": "all" if False else 8,
            "target_has_input": True,
            "shuffle_input_prob": 0.0,
            "reverse_input_prob": 0.0,
            "square_crop": True,
            "scene_scale": 1.0,
            "seed": 777,
            "resize_h": 224,
            "resize_w": 224,
        },
        "model": {"patch_size": 4, "patch_factor": 2},
        "training": {
            "num_views": [6], "target_views": [2], "res_dict": [[224, 224]],
        },
    })
    with open(cfg.data.data_path, "w", encoding="utf-8") as f:
        f.write(scene_json + "\n")
    return cfg


def load_frames(scene_json, n_frames):
    with open(scene_json, encoding="utf-8") as f:
        data = json.load(f)
    frames = data["frames"]
    step = max(1, len(frames) // n_frames)
    sel = frames[::step][:n_frames]
    base = os.path.dirname(scene_json)
    return sel, base


def make_synth(scene_json, n_frames, w=960, h=540, seed=0):
    """生成合成场景：随机图 + 合理的漫游相机（平移小、朝向一致）。"""
    rng = np.random.RandomState(seed)
    base = os.path.dirname(scene_json)
    os.makedirs(base, exist_ok=True)
    import PIL.Image as Image
    frames = []
    t = np.linspace(0, 0.6, n_frames)
    for i in range(n_frames):
        arr = rng.randint(0, 255, (h, w, 3), dtype=np.uint8)
        name = f"probe_{i:04d}.png"
        Image.fromarray(arr).save(os.path.join(base, name))
        # c2w：沿 x 缓慢平移，朝向 -z（OpenCV 相机系）
        angle = 0.15 * np.sin(t[i] * np.pi)
        c = np.cos(angle); s = np.sin(angle)
        c2w = np.array([
            [c, 0, s, t[i]],
            [0, 1, 0, 0.05 * np.sin(t[i] * 2 * np.pi)],
            [-s, 0, c, 0],
            [0, 0, 0, 1],
        ], dtype=np.float64)
        w2c = np.linalg.inv(c2w)
        frames.append({"file_path": name, "fx": 700.0, "fy": 705.0,
                       "cx": w / 2 + 3.0, "cy": h / 2 - 2.0,
                       "h": h, "w": w, "w2c": w2c.tolist()})
    with open(scene_json, "w", encoding="utf-8") as f:
        json.dump({"scene_name": "probe", "frames": frames}, f)
    return frames, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=os.getcwd())
    ap.add_argument("--scene-json", default=None)
    ap.add_argument("--n-frames", type=int, default=6)
    ap.add_argument("--make-synth", action="store_true")
    ap.add_argument("--tol", type=float, default=2e-5, help="像素值容差（cv2/PIL 实现差异）")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo_root)
    sys.path.insert(0, repo)
    os.chdir(repo)

    if args.make_synth:
        scene_json = os.path.join(repo, "_probe_scene", "opencv_cameras.json")
        frames, base = make_synth(scene_json, args.n_frames)
    else:
        assert args.scene_json, "真实对拍需 --scene-json；无数据用 --make-synth"
        scene_json = os.path.abspath(args.scene_json)
        frames, base = load_frames(scene_json, args.n_frames)

    cfg = build_config(scene_json, repo)

    # A. 官方 train.py 管线（根 dataset.py）
    import dataset as root_ds_mod
    ds_a = root_ds_mod.Dataset(cfg)
    out_a = ds_a.process_frames(frames, base)  # (images, intr, c2w, ratio)
    img_a, intr_a, c2w_a = out_a[0], out_a[1], out_a[2]

    # B. train_stage3 管线（data/dataset.py，已打 crop 补丁）
    from data.dataset import Dataset as BucketDataset
    ds_b = BucketDataset(cfg)
    img_b, intr_b, c2w_b = ds_b.process_frames(frames, base, [224, 224])

    ok = True
    def cmp(name, x, y):
        nonlocal ok
        x = x.float(); y = y.float()
        if x.shape != y.shape:
            print(f"❌ {name}: shape {tuple(x.shape)} vs {tuple(y.shape)}"); ok = False; return
        d = (x - y).abs().max().item()
        good = d <= (args.tol if x.dim() == 4 else 1e-5)
        print(f"{'✅' if good else '❌'} {name}: shape={tuple(x.shape)} max|diff|={d:.3e}")
        ok &= good

    cmp("image", img_a, img_b)
    cmp("intrinsics", intr_a, intr_b)
    cmp("c2w", c2w_a, c2w_b)

    # 关键数值抽查：crop 口径 fx' = fx_raw*400/w_raw（400=round(int(224/540*960)/8)*8），
    # stretch 口径 fx' = fx_raw*224/w_raw。用帧自身 K 与宽高判定，避免写死期望。
    f0, w0 = frames[0]["fx"], frames[0]["w"]
    fx_crop = f0 * 400 / w0
    fx_stretch = f0 * 224 / w0
    fx0 = intr_b[0, 0].item()
    print(f"fx[0]={fx0:.4f}（crop 口径≈{fx_crop:.4f}，stretch 口径≈{fx_stretch:.4f}）")
    if abs(fx0 - fx_crop) > max(1.0, 0.01 * fx_crop):
        print("❌ fx 不符合 crop 口径，预处理补丁未生效？"); ok = False

    os.remove(cfg.data.data_path)
    print("== 预处理对拍通过 ==" if ok else "== 预处理对拍失败 ==")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

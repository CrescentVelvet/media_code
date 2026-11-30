"""19_convert_train_data.py — 自有 DA3 场景 → FineSplat【训练】数据契约。

训练数据集（`src/datasets/dynamic_dataset.py:DynamicInputDataset`）按官方 `scene_lists.py`
的约定读：

    <data.root>/<data.split>/<scene_id>/opencv_cameras.json
    { "scene_name": str,
      "frames": [ {"file_path": <相对该 json 目录>, "fx","fy","cx","cy","w2c":4×4}, ... ] }

它与推理用的 `ext_dataset` cameras.json（存 c2w、内参按 image_size 基准）【不是一回事】：
训练侧存的是 **w2c**（`_w2c_stack_to_c2w` 会 inv 它），内参是**磁盘原图分辨率**口径——
数据集层再按 `resize_h/resize_w` resize 并同步缩放内参（`_prepare_image_and_intrinsics`）。
归一化（平移到均值相机系 + max|t|=1）由数据集层 `_normalize_poses_to_input_frame` 做，
本脚本【不做】任何归一化，只搬位姿 + 还原内参尺度，保持与官方 raw json 同构。

两个必须对齐的口径（错了不会报错但训练会崩）：

1. **相机↔图片对应**：`cameras.npz` 的相机 i 对应原图列表第 `view_indices[i]` 张。
   原图列表排序必须复刻 `da3_human/08_bench_official_gs.py:92-96`（glob jpg/jpeg/png 后整体
   sorted，即按文件名字典序）。08 用 `np.linspace(0,N-1,n_views).round()` 从这批文件里抽帧，
   `view_indices` 存进 npz，所以这里逆着它取图，位姿与像素才一一对得上。

2. **内参尺度**：npz 的 `intrinsics` 是 process_res（504p→378×504）口径，磁盘图是
   1440×1920。要乘回 `W_orig/W_proc, H_orig/H_proc`（`scale_factor`/`is_metric` 是【世界尺度】，
   与内参无关；训练层会把世界尺度归一掉，这里不碰平移缩放）。还原后 cx≈W/2、cy≈H/2 自检。

视角数上限（写进 selftest，这里先提示）：每场景 frames=len(cameras)=32 时，官方
`_FRAME_DIST_BY_NUM_INPUTS` 的 32 视角桶 `min_required=32 > 31` 会 assert 炸，只能用
2/6/12/24 桶。脚本会按 frames 数打印可用桶。

    # 单场景
    python 19_convert_train_data.py \
        --scene ~/output/da3_portrait_batch_v2/3a8b.../ \
        --out-root ~/datasets/finesplat_human --split train
    # 批量（自动发现含 cameras.npz 的子目录）
    python 19_convert_train_data.py --batch ~/output/da3_portrait_batch_v2 \
        --out-root ~/datasets/finesplat_human --split train --scene-list-out ~/datasets/finesplat_human/train_scenes.txt
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.exit("❌ 需要 Pillow（finesplat env 已装）：pip install pillow")

# 复刻 da3_human/08_bench_official_gs.py:92-96 的取图口径（glob 三类再整体 sorted）
def list_images_sorted(d: str) -> list[str]:
    files: list[str] = []
    for pat in ("*.jpg", "*.jpeg", "*.png"):
        files.extend(glob.glob(os.path.join(d, pat)))
    return sorted(files)


def convert_scene(scene_dir: str, out_scene_dir: str, images_mode: str) -> dict:
    scene_dir = os.path.abspath(os.path.expanduser(scene_dir))
    npz_path = os.path.join(scene_dir, "cameras.npz")
    images_dir = os.path.join(scene_dir, "images")
    if not os.path.isfile(npz_path):
        sys.exit(f"❌ 缺 {npz_path}")
    if not os.path.isdir(images_dir):
        sys.exit(f"❌ 缺 {images_dir}")

    z = np.load(npz_path)
    ext = np.asarray(z["extrinsics"], dtype=np.float64)   # (N,3,4) w2c（DA3 惯例，勿求逆）
    K = np.asarray(z["intrinsics"], dtype=np.float64).reshape(-1, 3, 3)
    if ext.ndim != 3 or ext.shape[1:] != (3, 4):
        if ext.shape[-2:] == (4, 4):
            ext = ext[:, :3, :]
        else:
            sys.exit(f"❌ extrinsics 形状异常 {ext.shape}，期望 (N,3,4)/(N,4,4)")
    N = ext.shape[0]

    # depth 尾两维是 process 分辨率 (H_proc, W_proc)；npz 内参是这个口径
    H_proc, W_proc = int(np.asarray(z["depth"]).shape[-2]), int(np.asarray(z["depth"]).shape[-1])
    view_indices = (np.asarray(z["view_indices"]).astype(int) if "view_indices" in z.files
                    else np.arange(N))
    if len(view_indices) != N:
        sys.exit(f"❌ view_indices 长度 {len(view_indices)} != 相机数 {N}")

    files_all = list_images_sorted(images_dir)
    if files_all and os.path.basename(files_all[0]) == ".done":
        files_all = [f for f in files_all if os.path.basename(f) != ".done"]
    if max(view_indices) >= len(files_all):
        sys.exit(f"❌ view_indices 最大 {max(view_indices)} >= 图片数 {len(files_all)}")

    # w2c 3x4 → 4x4（末行 [0,0,0,1]），与官方 _w2c_stack_to_c2w 的输入同构
    w2c = np.zeros((N, 4, 4), dtype=np.float64)
    w2c[:, :3, :] = ext
    w2c[:, 3, 3] = 1.0

    frames = []
    for i in range(N):
        path = files_all[int(view_indices[i])]
        with Image.open(path) as im:
            W_orig, H_orig = im.size
        # 内参从 process 口径还原到磁盘原图口径（等比缩放，不牵扯世界尺度）
        sx, sy = W_orig / W_proc, H_orig / H_proc
        fx, fy, cx, cy = K[i, 0, 0], K[i, 1, 1], K[i, 0, 2], K[i, 1, 2]
        fx, cx = fx * sx, cx * sx
        fy, cy = fy * sy, cy * sy

        # 内参合理性：主点应落在画面中心附近（偏离过半说明口径错了）
        if abs(cx - W_orig / 2) > 0.25 * W_orig or abs(cy - H_orig / 2) > 0.25 * H_orig:
            sys.exit(f"❌ 相机 {i} 主点 ({cx:.1f},{cy:.1f}) 远离原图中心 "
                     f"({W_orig/2:.0f},{H_orig/2:.0f})——内参尺度还原可能有误")

        # 图片落到 scene 目录（file_path 相对 json 目录，官方 os.path.join(base_dir,file_path)）
        base = os.path.basename(path)
        dst = os.path.join(out_scene_dir, base)
        if images_mode == "copy":
            if os.path.abspath(path) != os.path.abspath(dst):
                shutil.copy2(path, dst)
        elif images_mode == "symlink":
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(path, dst)
        # images_mode == "abs"：不落文件，file_path 用绝对路径（os.path.join 遇绝对路径会丢弃 base）
        frames.append({
            "file_path": base if images_mode in ("copy", "symlink") else path,
            "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
            "w2c": w2c[i].tolist(),
            "width": int(W_orig), "height": int(H_orig),
        })

    return {
        "scene_name": os.path.basename(os.path.normpath(scene_dir)),
        "_note": "w2c (OpenCV, DA3 extrinsics), intrinsics at disk-image resolution; "
                 "no scene normalization (done by training dataset layer)",
        "_process_res": [W_proc, H_proc],
        "frames": frames,
    }


def validate_frames(frames: list[dict]) -> None:
    """官方 _validate_poses 同判据：c2w=inv(w2c)，det(R)≈1、|t|<=1e3（dataset_utils.py:131）。"""
    W = np.stack([f["w2c"] for f in frames]).astype(np.float64)  # (N,4,4)
    C2W = np.linalg.inv(W)
    dets = np.linalg.det(C2W[:, :3, :3])
    if np.isnan(dets).any():
        sys.exit("❌ c2w 旋转行列式出现 NaN")
    if not np.allclose(dets, 1.0, atol=1e-3):
        sys.exit(f"❌ det(R)≠1（{dets.min():.4f}~{dets.max():.4f}），w2c 不是刚体")
    t = C2W[:, :3, 3]
    if np.abs(t).max() > 1e3:
        sys.exit(f"❌ 平移过大 max|t|={np.abs(t).max():.1f}，超出 _validate_poses 阈值")
    # 逐帧尺寸一致性（内参还原依赖每张图尺寸）
    sizes = {(f["width"], f["height"]) for f in frames}
    if len(sizes) != 1:
        sys.exit(f"❌ 场景内图片尺寸不一致 {sizes}；本转换器假设同尺寸 DA3 batch")


def usable_buckets(n_frames: int, target_has_input: bool = False) -> list[int]:
    """复刻 dynamic_dataset.py:105-112 的 assert 链，算该场景能喂哪些 input 桶。

    min_dist = min(_FRAME_DIST_BY_NUM_INPUTS[nv][0], n_frames-1)
    min_required = max(nv, tv)-1  若 target_has_input，否则 nv+tv-1（dl3dv 训练配置为 false）
    另加窗口可行性：randint(min_dist, max_dist+1) 要求 min_dist <= max_dist，
    且 frame_dist=n_frames-1 时 randint(0, n_frames-frame_dist)=randint(0,1) 仍合法。
    """
    bounds = {2: (30, 50), 6: (30, 50), 12: (50, 100), 24: (100, 150), 32: (150, 200)}
    target_views = {2: 6, 6: 6, 12: 6, 24: 6, 32: 1}  # 官方 target_views（224 stage2/e2e）
    ok = []
    for nv, (mn, mx) in bounds.items():
        mn2 = min(mn, n_frames - 1)
        mx2 = min(mx, n_frames - 1)
        tv = target_views.get(nv, 6)
        min_required = (max(nv, tv) - 1) if target_has_input else (nv + tv - 1)
        if mn2 <= mx2 and mn2 >= min_required:
            ok.append(nv)
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--scene", help="单个场景目录（含 cameras.npz + images/）")
    g.add_argument("--batch", help="根目录：自动发现所有含 cameras.npz 的直接/一级子目录")
    p.add_argument("--out-root", required=True, help="训练数据 root（将建 <root>/<split>/<id>/）")
    p.add_argument("--split", default="train")
    p.add_argument("--images-mode", choices=["symlink", "copy", "abs"], default="symlink",
                   help="图片落到 scene 目录的方式（symlink 省空间；abs 不拷但不可迁移）")
    p.add_argument("--scene-list-out", default="", help="写一个 scene_id 每行一个的 txt（给 data.scene_list）")
    args = p.parse_args()

    out_root = os.path.abspath(os.path.expanduser(args.out_root))
    scene_dirs = []
    if args.scene:
        scene_dirs = [args.scene]
    else:
        root = os.path.abspath(os.path.expanduser(args.batch))
        for name in sorted(os.listdir(root)):
            sd = os.path.join(root, name)
            if os.path.isfile(os.path.join(sd, "cameras.npz")):
                scene_dirs.append(sd)
        if not scene_dirs:
            sys.exit(f"❌ {root} 下没找到含 cameras.npz 的场景目录")

    scene_ids = []
    for sd in scene_dirs:
        sid = os.path.basename(os.path.normpath(sd))
        out_scene = os.path.join(out_root, args.split, sid)
        os.makedirs(out_scene, exist_ok=True)
        blob = convert_scene(sd, out_scene, args.images_mode)
        validate_frames(blob["frames"])
        out_json = os.path.join(out_scene, "opencv_cameras.json")
        with open(out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(blob, f, ensure_ascii=False)
        n = len(blob["frames"])
        ub = usable_buckets(n)
        f0 = blob["frames"][0]
        print(f"✅ {sid}: {n} 帧 → {out_json}")
        print(f"   内参 {f0['width']}×{f0['height']} 口径 fx={f0['fx']:.1f} cx={f0['cx']:.1f} "
              f"cy={f0['cy']:.1f} | 可用 input 桶 {ub}")
        if 6 not in ub:
            print(f"   ⚠️ 帧数 {n} 过少，连 6 视角桶都跑不了——该场景无法用于默认训练配置")
        scene_ids.append(sid)

    if args.scene_list_out:
        lo = os.path.abspath(os.path.expanduser(args.scene_list_out))
        os.makedirs(os.path.dirname(lo), exist_ok=True)
        with open(lo, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(scene_ids) + "\n")
        print(f"📃 scene list（{len(scene_ids)} 个）→ {lo}")

    print(f"🎉 完成 {len(scene_ids)} 个场景。data.root={out_root} data.split={args.split}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

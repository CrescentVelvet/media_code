#!/usr/bin/env python3
"""01c_check_preproc_parity.py — 训练侧与评测侧预处理差异的量化（不占 GPU）。

## 为什么要这一步

训练侧与评测侧是**两套代码、两套参数**，在 448² 下会产生系统性差异：

| | 训练（`$MVP/data/dataset.py` 打过 stage1-repro 补丁） | 评测（`FineSplat/src/utils/dataset_utils.py`） |
|---|---|---|
| 目标宽 | `round(int(resize_h/540*960)/patch)*patch` = **800**（按 32 对齐） | 不按 patch 对齐，cover 后 = **796** |
| 插值 | `cv2.resize` 默认 **bilinear** | `PIL.Image.LANCZOS` |
| 裁剪 | `cv2` 化后中心裁 448×448，**横裁 176 px** | 中心裁 448×448，**横裁 174 px** |

同一帧走两条路径，落到 448² 的**采样相位差约 0.5 px**，内参也随之不同。
不量化就报数字，等于把预处理偏移算进模型能力。

## ⚠️ 一个必须写进报告的边界（GPT 审查第 5 条）

**两张预处理图之间的 PSNR 不能换算成「模型评测偏移 X dB」。**
它是「同一帧两种重采样后的像素差」，而模型输出对输入扰动的敏感度是另一回事
（取决于网络、深度、高斯的密度）。所以本脚本报告三个量，**分别解释**：

  `preproc_psnr`     预处理图对预处理的 PSNR —— 衡量**输入**差多少
  `intr_rel_diff`    内参相对差（fx/fy/cx/cy 各自 |Δ|/值） —— 衡量**相机**差多少
  `crop_offset_diff` 裁剪起点差（px） —— 衡量**空间对应**差多少

报告里只允许写「训练与评测的输入在 448² 下相差 X dB / 主点差 Y px」，
**不允许**写「因此评测数字偏低 Z dB」。

## 两种模式

  `--geometry-only`（默认，无需 cv2/PIL 解码）
      只算尺寸、裁剪偏移、内参。800 vs 796 的差异全在这一层，**足以支撑决策**。
  `--full`（需要 cv2 + PIL，服务器上跑）
      额外做真实图像重采样并算像素 PSNR。本机没有 cv2 时自动退回 geometry-only。

## 用法

```bash
# 决策用（本机可跑）
python 01c_check_preproc_parity.py --resize-h 448 --patch-size 8 --patch-factor 4

# 完整（服务器，需要真实帧）
python 01c_check_preproc_parity.py --full \
    --scene-dir /data/sata/00950754/dl3dv/dl3dv_960_fs/train/<sid> \
    --resize-h 448 --patch-size 8 --patch-factor 4 --out parity_448.csv
```
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

# DL3DV 原始画幅（transforms.json 的 w/h）与 960P 产物画幅
SRC_W, SRC_H = 960, 540


def train_resize_targets(resize_h: int, patch_size: int, patch_factor: int) -> tuple[int, int]:
    """复刻 `stage1ab_setup.py` 的 NEW_PP_PROC：

        patch = patch_size * patch_factor
        resize_h = round(resize_h / patch) * patch
        resize_w = round(int(resize_h / 540 * 960) / patch) * patch

    注意原始代码里 `resize_w` 用的是 `self.config.data.resize_h`（不是已 round 的
    resize_h），所以 448 时得 `round(796/32)*32 = 800`。
    """
    patch = patch_size * patch_factor
    rh = int(round(resize_h / patch)) * patch
    raw_w = int(resize_h / 540 * 960)          # 796 for 448
    rw = int(round(raw_w / patch)) * patch     # 800 for patch=32
    return rw, rh


def eval_resize_targets(resize_h: int, resize_w: int) -> tuple[int, int]:
    """复刻 `_resize_to_cover`：按 max(th/h, tw/w) 等比缩放，两向都覆盖。

    50 号传的是 `h=resize_h, w=resize_w`（默认两者都 448），于是
    scale = max(448/540, 448/960) = 0.8296 → 796×448。
    """
    scale = max(resize_h / SRC_H, resize_w / SRC_W)
    return int(round(SRC_W * scale)), int(round(SRC_H * scale))


def center_crop_offset(w: int, h: int) -> tuple[int, int, int]:
    """返回 (crop_size, start_w, start_h)，与两侧实现一致（裁正方形取 min）。"""
    size = min(w, h)
    return size, (w - size) // 2, (h - size) // 2


def rescale_intr(fx, fy, cx, cy, sw, sh) -> tuple[float, float, float, float]:
    return (fx * sw / SRC_W, fy * sh / SRC_H, cx * sw / SRC_W, cy * sh / SRC_H)


def geometry_compare(resize_h: int, patch_size: int, patch_factor: int) -> dict:
    """纯几何比较：尺寸、裁剪偏移、内参（用 960P 的典型内参作样本）。"""
    tw, th = train_resize_targets(resize_h, patch_size, patch_factor)
    ew, eh = eval_resize_targets(resize_h, resize_h)

    ts, tsw, tsh = center_crop_offset(tw, th)
    es, esw, esh = center_crop_offset(ew, eh)

    # 用 960P 实测的典型内参（fl_x≈1720~1800，取中值 1760）作样本，便于给绝对量级
    fx0, fy0, cx0, cy0 = 1760.0, 1760.0, SRC_W / 2, SRC_H / 2
    tfx, tfy, tcx, tcy = rescale_intr(fx0, fy0, cx0, cy0, tw, th)
    efx, efy, ecx, ecy = rescale_intr(fx0, fy0, cx0, cy0, ew, eh)

    # 裁剪后主点
    tcx_c, tcy_c = tcx - tsw, tcy - tsh
    ecx_c, ecy_c = ecx - esw, ecy - esh

    intr_rel = {
        k: abs(a - b) / max(abs(a), 1e-9)
        for k, a, b in (("fx", tfx, efx), ("fy", tfy, efy),
                        ("cx", tcx_c, ecx_c), ("cy", tcy_c, ecy_c))
    }
    return {
        "train_target_wh": [tw, th],
        "eval_target_wh": [ew, eh],
        "width_diff_px": tw - ew,
        "train_crop": [ts, tsw, tsh],
        "eval_crop": [es, esw, esh],
        "crop_offset_diff_px": [tsw - esw, tsh - esh],
        "train_intr_after": [tfx, tfy, tcx_c, tcy_c],
        "eval_intr_after": [efx, efy, ecx_c, ecy_c],
        "intr_rel_diff": intr_rel,
        # 横向缩放的相位差：800 vs 796 落到同样 448 宽，每个源像素的采样位置差
        "phase_shift_px_at_448": (tw / tw - ew / ew) if tw and ew else 0.0,
        "sample_step_src_px": [SRC_W / tw, SRC_W / ew],
        "verdict": ("一致" if (tw == ew and tsw == esw and tsh == esh)
                    else f"不一致：训练 {tw}×{th}（横裁 {tsw}）vs 评测 {ew}×{eh}（横裁 {esw}）"),
    }


def full_compare(scene_dir: str, resize_h: int, patch_size: int, patch_factor: int,
                 max_frames: int) -> list[dict]:
    """真实图像重采样对比（需要 cv2 + PIL）。返回逐帧记录。"""
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except ImportError as e:
        raise RuntimeError(f"--full 需要 cv2 + PIL + numpy：{e}")

    jp = os.path.join(scene_dir, "opencv_cameras.json")
    if not os.path.isfile(jp):
        raise RuntimeError(f"找不到 {jp}")
    with open(jp, encoding="utf-8") as f:
        frames = json.load(f)["frames"]

    tw, th = train_resize_targets(resize_h, patch_size, patch_factor)
    ew, eh = eval_resize_targets(resize_h, resize_h)
    out = []
    for fr in frames[:max_frames]:
        p = os.path.join(scene_dir, fr["file_path"])
        if not os.path.isfile(p):
            continue
        # 训练侧：PIL 读 → cv2.resize(bilinear) → 中心裁
        arr = np.array(Image.open(p).convert("RGB"))
        t_img = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LINEAR)
        ts = min(tw, th)
        t_img = t_img[(th - ts) // 2:(th - ts) // 2 + ts,
                      (tw - ts) // 2:(tw - ts) // 2 + ts]
        # 评测侧：cover(LANCZOS) → 中心裁
        scale = max(resize_h / arr.shape[0], resize_h / arr.shape[1])
        e_img = np.array(Image.open(p).convert("RGB").resize(
            (int(round(arr.shape[1] * scale)), int(round(arr.shape[0] * scale))),
            Image.LANCZOS))
        es = min(e_img.shape[1], e_img.shape[0])
        e_img = e_img[(e_img.shape[0] - es) // 2:(e_img.shape[0] - es) // 2 + es,
                      (e_img.shape[1] - es) // 2:(e_img.shape[1] - es) // 2 + es]

        mse = float(((t_img.astype(np.float64) - e_img.astype(np.float64)) ** 2).mean())
        psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-12))
        out.append({"file_path": fr["file_path"],
                    "train_wh": [t_img.shape[1], t_img.shape[0]],
                    "eval_wh": [e_img.shape[1], e_img.shape[0]],
                    "preproc_mse_255": mse,
                    "preproc_psnr": float(psnr)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resize-h", type=int, default=448)
    ap.add_argument("--patch-size", type=int, default=8)
    ap.add_argument("--patch-factor", type=int, default=4)
    ap.add_argument("--scene-dir", default="", help="--full 用：含 opencv_cameras.json 的场景目录")
    ap.add_argument("--full", action="store_true", help="做真实图像重采样（需 cv2）")
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--out", default="", help="CSV 输出路径（--full 用）")
    args = ap.parse_args()

    print("=" * 70)
    print("训练 vs 评测 预处理一致性检查")
    print(f"  resize_h={args.resize_h}  patch={args.patch_size}×{args.patch_factor}"
          f"={args.patch_size * args.patch_factor}")
    print("=" * 70)

    geo = geometry_compare(args.resize_h, args.patch_size, args.patch_factor)
    print(f"\n【几何】")
    print(f"  训练: {geo['train_target_wh'][0]}×{geo['train_target_wh'][1]}"
          f" → 裁 {geo['train_crop'][0]}² @ ({geo['train_crop'][1]}, {geo['train_crop'][2]})")
    print(f"  评测: {geo['eval_target_wh'][0]}×{geo['eval_target_wh'][1]}"
          f" → 裁 {geo['eval_crop'][0]}² @ ({geo['eval_crop'][1]}, {geo['eval_crop'][2]})")
    print(f"  宽度差: {geo['width_diff_px']} px；裁剪偏移差: {geo['crop_offset_diff_px']} px")
    print(f"  采样步长(源px): 训练 {geo['sample_step_src_px'][0]:.4f} "
          f"vs 评测 {geo['sample_step_src_px'][1]:.4f}")
    print(f"\n【内参（裁后，样本 fx=1760）】")
    print(f"  训练 fx={geo['train_intr_after'][0]:.3f} cx={geo['train_intr_after'][2]:.3f}")
    print(f"  评测 fx={geo['eval_intr_after'][0]:.3f} cx={geo['eval_intr_after'][2]:.3f}")
    print(f"  相对差: " + ", ".join(f"{k}={v:.3e}" for k, v in geo["intr_rel_diff"].items()))
    print(f"\n  判定: {geo['verdict']}")

    rc = 0
    if args.full:
        try:
            rows = full_compare(args.scene_dir, args.resize_h, args.patch_size,
                                args.patch_factor, args.max_frames)
        except RuntimeError as e:
            print(f"\n⚠️ --full 跳过：{e}")
            print("   几何检查已足够支撑「差多少像素/内参」的决策。")
            rows = []
        if rows:
            ps = [r["preproc_psnr"] for r in rows]
            print(f"\n【像素】{len(rows)} 帧，preproc_psnr "
                  f"mean={sum(ps) / len(ps):.3f} min={min(ps):.3f} max={max(ps):.3f}")
            print("  ⚠️ 这是**输入图像**之间的 PSNR，不能换算成模型评测偏移。")
            if args.out:
                with open(args.out, "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                print(f"  CSV → {args.out}")

    # 把结论落一份 json，便于回填报告
    dst = args.out.rsplit(".", 1)[0] + ".json" if args.out else ""
    if dst:
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            json.dump(geo, f, ensure_ascii=False, indent=2)
        print(f"  几何结论 → {dst}")

    if geo["train_target_wh"] != geo["eval_target_wh"]:
        print("\n💡 三条可选契约（必须选一条并在报告里声明）：")
        print("   C1 接受差异：训练 800 / 评测 796，报告量化数字（本脚本的输出）")
        print("   C2 评测侧改成按 patch 对齐（对齐训练，但偏离官方评测协议）")
        print("   C3 训练侧改成 796（去掉 32 对齐，但 tokenizer 要求 448 能被 patch 整除，")
        print("      796 需先缩到 796 再裁 448 再缩 448 —— 多一次重采样，不推荐）")
    return rc


if __name__ == "__main__":
    sys.exit(main())

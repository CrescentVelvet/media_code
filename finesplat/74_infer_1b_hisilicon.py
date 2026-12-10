#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""74 号：自训 1-b 权重在海思 v2 上跑「224 输入 / 704 渲染 / 10 输入视角 PSNR」。

## 口径（对齐 hisilicon_bench 铁律 1）

| 项 | 值 | 依据 |
|---|---|---|
| 输入分辨率 | **224×224** | 1-b 训练就是 224²（`app_backbone_finetune.yaml` 的 `resize_h: 224`），**不外推** |
| 渲染分辨率 | **704×704** | 铁律 1：渲染分辨率强制统一 704²，PSNR 分母才可比 |
| 评测视角 | **10 个输入视角自身** | 1-b 是逐视角 patch 生成高斯，没喂进去的视角没有高斯，不能当 held-out |
| 背景 | alpha 合成白底 `rgb + (1-alpha)*1.0` | 与 `01_render_case.py:196` 一致，不用 gsplat `backgrounds` |
| 指标 | 整图 PSNR，逐视角算后取算术平均 | 与海思主榜同口径 |

**为什么渲染能换分辨率**：高斯是几何量，与光栅化分辨率无关。`render_one`
（`model/mvp.py:332`）接任意 `W,H` + 对应内参即可。**但输入必须留在 224²**
——PROPE 网格（28×28 / 14×14）在 224² 下才与训练一致，换成 960×544 会变成
120×68，属分布外推理。

## 为什么不能直接用 mvp/11_infer_case.py

11 号是为**官方 `mvp.pt`** 硬编码的，与 1-b 有 6 处不兼容：

| 项 | 11 号（官方 mvp.pt） | 1-b |
|---|---|---|
| `class_name` | `model.mvp.MVPModel` | `model.mvp_offset.MVPModel` |
| `patch_size` | 8 | **4** |
| `gaussians_per_patch` | 无（=64） | **4** |
| `opacity_degree` | 2（视角相关） | **0** |
| `scale_bias` / `opacity_bias` | −6.9 / −2.0 | **−5.5137 / +4.0** |
| 输入分辨率 | 960×544 拉伸 | **224²**（1-b 训练分辨率） |

改 11 号会破坏官方 mvp.pt 的海思主榜（25.394），所以另开一个。

## 两个必须钉死的实现点

1. **走训练分支（`inference_mode=False`）而不是推理分支。**
   父类 `model/mvp.py:254-262` 的 inference 分支把 PROPE 网格**硬编码成
   60×34 / 30×17（960×544）**，224² 下 `prope_custom.py:223` 的
   `seqlen == cameras*patches_x*patches_y` 断言必崩。
   `evaluate_stage1_native.build_model` 也是因此**不给 config 加 `inference` 段**
   （见其 docstring:416-420）。本脚本沿用同一做法：模型照训练 yaml 建，
   高斯用 `GaussianRenderer.apply` 捕获壳取，再自己调 `render_one` 渲 704。

2. **高斯不外露，必须捕获。**
   `mvp_offset.MVPModel.forward` 只返回 `render`/`loss_metrics`，高斯算完就丢。
   这里套 `GaussianRenderer.apply` 的壳（与 `54_gauss_stats.py:53-79` 同款），
   拿到 `xyz/feature/scale/rotation/opacity` 后逐视角渲 704²。

## 用法

    # 单 case
    python 74_infer_1b_hisilicon.py \
        --case-dir "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered" \
        --out /mnt/d/output/results/hisilicon_bench/fs_1b_224/case1

    # 指定权重（默认 70K = PSNR 峰值档）
    python 74_infer_1b_hisilicon.py --case-dir ... --out ... \
        --ckpt /mnt/d/output/model/finesplat/1b/ckpt_0000000000070000_ema.pt

    # 只做链路自检（不落盘）
    python 74_infer_1b_hisilicon.py --case-dir ... --out /tmp/x --dry-run

## 环境

WSL `mvp` env（torch 2.4.1+cu121 + MVP 的 gsplat fork）。cwd 必须能读到
`imagenet-vgg-verydeep-19.mat`（`model/loss.py:37` 相对路径依赖），
故 `--mvp-repo` 指向 MVP 仓且脚本会 `os.chdir` 过去。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import PIL.Image as Image


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """整图 PSNR，覆盖全部 H×W×3。a/b 均为 [0,1] float。"""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def load_case(case_dir: str, in_size: int):
    """读 cameras_mvp.json + 图片。

    - 相机：`cameras_mvp.json` 已是 OpenCV 手性（`10_convert_hisilicon_cameras.py`
      产），字段 `file_path/fx/fy/cx/cy/h/w/w2c`，**这里不再翻轴**。
    - 图像：原图 704² → 224²，**LANCZOS**（与 1-b 评测侧 `_resize_to_cover`
      的 `lanczos` 一致；11 号实测 LANCZOS 比 cv2 双线性高 0.30 dB）。
    - 归一化：复刻 `dataset.py:203-224`（avg camera frame + max|t|），
      喂原始 w2c 的逆即可，**不要预先归一化**（会二次缩放）。

    GT 保留**原图 704² 原始像素**，不做任何缩放 —— PSNR 的分母必须是 704²。
    """
    cams = os.path.join(case_dir, "cameras_mvp.json")
    if not os.path.isfile(cams):
        sys.exit("❌ 缺 %s（先跑 mvp/10_convert_hisilicon_cameras.py）" % cams)
    with open(cams, encoding="utf-8") as f:
        blob = json.load(f)
    frames = blob["frames"]
    if len(frames) != 10:
        print("  ⚠️ 视角数 %d != 10，按实际数继续（group_size 需整除）" % len(frames))

    src_h, src_w = int(frames[0]["h"]), int(frames[0]["w"])
    imgs, intrs, c2ws, gts, names = [], [], [], [], []
    for fr in frames:
        p = os.path.join(case_dir, fr["file_path"])
        if not os.path.isfile(p):
            sys.exit("❌ 图片不存在: %s" % p)
        raw = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        gts.append(raw)                      # 原始分辨率 GT，不缩放
        names.append(os.path.basename(fr["file_path"]))
        img = np.asarray(
            Image.fromarray(raw).resize((in_size, in_size), Image.LANCZOS),
            dtype=np.float32) / 255.0
        imgs.append(torch.from_numpy(img).permute(2, 0, 1))
        intrs.append([fr["fx"] * in_size / src_w, fr["fy"] * in_size / src_h,
                      fr["cx"] * in_size / src_w, fr["cy"] * in_size / src_h])
        c2ws.append(np.linalg.inv(np.asarray(fr["w2c"], dtype=np.float64)))

    intr = torch.tensor(intrs, dtype=torch.float32)
    c2w = torch.tensor(np.stack(c2ws), dtype=torch.float32)

    # 复刻 dataset.py:203-224：avg camera frame + 除 max|t|
    pos_avg = c2w[:, :3, 3].mean(0)
    fwd = F.normalize(c2w[:, :3, 2].mean(0), dim=0)
    down = c2w[:, :3, 1].mean(0)
    down = F.normalize(down - down.dot(fwd) * fwd, dim=0)
    right = torch.linalg.cross(down, fwd)
    mat = torch.eye(4)
    mat[:3, 0], mat[:3, 1], mat[:3, 2], mat[:3, 3] = right, down, fwd, pos_avg
    c2w = torch.linalg.inv(mat).unsqueeze(0) @ c2w
    c2w = c2w.clone()
    c2w[:, :3, 3] *= 1.0 / float(c2w[:, :3, 3].abs().max())

    return torch.stack(imgs, 0), intr, c2w, np.stack(gts), (src_w, src_h), names


def scale_intr(intr: torch.Tensor, from_size: int, to_size: int) -> torch.Tensor:
    """内参从 from_size² 基准换到 to_size² 基准（宽高等比，224→704）。"""
    s = to_size / float(from_size)
    return intr * s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True, help="含 cameras_mvp.json 与 images/ 的 case 目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="/mnt/d/output/model/finesplat/1b/"
                                      "ckpt_0000000000070000_ema.pt",
                    help="默认 70K = 1-b PSNR 峰值档；85K 见 EVAL 记录")
    ap.add_argument("--config", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "configs/stage1/app_backbone_finetune.server.yaml"))
    ap.add_argument("--mvp-repo", default="/mnt/c/code/MVP")
    ap.add_argument("--fs-repo", default=os.path.expanduser("~/repos/FineSplat"))
    ap.add_argument("--in-size", type=int, default=224, help="输入边长（1-b 训练分辨率）")
    ap.add_argument("--render-size", type=int, default=704, help="渲染边长（海思榜统一口径）")
    ap.add_argument("--group-size", type=int, default=2,
                    help="1-b 训练用 2；10 视角必须能被它整除")
    ap.add_argument("--bg", type=float, default=1.0, help="alpha 合成背景（1.0=白底）")
    ap.add_argument("--dry-run", action="store_true", help="只跑链路自检，不落盘")
    args = ap.parse_args()

    script_dir = os.path.abspath(os.path.dirname(__file__))
    for k in ("case_dir", "out", "ckpt", "config", "mvp_repo", "fs_repo"):
        setattr(args, k, os.path.abspath(os.path.expanduser(getattr(args, k))))
    if not os.path.isfile(args.ckpt):
        sys.exit("❌ 权重不存在: %s" % args.ckpt)
    if not os.path.isfile(args.config):
        sys.exit("❌ 配置不存在: %s" % args.config)

    sys.path.insert(0, args.fs_repo)
    sys.path.insert(0, script_dir)
    sys.path.insert(0, args.mvp_repo)

    case_name = os.path.basename(args.case_dir.rstrip("/"))
    print("🚀 [74] 1-b 海思推理 %s" % case_name)
    print("  🤖 %s" % args.ckpt)
    print("  📐 输入 %d² → 渲染 %d²  group_size=%d"
          % (args.in_size, args.render_size, args.group_size))

    t0 = time.time()
    images, intr, c2w, gts, (src_w, src_h), names = load_case(
        args.case_dir, args.in_size)
    v = images.shape[0]
    if v % args.group_size != 0:
        sys.exit("❌ 视角数 %d 不能被 group_size %d 整除（mvp.py 的 rearrange 要求）"
                 % (v, args.group_size))
    print("  🖼️ 原图 %dx%d，%d 视角" % (src_w, src_h, v))

    # ---- 模型：走训练分支（不给 inference 段），避免硬编码 60x34 网格 ----
    from evaluate_stage1_native import build_model, load_ema_weights
    model, mcfg, meta = build_model(args.config, args.mvp_repo)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    step = load_ema_weights(model, ck)     # 自一致门：键集不符即 CKPT_MISMATCH
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)                  # ⚠️ 不能 .to(dev).eval()：train() 不返回 self
    model.eval()
    print("  🏗️ %s  state_dict %d  prope2=%s prope3=%s  step=%s"
          % (meta["class_name"], meta["state_dict_n"],
             meta.get("prope_grid_stage2"), meta.get("prope_grid_stage3"), step))

    # ---- 捕获高斯（forward 不外露）----
    import model.mvp as mvp_mod
    captured = {}
    orig_apply = mvp_mod.GaussianRenderer.apply

    class _Capture:
        def __init__(self, *a, **kw):
            for i, key in enumerate(("xyz", "feature", "scale", "rotation", "opacity")):
                captured[key] = a[i].detach().clone()
            self._out = orig_apply(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._out, name)

        def __iter__(self):
            return iter(self._out)

        def __getitem__(self, i):
            return self._out[i]

    mvp_mod.GaussianRenderer.apply = _Capture
    try:
        batch = {"image": images.unsqueeze(0).to(dev),
                 "fxfycxcy": intr.unsqueeze(0).to(dev),
                 "c2w": c2w.unsqueeze(0).to(dev)}
        with torch.no_grad():
            out = model(batch, {k: t.clone() for k, t in batch.items()})
    finally:
        mvp_mod.GaussianRenderer.apply = orig_apply

    if not captured:
        sys.exit("❌ 没捕获到高斯——GaussianRenderer.apply 未被调用")
    n_gauss = int(captured["xyz"].shape[1])
    print("  ⏱️ 前向 %.1fs，高斯 %d（=%d 视角 × %d）"
          % (time.time() - t0, n_gauss, v, n_gauss // v))
    print("  🔍 forward 自渲 %d² 越界检查: raw [%.4f, %.4f]"
          % (args.in_size, float(out["render"].min()), float(out["render"].max())))

    # ---- 704 渲染：内参从 224² 基准换到 704² 基准 ----
    # ⚠️ 不用 `model.render_one`：它内部硬编码 `backgrounds=torch.ones(1,3)`
    # （`model/mvp.py:353`），**已经做过白底合成**，且只返回 rgb、不给 alpha。
    # 拿它的输出再按 `rgb + (1-alpha)*bg` 合成一次，白底会被叠加两遍。
    # 这里直接调 gsplat `rasterization` 一次拿 rgb+alpha，
    # 合成方式与海思榜 `hisilicon_bench/01_render_case.py:183-196` 逐行一致。
    R = args.render_size
    intr_R = scale_intr(intr, args.in_size, R).to(dev)
    cfg = model.config.model.gaussians
    from gsplat import rasterization

    rgbs, alphas = [], []
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for i in range(v):
            w2c = c2w[i].float().inverse().unsqueeze(0).to(dev)
            K = torch.zeros(1, 3, 3, device=dev)
            K[0, 0, 0], K[0, 1, 1] = intr_R[i, 0], intr_R[i, 1]
            K[0, 0, 2], K[0, 1, 2], K[0, 2, 2] = intr_R[i, 2], intr_R[i, 3], 1.0
            rgb, alpha, _ = rasterization(
                captured["xyz"][0],
                F.normalize(captured["rotation"][0], p=2, dim=-1),
                captured["scale"][0].exp(),
                captured["opacity"][0],
                captured["feature"][0],
                w2c, K, R, R,
                sh_degree=cfg.sh_degree, sh_degree_opacity=cfg.opacity_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                packed=False, absgrad=False, sparse_grad=False,
                render_mode="RGB", backgrounds=None, rasterize_mode="classic")
            rgbs.append(rgb[0])                  # (H,W,3)
            alphas.append(alpha[0, ..., 0])      # (H,W)
    rgbs = torch.stack(rgbs, 0).cpu().numpy()
    alphas = torch.stack(alphas, 0).cpu().numpy()

    # alpha 合成白底（不用 gsplat backgrounds：packed 语义不一致）
    # rgbs (V,H,W,3) / alphas (V,H,W) → alpha 需在最后补一维通道，**不是 [:, None]**
    # （后者得到 (V,1,H,W)，与 rgb 的 (V,H,W,3) 广播失败——2026-12-10 冒烟实测踩到）。
    r_np = np.clip(rgbs + (1.0 - alphas)[..., None] * args.bg, 0.0, 1.0)
    print("  ✅ alpha 均值 %.4f  raw 范围 [%.4f, %.4f]"
          % (float(alphas.mean()), float(rgbs.min()), float(rgbs.max())))

    per_view = {}
    for i, fn in enumerate(names):
        gt = gts[i].astype(np.float32) / 255.0
        if gt.shape[0] != R or gt.shape[1] != R:
            sys.exit("❌ GT %s 不是 %d²，实际 %s —— 口径不一致，不出数"
                     % (fn, R, gt.shape[:2]))
        p = psnr(r_np[i], gt)
        per_view[fn[:-4] if fn.lower().endswith(".png") else fn] = p
        print("  ✅ %s: PSNR %.3f dB  alpha=%.4f" % (fn, p, float(alphas[i].mean())))

    mean = float(np.mean(list(per_view.values())))
    summary = {
        "case": case_name, "model": "finesplat_1b_selftrained",
        "ckpt": args.ckpt, "step": step,
        "input_resolution": [args.in_size, args.in_size],
        "resolution": [R, R],
        "gt_resolution": [src_w, src_h],
        "group_size": args.group_size, "bg": args.bg,
        "alpha_mean": float(alphas.mean()), "n_gaussians": n_gauss,
        "n_views": len(per_view),
        "psnr_per_view": per_view, "psnr_mean": mean,
        "sh_degree": int(cfg.sh_degree), "opacity_degree": int(cfg.opacity_degree),
        "note": ("输入 224²（1-b 训练分辨率，不外推）/ 渲染 704²（海思榜统一口径）/ "
                 "10 个输入视角自身整图 PSNR / alpha 合成白底。"
                 "1-b 是逐视角 patch 生成高斯，未喂入视角无高斯，不能当 held-out。"),
    }
    print("  🎉 mean PSNR %.3f dB   ⏱️ 总 %.1fs" % (mean, time.time() - t0))

    if args.dry_run:
        print("  ℹ️ --dry-run，不落盘")
        return 0

    os.makedirs(os.path.join(args.out, "render"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "compare"), exist_ok=True)
    for i, fn in enumerate(names):
        Image.fromarray((r_np[i] * 255).astype(np.uint8)).save(
            os.path.join(args.out, "render", fn))
        gt = gts[i].astype(np.float32) / 255.0
        Image.fromarray((np.concatenate([r_np[i], gt], axis=1) * 255).astype(np.uint8)).save(
            os.path.join(args.out, "compare", "cmp_%s" % fn))
    with open(os.path.join(args.out, "psnr.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("  💾 %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""70_eval_abc_dl3dv.py —— A/B/C 三点配对评测（DL3DV 独立测试集）。

## 三个评测点

| 点 | 配置 | 权重 | 回答什么 |
|---|---|---|---|
| **A** | 224²/p4/gpp4 + **官方 opacity 参数** | 原官方 `stage1_224res.pt` | 原模型基线 |
| **B** | 448²/p8/gpp64 | 迁移产物，**未训练** | 结构迁移本身带来多少变化 |
| **C** | 同 B | 续训后（如 40K） | 训练收益 + 最终净收益 |

- **C−B** → 续训是否有效
- **C−A** → 整套方案净收益
- **B−A** → 迁移与配置变化的影响

## 🔴 口径声明（必须随数字一起报，不可省略）

1. **A vs B/C 混了两个差异**：结构（p4→p8、gpp4→64）**与** opacity 参数化
   （`opacity_degree` 2→0、`opacity_bias` −2.0→4.0）。
   方案 §2.1 明确「**本轮不归因单项改动**」—— 所以 C−A 只能读作
   「**整套方案的净收益**」，**不能**说「p8/gpp64 带来了 X dB」。

2. **A 在 448² 上是外推**：A 用 224² 训练，让它在 448² 上推理属于
   **超分辨率外推**，不是它训练时的分布。该口径的数字**必须标「外推」**。

3. **自重建 ≠ 泛化**：`self` 口径渲染的是**输入视角自身**（模型已经"看过"这些图），
   属自一致性检查，**不能当泛化能力**；`heldout` 才是真泛化。两者**分开报**。

4. **分辨率口径（2026-12-12 峰哥纠正）**：**输入分辨率 ≠ 渲染分辨率**。
   - **输入分辨率**决定 token 数与**高斯数**（`model.py:419-420`
     `h_patches = h // patch_size`），也决定模型是否在训练分布内；
   - **渲染分辨率**只由 `target_data_dict["image"].shape` 决定（`model.py:915`），
     光栅化对**任意**分辨率都成立。

   所以 **A 用 224² 输入生成高斯、再渲染到 448² 是合法的，不是外推**。
   真正的外推是「A 用 448² **输入**」（它训练时只见过 224² 输入）。

   本脚本**统一 448² 渲染/评分**（本实验目的分辨率）；
   输入分辨率 A=224（默认）、B/C=448。

   ⚠️ **A 的高斯数是 B/C 的 1/4**（224²/p4/gpp4 = 50,176 vs
   448²/p8/gpp64 = 200,704）—— 这是**模型能力差异**，本来就该体现在数字里，
   不是评测口径问题。

## 取帧（不依赖官方 fixture）

官方 `InferenceDataset` 要 `json_path` fixture（只有 ctx6/12/24 + tgt8），
**10 视角不在任何 fixture 里**。所以本脚本自建取帧，但**严格复刻训练时的取帧逻辑**：

- 窗口：`_FRAME_DIST_BY_NUM_INPUTS[10] = (40, 75)`（我们补丁加的，**内插值**）
- 输入：`uniform`（与 yaml `input_frame_select_type` 一致）
- 目标：`uniform`，`heldout` 时从候选池**剔除**后再选输入（复刻
  `dynamic_dataset.py:178-183` 的 `target_has_input=false` 分支）
- **seed 固定**，三点用**同一组帧索引**（否则三点不可比）

## 归一化与渲染

复用 `50_eval_context_fit.py::render_split` 的逻辑（该函数已修正
「tgt 分支把 target 当输入」导致的自重建虚高 0.81 dB 问题）：
- 归一化只用**输入相机**建 avg frame，被渲染相机跟随同一变换
- 预处理走官方 `_load_frame_image_and_intrinsics`（Lanczos + 方形中心裁剪）

## 用法

    # 三点一起评（推荐：三点必须同场景同帧才有可比性）
    python 70_eval_abc_dl3dv.py \\
        --repo /path/2Xplat \\
        --scenes-file /path/test20.txt \\
        --data-root /path/dl3dv_960_fs/test \\
        --ckpt-a /path/stage1_224res.pt \\
        --ckpt-b /path/stage1_448_p8_gpp64.pt \\
        --ckpt-c /path/ckpt_0000000000040000.pt \\
        --out /path/abc_eval.json

    # 只评单点（调试）
    python 70_eval_abc_dl3dv.py --repo ... --ckpt-a ... --only a

    # 渲染分辨率默认 448；A 的输入分辨率默认 224（**不要**改成 448 —— 那是外推）
    python 70_eval_abc_dl3dv.py ... --render-res 448 --input-res-a 224
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# 常量（与训练 yaml 一致，改这里必须同步改 yaml）
# --------------------------------------------------------------------------- #
NUM_INPUT = 10          # yaml: num_views: [10]
NUM_TARGET_HELDOUT = 4  # 峰哥定（2026-12-12）
SEED = 777              # yaml: data.seed
FRAME_DIST_10 = (40, 75)  # 我们的补丁加的内插值，**不是官方实测**

# A 点的模型配置（复现官方 stage1，**不能**用 448 的那份）
A_CFG_OVERRIDES = {
    "model.patch_size": 4,
    "model.gaussians_per_patch": 4,
    "model.gaussians.opacity_degree": 2,
    "model.gaussians.opacity_bias": -2.0,
}
# ⚠️ **不**在这里设 resize：输入分辨率由 `--input-res-a/bc` 统一控制
#    （A 必须 224，不能给 448 —— 那是外推；B/C 用 448）。


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- #
# 场景与取帧
# --------------------------------------------------------------------------- #
def load_frames(cam_json: str) -> list:
    """读 opencv_cameras.json，返回 frames 列表。"""
    with open(cam_json, encoding="utf-8") as f:
        d = json.load(f)
    frames = d.get("frames", d if isinstance(d, list) else [])
    if not frames:
        raise RuntimeError(f"{cam_json} 里没有 frames")
    return frames


def pick_indices(n_total: int, num_input: int, num_target: int,
                 heldout: bool, seed: int):
    """复刻 dynamic_dataset 的取帧逻辑，返回 (input_idx, target_idx)。

    heldout=False → target ≡ input（自重建）
    heldout=True  → target 先从候选池选，**再从池里剔除**后才选 input
                    （对应官方 `target_has_input=false`，见 dynamic_dataset.py:178-183）
    """
    lo, hi = FRAME_DIST_10
    lo = min(lo, n_total - 1)
    hi = min(hi, n_total - 1)
    if lo > hi:
        raise RuntimeError(f"场景只有 {n_total} 帧，窗口 {FRAME_DIST_10} 不可用")

    # ⚠️ 场景帧数不足时窗口被压缩 → 视角跨度小于训练分布 (40,75)，
    #    相邻帧重叠度变高、基线变短，数字与训练分布**不可比**。必须可见，不能静默。
    if hi < FRAME_DIST_10[0]:
        log(f"    ⚠️ 场景仅 {n_total} 帧 → 窗口压缩到 ({lo},{hi})，"
            f"小于训练分布 {FRAME_DIST_10}；该场景数字**与训练分布不可比**")

    min_required = (max(num_input, num_target) - 1 if not heldout
                    else num_input + num_target - 1)
    if lo < min_required:
        # 窗口下界不够时抬到刚好够（不静默截断 num_input）
        lo = min_required
        if lo > hi:
            raise RuntimeError(
                f"场景 {n_total} 帧 < 需要的 {min_required + 1} 帧"
                f"（{num_input} 输入 + {num_target} 留出）")

    rng = np.random.RandomState(seed)
    frame_dist = rng.randint(lo, hi + 1)
    start = rng.randint(0, n_total - frame_dist)
    cand = list(range(start, start + frame_dist + 1))

    def uniform(pool, n):
        if len(pool) < n:
            raise RuntimeError(f"候选池 {len(pool)} 帧 < 要选的 {n} 帧")
        li = np.linspace(0, len(pool) - 1, n, dtype=int)
        return sorted(pool[i] for i in li)

    if heldout:
        tgt = uniform(cand, num_target)
        cand_in = [x for x in cand if x not in tgt]      # 🔴 剔除后才选输入
        inp = uniform(cand_in, num_input)
    else:
        inp = uniform(cand, num_input)
        tgt = list(inp)                                   # 自重建：target ≡ input
    return inp, tgt


# --------------------------------------------------------------------------- #
# 模型构建（走 2Xplat 的 load_model + 薄壳注册）
# --------------------------------------------------------------------------- #
def build_model(repo: str, cfg_path: str, ckpt_path: str, in_res: int,
                is_a: bool, dev):
    """用官方 load_model 建模型，再灌 EMA（或 model）权重。

    🔴 评测走 `inference_mode=True`（model.py:617 是 `hasattr(config, "inference")`），
    所以必须给 config 注入 `inference` 段，否则走的是训练 forward（要 GT loss）。
    """
    import torch
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)

    # 薄壳注册（否则 class_name 取不到动态生成的类）
    reg_path = os.path.join(SCRIPT_DIR, "12_register_known_camera_model.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("_exp448_reg", reg_path)
    reg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reg)
    dotted = reg.register(repo, verbose=False)

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(cfg_path)
    cfg = OmegaConf.to_container(cfg, resolve=True)

    # 🔴 注入 inference 段 → 走 _inference_forward（返回 render）
    cfg["inference"] = {
        "if_inference": True,
        "camera_mode": "gt_pose_gt_intr",   # 已知相机：位姿与内参都用 GT
        "pose_optimization": False,          # 评测不做位姿精炼（否则不可比）
        "amp_dtype": "bf16",
        "use_amp": False,                    # 评测关 AMP，避免数值差异
    }
    cfg["model"]["class_name"] = dotted

    if is_a:
        for k, v in A_CFG_OVERRIDES.items():
            sec, key = k.split(".", 1)
            cfg[sec][key] = v

    # 输入分辨率决定 token 数与高斯数（model.py:419-420）
    cfg["data"]["resize_h"] = in_res
    cfg["data"]["resize_w"] = in_res

    from easydict import EasyDict
    cfg = EasyDict(cfg)

    # 直接构造模型类（不包 DDP：评测单进程）
    import importlib
    mod_path, cls_name = cfg.model.class_name.rsplit(".", 1)
    ModelClass = importlib.import_module(mod_path).__dict__[cls_name]
    model = ModelClass(cfg)
    model = model.to(dev)
    model.eval()

    # 灌权重：优先 ema（与主评测一致），A 点官方 ckpt 只有 ema
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck))
    if not isinstance(sd, dict):
        raise RuntimeError(f"{ckpt_path} 里没有 ema/model 字典")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    n_miss = len(missing)
    n_unexp = len(unexpected)
    log(f"    load_state_dict: missing={n_miss} unexpected={n_unexp}")
    # 🔴 关键键缺失必须报错（否则可能静默用了随机初始化）
    crit = [k for k in missing
            if k.startswith(("image_tokenizer.", "gaussian_decoder.", "stage1."))]
    if crit:
        raise RuntimeError(f"关键权重缺失 {len(crit)} 个（前 5）：{crit[:5]}")
    return model, cfg, {"missing": n_miss, "unexpected": n_unexp}


# --------------------------------------------------------------------------- #
# 单场景前向（复刻 50 号 render_split 的口径）
# --------------------------------------------------------------------------- #
def render_scene(model, cfg, frames, scene_dir, in_idx, out_idx, dev,
                 in_res: int, tgt_res: int):
    """返回 (raw_render, gt)，都在归一化后的同一参考系。raw 未 clamp。

    🔴 **输入分辨率与渲染分辨率是两回事**（2026-12-12 峰哥纠正）：
      · **输入分辨率**决定 token 数与**高斯数**（`model.py:419-420`
        `h_patches = h // patch_size`），也决定模型是否在训练分布内。
      · **渲染分辨率**只由 `target_data_dict["image"].shape` 决定
        （`model.py:915`），光栅化对**任意**分辨率都成立。

      所以 A 用 224² 输入生成高斯、再渲染到 448² 是**合法的**，不是外推。
      真正的外推是「A 用 448² **输入**」（它训练时只见过 224² 输入）。

    参数：
      in_res  : 输入图分辨率（A=224，B/C=448）
      tgt_res : 渲染/评分分辨率（三点统一，本实验目的分辨率 448）
    """
    import torch
    from src.utils.dataset_utils import (
        _build_avg_camera_frame,
        _load_frame_image_and_intrinsics,
        _w2c_stack_to_c2w,
    )

    crop = bool(cfg.data.get("square_crop", True))

    def load(idx, res):
        imgs, intr = [], []
        for i in idx:
            # 🔴 签名自适应：2Xplat 的 `_load_frame_image_and_intrinsics`
            #    **只有 5 个参数**（无 resample），FineSplat 的有第 6 个。
            #    50 号给的是 FineSplat 仓所以带 resample，这里按实际签名传。
            try:
                t, k = _load_frame_image_and_intrinsics(
                    frames[i], scene_dir, res, res, crop)
            except TypeError:
                t, k = _load_frame_image_and_intrinsics(
                    frames[i], scene_dir, res, res, crop, "lanczos")
            imgs.append(t)
            intr.append(k)
        return (torch.stack(imgs),
                torch.from_numpy(np.array(intr, dtype=np.float32)),
                _w2c_stack_to_c2w([frames[i] for i in idx]))

    im_in, kk_in, c2w_in = load(in_idx, in_res)
    # 🔴 自重建时输入=输出帧，但**分辨率仍按 tgt_res 渲染**（GT 也取 tgt_res）
    im_out, kk_out, c2w_out = load(out_idx, tgt_res)

    # 归一化只用**输入相机**（与官方 `_normalize_poses_to_input_frame` 等价）
    w2a = torch.inverse(_build_avg_camera_frame(c2w_in))
    in_n = torch.matmul(w2a.unsqueeze(0), c2w_in)
    out_n = torch.matmul(w2a.unsqueeze(0), c2w_out).clone()
    scale = 1.0 / (float(cfg.data.get("scene_scale", 1.0))
                   * in_n[:, :3, 3].abs().max())
    in_n[:, :3, 3] *= scale
    out_n[:, :3, 3] *= scale

    inp = {"image": im_in[None].to(dev), "fxfycxcy": kk_in[None].to(dev),
           "c2w": in_n[None].to(dev)}
    tgt = {"image": im_out[None].to(dev), "fxfycxcy": kk_out[None].to(dev),
           "c2w": out_n[None].to(dev)}

    with torch.no_grad():
        out = model(inp, tgt)
    raw = out["render"][0].detach().float()
    gt = im_out.to(dev).float()
    if not torch.isfinite(raw).all():
        raise RuntimeError(
            f"渲染含 {int((~torch.isfinite(raw)).sum())} 个非有限值")
    return raw, gt


def metrics_of(raw, gt):
    """官方 metric_utils 的三项指标。"""
    import torch
    from src.utils.metric_utils import compute_lpips, compute_psnr, compute_ssim
    r = raw.clamp(0, 1)
    g = gt.clamp(0, 1)
    return {
        "psnr": float(compute_psnr(g, r).mean().item()),
        "ssim": float(compute_ssim(g, r).mean().item()),
        "lpips": float(compute_lpips(g, r).mean().item()),
        "flat_psnr": float(compute_psnr(
            g, g.mean(dim=(2, 3), keepdim=True).expand_as(g)).mean().item()),
    }


def save_abc_sheet(sheet_dir: str, scene: str, mode: str, rows: list,
                   view_idx: int = 0) -> str:
    """2×2 对比图：GT / A / B / C 四格，每格上方标方法名与该场景 PSNR。

    ```
    ┌──────────────┬──────────────┐
    │ GT           │ A  28.12 dB  │
    │   [img]      │   [img]      │
    ├──────────────┼──────────────┤
    │ B  21.34 dB  │ C  26.70 dB  │
    │   [img]      │   [img]      │
    └──────────────┴──────────────┘
    ```

    rows: [(label, psnr_or_None, uint8_nchw), ...]，第一项必须是 GT。

    🔴 **保密约束**（AGENTS.md:72）：黄区的数据样本、**渲染图**一律不得提交。
    本函数只把图写到黄区本地，**绝不要** `git add` 这些产物。
    图像仅供人工目检，不参与任何指标计算。

    view_idx: 取第几个视角（heldout 口径取 0 = 第一个留出视角）。
    """
    from PIL import Image, ImageDraw

    tiles = [(lb, ps, arr) for lb, ps, arr in rows
             if arr is not None and arr.shape[0] > view_idx]
    if not tiles:
        return ""
    if len(tiles) != 4:
        # 不是 4 格就按实际数量排一行（不做静默补位）
        log(f"    ⚠️ {scene} 只有 {len(tiles)} 格（期望 4：GT/A/B/C），仍按现有排出图")

    _, _, t0 = tiles[0]
    h, w = t0.shape[2], t0.shape[3]
    lab_h = 24                        # 每格上方标注栏高
    pad = 6
    ncol = 2
    nrow = (len(tiles) + ncol - 1) // ncol
    W = ncol * (w + pad) + pad
    H = nrow * (h + lab_h + pad) + pad

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for k, (label, psnr, arr) in enumerate(tiles):
        r, c = divmod(k, ncol)
        x0 = pad + c * (w + pad)
        y0 = pad + r * (h + lab_h + pad)
        txt = label if psnr is None else f"{label}   {psnr:.2f} dB"
        draw.text((x0 + 4, y0 + 5), txt, fill=(0, 0, 0))
        # (C,H,W) uint8 → (H,W,C)
        im = Image.fromarray(np.transpose(arr[view_idx], (1, 2, 0)))
        canvas.paste(im, (x0, y0 + lab_h))

    os.makedirs(sheet_dir, exist_ok=True)
    path = os.path.join(sheet_dir, f"{mode}__{scene}.png")
    canvas.save(path)
    return path


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="2Xplat 仓根（已打全部补丁）")
    ap.add_argument("--scenes-file", required=True,
                    help="测试场景清单：每行一个 opencv_cameras.json 绝对路径")
    ap.add_argument("--ckpt-a", default="")
    ap.add_argument("--ckpt-b", default="")
    ap.add_argument("--ckpt-c", default="")
    ap.add_argument("--cfg-448", default=os.path.join(
        SCRIPT_DIR, "configs/stage1/exp448_p8_gpp64_2xplat.yaml"),
        help="B/C 用的配置（A 会在此基础上 override 回 224/p4/gpp4）")
    ap.add_argument("--only", default="", help="只评某一点：a / b / c（调试用）")
    ap.add_argument("--render-res", type=int, default=448,
                    help="渲染/评分分辨率（三点统一；本实验目的分辨率 448）")
    ap.add_argument("--input-res-a", type=int, default=224,
                    help="A 的**输入**分辨率。默认 224（官方 stage1 训练分辨率）。"
                         "⚠️ 不要设 448 —— A 训练时只见过 224² 输入，那是外推")
    ap.add_argument("--input-res-bc", type=int, default=448,
                    help="B/C 的**输入**分辨率（= 训练分辨率 448）")
    ap.add_argument("--modes", default="self,heldout",
                    help="self=自重建；heldout=留出视角（真泛化）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sheet-dir", default="",
                    help="每场景出 A/B/C 四行对比图（GT/A/B/C）的输出目录。"
                         "⚠️ 图像只落黄区本地，**绝不入库**（AGENTS.md:72 保密约束）")
    ap.add_argument("--sheet-view", type=int, default=0,
                    help="拼图取第几个视角（默认 0 = 第一个；heldout 下即第一个留出视角）")
    ap.add_argument("--no-lpips", action="store_true",
                    help="跳过 LPIPS（省时间；VGG19 权重缺失时用）")
    args = ap.parse_args()

    # 所有外部路径先转绝对（build_model 内部会 os.chdir）
    args.repo = os.path.abspath(args.repo)
    args.scenes_file = os.path.abspath(args.scenes_file)
    args.cfg_448 = os.path.abspath(args.cfg_448)
    for k in ("ckpt_a", "ckpt_b", "ckpt_c"):
        v = getattr(args, k)
        if v:
            setattr(args, k, os.path.abspath(v))
    args.out = os.path.abspath(args.out)

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    points = {}
    if args.ckpt_a:
        points["a"] = {"ckpt": args.ckpt_a, "is_a": True,
                       "in_res": args.input_res_a}
    if args.ckpt_b:
        points["b"] = {"ckpt": args.ckpt_b, "is_a": False,
                       "in_res": args.input_res_bc}
    if args.ckpt_c:
        points["c"] = {"ckpt": args.ckpt_c, "is_a": False,
                       "in_res": args.input_res_bc}
    if args.only:
        points = {k: v for k, v in points.items() if k == args.only.lower()}
    if not points:
        log("❌ 没有可评的点：至少给一个 --ckpt-a/b/c")
        return 1

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    with open(args.scenes_file, encoding="utf-8") as f:
        cam_paths = [l.strip() for l in f if l.strip()]
    if args.limit:
        cam_paths = cam_paths[: args.limit]

    log("=" * 78)
    log("A/B/C 三点配对评测（DL3DV 独立测试集）")
    log("=" * 78)
    log(f"  2Xplat 仓 : {args.repo}")
    log(f"  场景数     : {len(cam_paths)}")
    log(f"  评测点     : {sorted(points)}")
    log(f"  渲染分辨率 : {args.render_res}²（三点统一，本实验目的分辨率）")
    log(f"  输入分辨率 : A={args.input_res_a}²  B/C={args.input_res_bc}²")
    log(f"               （输入分辨率决定高斯数：A 50,176 vs B/C 200,704，差 4 倍）")
    log(f"  任务口径   : {modes}")
    log(f"  输入/留出  : {NUM_INPUT} / {NUM_TARGET_HELDOUT}")
    log(f"  seed       : {SEED}（三点用同一组帧索引）")
    log(f"  设备       : {dev}")
    log("")
    log("  🔴 口径声明（必须随数字一起报）：")
    log("     1) A vs B/C 混了结构与 opacity 参数化两项差异 → 不归因单项改动")
    log("     2) A 在 448² 上是**外推**（训练分辨率 224）")
    log("     3) self ≠ 泛化；heldout 才是真泛化，两者分开报")
    log("     4) 输入分辨率≠渲染分辨率：A 用 224² 输入、渲染 448² 是**合法**的")
    log("        A 高斯数 50,176 vs B/C 200,704（差 4 倍）是模型能力差异，不是口径问题")
    log("")

    results = {}
    # 拼图缓存：{point: {mode: {scene: (render_u8, gt_u8)}}}
    sheets = {p: {m: {} for m in modes} for p in points}
    want_sheets = bool(args.sheet_dir)
    t0 = time.time()

    for pname, pinfo in points.items():
        log(f"─── 评测点 {pname.upper()}  ckpt={os.path.basename(pinfo['ckpt'])} ───")
        log(f"  输入 {pinfo['in_res']}² → 渲染 {args.render_res}²")
        model, cfg, loadinfo = build_model(
            args.repo, args.cfg_448, pinfo["ckpt"], pinfo["in_res"],
            pinfo["is_a"], dev)
        results[pname] = {}
        for mode in modes:
            n_tgt = NUM_TARGET_HELDOUT if mode == "heldout" else NUM_INPUT
            per_scene = {}
            for cjp in cam_paths:
                scene_dir = os.path.dirname(cjp)
                scene_name = os.path.basename(scene_dir)
                try:
                    frames = load_frames(cjp)
                    in_idx, out_idx = pick_indices(
                        len(frames), NUM_INPUT, n_tgt,
                        heldout=(mode == "heldout"), seed=SEED)
                    raw, gt = render_scene(
                        model, cfg, frames, scene_dir, in_idx, out_idx, dev,
                        in_res=pinfo["in_res"], tgt_res=args.render_res)
                    m = metrics_of(raw, gt)
                    if args.no_lpips:
                        m.pop("lpips", None)
                    m["n_frames"] = len(frames)
                    m["in_idx"] = in_idx
                    m["out_idx"] = out_idx
                    per_scene[scene_name] = m
                    # 🔴 拼图用：uint8 量化（20 场景×2 模式×3 点×4 视角 ≈ 276 MB）
                    if want_sheets:
                        sheets[pname][mode][scene_name] = (
                            (raw.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(),
                            (gt.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(),
                        )
                except Exception as e:
                    log(f"    ⚠️ {scene_name} 失败: {type(e).__name__}: {e}")
                    per_scene[scene_name] = {"error": f"{type(e).__name__}: {e}"}
            results[pname][mode] = per_scene
            ok_s = [v for v in per_scene.values() if "error" not in v]
            if ok_s:
                log(f"    {mode:8s} PSNR {np.mean([v['psnr'] for v in ok_s]):.4f}  "
                    f"SSIM {np.mean([v['ssim'] for v in ok_s]):.4f}  "
                    f"LPIPS {np.mean([v.get('lpips', float('nan')) for v in ok_s]):.4f}  "
                    f"({len(ok_s)}/{len(per_scene)} 场景)")
            else:
                log(f"    {mode:8s} ❌ 全部场景失败")
        del model
        torch.cuda.empty_cache()
        log("")

    # ── 汇总与两两差值 ──
    summary = {}
    for pname in results:
        summary[pname] = {}
        for mode in results[pname]:
            ok_s = {k: v for k, v in results[pname][mode].items()
                    if "error" not in v}
            if not ok_s:
                summary[pname][mode] = {"n": 0}
                continue
            summary[pname][mode] = {
                "n": len(ok_s),
                "psnr": float(np.mean([v["psnr"] for v in ok_s.values()])),
                "ssim": float(np.mean([v["ssim"] for v in ok_s.values()])),
                "lpips": float(np.mean([v.get("lpips", float("nan"))
                                        for v in ok_s.values()])),
                "flat_psnr": float(np.mean([v["flat_psnr"]
                                            for v in ok_s.values()])),
            }

    def pairwise(x, y, mode):
        """配对差值 + 胜率（只在两者都成功的场景上算）。"""
        sx = results.get(x, {}).get(mode, {})
        sy = results.get(y, {}).get(mode, {})
        common = [k for k in sx if k in sy
                  and "error" not in sx[k] and "error" not in sy[k]]
        if not common:
            return None
        d = np.array([sy[k]["psnr"] - sx[k]["psnr"] for k in common])
        win = int((d > 0).sum())
        return {
            "n_paired": len(common),
            "psnr_diff_mean": float(d.mean()),
            "psnr_diff_median": float(np.median(d)),
            "wins": win,
            "win_rate": f"{win}/{len(common)}",
        }

    comparisons = {}
    for mode in modes:
        for x, y in (("a", "b"), ("b", "c"), ("a", "c")):
            r = pairwise(x, y, mode)
            if r:
                comparisons[f"{y}-{x}@{mode}"] = r

    log("=" * 78)
    log("汇总（把这一段连同口径声明一起贴回）")
    log("=" * 78)
    for pname in sorted(summary):
        for mode in summary[pname]:
            sv = summary[pname][mode]
            if not sv.get("n"):
                log(f"  {pname.upper()} {mode:8s} ❌ 无有效场景")
                continue
            log(f"  {pname.upper()} {mode:8s} "
                f"PSNR {sv['psnr']:.4f}  SSIM {sv['ssim']:.4f}  "
                f"LPIPS {sv['lpips']:.4f}  (n={sv['n']}, 平坦基线 {sv['flat_psnr']:.3f})")
    log("")
    log("  配对差值（后 − 前，只在两者都成功的场景上算）：")
    for k, v in comparisons.items():
        log(f"    {k:32s} ΔPSNR {v['psnr_diff_mean']:+.4f} "
            f"(中位 {v['psnr_diff_median']:+.4f})  胜 {v['win_rate']}")
    log("")
    log("  🔴 读法：")
    log("     C−B → 续训是否有效")
    log("     C−A → **整套方案**净收益（混了结构与 opacity 两项，不归因单项）")
    log("     B−A → 迁移与配置变化的影响")
    log("     A 用 224² 输入渲染到 448² 是合法的（光栅化对任意分辨率成立）")
    log("     ⚠️ 但 A 的高斯数只有 B/C 的 1/4 —— 差异来自模型，不是评测口径")
    log(f"  耗时: {time.time() - t0:.1f} s")

    # ── A/B/C 四行对比图（纯目检，不参与任何指标）──
    if want_sheets:
        log("")
        log("  🖼️  生成 2×2 对比图（GT / A / B / C）")
        log(f"     视角索引: {args.sheet_view}（heldout 下即第一个留出视角）")
        log(f"     输出目录: {args.sheet_dir}")
        log("     🔴 **保密**：图像只落黄区本地，**绝不要** git add（AGENTS.md:72）")
        n_written = 0
        for mode in modes:
            # 只在三点都成功的场景上出图（否则缺行没意义）
            scenes = None
            for pname in sheets:
                ks = set(sheets[pname][mode].keys())
                scenes = ks if scenes is None else (scenes & ks)
            for scene in sorted(scenes or []):
                rows = []
                # 第一行 GT（取任一点的 gt，三点同帧同分辨率）
                any_p = sorted(sheets)[0]
                gt_u8 = sheets[any_p][mode][scene][1]
                rows.append(("GT", None, gt_u8))
                for pname in sorted(sheets):
                    if scene not in sheets[pname][mode]:
                        continue
                    r_u8, _ = sheets[pname][mode][scene]
                    m = results[pname][mode].get(scene, {})
                    rows.append((pname.upper(),
                                 m.get("psnr"), r_u8))
                p = save_abc_sheet(args.sheet_dir, scene, mode, rows,
                                   args.sheet_view)
                if p:
                    n_written += 1
        log(f"     ✅ 写出 {n_written} 张对比图")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "config": {
                "repo": args.repo, "scenes_file": args.scenes_file,
                "num_input": NUM_INPUT, "num_target_heldout": NUM_TARGET_HELDOUT,
                "seed": SEED, "frame_dist_10": FRAME_DIST_10,
                "render_res": args.render_res,
                "input_res_a": args.input_res_a,
                "input_res_bc": args.input_res_bc,
                "modes": modes,
                "ckpt": {k: v["ckpt"] for k, v in points.items()},
            },
            "caveats": [
                "A vs B/C 混了结构(p4→p8,gpp4→64)与 opacity 参数化(degree 2→0,bias -2.0→4.0)两项差异",
                "本轮不归因单项改动；C−A 只能读作整套方案净收益",
                "输入分辨率≠渲染分辨率：A 用 224² 输入、渲染 448² 是合法的（非外推）",
                "A 高斯数 50,176 vs B/C 200,704（差 4 倍）是模型能力差异，不是口径问题",
                "self 口径是自一致性检查，不等于泛化；heldout 才是真泛化",
                "frame_dist 10=(40,75) 是内插设定，非官方实测值",
            ],
            "summary": summary,
            "comparisons": comparisons,
            "per_scene": results,
        }, f, ensure_ascii=False, indent=2)
    log(f"  ✅ 已写 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

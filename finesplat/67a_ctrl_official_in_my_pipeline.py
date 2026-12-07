#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""67a_ctrl_official_in_my_pipeline.py — 记录「自训 1-a 与官方 Stage-1 结构不兼容」。

## 结论（2026-12-07 实测，别再试）

本想用「官方权重灌进 67 号管线」来判定 19.35 dB 是模型水平还是管线 bug，**做不到**——
两者根本不是同一个模型：

| | 自训 1-a（120K） | 官方 `stage1_from_finesplat_224res.pt` |
|---|---|---|
| 架构 | `MVPModel`（appearance backbone） | `Stage1Model`（geometry + appearance） |
| `gaussian_decoder.1.weight` | 输出 **224** = 16×14（每像素 1 高斯、sh_degree=0） | 输出 **690**（gaussians_per_patch=4、sh_degree=1） |
| 位姿 | 无 `pose_regressor`，必须外部给 | 685 个 `pose_regressor.*` |

实测交集只能载入 **161/228** 个张量，缺的正是 `gaussian_decoder.1.weight` 与
`loss_computer.*`（本配置未启用感知损失）。改 `sh_degree` 也救不回来——那是
`gaussians_per_patch` 与 decoder 结构的差异，不是 SH 阶数。

**所以旧 `s1_p` 的 28.09 dB 与自训的 19.35 dB 不可比**：前者是 FineSplat 完整
Stage-1 走 `13_case_quad.sh`（`Stage1Model`）口径，后者是 MVP 1-a 走 `MVPModel`
口径。8.7 dB 来自架构差，不是管线错。

管线正确性的硬证据另有其处：67 号里同权重下 `render_one` 单帧渲与 `forward`
批量渲相差 **120 dB**（完全重合），相机/内参/规范系/手性四项都没有偏差。

本脚本保留为**诊断工具**：它按交集加载并报告缺哪些键，用来在换权重时快速判断
「结构是否兼容」，而不是用来做数值对照。

用法：
    python 67a_ctrl_official_in_my_pipeline.py --case-dir <case1_nopose_recentered>
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--ckpt", default=os.path.expanduser(
        "~/model/finesplat/stage1_from_finesplat_224res.pt"))
    ap.add_argument("--config", default=os.path.join(
        SCRIPT_DIR, "configs/stage1/app_backbone_pretrain.server.yaml"))
    ap.add_argument("--mvp-repo", default="/mnt/c/code/MVP")
    ap.add_argument("--fs-repo", default=os.path.expanduser("~/repos/FineSplat"))
    ap.add_argument("--sh-degree", type=int, default=-1,
                    help="覆盖配置的 sh_degree。官方 stage1_224res 是 1、自训 1-a 是 0；"
                         "不匹配时 gaussian_decoder.1.weight 形状对不上，会漏载关键张量")
    args = ap.parse_args()

    import torch
    from evaluate_stage1_native import build_model

    # 文件名以数字开头，不能直接 import；用 importlib 从路径载
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "m67", os.path.join(SCRIPT_DIR, "67_render_stage1_video.py"))
    m67 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m67)

    for p in (args.mvp_repo, args.fs_repo):
        if p not in sys.path:
            sys.path.insert(0, p)

    ckpt = os.path.abspath(os.path.expanduser(args.ckpt))
    tag = os.path.basename(ckpt)

    # ---- 相机与图片（与 67 完全同一份代码）
    images_dir = os.path.join(args.case_dir, "images")
    names = m67.list_images(images_dir)
    cands = list(__import__("pathlib").Path(args.case_dir).glob("*_stage1_cameras.json"))
    if len(cands) != 1:
        sys.exit(f"❌ 需要恰好一份 *_stage1_cameras.json，实际 {len(cands)}")
    c2w, intr, _ = m67.load_hisilicon_cameras(str(cands[0]))
    c2w_n, sf, _ = m67.normalize_poses(c2w, 1.0)
    print(f"🚀 [67a] 官方权重对照 @ {os.path.basename(args.case_dir)}")
    print(f"  🏋️ 权重   : {tag}")

    # sh_degree 必须与权重一致，否则 gaussian_decoder.1.weight 形状不同（368 vs 224 输出通道），
    # 会被静默跳过。临时 yaml 写到系统临时目录，不污染仓库（configs/ 里不出现 .ctrl_*.yaml）。
    if args.sh_degree >= 0:
        import tempfile
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(args.config)
        cfg.model.gaussians.sh_degree = args.sh_degree
        tmp = os.path.join(tempfile.gettempdir(), f"finesplat_ctrl_sd{args.sh_degree}.yaml")
        OmegaConf.save(cfg, tmp)
        args.config = tmp
        print(f"  ⚙️ 覆盖   : sh_degree={args.sh_degree}（临时 yaml {tmp}）")

    model, mcfg, meta = build_model(args.config, args.mvp_repo)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    ema = ck["ema"]

    # ---- 交集加载（官方多出 pose_regressor；另有 model. 前缀可能）
    state = {k: v for k, v in ema.items()}
    if any(k.startswith("model.") for k in state):
        state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    own = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    usable, skipped = {}, []
    for k, v in state.items():
        if k in own and tuple(v.shape) == own[k]:
            usable[k] = v
        else:
            skipped.append(k)
    model.load_state_dict(usable, strict=False)
    loaded = len(usable)
    missing = [k for k in own if k not in usable]
    print(f"  📦 加载   : {loaded}/{len(own)} 个张量；跳过 {len(skipped)}（多为 pose_regressor.*）")
    if missing:
        print(f"  ⚠️ 模型缺: {len(missing)} 个键未载入，前 5 个 {missing[:5]}")
    if loaded < len(own):
        sys.exit(f"❌ 只载入 {loaded}/{len(own)}，不足以构成有效对照，先查键名")

    dev = torch.device("cuda")
    model = model.to(dev)
    model.eval()

    from src.utils.dataset_utils import _prepare_image_and_intrinsics
    import PIL.Image as Image

    h = int(mcfg.data.resize_h)
    imgs, ks = [], []
    for i, nm in enumerate(names):
        with Image.open(os.path.join(images_dir, nm)) as im:
            im = im.convert("RGB")
            t, k = _prepare_image_and_intrinsics(
                im, intr[i].astype(np.float32), h, int(mcfg.data.get("resize_w", h)),
                bool(mcfg.data.get("square_crop", True)),
                str(mcfg.data.get("resize_mode", "lanczos")))
        imgs.append(t.numpy())
        ks.append(k)
    intr_n = np.asarray(ks, dtype=np.float32)

    render, _ = m67.run_forward(model, mcfg, imgs, intr_n, c2w_n, dev)
    gt = torch.from_numpy(np.stack(imgs)).float().to(dev)
    r01 = render[0].clamp(0, 1)
    pv = []
    for i in range(r01.shape[0]):
        mse = float(((r01[i] - gt[i]) ** 2).mean())
        pv.append(10 * math.log10(1.0 / max(mse, 1e-12)))
    print(f"  📊 自一致 : PSNR {np.mean(pv):.3f} dB "
          f"（逐视角 {min(pv):.2f}～{max(pv):.2f}）")
    print(f"  📌 对照值 : 旧 s1_p（官方权重，同场景）= 28.095 dB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

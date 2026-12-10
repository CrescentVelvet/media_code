#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""50_eval_context_fit.py — context 视角自拟合判别（回答「模糊是学不到还是跨视角不会」）。

## 为什么要有这一步

12K 的图糊。可能的两个方向，**用同一份权重就能分开**：

  A. 模型连「已经给它看的 context 视角」都重建不出来
     → 问题在 appearance backbone / 渲染链路 / 训练是否真的在学
  B. context 视角能重建清楚，只有 held-out target 视角糊
     → 才轮到跨视角几何、位姿、泛化能力

原评测器（`evaluate_stage1_native.py`）只评 held-out target，永远拉不开这两者。
本脚本对**同一份 ckpt、同一套预处理、同一个模型前向**，分别渲染：

  ctx  : context 视角（投给模型的就是这些图）
  tgt  : held-out target 视角（原有协议，用于对照）

## 关键口径（不可改，否则数字不可比）

- 预处理：完全复用官方 `_load_frame_image_and_intrinsics` + 同一 `resize_h/square_crop`
- 位姿归一化：与目标逐行等价（avg frame → max|t| 归一）
- 评分：官方 `_save_metrics`，raw 未 clamp 进 PSNR/LPIPS/SSIM
- 权重：EMA（与主评测一致）

## 读法

- `ctx_psnr` ≈ `tgt_psnr` → 两者一样糊，指向 A
- `ctx_psnr >> tgt_psnr`（比如 +5dB 以上）→ 拟合没问题，指向 B
- `ctx_psnr` 本身很低（接近 flat baseline）→ 模型没学到东西，A 的强证据

⚠️ ctx 是「训练时见过的视角」，但**这里不是在测过拟合泄漏**：
   context 视角的图在推理时作为输入喂进去，渲染它们属于自一致性检查，
   不能当泛化能力。它唯一用途是**定位瓶颈在链路哪一段**。

## 环境注意（2026-12-03 实测）

**必须用 `mvp` env，不能用 `finesplat` env。** 模型类 `model.mvp.MVPModel` 依赖
`mvp_cuda`（MVP/sh_cuda 编的扩展）与 MVP 版 gsplat，只有 `mvp` env 装了。

**`build_model(config_path, repo)` 的 repo 必须是 MVP 仓**（不是 FineSplat 仓）——
它既加 `sys.path` 也找 `imagenet-vgg-verydeep-19.mat`。用 `--mvp-repo` 单独指。

**不要写 `model = model.to(dev).eval()`**。`MVPModel` 覆写了 `train()` 且不返回 self，
`eval()` 内部调用 `train(False)`，链式写法会把 model 变成 None（本轮踩过）。

**数据帧数决定能跑哪个 views。** `eval_ctx{N}_tgt8.json` 的最大帧索引：
6v→49、12v→99、24v→149。本机 monitor31 各场景只有 14 帧（为 6v 拉的），
所以本机只能跑 `--views 6`；跑 12v/24v 会 `FileNotFoundError: frame_00045.png`。

## 用法

```bash
~/miniconda3/envs/mvp/bin/python 50_eval_context_fit.py \
    --ckpt /path/ckpt_0000000000005000_ema.pt \
    --config configs/stage1/app_backbone_pretrain.server.yaml \
    --data-root ~/datasets/dl3dv_480_fs \
    --scenes-file monitor31_scenes.txt \
    --out ~/output/ctx_fit_5k --views 6 \
    --finesplat-repo ~/repos/FineSplat --mvp-repo /mnt/c/code/MVP
```

依赖：`FINESPLAT_REPO`（默认 `~/repos/FineSplat`）提供官方预处理与评分；
`MVP_REPO`（默认 `~/repos/MVP`）提供模型类。**env 必须用 `mvp`，见上方环境注意。**
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def sha256_partial(path: str, chunk: int = 16 * 1024 * 1024) -> str:
    """头尾各 chunk 字节的 sha256（与评测器同算法，便于跨报告核对）。"""
    import hashlib

    h = hashlib.sha256()
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        h.update(f.read(min(chunk, size)))
        if size > chunk:
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()


def sha256_file(path: str) -> str:
    """全文件 sha256。fixture 很小（KB 级），用全量而不是 partial。
    ⚠️ partial 查不出中间块损坏（115K ckpt 踩过），fixture 不冒这个险。"""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def psnr_t(a, b) -> float:
    """逐视角 PSNR（与官方 compute_psnr 同式：clamp 后 mse）。"""
    import torch

    mse = ((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean()
    return float(-10 * torch.log10(mse.clamp_min(1e-12)))


def grad_energy(x) -> float:
    dx = (x[..., 1:] - x[..., :-1]).abs().mean()
    dy = (x[..., 1:, :] - x[..., :-1, :]).abs().mean()
    return float(dx + dy)


def corr_t(a, b) -> float:
    a = a.flatten() - a.flatten().mean()
    b = b.flatten() - b.flatten().mean()
    d = float(a.norm() * b.norm())
    return float((a @ b) / d) if d > 0 else 0.0


def render_split(model, mcfg, frames, scene_dir, in_idx, out_idx, dev):
    """对给定帧索引做一次前向，返回渲染与 GT（都在归一化后的同一场景帧里）。

    参数分开是**必须的**（2026-12-06 修正）：
      in_idx  : 喂给模型、用来提高斯的视角（context）
      out_idx : 被渲染并与 GT 比的视角（ctx 自重建时 = in_idx；tgt 留出时 = target）

    旧版只有一个 idx，tgt 分支把 target 帧同时当输入和渲染目标，实际变成了
    **自重建**（模型已经"看过"这些图），比真正的留出视角虚高约 0.81 dB。
    本机 vs 服务器同一 65K ckpt 曾差 0.79 dB 就是这一处造成的。

    归一化参考系按官方 `_normalize_poses_to_input_frame`：只用 **输入相机**
    建 avg frame，被渲染相机跟随同一变换。

    返回 (raw_render, gt, per_view_psnr, diag)。raw 未 clamp。
    """
    import torch

    from src.utils.dataset_utils import (
        _build_avg_camera_frame, _load_frame_image_and_intrinsics,
        _w2c_stack_to_c2w,
    )

    h = int(mcfg.data.resize_h)
    w = int(mcfg.data.get("resize_w", h))
    crop = bool(mcfg.data.get("square_crop", True))

    def load(idx):
        imgs, intr = [], []
        for i in idx:
            t, k = _load_frame_image_and_intrinsics(frames[i], scene_dir, h, w,
                                                    crop, "lanczos")
            imgs.append(t)
            intr.append(k)
        return (torch.stack(imgs),
                torch.from_numpy(np.array(intr, dtype=np.float32)),
                _w2c_stack_to_c2w([frames[i] for i in idx]))

    im_in, kk_in, c2w_in = load(in_idx)
    if list(in_idx) == list(out_idx):
        im_out, kk_out, c2w_out = im_in, kk_in, c2w_in
    else:
        im_out, kk_out, c2w_out = load(out_idx)

    # 与官方逐行等价：归一化只依赖"输入相机"，被渲染相机同变换
    w2a = torch.inverse(_build_avg_camera_frame(c2w_in))
    in_n = torch.matmul(w2a.unsqueeze(0), c2w_in)
    out_n = torch.matmul(w2a.unsqueeze(0), c2w_out).clone()
    scale = 1.0 / (float(mcfg.data.get("scene_scale", 1.0))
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
        raise RuntimeError("渲染含 %d 个非有限值" % int((~torch.isfinite(raw)).sum()))

    r01 = raw.clamp(0, 1)
    pv = [psnr_t(r01[i], gt[i]) for i in range(r01.shape[0])]
    flat = [psnr_t(gt[i].mean(dim=(1, 2), keepdim=True).expand_as(gt[i]), gt[i])
            for i in range(gt.shape[0])]
    ge_r, ge_g = grad_energy(r01), grad_energy(gt)
    diag = {
        "psnr_mean": float(np.mean(pv)),
        "per_view_psnr": pv,
        "flat_baseline_psnr": float(np.mean(flat)),
        "grad_energy_ratio": (ge_r / ge_g) if ge_g > 0 else None,
        "render_vs_gt_corr": float(np.mean([corr_t(r01[i], gt[i]) for i in range(r01.shape[0])])),
        "render_std": float(r01.std()),
        "gt_std": float(gt.std()),
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
    }
    return raw, gt, diag


def save_pngs(raw, gt, out_dir):
    import torchvision

    os.makedirs(os.path.join(out_dir, "render"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "gt"), exist_ok=True)
    r = raw.clamp(0, 1)
    for i in range(r.shape[0]):
        torchvision.utils.save_image(r[i], os.path.join(out_dir, "render", "%d.png" % i))
        torchvision.utils.save_image(gt[i].clamp(0, 1),
                                     os.path.join(out_dir, "gt", "%d.png" % i))


def save_sheet(raw, gt, path):
    """一行：上排 GT、下排渲染，便于一眼看“糊在哪”。

    纯诊断用途，不参与任何指标计算。
    """
    import torch
    import torchvision

    r = raw.clamp(0, 1)
    g = gt.clamp(0, 1)
    n = min(r.shape[0], 8)
    grid = torch.cat([g[:n], r[:n]], dim=0)              # (2n, C, H, W)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torchvision.utils.save_image(grid, path, nrow=n, padding=2, pad_value=1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True, help="含 test/<id>/opencv_cameras.json 的根")
    ap.add_argument("--scenes-file", default=os.path.join(SCRIPT_DIR, "monitor31_scenes.txt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", type=int, default=6,
                    help="视角数。默认 6。**不再限制 choices**——10 视角自一致走 "
                         "--self-consistency + --fixture，别的值仍按 eval_ctx{N}_tgt8.json 找")
    ap.add_argument("--fixture", default="",
                    help="显式指定 fixture 路径；不填则按 views 拼 eval_ctx{N}_tgt8.json")
    ap.add_argument("--self-consistency", action="store_true",
                    help="自重建模式：fixture 的 target 必须与 context 逐位相同，"
                         "只渲一次（渲染视角=输入视角）。此时不计算 ctx-tgt gap，"
                         "也不出瓶颈判读。需配 --fixture 指向 02b 的产物")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个场景（调试）")
    ap.add_argument("--n-ctx-render", type=int, default=0,
                    help="context 里只渲染前 N 个视角（0=全部）")
    ap.add_argument("--no-sheets", action="store_true",
                    help="不生成 _sheets/ 下的 GT/渲染对照拼图（默认生成，纯诊断）")
    ap.add_argument("--finesplat-repo", default=os.environ.get(
        "FINESPLAT_REPO", os.path.expanduser("~/repos/FineSplat")),
        help="官方预处理与评分（dataset_utils / metric_utils）所在仓")
    ap.add_argument("--mvp-repo", default=os.environ.get(
        "MVP_REPO", os.path.expanduser("~/repos/MVP")),
        help="MVP 模型类所在仓（build_model 会 chdir 到这里找 imagenet-vgg mat）")
    ap.add_argument("--config", default="",
                    help="模型配置 yaml（默认用 ckpt 同目录 config.yaml）")
    args = ap.parse_args()
    save_sheets = not args.no_sheets

    import torch

    # build_model 内部 os.chdir 到 MVP 仓（LossComputer 的相对路径依赖），
    # 所以所有外部路径必须先转绝对，否则 chdir 之后全部失效。
    script_dir_abs = os.path.abspath(SCRIPT_DIR)
    args.ckpt = os.path.abspath(args.ckpt)
    args.data_root = os.path.abspath(os.path.expanduser(args.data_root))
    args.scenes_file = os.path.abspath(os.path.expanduser(args.scenes_file))
    args.out = os.path.abspath(args.out)
    args.finesplat_repo = os.path.abspath(os.path.expanduser(args.finesplat_repo))
    args.mvp_repo = os.path.abspath(os.path.expanduser(args.mvp_repo))
    cfg_path = os.path.abspath(args.config or os.path.join(
        os.path.dirname(args.ckpt), "config.yaml"))
    if not os.path.isfile(cfg_path):
        print("ERROR: 找不到模型配置 %s（用 --config 指定）" % cfg_path)
        return 1

    fs = args.finesplat_repo
    if fs not in sys.path:
        sys.path.insert(0, fs)
    # 复用主评测器的模型构建与 ckpt 自一致门，避免两份实现漂移
    sys.path.insert(0, script_dir_abs)
    from evaluate_stage1_native import build_model, check_ckpt_against, load_ema_weights

    print("=" * 78)
    print("context 自拟合判别")
    print("=" * 78)
    print("  ckpt   : %s" % args.ckpt)
    print("  sha256 : %s (头尾各16MB)" % sha256_partial(args.ckpt))
    print("  config : %s" % cfg_path)
    print("  data   : %s" % args.data_root)
    print("  views  : %d" % args.views)

    # build_model(config_path, repo) 的 repo 既用于 sys.path 也用于找
    # imagenet-vgg-verydeep-19.mat，必须传 MVP 仓（不是 FineSplat 仓）
    # 返回 (model, mcfg, meta)
    model, mcfg, meta = build_model(cfg_path, args.mvp_repo)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    ok, why = check_ckpt_against(ck, shapes)
    if not ok:
        print("CKPT_MISMATCH: %s" % why)
        return 1
    step = load_ema_weights(model, ck)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # ⚠️ 不能写 model = model.to(dev).eval()：MVPModel 覆写了 train() 且不返回 self，
    # 而 eval() 内部调用 train(False)，链式写法会把 model 变成 None。
    model = model.to(dev)
    model.eval()
    print("  step   : %s  device: %s" % (step, dev))

    if args.fixture:
        fx_path = os.path.abspath(os.path.expanduser(args.fixture))
    else:
        fx_path = os.path.join(fs, "src/data/DL3DV/eval_ctx%d_tgt8.json" % args.views)
    if not os.path.isfile(fx_path):
        print("ERROR: 找不到 fixture %s（用 --fixture 指定）" % fx_path)
        return 1
    print("  fixture: %s" % fx_path)
    if args.self_consistency:
        print("  模式   : 自重建（target ≡ context，不计算 gap）")
    with open(fx_path, encoding="utf-8") as f:
        fixture = json.load(f)
    if isinstance(fixture, list):
        fixture = {x["scene_name"]: x for x in fixture}

    with open(args.scenes_file, encoding="utf-8") as f:
        ids = sorted(l.strip() for l in f if l.strip())
    if args.limit:
        ids = ids[: args.limit]

    os.makedirs(args.out, exist_ok=True)
    rows, skipped = [], []
    for k, sid in enumerate(ids, 1):
        scene_dir = os.path.join(args.data_root, "test", sid)
        jp = os.path.join(scene_dir, "opencv_cameras.json")
        if not os.path.isfile(jp):
            skipped.append((sid, "no json"))
            continue
        with open(jp, encoding="utf-8") as f:
            frames = json.load(f)["frames"]
        info = fixture.get(sid)
        if not info:
            skipped.append((sid, "not in fixture"))
            continue
        ctx = list(info["context"])
        tgt = list(info["target"])
        if not ctx or not tgt:
            skipped.append((sid, "empty ctx/tgt"))
            continue

        if args.self_consistency:
            # 自重建模式：target 必须与 context **逐位相同**。不同就是 fixture 造错了，
            # 不能"尽量评"——那会变成留出视角协议，与 --self-consistency 的声明矛盾。
            if list(ctx) != list(tgt):
                skipped.append((sid, "self-consistency 要求 target≡context，实际不同"))
                continue
        else:
            # 留出视角模式：原有的互斥检查保持不变（这是主评测协议的硬约束）
            if set(ctx) & set(tgt):
                skipped.append((sid, "ctx∩tgt not empty"))
                continue

        need = max(ctx + tgt) + 1
        if need > len(frames):
            skipped.append((sid, "需要 %d 帧，实际 %d" % (need, len(frames))))
            continue

        ctx_r = ctx[: args.n_ctx_render] if args.n_ctx_render else ctx
        print("\n[%d/%d] %s  ctx=%d tgt=%d" % (k, len(ids), sid[:12], len(ctx_r), len(tgt)))

        # ---- context 视角（模型输入的那些图）自行渲染：输入=渲染，真正的自一致性
        d = os.path.join(args.out, sid, "ctx")
        raw_c, gt_c, d_c = render_split(model, mcfg, frames, scene_dir,
                                        ctx_r, ctx_r, dev)
        save_pngs(raw_c, gt_c, d)
        if save_sheets:
            save_sheet(raw_c, gt_c, os.path.join(args.out, "_sheets", sid[:12] + "_ctx.png"))

        if args.self_consistency:
            # 只渲一次。**不能**再跑 tgt 分支（同输入同输出，白烧一倍算力），
            # 也不能把 gap 设成 0.0 —— 那会让下游把"无意义"当"零差距"。
            d_t = None
            gap = None
            print("    PSNR %.3f dB (flat %.3f, ge %.4f, corr %.4f)"
                  % (d_c["psnr_mean"], d_c["flat_baseline_psnr"],
                     d_c["grad_energy_ratio"] or -1, d_c["render_vs_gt_corr"]))
            rows.append({"scene": sid, "ctx": d_c, "tgt": None, "gap": None,
                         "n_ctx_rendered": len(ctx_r)})
            continue

        # ---- held-out target：输入仍是 context，只有**渲染相机**换成 target。
        # 旧版把 target 也当输入，等于自重建，虚高约 0.81 dB（2026-12-06 修正）
        d2 = os.path.join(args.out, sid, "tgt")
        raw_t, gt_t, d_t = render_split(model, mcfg, frames, scene_dir,
                                        ctx_r, tgt, dev)
        save_pngs(raw_t, gt_t, d2)
        if save_sheets:
            save_sheet(raw_t, gt_t, os.path.join(args.out, "_sheets", sid[:12] + "_tgt.png"))

        gap = d_c["psnr_mean"] - d_t["psnr_mean"]
        print("    ctx PSNR %.3f dB (flat %.3f, ge %.4f)"
              % (d_c["psnr_mean"], d_c["flat_baseline_psnr"],
                 d_c["grad_energy_ratio"] or -1))
        print("    tgt PSNR %.3f dB (flat %.3f, ge %.4f)"
              % (d_t["psnr_mean"], d_t["flat_baseline_psnr"],
                 d_t["grad_energy_ratio"] or -1))
        print("    ctx - tgt = %+.3f dB" % gap)

        rows.append({"scene": sid, "ctx": d_c, "tgt": d_t, "gap": gap,
                     "n_ctx_rendered": len(ctx_r)})

    if not rows:
        print("\nERROR: 没有一个场景可评（skipped=%d）" % len(skipped))
        for s in skipped[:10]:
            print("   %s: %s" % (s[0][:12], s[1]))
        return 1

    # ---- 汇总
    def mean_of(key, sub):
        """只对 sub 非 None 的行求均值；自一致模式下 tgt 全为 None。"""
        vals = [r[sub][key] for r in rows if r.get(sub) is not None]
        return float(np.mean(vals)) if vals else None

    ctx_p = mean_of("psnr_mean", "ctx")
    ctx_f = mean_of("flat_baseline_psnr", "ctx")
    ctx_g = mean_of("grad_energy_ratio", "ctx")
    self_cons = bool(args.self_consistency)

    if self_cons:
        # 自重建模式：tgt 与 ctx 是同一批图，再报一份 tgt 只会让人误以为有两组数据
        tgt_p = tgt_f = tgt_g = None
        gap_db = None
    else:
        tgt_p = mean_of("psnr_mean", "tgt")
        tgt_f = mean_of("flat_baseline_psnr", "tgt")
        tgt_g = mean_of("grad_energy_ratio", "tgt")
        gap_db = (ctx_p - tgt_p) if (ctx_p is not None and tgt_p is not None) else None

    summary = {
        "ckpt": os.path.abspath(args.ckpt),
        "ckpt_sha256_partial": sha256_partial(args.ckpt),
        "step": step,
        "views": args.views,
        "mode": "self_consistency" if self_cons else "heldout",
        "fixture": fx_path,
        "fixture_sha256": sha256_file(fx_path),
        "n_scenes": len(rows),
        "n_skipped": len(skipped),
        "skipped": [{"scene": s, "why": w} for s, w in skipped],
        "ctx_psnr_mean": ctx_p,
        "ctx_flat_baseline": ctx_f,
        "ctx_gain_over_flat_db": ((ctx_p - ctx_f)
                                  if (ctx_p is not None and ctx_f is not None) else None),
        "ctx_ge_ratio": ctx_g,
        # 以下四项在自一致模式下显式为 None（不是 0），避免下游把无意义当零差距
        "tgt_psnr_mean": tgt_p,
        "tgt_flat_baseline": tgt_f,
        "tgt_ge_ratio": tgt_g,
        "ctx_minus_tgt_db": gap_db,
        "gap_valid": (not self_cons),
        "per_scene": rows,
        "note": ("ctx 是模型输入视角的自一致性渲染，不是泛化能力"
                 if not self_cons else
                 "自重建口径：target≡context，模型看过被评的图。PSNR 显著高于 held-out，"
                 "不可与 evaluate_stage1_native 的留出数字比较。"),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    if self_cons:
        print("汇总（%d 场景，%dv 自重建，step=%s）" % (len(rows), args.views, step))
    else:
        print("汇总（%d 场景，%dv，step=%s）" % (len(rows), args.views, step))
    print("=" * 78)
    if self_cons:
        print("           PSNR    -flat    ge_ratio")
        print("  self  %7.3f  %+7.3f   %.4f"
              % (ctx_p, ctx_p - ctx_f, ctx_g if ctx_g is not None else -1))
        print("\n  ⚠️ 自重建口径：target ≡ context，不计算 ctx-tgt gap，"
              "也不出瓶颈判读。")
        verdict = "自重建口径：只报绝对 PSNR 与 flat 基线增益，不做 A/B 判读"
    else:
        print("           PSNR    -flat    ge_ratio")
        print("  ctx   %7.3f  %+7.3f   %.4f" % (ctx_p, ctx_p - ctx_f,
                                               summary["ctx_ge_ratio"]))
        print("  tgt   %7.3f  %+7.3f   %.4f" % (tgt_p, tgt_p - tgt_f,
                                               summary["tgt_ge_ratio"]))
        print("  ctx - tgt = %+.3f dB" % gap_db)
        print()
        gap = gap_db
        if ctx_p - ctx_f < 1.0:
            verdict = "A-强：context 自身几乎不可重建（增益 %.2f dB ≪ 1dB）→ 链路/学习问题" % (ctx_p - ctx_f)
        elif gap is not None and gap > 3.0:
            verdict = "B：context 明显好于 target（+%.2f dB）→ 跨视角几何/泛化问题" % gap
        else:
            verdict = "两者接近（%+.2f dB）→ 偏 A，主要瓶颈不在跨视角" % (gap or 0.0)
    print("  判读：%s" % verdict)
    summary["verdict"] = verdict
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n  产物：%s" % os.path.abspath(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

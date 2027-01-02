#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""89_b006_finesplat.py — 在 FineSplat 兼容仓（Stage1Model 版）上跑 TwinSplat B006（768²/p8/gpp16），源仓一行不改。

═══════════════════════════════════════════════════════════════════
和 57 号（B003）的关系
═══════════════════════════════════════════════════════════════════
57_b003_finesplat.py 是给 B003 写的（448²/p8/gpp64，官方 FineSplat 原版 Stage1Model）。
B006 权重来自 **TwinSplat 分支**（gitcode SpatialImage/TwinSplat commit 98a60ca2，B005 暖启 28K），
相对 B005 只改高斯解码后的前向三处（`src/model/stage1.py::AppearanceBackbone.gaussians_from_raw`）：

  1. rotation += [1,0,0,0]（在预测四元数上加 (1,0,0,0)，wxyz；gsplat 内归一化）
     ⚠️ patch 文本写的是 `=`，同事 2026-12-30 确认实际训练用 `+=`；按 `=` 会掉 ~2.6 dB。
  2. opacity = opacity / 0.28209479177387814（不再 + opacity_bias；与 Y00 抵消）
  3. feature = torch.tanh(feature) * 2（SH 系数限幅 ±2）

另外 TwinSplat 仓 `_expand_gaussian_head` 加了「head shape 与目标一致即放行」的短路：

    if w.shape == self.gaussian_decoder[1].weight.shape:
        return state_dict

——B006 的 ema 是 slim 版没有 `_image_offset_version` 标记，**官方 FineSplat 原版**
`_expand_gaussian_head` 第一道短路是 `if image_offset and shape == ...`（官方 stage1.py:1103），
缺标记会走到「把 depth 按 xyz 均值、offset 清零」的转换 → **权重静默损坏**（实测按 `=` 且不打
补丁只有 ~14.3 dB）。所以本脚本**必须**对 `_expand_gaussian_head` 和 `gaussians_from_raw`
各做一处子类覆写（官方源文件一行不动）。

═══════════════════════════════════════════════════════════════════
用法
═══════════════════════════════════════════════════════════════════
脚本放在仓根（与 `src/model/stage1.py` 同级）：

  CKPT=/path/twinsplatB006_768b_p8g16_28k.pt \
  DATA_ROOT=/path/海思端侧重建拍摄数据v2 \
    bash 89_b006_finesplat.sh

或在 media_code/hisilicon_bench/ 里指向 `REPO=` 运行。本文件只依赖：
  · 仓是 **FineSplat 兼容的 Stage1Model 仓**（官方 FineSplat 或 TwinSplat 派生仓均可）
  · `src.model.stage1.Stage1Model` / `src.utils.dataset_utils` / `src.utils.ply_io`

口径（报数必须一起写）：
  输入 768²（= 训练分辨率）→ 渲染 **704²**（与 hisilicon_bench 主榜同分母）
  10 个输入视角**自身**（self，自一致）—— 不是留出视角
  位姿 cameras_mvp.json（海思端侧）/ 仅 Stage-1 / 白底 alpha 合成 / 整图 PSNR 无 mask
  ⚠️ 海思每 case 仅 10 帧 → 窗口被压缩、无真留出，只能验证「模型没坏」，不能判几何作弊。

已实测（2026-12-30，本机 WSL 3090，独立副本 151 链路；本脚本首次在官方 FineSplat 上跑需先对拍）：
  34 例 self PSNR@704 均值 24.6309 dB（case1 29.336）
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

# ── B006 的模型配置（= finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml 的 model 段）──
# 🔴 不是官方 224/p4/gpp4 的值，改任何一项都会与 B006 权重形状不匹配。
#    本权重来自 TwinSplat 分支（B005 暖启），bias 谱系 = E8-1-A1：scale_bias -6.9 / opacity_bias -2.0。
MODEL_CFG = {
    "dim1": 256, "dim2": 512, "dim3": 1024,
    "num_register_tokens": 4, "head_dim": 64, "inter_multi": 4,
    "qk_norm": True,
    "stage1_nlayer": 2, "stage2_nlayer": 4, "stage3_nlayer": 8,
    "group_size": 2,
    "patch_size": 8,
    "gaussians_per_patch": 16,   # 768/8=96 patch → 96²×16 = 147,456 高斯/视角
    "in_channels": 12,
    "gaussians": {
        "sh_degree": 1,
        "opacity_degree": 0,
        "near_plane": 0.01,
        "far_plane": 1000000.0,
        "scale_bias": -6.9,      # E8-1-A1 谱系值（不是 E8 设计的 -5.5137）
        "scale_max": -1.2,
        "opacity_bias": -2.0,    # 仅作兼容占位；B006 前向已改为 opacity / Y00，不再加 bias
        "align_to_pixel": True,
        "max_dist": 500.0,
    },
    "da_model_name": "da3-giant",
    "da_model_weights_path": "",
    "mvp_weights_path": "",
}
DATA_CFG = {"scene_scale": 1.0, "square_crop": True, "resize_h": 768, "resize_w": 768}
INFER_CFG = {
    "if_inference": True,
    "camera_mode": "gt_pose_gt_intr",
    "pose_optimization": False,
    "amp_dtype": "bf16",
    "use_amp": False,
    "epa_steps": 200,
}
BENIGN_UNEXPECTED = {"loss_computer"}


def _is_benign_unexpected(key: str) -> bool:
    """推理模式下可安全忽略的 ckpt 键：
      · loss_computer.*  —— Stage1Model 仅在非推理模式构造 loss（官方 stage1.py）
      · attention2/3.coeffs_* —— PRoPE 预计算系数（persistent=False，按 patch 网格现算，不从 ckpt 加载）
    """
    if key.split(".", 1)[0] in BENIGN_UNEXPECTED:
        return True
    return any(key.startswith(p) for p in ("attention2.coeffs_", "attention3.coeffs_"))


def log(*a):
    print(*a, flush=True)


def psnr(a, b) -> float:
    a = np.clip(a, 0.0, 1.0)
    b = np.clip(b, 0.0, 1.0)
    mse = float(((a - b) ** 2).mean())
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def _torch_imports():
    """延迟导入：把仓根放进 sys.path 后再 import，避免在 --help 阶段就依赖 torch。"""
    import torch
    from torch import nn
    return torch, nn


def _b006_gaussians_from_raw(self, raw, i_fxfycxcy, i_c2w, t_c2w, h, w):
    """B006 的高斯解码前向（`self` 是 AppearanceBackbone 实例）。

    与官方 stage1.py:604 的唯一差别是三处激活（98a60ca2）：
      rotation += [1,0,0,0] / opacity /= Y00 / feature = tanh(feature)*2
    """
    b, v = i_c2w.shape[:2]
    global torch
    from src.model.gaussians import GaussianField
    from src.model.sh_eval import _spherical_harmonics
    from einops import rearrange

    t = t_c2w.shape[1] if t_c2w is not None else 0
    depth, image_offset, feature, scale, rotation, opacity = torch.split(
        raw, [1, 2, self.color_dim, 3, 4, self.opacity_dim], dim=-1,
    )
    depth = depth.float()
    image_offset = image_offset.float()
    feature = feature.float()
    scale = scale.float()
    rotation = rotation.float()
    opacity = opacity.float()
    with torch.autocast(device_type="cuda", enabled=False):
        rayo_gs, rayd_gs = self._compute_offset_rays(i_fxfycxcy, i_c2w, h, w, image_offset)
        # ── B006 三处前向改动（98a60ca2）──
        rotation = rotation + rotation.new_tensor([1.0, 0.0, 0.0, 0.0])
        scale = (scale + self.scale_bias).clamp(max=self.scale_max)
        opacity = opacity / 0.28209479177387814
        feature = rearrange(feature, "b n (c d) -> b n d c", c=3).contiguous()
        feature = torch.tanh(feature) * 2.0
        opacity = rearrange(opacity, "b n (c d) -> b n d c", c=1).contiguous()
        dist = depth.sigmoid() * self.max_dist
        xyz = dist * rayd_gs + rayo_gs
        if not self.inference_mode:
            dirs = xyz[:, None, :, :] - t_c2w[..., :3, 3][..., None, :]
            opacity_broad = torch.broadcast_to(
                opacity[..., None, :, :, :], (b, t, opacity.shape[1], -1, 1),
            )
            opacity_precompute = _spherical_harmonics(self.opacity_degree, dirs, opacity_broad)
        else:
            opacity_precompute = None
    return GaussianField(
        xyz=xyz, feature=feature, scale=scale, rotation=rotation,
        opacity=opacity, opacity_precompute=opacity_precompute,
    )


def _make_class():
    """动态生成 KnownCameraB006Stage1：在官方 Stage1Model 上做两处覆写，不改源仓。

    1. _build_geometry_modules → pose_regressor = None（已知相机，不构造 DA3；同 57 号手法）
    2. _expand_gaussian_head → shape 已匹配时直接放行
       （slim ckpt 缺 `_image_offset_version` 标记，官方逻辑会把 depth/offset 改写毁权重）

    ⚠️ `gaussians_from_raw` 住在 AppearanceBackbone 上（不是 Stage1Model），
    所以在 build_model 里把它绑到 `model.appearance_backbone` 实例，见 bind_b006_forward()。
    """
    from src.model.stage1 import Stage1Model

    class KnownCameraB006Stage1(Stage1Model):
        def _build_geometry_modules(self):
            self.pose_regressor = None

        def _expand_gaussian_head(self, state_dict):
            key = "gaussian_decoder.1.weight"
            w = state_dict.get(key, None)
            if w is not None and w.shape == self.gaussian_decoder[1].weight.shape:
                return state_dict
            return super()._expand_gaussian_head(state_dict)

    return KnownCameraB006Stage1


def bind_b006_forward(model):
    """把 B006 的 gaussians_from_raw 绑到 AppearanceBackbone 实例（不改类与源文件）。"""
    import types
    model.appearance_backbone.gaussians_from_raw = types.MethodType(
        _b006_gaussians_from_raw, model.appearance_backbone)


def build_model(repo: str, ckpt_path: str, in_res: int, dev):
    global torch
    torch, _ = _torch_imports()
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)  # 官方部分 import 依赖 cwd = 仓根

    from easydict import EasyDict
    cfg = EasyDict({
        "model": json.loads(json.dumps(MODEL_CFG)),
        "data": dict(DATA_CFG, resize_h=in_res, resize_w=in_res),
        "inference": dict(INFER_CFG),
    })

    ModelClass = _make_class()
    model = ModelClass(cfg).to(dev)
    model.eval()
    assert model.pose_regressor is None, "薄壳未生效：DA3 仍会被构造"
    bind_b006_forward(model)
    assert model.patch_size == 8 and model.gaussians_per_patch == 16, \
        f"patch/gpp 不符：{model.patch_size}/{model.gaussians_per_patch}"
    assert model.gaussian_stride == 2, f"stride 应为 2（gpp16/p8），实得 {model.gaussian_stride}"

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    sd = ck.get("ema", ck.get("model", ck)) if isinstance(ck, dict) else ck
    if not isinstance(sd, dict):
        raise RuntimeError(f"{ckpt_path} 里没有 ema/model 字典")

    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in unexpected if not _is_benign_unexpected(k)]
    if bad:
        by_mod = {}
        for k in bad:
            by_mod.setdefault(k.split(".", 1)[0], []).append(k)
        for m, ks in sorted(by_mod.items(), key=lambda x: -len(x[1]))[:12]:
            log(f"    ❌ {m:24s} 弃 {len(ks):4d} 键  例: {ks[0]}")
        raise RuntimeError(
            f"unexpected={len(bad)}：ckpt 与模型结构不匹配（模块 {sorted(by_mod)}）")
    if unexpected:
        log(f"    ℹ️ 忽略 {len(unexpected)} 个 ckpt 键（loss_computer / PRoPE coeffs，推理模式不加载）")
    # `_image_offset_version` 是 buffer 标记（不是权重），slim ckpt 不带它，缺了不影响数值
    missing_real = [k for k in missing if k != "_image_offset_version"]
    miss_by_mod = {}
    for k in missing_real:
        miss_by_mod.setdefault(k.split(".", 1)[0], []).append(k)
    if miss_by_mod:
        log(f"    ⚠️ {len(missing_real)} 个键缺失，涉及 {len(miss_by_mod)} 个模块（这些模块会用随机初始化）：")
        for m, ks in sorted(miss_by_mod.items(), key=lambda x: -len(x[1]))[:12]:
            log(f"       {m:24s} 缺 {len(ks):4d} 键  例: {ks[0]}")
    crit = [k for k in missing_real if k.startswith(("image_tokenizer.", "gaussian_decoder.", "stage1."))]
    if crit:
        raise RuntimeError(f"关键权重缺失 {len(crit)} 个（前 5）：{crit[:5]}")
    log(f"    load_state_dict: missing={len(missing)}（权重 {len(missing_real)} + buffer 标记 {len(missing) - len(missing_real)}）unexpected={len(unexpected)}")
    return model, cfg, {"missing": len(missing), "missing_weights": len(missing_real),
                        "unexpected": len(unexpected)}


def load_frames(cam_json: str) -> list:
    with open(cam_json, encoding="utf-8") as f:
        d = json.load(f)
    frames = d.get("frames", d if isinstance(d, list) else [])
    if not frames:
        raise RuntimeError(f"{cam_json} 里没有 frames")
    return frames


def render_scene(model, cfg, frames, scene_dir, in_idx, out_idx, dev, in_res, tgt_res):
    from src.utils.dataset_utils import (
        _load_frame_image_and_intrinsics,
        _normalize_poses_to_input_frame,
        _w2c_stack_to_c2w,
    )
    crop = bool(cfg.data.get("square_crop", True))

    def load(idx, res):
        imgs, intr = [], []
        for i in idx:
            t, k = _load_frame_image_and_intrinsics(frames[i], scene_dir, res, res, crop, "lanczos")
            imgs.append(t)
            intr.append(k)
        return (torch.stack(imgs),
                torch.from_numpy(np.array(intr, dtype=np.float32)),
                _w2c_stack_to_c2w([frames[i] for i in idx]))

    im_in, kk_in, c2w_in = load(in_idx, in_res)
    im_out, kk_out, c2w_out = load(out_idx, tgt_res)
    c2w_in, c2w_out = _normalize_poses_to_input_frame(
        c2w_in, c2w_out, float(cfg.data.get("scene_scale", 1.0)))

    inp = {"image": im_in[None].to(dev), "fxfycxcy": kk_in[None].to(dev), "c2w": c2w_in[None].to(dev)}
    tgt = {"image": im_out[None].to(dev), "fxfycxcy": kk_out[None].to(dev), "c2w": c2w_out[None].to(dev)}
    with torch.no_grad():
        out = model(inp, tgt)
    raw = out["render"][0].detach().float()
    gt = im_out.to(dev).float()
    if raw.shape != gt.shape:
        raise RuntimeError(f"渲染形状 {tuple(raw.shape)} 与 GT {tuple(gt.shape)} 不符")
    if not torch.isfinite(raw).all():
        raise RuntimeError(f"渲染含 {int((~torch.isfinite(raw)).sum())} 个非有限值")
    return raw, gt, out


def to_np(x, i=0):
    x = x.detach().float().cpu().numpy()
    if x.ndim == 4:
        x = x[i]
    return np.transpose(x, (1, 2, 0))


def main() -> int:
    global torch
    ap = argparse.ArgumentParser(description="B006 768b/p8/gpp16 on FineSplat 兼容仓（仓不改）")
    ap.add_argument("--repo", required=True, help="FineSplat 兼容仓根（含 src/model/stage1.py）")
    ap.add_argument("--ckpt", required=True, help="twinsplatB006_768b_p8g16_28k.pt")
    ap.add_argument("--data-root", required=True, help="海思数据根")
    ap.add_argument("--out", required=True, help="输出根")
    ap.add_argument("--cases", nargs="*", default=[], help="只跑这些 case（缺省自动扫）")
    ap.add_argument("--label", default="b006", help="标签，进文件名")
    ap.add_argument("--in-res", type=int, default=768, help="输入分辨率（= 训练分辨率）")
    ap.add_argument("--tgt-res", type=int, default=704, help="渲染分辨率（与主榜同分母）")
    ap.add_argument("--num-input", type=int, default=10)
    ap.add_argument("--ply", action="store_true")
    ap.add_argument("--save-render", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    args.repo = os.path.abspath(args.repo)
    args.ckpt = os.path.abspath(args.ckpt)
    args.data_root = os.path.abspath(args.data_root)
    args.out = os.path.abspath(args.out)
    if not os.path.isfile(os.path.join(args.repo, "src", "model", "stage1.py")):
        log(f"❌ {args.repo} 不像 FineSplat 仓（缺 src/model/stage1.py）")
        return 1
    if not os.path.isfile(args.ckpt):
        log(f"❌ 缺 ckpt: {args.ckpt}")
        return 1

    torch, _ = _torch_imports()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.cases:
        cases = list(args.cases)
    else:
        cases = sorted(
            (os.path.basename(p) for p in
             glob.glob(os.path.join(args.data_root, "case*_nopose_recentered")) if os.path.isdir(p)),
            key=lambda s: int("".join(c for c in s.split("_")[0] if c.isdigit()) or 0))
    if not cases:
        log(f"❌ {args.data_root} 下没有 case*_nopose_recentered")
        return 1

    log("=" * 74)
    log(f"🚀 B006 on FineSplat 兼容仓 | {len(cases)} 例 | label={args.label}")
    log(f"  repo  : {args.repo}")
    log(f"  ckpt  : {os.path.basename(args.ckpt)}")
    log(f"  分辨率: 输入 {args.in_res}² → 渲染 {args.tgt_res}²")
    log(f"  视角  : {args.num_input} 个输入视角**自身**（self）")
    log(f"  输出  : {args.out}")
    log(f"  device: {dev}")

    os.makedirs(args.out, exist_ok=True)
    model, cfg, info = build_model(args.repo, args.ckpt, args.in_res, dev)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  ✅ 模型就绪（params {n_params/1e6:.1f}M，DA3 未构造）")

    from src.utils.ply_io import gaussians_to_ply, save_scene_cameras

    ok, skip, fail, failed = 0, 0, 0, []
    all_metrics = {"label": args.label, "ckpt": os.path.basename(args.ckpt), "repo": args.repo,
                   "in_res": args.in_res, "tgt_res": args.tgt_res, "num_input": args.num_input,
                   "load_info": info, "scenes": []}

    for ci, case in enumerate(cases):
        out_dir = os.path.join(args.out, case)
        mpath = os.path.join(out_dir, f"metrics_{args.label}.json")
        if os.path.isfile(mpath) and not args.force:
            log(f"⏭️  [{case}] 已有结果，跳过（--force 重跑）")
            skip += 1
            continue
        case_dir = os.path.join(args.data_root, f"{case}_nopose_recentered")
        cam_json = os.path.join(case_dir, "cameras_mvp.json")
        if not os.path.isfile(cam_json):
            log(f"  ❌ [{case}] 缺相机 {cam_json}")
            fail += 1; failed.append(case); continue
        os.makedirs(out_dir, exist_ok=True)
        try:
            frames = load_frames(cam_json)
            n_total = len(frames)
            if n_total < args.num_input:
                raise RuntimeError(f"{n_total} 帧 < 需要的 {args.num_input} 帧")
            in_idx = list(range(args.num_input))
            out_idx = list(in_idx)
            if n_total < 41:
                log(f"  ⚠️ [{case}] 仅 {n_total} 帧 < 窗口下界 41 → 窗口被压缩，"
                    f"无真留出，只能验证「模型没坏」")
            raw, gt, out = render_scene(model, cfg, frames, case_dir, in_idx, out_idx,
                                        dev, args.in_res, args.tgt_res)
            per = [psnr(to_np(raw, i), to_np(gt, i)) for i in range(raw.shape[0])]
            entry = {"scene": case, "n_frames": n_total, "input_idx": in_idx,
                     "psnr": round(float(np.mean(per)), 4),
                     "psnr_per_view": [round(v, 4) for v in per], "n_views": raw.shape[0]}
            if args.ply:
                scene_out = os.path.join(out_dir, "gaussians")
                os.makedirs(scene_out, exist_ok=True)
                n_g = gaussians_to_ply(os.path.join(scene_out, "point_cloud.ply"), out["gaussians"])
                save_scene_cameras(os.path.join(scene_out, "cameras.json"), out["cameras"],
                                   np.array(in_idx), np.array(out_idx), args.in_res)
                entry["n_gaussians"] = int(n_g)
                entry["ply"] = os.path.join(scene_out, "point_cloud.ply")
            if args.save_render:
                from PIL import Image
                rd = os.path.join(out_dir, f"render{args.tgt_res}")
                os.makedirs(rd, exist_ok=True)
                for i, fi in enumerate(out_idx):
                    arr = np.clip(to_np(raw, i), 0, 1)
                    Image.fromarray((arr * 255).astype(np.uint8)).save(
                        os.path.join(rd, os.path.basename(frames[fi]["file_path"])))
            entry["window_compressed"] = n_total < 41
            entry["strict_unavailable"] = n_total < 19
            all_metrics["scenes"].append(entry)
            with open(mpath, "w", encoding="utf-8", newline="\n") as f:
                json.dump(entry, f, ensure_ascii=False, indent=2)
            log(f"  ✅ [{ci+1}/{len(cases)}] {case:8s} self PSNR@{args.tgt_res} = {entry['psnr']:.4f} dB"
                + (f" | gauss={entry['n_gaussians']:,}" if args.ply else ""))
            ok += 1
        except Exception as e:
            log(f"  ❌ [{case}] {type(e).__name__}: {e}")
            fail += 1; failed.append(case)

    vals = [s["psnr"] for s in all_metrics["scenes"]]
    if vals:
        log(f"🎉 {len(vals)} 例均值：self PSNR@{args.tgt_res} = {float(np.mean(vals)):.4f} dB"
            f"  (min {min(vals):.4f} / max {max(vals):.4f})")
    log(f"   ✅ 成功 {ok} | ⏭️ 跳过 {skip} | ❌ 失败 {fail}")
    if failed:
        log(f"   失败案例: {' '.join(failed)}")
    log("⚠️ 口径：768 输入 / 704 渲染 / 10 输入视角自身(self) / cameras_mvp.json / 仅 Stage-1 / 白底 / 整图 PSNR 无 mask")
    sm = os.path.join(args.out, f"summary_{args.label}_{args.tgt_res}.json")
    with open(sm, "w", encoding="utf-8", newline="\n") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    log(f"📄 汇总: {sm}")
    return 0 if ok or skip else 2


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""57a_b003_finesplat.py —— 在**官方 FineSplat 仓**上跑 B003（448²/p8/gpp64），**官方仓一行不改**。

═══════════════════════════════════════════════════════════════════
为什么能跑（已实测核过，不是推测）
═══════════════════════════════════════════════════════════════════
B003 是 **2Xplat 训练 ckpt**，但 2Xplat 的 `TwoExpertModel` 外观分支就是从
FineSplat `Stage1Model` 移植的（`dpt_head.py` / `transformer.py` /
`prope_custom.py` / `sh_eval.py` / `camera_utils.py` 两仓**逐字节相同**），
模块名与参数形状完全一致。实测 B003 `ema` 的 229 个键：

    image_tokenizer.1.weight     (256, 768)   = 12 × 8²   → patch_size 8
    gaussian_decoder.1.weight   (1472, 1024)  = 64 × 23   → gpp 64
    _image_offset_version        在位         → depth+image_offset 布局

官方 `Stage1Model._expand_gaussian_head` 的第一道短路
（`image_offset and w.shape == self.gaussian_decoder[1].weight.shape`）
正好命中 → **原样透传，不做 layout 转换**，不会像 2Xplat 那边需要打
`[exp448-loadckpt]` 补丁防「depth 被平均、offset 清零」。

═══════════════════════════════════════════════════════════════════
为什么不能直接 `python -m src.commands.inference_finesplat`
═══════════════════════════════════════════════════════════════════
三条硬差异（都核过官方源码）：

1. **输入分辨率 ≠ 渲染分辨率**。官方 `InferenceDataset` 全流程只有一组
   `data.resize_h/w`，渲染分辨率 = target 图的尺寸。B003 口径要
   **448 输入 → 704 渲染**，官方入口做不到。
2. **stage-2 会被构造**。`load_finesplat()` 无条件 `build_finesplat(base, config)`
   挂 PTv3 refiner；B003 只有 stage-1。
3. **DA3 会被构造**（1320M 参数、约 5 GB），而 `camera_mode=gt_pose_gt_intr`
   下 `predict_cameras` 直接短路、DA3 输出被丢弃 —— 白占显存。

所以本脚本 = **薄壳**：继承官方 `Stage1Model`，只覆盖 `_build_geometry_modules`
把 `pose_regressor` 置 None（与 `finesplat/11_known_camera_two_expert.py` 同款手法），
其余全部走官方实现（归一化 / raymap / 高斯解码 / gsplat 渲染 / PLY 导出）。

═══════════════════════════════════════════════════════════════════
口径（报数必须一起写）
═══════════════════════════════════════════════════════════════════
  输入分辨率 448（= 训练分辨率，不外推）
  渲染分辨率 704（与 hisilicon_bench 四方榜同分母）
  评测视角   10 个输入视角**自身**（self，自一致）—— 不是留出视角
  位姿       cameras_mvp.json（海思端侧）
  Stage      只跑 Stage-1（B003 无 stage-2）
  背景       alpha 合成白底 rgb + (1-alpha)·1.0（gsplat 默认 backgrounds=ones）
  指标       整图 PSNR，clamp 到 [0,1]，无 mask

⚠️ 海思每 case 只有 10 帧 → 窗口必然被压缩、无真留出，只能验证「模型没坏」，
   **不能**判断几何作弊（详见 B003_REPRO_HANDOFF.md §6）。

用法：
  python 57a_b003_finesplat.py --repo /mnt/c/code/FineSplat \\
      --ckpt <B003 ckpt> --data-root <海思数据根> --out <输出根>

  --cases case1 case6      只跑指定 case（缺省自动扫 case*_nopose_recentered）
  --ply                    额外导出 PLY + cameras.json（走官方 ply_io）
  --save-render            落 704 渲染图
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

# ── B003 的模型配置（= finesplat/configs/stage1/exp448_p8_gpp64_2xplat.yaml 的 model 段）──
# 🔴 这里**不是**官方 224/p4/gpp4 的值，改任何一项都会与 B003 权重形状不匹配。
#    两处形状耦合：patch_size=8 → image_tokenizer (256, 768)
#                gaussians_per_patch=64 → gaussian_decoder (1472, 1024)
MODEL_CFG = {
    "dim1": 256, "dim2": 512, "dim3": 1024,
    "num_register_tokens": 4, "head_dim": 64, "inter_multi": 4,
    "qk_norm": True,
    "stage1_nlayer": 2, "stage2_nlayer": 4, "stage3_nlayer": 8,
    # 10 视角：10 // group_size 必须整除（_run_stage2_blocks 的 rearrange "(b g v)"）
    "group_size": 2,
    "patch_size": 8,
    "gaussians_per_patch": 64,
    "in_channels": 12,
    "gaussians": {
        "sh_degree": 1,
        "opacity_degree": 0,
        "near_plane": 0.01,
        "far_plane": 1000000.0,
        # -6.9 而非官方 224 的 -5.5137：gpp=64 → stride=1（1×1 cell）不需 ln4 补偿
        "scale_bias": -6.9,
        "scale_max": -1.2,
        "opacity_bias": 4.0,
        "align_to_pixel": True,
        "max_dist": 500.0,
    },
    "da_model_name": "da3-giant",
    # 必须显式给空串：官方 `if self.mvp_weights_path != ""` 拿到 None 会去 torch.load(None)
    "da_model_weights_path": "",
    "mvp_weights_path": "",
}
DATA_CFG = {"scene_scale": 1.0, "square_crop": True, "resize_h": 448, "resize_w": 448}
INFER_CFG = {
    "if_inference": True,
    # 已知相机：位姿与内参都直用 GT → predict_cameras 短路，DA3 输出被丢弃
    "camera_mode": "gt_pose_gt_intr",
    "pose_optimization": False,   # 不做 EPA，否则与历史数字不可比
    "amp_dtype": "bf16",
    "use_amp": False,             # 评测关 AMP，避免数值差异
    "epa_steps": 200,
}
# B003 权重里必然出现、但推理模式不构造的模块（Stage1Model 仅在非推理模式建
# loss_computer，见 stage1.py:794-796）。出现它不是结构错配。
BENIGN_UNEXPECTED = {"loss_computer"}


def log(*a):
    print(*a, flush=True)


def psnr(a, b) -> float:
    """a/b: (H,W,3) float。clamp 到 [0,1] 后整图 PSNR —— 与 72/44 号同口径。"""
    a = np.clip(a, 0.0, 1.0)
    b = np.clip(b, 0.0, 1.0)
    mse = float(((a - b) ** 2).mean())
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def _make_class():
    """动态生成 KnownCameraStage1 —— 覆盖 `_build_geometry_modules` 把 DA3 置 None。

    官方 `Stage1Model.__init__` 里 `GeometryBackbone(pose_regressor=self.pose_regressor, ...)`
    接受 None；`camera_mode=gt_pose_gt_intr` 时 `predict_cameras` 第一分支就 return，
    不会碰 pose_regressor。B003 的 ema 里也**根本没有** pose_regressor 键
    （它是已知相机薄壳训出来的），所以不构造 DA3 与权重完全自洽。
    """
    from src.model.stage1 import Stage1Model

    class KnownCameraStage1(Stage1Model):
        def _build_geometry_modules(self):
            self.pose_regressor = None      # 不注册为 nn.Module → 不进 state_dict

    return KnownCameraStage1


def build_model(repo: str, ckpt_path: str, in_res: int, dev):
    """用官方 Stage1Model 建模 + 灌 B003 的 ema。返回 (model, cfg, info)。"""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)          # 官方部分 import 依赖 cwd = 仓根

    from easydict import EasyDict
    cfg = EasyDict({
        "model": json.loads(json.dumps(MODEL_CFG)),     # 深拷贝，避免跨 case 污染
        "data": dict(DATA_CFG, resize_h=in_res, resize_w=in_res),
        "inference": dict(INFER_CFG),
    })

    ModelClass = _make_class()
    model = ModelClass(cfg)
    model = model.to(dev)
    model.eval()
    assert model.pose_regressor is None, "薄壳未生效：DA3 仍会被构造"
    assert model.patch_size == 8 and model.gaussians_per_patch == 64, \
        f"patch/gpp 不符：{model.patch_size}/{model.gaussians_per_patch}"
    assert model.gaussian_stride == 1, f"stride 应为 1（gpp64/p8），实得 {model.gaussian_stride}"

    # 🔴 不用官方 load_ckpt：它写死 weights_only=True，而 B003 ckpt 带 optimizer /
    #    lr_scheduler 状态，5 GB 全量反序列化进内存。这里 mmap + 只取 ema。
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    sd = ck.get("ema", ck.get("model", ck))
    if not isinstance(sd, dict):
        raise RuntimeError(f"{ckpt_path} 里没有 ema/model 字典")
    if "_image_offset_version" not in sd:
        raise RuntimeError(
            "ckpt 缺 _image_offset_version —— 官方 _expand_gaussian_head 会把它当"
            "pixel-aligned 布局做转换，depth 被平均、offset 清零（权重静默损坏）")

    missing, unexpected = model.load_state_dict(sd, strict=False)

    # unexpected：ckpt 有、模型没有。推理模式不构造 loss_computer，属设计使然；
    # 其余任何模块被丢弃都是结构错配（形如 42 层 ckpt 配 14 层模型）→ 硬拦。
    by_mod = {}
    for k in unexpected:
        by_mod.setdefault(k.split(".", 1)[0], []).append(k)
    bad = {m: ks for m, ks in by_mod.items() if m not in BENIGN_UNEXPECTED}
    if bad:
        for m, ks in sorted(bad.items(), key=lambda x: -len(x[1]))[:12]:
            log(f"    ❌ {m:24s} 弃 {len(ks):4d} 键  例: {ks[0]}")
        raise RuntimeError(
            f"unexpected={sum(len(v) for v in bad.values())}：ckpt 与模型结构不匹配"
            f"（模块 {sorted(bad)}）。确认要丢弃才设 B003_ALLOW_UNEXPECTED=1")
    if by_mod:
        n_benign = sum(len(v) for m, v in by_mod.items() if m in BENIGN_UNEXPECTED)
        log(f"    ℹ️ 忽略 {n_benign} 个 loss_computer 键（推理模式不构造，非结构错配）")

    # missing：模型有、ckpt 没有 → 该模块会用**随机初始化**，必须可见。
    miss_by_mod = {}
    for k in missing:
        miss_by_mod.setdefault(k.split(".", 1)[0], []).append(k)
    if miss_by_mod:
        log(f"    ⚠️ {len(missing)} 个键缺失，涉及 {len(miss_by_mod)} 个模块"
            f"（这些模块会用随机初始化！）：")
        for m, ks in sorted(miss_by_mod.items(), key=lambda x: -len(x[1]))[:12]:
            log(f"       {m:24s} 缺 {len(ks):4d} 键  例: {ks[0]}")
        if os.environ.get("B003_STRICT_MISSING", "0") == "1":
            raise RuntimeError(f"B003_STRICT_MISSING=1 且缺 {len(missing)} 键")
    # 关键三件套缺一不可（缺了模型基本不可用）
    crit = [k for k in missing
            if k.startswith(("image_tokenizer.", "gaussian_decoder.", "stage1."))]
    if crit:
        raise RuntimeError(f"关键权重缺失 {len(crit)} 个（前 5）：{crit[:5]}")

    log(f"    load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
    info = {"missing": len(missing), "unexpected": len(unexpected),
            "missing_by_mod": {m: len(v) for m, v in miss_by_mod.items()}}
    return model, cfg, info


def load_frames(cam_json: str) -> list:
    with open(cam_json, encoding="utf-8") as f:
        d = json.load(f)
    frames = d.get("frames", d if isinstance(d, list) else [])
    if not frames:
        raise RuntimeError(f"{cam_json} 里没有 frames")
    return frames


def render_scene(model, cfg, frames, scene_dir, in_idx, out_idx, dev,
                 in_res: int, tgt_res: int):
    """输入 in_res² → 渲染 tgt_res²。归一化/预处理/渲染全部走官方实现。

    🔴 输入分辨率与渲染分辨率是两回事（2Xplat/FineSplat 同理）：
      · 输入分辨率决定 token 数与**高斯数**（`h_patches = h // patch_size`）
      · 渲染分辨率只由 `target_data_dict["image"].shape` 决定，光栅化对任意分辨率成立
    官方 `InferenceDataset` 只有一组 resize，做不到这个分离 —— 所以才需要本脚本。
    """
    from src.utils.dataset_utils import (
        _load_frame_image_and_intrinsics,
        _normalize_poses_to_input_frame,
        _w2c_stack_to_c2w,
    )

    crop = bool(cfg.data.get("square_crop", True))

    def load(idx, res):
        imgs, intr = [], []
        for i in idx:
            t, k = _load_frame_image_and_intrinsics(
                frames[i], scene_dir, res, res, crop, "lanczos")
            imgs.append(t)
            intr.append(k)
        return (torch.stack(imgs),
                torch.from_numpy(np.array(intr, dtype=np.float32)),
                _w2c_stack_to_c2w([frames[i] for i in idx]))

    im_in, kk_in, c2w_in = load(in_idx, in_res)
    im_out, kk_out, c2w_out = load(out_idx, tgt_res)

    # 归一化用官方函数（与 72 号 render_scene 里手写的 w2a+scale 数学等价）：
    #   avg_frame = _build_avg_camera_frame(input)；两侧左乘 inv；平移再乘
    #   1/(scene_scale × max|input 平移|)
    c2w_in, c2w_out = _normalize_poses_to_input_frame(
        c2w_in, c2w_out, float(cfg.data.get("scene_scale", 1.0)))

    inp = {"image": im_in[None].to(dev), "fxfycxcy": kk_in[None].to(dev),
           "c2w": c2w_in[None].to(dev)}
    tgt = {"image": im_out[None].to(dev), "fxfycxcy": kk_out[None].to(dev),
           "c2w": c2w_out[None].to(dev)}

    with torch.no_grad():
        out = model(inp, tgt)
    raw = out["render"][0].detach().float()          # (T,3,H,W)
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
    return np.transpose(x, (1, 2, 0))        # (3,H,W) → (H,W,3)


def main() -> int:
    ap = argparse.ArgumentParser(description="B003 on 官方 FineSplat（仓不改）")
    ap.add_argument("--repo", required=True, help="官方 FineSplat 仓根")
    ap.add_argument("--ckpt", required=True, help="B003 ckpt（ckpt_0000000000080000.pt）")
    ap.add_argument("--data-root", required=True, help="海思数据根")
    ap.add_argument("--out", required=True, help="输出根")
    ap.add_argument("--cases", nargs="*", default=[], help="只跑这些 case（缺省自动扫）")
    ap.add_argument("--label", default="b003", help="标签，进文件名")
    ap.add_argument("--in-res", type=int, default=448, help="输入分辨率（= 训练分辨率）")
    ap.add_argument("--tgt-res", type=int, default=704,
                    help="渲染分辨率（🔴 默认 704，与四方榜同分母；改 448 就不同分母）")
    ap.add_argument("--num-input", type=int, default=10)
    ap.add_argument("--ply", action="store_true", help="导出 PLY + cameras.json")
    ap.add_argument("--save-render", action="store_true", help="落 704 渲染图")
    ap.add_argument("--force", action="store_true", help="重跑已有结果")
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

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.cases:
        cases = list(args.cases)
    else:
        cases = sorted(
            (os.path.basename(p) for p in
             glob.glob(os.path.join(args.data_root, "case*_nopose_recentered"))
             if os.path.isdir(p)),
            key=lambda s: int("".join(c for c in s.split("_")[0] if c.isdigit()) or 0))
    if not cases:
        log(f"❌ {args.data_root} 下没有 case*_nopose_recentered")
        return 1

    log("=" * 74)
    log(f"🚀 B003 on 官方 FineSplat | {len(cases)} 例 | label={args.label}")
    log(f"  repo  : {args.repo}")
    log(f"  ckpt  : {os.path.basename(args.ckpt)}")
    log(f"  分辨率: 输入 {args.in_res}² → 渲染 {args.tgt_res}²")
    log(f"  视角  : {args.num_input} 个输入视角**自身**（self）")
    log(f"  位姿  : cameras_mvp.json（海思端侧）")
    log(f"  输出  : {args.out}")
    log(f"  device: {dev}")
    log("")

    os.makedirs(args.out, exist_ok=True)
    log("  🔧 建模型 + 灌 EMA …")
    model, cfg, info = build_model(args.repo, args.ckpt, args.in_res, dev)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  ✅ 模型就绪（params {n_params/1e6:.1f}M，DA3 未构造）")
    log("")

    from src.utils.ply_io import gaussians_to_ply, save_scene_cameras

    ok, skip, fail, failed = 0, 0, 0, []
    all_metrics = {"label": args.label, "ckpt": os.path.basename(args.ckpt),
                   "repo": args.repo, "in_res": args.in_res,
                   "tgt_res": args.tgt_res, "num_input": args.num_input,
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
            fail += 1
            failed.append(case)
            continue
        os.makedirs(out_dir, exist_ok=True)
        try:
            frames = load_frames(cam_json)
            n_total = len(frames)
            if n_total < args.num_input:
                raise RuntimeError(f"{n_total} 帧 < 需要的 {args.num_input} 帧")
            # 🔴 海思每 case 恰好 10 帧且无真留出：直接取前 num_input 帧、
            #    target ≡ input（self）。72 号在 10 帧场景上取到的 input_idx
            #    实测也是 [0..9]，两者一致；这里不用随机窗口，保证可复现。
            in_idx = list(range(args.num_input))
            out_idx = list(in_idx)
            if n_total < 41:
                log(f"  ⚠️ [{case}] 仅 {n_total} 帧 < 窗口下界 41 → 窗口被压缩，"
                    f"与训练分布 (40,75) 不可比；无真留出，只能验证「模型没坏」")

            raw, gt, out = render_scene(model, cfg, frames, case_dir,
                                        in_idx, out_idx, dev,
                                        args.in_res, args.tgt_res)
            per = [psnr(to_np(raw, i), to_np(gt, i)) for i in range(raw.shape[0])]
            entry = {"scene": case, "n_frames": n_total, "input_idx": in_idx,
                     "psnr": round(float(np.mean(per)), 4),
                     "psnr_per_view": [round(v, 4) for v in per],
                     "n_views": raw.shape[0]}

            if args.ply:
                scene_out = os.path.join(out_dir, "gaussians")
                os.makedirs(scene_out, exist_ok=True)
                n_g = gaussians_to_ply(os.path.join(scene_out, "point_cloud.ply"),
                                       out["gaussians"])
                save_scene_cameras(
                    os.path.join(scene_out, "cameras.json"), out["cameras"],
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
                        os.path.join(rd,
                                     os.path.basename(frames[fi]["file_path"])))

            entry["window_compressed"] = n_total < 41
            entry["strict_unavailable"] = n_total < 19
            all_metrics["scenes"].append(entry)
            with open(mpath, "w", encoding="utf-8", newline="\n") as f:
                json.dump(entry, f, ensure_ascii=False, indent=2)
            log(f"  ✅ [{ci+1}/{len(cases)}] {case:8s} self PSNR@{args.tgt_res} = "
                f"{entry['psnr']:.4f} dB"
                + (f" | gauss={entry['n_gaussians']:,}" if args.ply else ""))
            ok += 1
        except Exception as e:
            log(f"  ❌ [{case}] {type(e).__name__}: {e}")
            fail += 1
            failed.append(case)

    log("")
    log("=" * 74)
    vals = [s["psnr"] for s in all_metrics["scenes"]]
    if vals:
        log(f"🎉 {len(vals)} 例均值：self PSNR@{args.tgt_res} = "
            f"{float(np.mean(vals)):.4f} dB")
        log(f"   min {min(vals):.4f}  max {max(vals):.4f}")
    log(f"   ✅ 成功 {ok} | ⏭️ 跳过 {skip} | ❌ 失败 {fail}")
    if failed:
        log(f"   失败案例: {' '.join(failed)}")
    log("")
    log("⚠️ 口径（报数必须一起写）：")
    log(f"   输入 {args.in_res}² / 渲染 {args.tgt_res}² / {args.num_input} 输入视角自身（self）")
    log("   cameras_mvp.json 位姿 / 仅 Stage-1 / 白底合成 / 整图 PSNR 无 mask")
    log("   海思 10 帧无真留出 → 只能验证「模型没坏」，不能判断几何作弊")

    sm = os.path.join(args.out, f"summary_{args.label}_{args.tgt_res}.json")
    with open(sm, "w", encoding="utf-8", newline="\n") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    log(f"📄 汇总: {sm}")
    return 0 if ok or skip else 2


if __name__ == "__main__":
    import torch  # noqa: E402  （build_model/render_scene 内部按需用，此处提前确保可用）
    sys.exit(main())

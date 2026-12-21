#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""96 号：把 B005（TwoExpert 已知相机薄壳）的外观分支导成单个 ONNX，供 Kirin 9050 `omg` 编译。

## 导出范围（端侧只需要这一段）

    image[1,V,3,H,W]∈[0,1], fxfycxcy[1,V,4], c2w[1,V,4,4]
      → Plücker raymap（复刻 `model.py::_build_raymap_input`）
      → `appearance_expert.predict_gaussians`（tokenizer / stage1-3 / DPT / 高斯头 / 深度+偏移解射线）
      → xyz, feature(SH), scale, rotation, opacity   —— 与训练侧 `GaussianField` 同布局、未做激活

不导出：DA3 几何分支（手机用 AR 位姿）、训练损失、gsplat 渲染（手机走 GLES 渲染器）。

## 用法（WSL `finesplat` env，可 GPU trace）

    python 96_export_b005_onnx.py --res 256 --out ~/b005_onnx        # 小分辨率先打通链路
    python 96_export_b005_onnx.py --res 768 --out ~/b005_onnx        # 训练分辨率

合成相机只用于导出与数值自检（10 视角环绕、与数据集同一套归一化），
真实相机由 App 在运行时传入。`--res` 必须能被 32 整除（patch 8 × 两级 2×2 merge）。
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg: str) -> None:
    print(f"[96] {msg}", flush=True)


def register_known_camera(repo: str) -> str:
    """与 70 号 `build_model` 同款：把 11 号薄壳注册成可 import 的类名。"""
    reg_path = os.path.join(SCRIPT_DIR, "12_register_known_camera_model.py")
    spec = importlib.util.spec_from_file_location("_b005_reg", reg_path)
    reg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reg)
    return reg.register(repo, verbose=False)


def patch_dpt_pos_embed_float32() -> None:
    """`make_sincos_pos_embed` 用 torch.double 生成 omega，再与 float 的 pos 做 einsum。
    PyTorch 会自动提升类型，ONNX 不允许 Einsum 混合 float/double；输出本来就 `.float()`，
    这里直接改成 float32 计算（数值差异在 1e-6 量级，由 ORT 对拍把关）。"""
    import src.model.dpt_head as dh

    def make_sincos_pos_embed(embed_dim, pos, omega_0=100):
        assert embed_dim % 2 == 0
        omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=pos.device)
        omega /= embed_dim / 2.0
        omega = 1.0 / omega_0 ** omega
        out = torch.einsum("m,d->md", pos.reshape(-1).float(), omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    dh.make_sincos_pos_embed = make_sincos_pos_embed


def build_model(repo: str, cfg_path: str, ckpt_path: str, res: int, dev: str) -> nn.Module:
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)  # 模型内部有相对路径依赖（与 70 号一致）
    from omegaconf import OmegaConf
    from easydict import EasyDict

    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    cfg["inference"] = {
        "if_inference": True, "camera_mode": "gt_pose_gt_intr",
        "pose_optimization": False, "amp_dtype": "bf16", "use_amp": False,
    }
    cfg["model"]["class_name"] = register_known_camera(repo)
    cfg["data"]["resize_h"] = res
    cfg["data"]["resize_w"] = res
    cfg = EasyDict(cfg)

    mod_path, cls_name = cfg.model.class_name.rsplit(".", 1)
    model = importlib.import_module(mod_path).__dict__[cls_name](cfg)
    patch_dpt_pos_embed_float32()
    model = model.to(dev)
    # 官方 train() 重写后没有 return self，而 eval() 返回的是 train(False) 的返回值 → 不能写 model = model.eval()
    model.eval()

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # 推理模式不构造 loss_computer，ckpt 里的 loss_computer.* 必然 unexpected（与 70 号一致）
    # attention2/3.coeffs_* 是 persistent=False 的 RoPE 系数，按网格现算，ckpt 里的旧值同样良性
    bad_unexp = [k for k in unexpected
                 if "loss_computer" not in k and not k.startswith(("attention2.coeffs_", "attention3.coeffs_"))]
    if missing or bad_unexp:
        raise RuntimeError(f"权重不匹配: missing={len(missing)} unexpected(非loss)={len(bad_unexp)} "
                           f"例: {missing[:3]} {bad_unexp[:3]}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"模型构造+权重加载 OK: params={n_params/1e6:.1f}M, ckpt step={ck.get('step', '?')}")
    return model


def synthetic_cameras(views: int, res: int, dev: str) -> tuple[torch.Tensor, torch.Tensor]:
    """10 视角环绕目标、朝向原点；再走数据集同一套 `_normalize_poses_to_input_frame`。
    数值本身无意义，只需形状/坐标系与训练一致，供导出 trace 与 ORT 对拍。"""
    from src.utils.dataset_utils import _normalize_poses_to_input_frame
    c2ws = []
    for i in range(views):
        a = 2 * math.pi * i / views
        eye = torch.tensor([math.cos(a), 0.15 * math.sin(2 * a), math.sin(a)]) * 2.0
        fwd = torch.tensor([0.0, 0.0, 0.0]) - eye
        fwd = fwd / fwd.norm()
        right = torch.cross(fwd, torch.tensor([0.0, 1.0, 0.0]))
        right = right / right.norm()
        up = torch.cross(right, fwd)
        # OpenCV 相机：z 向前、x 向右、y 向下
        R = torch.stack([right, -up, fwd], dim=1)
        T = torch.eye(4)
        T[:3, :3], T[:3, 3] = R, eye
        c2ws.append(T)
    c2w = torch.stack(c2ws)[None]  # 该函数内部在 CPU 上构造平均相机系，先归一化再上设备
    c2w_n, _ = _normalize_poses_to_input_frame(c2w[0].clone(), c2w[0].clone(), 1.0)  # 该函数要 [V,4,4]
    c2w = c2w_n[None].to(dev).contiguous()
    fx = fy = res * 1.2
    fxfycxcy = torch.tensor([[fx, fy, res / 2, res / 2]], dtype=torch.float32, device=dev)
    fxfycxcy = fxfycxcy[:, None].expand(1, views, 4).contiguous()
    return fxfycxcy, c2w


class OnnxAppearance(nn.Module):
    """可导出的外观分支壳：输入原图+相机，输出 GaussianField 五元组（未激活）。"""

    def __init__(self, model: nn.Module, repo: str):
        super().__init__()
        # 必须持有整个 model：AppearanceExpert 是普通对象，参数注册在 TwoExpertModel 上，
        # 否则导出模块的 parameters() 为空，tracer 会把带 grad 的权重当常量报错
        self.model = model
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from src.utils.camera_utils import compute_plucmap, fxfycxcy_to_K, invert_SE3
        self._plucmap, self._to_K, self._inv = compute_plucmap, fxfycxcy_to_K, invert_SE3

    def forward(self, image: torch.Tensor, fxfycxcy: torch.Tensor, c2w: torch.Tensor):
        h, w = image.shape[-2:]
        ray_o, ray_d = self._plucmap(fxfycxcy, c2w, h, w)
        o_cross_d = torch.cross(ray_o, ray_d, dim=2)
        raymap = torch.cat([ray_o, ray_d, o_cross_d, image * 2.0 - 1.0], dim=2)
        Ks = self._to_K(fxfycxcy)
        i_w2c = self._inv(c2w)
        g = self.model.appearance_expert.predict_gaussians(raymap, i_w2c, Ks, fxfycxcy, c2w, None)
        return g.xyz, g.feature, g.scale, g.rotation, g.opacity


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "C:/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-ort", action="store_true", help="跳过 onnxruntime 对拍")
    args = ap.parse_args()
    if args.res % 32 != 0:
        sys.exit(f"❌ --res 必须能被 32 整除，收到 {args.res}")
    os.makedirs(args.out, exist_ok=True)
    dev = args.device

    model = build_model(args.repo, args.cfg, args.ckpt, args.res, dev)
    wrapper = OnnxAppearance(model, args.repo)
    wrapper.eval()  # 同上：官方 train() 不返回 self，不能写 wrapper = wrapper.eval()

    fxfycxcy, c2w = synthetic_cameras(args.views, args.res, dev)
    torch.manual_seed(0)
    image = torch.rand(1, args.views, 3, args.res, args.res, device=dev)
    log(f"输入: image={tuple(image.shape)} fxfycxcy={tuple(fxfycxcy.shape)} c2w={tuple(c2w.shape)} dev={dev}")

    t0 = time.time()
    with torch.no_grad():
        ref = wrapper(image, fxfycxcy, c2w)
    log(f"torch 前向 {time.time()-t0:.1f}s: " + ", ".join(f"{n}{tuple(t.shape)}" for n, t in zip(
        ["xyz", "feature", "scale", "rotation", "opacity"], ref)))
    for n, t in zip(["xyz", "feature", "scale", "rotation", "opacity"], ref):
        if not torch.isfinite(t).all():
            sys.exit(f"❌ {n} 含 NaN/Inf")
        log(f"  {n}: mean={t.float().mean():.4f} std={t.float().std():.4f} min={t.float().min():.4f} max={t.float().max():.4f}")

    onnx_path = os.path.join(args.out, f"b005_appearance_v{args.views}_r{args.res}.onnx")
    log(f"导出 ONNX → {onnx_path} (opset {args.opset})")
    # TorchScript tracer 会把带 grad 的参数衍生张量当常量插入而报错，导出前统一关掉梯度
    for p in wrapper.parameters():
        p.requires_grad_(False)
    t0 = time.time()
    torch.onnx.export(
        wrapper, (image, fxfycxcy, c2w), onnx_path,
        input_names=["image", "fxfycxcy", "c2w"],
        output_names=["xyz", "feature", "scale", "rotation", "opacity"],
        opset_version=args.opset, dynamo=False, do_constant_folding=True,
    )
    log(f"ONNX 导出完成 {time.time()-t0:.1f}s, {os.path.getsize(onnx_path)/2**20:.1f} MiB")

    if not args.no_ort:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        feeds = {k: v.cpu().numpy() for k, v in zip(["image", "fxfycxcy", "c2w"], [image, fxfycxcy, c2w])}
        outs = sess.run(None, feeds)
        worst = 1.0
        for n, r, o in zip(["xyz", "feature", "scale", "rotation", "opacity"], ref, outs):
            r = r.float().cpu().numpy()
            cos = float((r.ravel() @ o.ravel()) / (np.linalg.norm(r) * np.linalg.norm(o) + 1e-12))
            mae = float(np.abs(r - o).mean())
            worst = min(worst, cos)
            log(f"  ORT {n}: cos={cos:.6f} mae={mae:.3e}")
        if worst < 0.999:
            sys.exit(f"❌ ORT 对拍不一致 (min cos={worst:.6f})")
        log("✅ ORT 对拍通过")

    meta = {
        "res": args.res, "views": args.views, "opset": args.opset,
        "cfg": os.path.basename(args.cfg), "ckpt": os.path.basename(args.ckpt),
        "scale_bias": float(model.appearance_expert.scale_bias),
        "opacity_bias": float(model.appearance_expert.opacity_bias),
        "gaussians_per_patch": int(model.gaussians_per_patch),
        "n_gaussians": int(ref[0].shape[1]),
        "onnx": os.path.basename(onnx_path),
    }
    with open(os.path.join(args.out, "export_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    log(f"🎉 Done. {meta}")


if __name__ == "__main__":
    main()

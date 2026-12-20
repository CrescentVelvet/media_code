#!/usr/bin/env python3
"""01i_check_gpp_conversion.py — 续训起点门：gpp16 起点权重 → 模型加载核验。

方案 ABLATION_768_P8_GPP16.md §2.2 / §2.4 #2（2026-12-19 审查后改写）。
背景：2Xplat 打了 exp448-loadckpt 补丁后**没有任何路径会做 64→16 转换**（构造期的调用被删，
`load_ckpt` 只做 `load_state_dict`），shape 不匹配会直接 RuntimeError。所以 E8 的起点必须先经
`10b_migrate_gpp64_to_gpp16.py` 离线转成 368 行头，本脚本核的就是这份**转换后**的起点：
  ① 起点文件带 `_image_offset_version`、头行数 == gpp_new × 23（已是 gpp16 布局）
  ② 用运行 yaml 真构造模型：构造期加载**不得**出现 `[exp448-loadckpt] head ... != 模型` 的形状不符打印；
     `load_ckpt` 返回 0；模型里的高斯头与起点文件逐位相同
  ③ model 全部参数有限；resize_h/w、res_dict 与 patch 整除关系正确；opacity_bias 与续训谱系一致
另打印 step-0 的 α 量级（sigmoid(0.2821·(dc_pred+bias))），供与 E3 C80K 对照。

用法（2Xplat 仓根、训练 env 的 python，CPU 即可）：
  python 01i_check_gpp_conversion.py --repo <2Xplat 仓根> --config <运行 yaml> \
      --expect-opacity-bias 4.0 [--out <json>]
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import io
import json
import math
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description="续训起点（已转 gpp16）加载核验")
    ap.add_argument("--repo", required=True, help="2Xplat 仓根（已打全部补丁）")
    ap.add_argument("--config", required=True, help="运行 yaml（mvp_weights_path 指向转换后的起点）")
    ap.add_argument("--expect-opacity-bias", default="", help="硬断言 opacity_bias（E8 传 4.0）")
    ap.add_argument("--out", default="", help="结果 json 落点（可空）")
    a = ap.parse_args()

    repo = os.path.abspath(a.repo)
    os.chdir(repo)  # VGG19 .mat 按 `pretrained_weights/...` 相对路径读
    if repo not in sys.path:
        sys.path.insert(0, repo)

    import torch
    from omegaconf import OmegaConf
    reg = _load_module("_e8_reg", os.path.join(_THIS_DIR, "12_register_known_camera_model.py"))
    reg.register(repo, verbose=True)

    cfg = OmegaConf.load(a.config)
    gpp_new = int(cfg.model.gaussians_per_patch)
    side_new = int(round(gpp_new ** 0.5))
    patch = int(cfg.model.patch_size)
    dim3 = int(cfg.model.dim3)
    sh = int(cfg.model.gaussians.sh_degree)
    opd = int(cfg.model.gaussians.opacity_degree)
    per_g = 1 + 2 + 3 * (sh + 1) ** 2 + 3 + 4 + (opd + 1) ** 2
    want_rows = gpp_new * per_g
    init_path = str(cfg.model.mvp_weights_path)
    bias = float(cfg.model.gaussians.opacity_bias)
    print(f"🚀 [01i] gpp_new={gpp_new} side={side_new} patch={patch} per_gaussian={per_g} "
          f"→ 期望头 ({want_rows}, {dim3})；opacity_bias={bias}；起点={init_path}")
    fails: list[str] = []

    # ── ① 起点文件本身：必须是已转换的 gpp16 布局 ──
    ck = torch.load(init_path, map_location="cpu", weights_only=True)
    ema = ck["ema"] if "ema" in ck else ck.get("model")
    if not isinstance(ema, dict):
        raise SystemExit(f"❌ {init_path} 既无 'ema' 也无 'model' 键")
    w_init = ema.get("gaussian_decoder.1.weight")
    if w_init is None:
        raise SystemExit("❌ 起点缺 gaussian_decoder.1.weight")
    print(f"  起点头: {tuple(w_init.shape)}  _image_offset_version={'_image_offset_version' in ema}  "
          f"_migration={ck.get('_migration', {})}")
    if "_image_offset_version" not in ema:
        fails.append("起点缺 _image_offset_version —— 不是 depth+image_offset 布局")
    if tuple(w_init.shape) != (want_rows, dim3):
        fails.append(f"起点头 {tuple(w_init.shape)} != ({want_rows}, {dim3}) —— 没经过 10b 转换？"
                     "直接拿 E3 的 1472 行头会在构造期 RuntimeError")

    # ── ② 真构造 + load_ckpt（必须同形状、无形状不符打印）──
    mod_name, cls_name = str(cfg.model.class_name).rsplit(".", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    buf = io.StringIO()
    rc = None
    model = None
    with contextlib.redirect_stdout(buf):
        try:
            model = cls(cfg)
            rc = model.load_ckpt(init_path)
        except Exception as e:  # 让失败原因进入报告，而不是只剩 traceback
            fails.append(f"构造 / load_ckpt 抛异常：{type(e).__name__}: {str(e)[:300]}")
    log = buf.getvalue()
    for line in log.splitlines():
        if any(s in line for s in ("exp448-loadckpt", "Loaded MVP appearance weights", "Loaded 2Xplat")):
            print("  | " + line.strip())
    if "[exp448-loadckpt] head" in log:
        fails.append("构造期出现形状不符打印 —— 起点未经 10b 转换")
    dc_scale = float("nan")
    if model is not None:
        if rc != 0:
            fails.append(f"load_ckpt 返回 {rc}（应为 0）")
        w_model = model.gaussian_decoder[1].weight.detach()
        print(f"  模型头: {tuple(w_model.shape)}")
        if tuple(w_model.shape) != (want_rows, dim3):
            fails.append(f"模型头 {tuple(w_model.shape)} != ({want_rows}, {dim3})")
        elif not torch.equal(w_model, w_init.to(w_model.dtype)):
            fails.append("模型里的高斯头与起点文件不逐位相同（加载被别的东西改了？）")
        if int(model.gaussian_side) != side_new or int(model.gaussian_stride) != patch // side_new:
            fails.append(f"gaussian_side/stride 异常：{model.gaussian_side}/{model.gaussian_stride}")
        n_bad = 0
        for k, v in model.state_dict().items():
            if hasattr(v, "dtype") and v.dtype.is_floating_point and not torch.isfinite(v).all():
                n_bad += 1
                if n_bad <= 3:
                    print(f"  ❌ 非有限: {k}")
        if n_bad:
            fails.append(f"模型有 {n_bad} 个张量含 NaN/Inf")
        # 头输出行布局 (ph, pw, d)：[depth, off_x, off_y, color…, scale(3), rot(4), opacity]，opacity 是最后一行。
        # dc_pred = dc_w · LN(f)，LN 后每 token 范数 ≈ sqrt(dim3)，只能给量级；精确 α 分布看 19/52 号诊断。
        dc_scale = float(w_model.float().reshape(side_new, side_new, per_g, dim3)[..., per_g - 1, :]
                         .norm(dim=-1).mean()) * math.sqrt(dim3)
    if int(cfg.data.resize_h) % patch or int(cfg.data.resize_w) % patch:
        fails.append("resize_h/w 不能被 patch_size 整除")
    rd = cfg.training.res_dict[0]
    if [int(rd[0]), int(rd[1])] != [int(cfg.data.resize_h), int(cfg.data.resize_w)]:
        fails.append(f"res_dict[0]={list(rd)} 与 resize_h/w 不一致（PRoPE 网格会错）")
    if a.expect_opacity_bias and abs(bias - float(a.expect_opacity_bias)) > 1e-6:
        fails.append(f"opacity_bias={bias}，期望 {a.expect_opacity_bias}（续训谱系须与 E3 一致）")
    sig = lambda x: 1 / (1 + math.exp(-0.2820948 * x))
    if not math.isnan(dc_scale):
        print(f"  step-0 α 量级：dc=0 → {sig(bias):.3f}；|dc_pred|≈{dc_scale:.2f} 时 "
              f"∈ [{sig(-dc_scale + bias):.3f}, {sig(dc_scale + bias):.3f}]")

    result = {"init_ckpt": init_path, "init_rows": list(w_init.shape), "gpp_new": gpp_new,
              "opacity_bias": bias, "scale_bias": float(cfg.model.gaussians.scale_bias),
              "alpha_dc0": sig(bias), "fails": fails}
    print("\n" + ("✅ 01i 通过" if not fails else "❌ 01i 未过："))
    for f in fails:
        print("  ❌ " + f)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())

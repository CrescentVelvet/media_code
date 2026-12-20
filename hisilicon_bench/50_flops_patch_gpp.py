#!/usr/bin/env python3
"""50_flops_patch_gpp.py — 实测 patch/gpp 组合的 FLOPs 与参数量。

## 为什么必须实测，不能推算

用户的直觉「patch=8 计算量更小」**只对了一半**：

- patch 4→8 让 token 数降到 **1/4**（`(448/4)²=12544` → `(448/8)²=3136`），
  主干 transformer 的注意力/FFN 确实按 token² 或 token 线性下降
- 但 gpp 4→64 让**高斯数不变**（12544×4 = 3136×64 = 50,176/视角），
  `gaussian_decoder` 的输出维度从 92 涨到 1472（=64×23），**这一层是线性涨 16 倍**

所以净效果取决于「主干省下的」与「高斯头多花的」谁大 —— **只能实测**。

## 口径（三条，缺一不可比）

1. **同一架构内对比**（2Xplat），只改 `patch_size`/`gaussians_per_patch`。
   ⚠️ B001 是 FineSplat 架构、B003 是 2Xplat 架构，**跨架构比 FLOPs 不干净**，
   所以这里不拿 B001 的权重，而是构造 4 组配置在同一 2Xplat 代码上测。
2. **FLOPs 口径 = MACs×2**（乘加算一次 op 记 2 FLOPs）。
   `torch.utils.flop_counter.FlopCounterMode` 报的是 **FLOPs（已含 ×2）**，直接用它的值。
3. **只算前向、batch=1、10 视角**；不含反向（训练约为前向 3 倍）、
   不含光栅化（gsplat 渲染成本另算，与 patch 无关但与高斯数强相关）。

## 四组配置

| 标签 | patch | gpp | patch 网格 | 每视角高斯 | 对应 |
|---|---|---|---|---|---|
| p4g4_448 | 4 | 4 | 112² = 12,544 | 50,176 | B001 配方 |
| p8g64_448 | 8 | 64 | 56² = 3,136 | 200,704 | **B003 配方** |
| p4g4_224 | 4 | 4 | 56² = 3,136 | 12,544 | 官方原版配方 |
| p8g16_448 | 8 | 16 | 56² = 3,136 | 50,176 | 补一组「同高斯数」对照 |

`p8g16_448` 是关键对照：**高斯数与 B001 相同（50,176）但 token 数是 1/4**，
用它才能分离「token 减少」与「高斯数增加」各自的贡献。

用法（WSL finesplat env）：
  python 50_flops_patch_gpp.py --repo /mnt/c/code/2Xplat \
      --config finesplat/configs/stage1/exp448_p8_gpp64_2xplat.yaml --out <json>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MC_DIR = os.path.dirname(SCRIPT_DIR)

# (标签, in_res, patch, gpp, scale_bias, 说明[, yaml 文件名])
# scale_bias 必须跟着 gpp 变（yaml 注释：gpp=4 配 2×2 cell 需 ln4 补偿 → -5.5137；
# gpp=64 配 1×1 cell 用 -6.9）。但**它只影响数值不影响 FLOPs**，这里按配方填。
# 🔴 第 7 项是可选的 yaml 文件名：默认用 `--config`（基线 2/4/8 层），
#    **B004 是 depth3x（6/12/24 层）必须换 yaml**，否则 FLOPs 算的是基线层数。
BASE_YAML = "exp448_p8_gpp64_2xplat.yaml"
DEPTH3X_YAML = "exp448_p8_gpp64_depth3x.yaml"
CASCADE_YAML = "exp448_p8_gpp64_cascade.yaml"
E768_YAML = "exp768_p8_gpp16_2xplat.yaml"   # 768 档：resize_h/w 与 res_dict 都要是 768（ABLATION_768 §2.4 #3）
# 计时口径：预热 1 次后跑 N 次取平均（见主循环注释）
TIMING_REPEAT = 3
CONFIGS = [
    ("p4g4_448",  448, 4, 4,  -5.5137, "B001 配方（448²/p4/gpp4）"),
    ("p8g64_448", 448, 8, 64, -6.9,    "B003 配方（448²/p8/gpp64）"),
    ("p8g16_448", 448, 8, 16, -6.9,    "同高斯数对照（token 1/4，高斯数与 B001 同）"),
    ("p4g4_224",  224, 4, 4,  -5.5137, "官方原版配方（224²/p4/gpp4）"),
    ("p4g4_896",  896, 4, 4,  -5.5137, "B002 配方（896²/p4/gpp4）"),
    # B004：patch/gpp 与 B003 完全相同，**只有层数 2/4/8 → 6/12/24**
    ("d3x_p8g64_448", 448, 8, 64, -6.9, "B004 配方（448²/p8/gpp64 + depth3x）",
     DEPTH3X_YAML),
    # E5 cascade：三段 KC（各 2/4/8 层）+ proj12/proj23，等效 42 层但**不是简单加深**
    # 第 8 项 = 注册器类型（cascade 走 12b）
    ("casc_p8g64_448", 448, 8, 64, -6.9, "E5 配方（448²/p8/gpp64 + cascade 三段）",
     CASCADE_YAML, "cascade"),
    # E8（B005）：768²/p8/gpp16，结构 = KC 14 层，只有分辨率与 gpp 变；scale_bias 取实际起训值 -6.9
    ("p8g16_768", 768, 8, 16, -6.9, "E8 配方（768²/p8/gpp16）", E768_YAML),
]


def log(m):
    print(m, flush=True)


def _build_no_weight(sc70, repo, cfg_path, in_res, dev, patch=None, gpp=None,
                     sbias=None, reg_kind="kc"):
    """不灌权重建模型（FLOPs 只看形状）。

    复刻 70 号 build_model 的前半段（cwd / sys.path / 薄壳注册 / inference 注入），
    只跳过 `torch.load(ckpt)`；patch/gpp 直接在内存里 override，**不写临时 yaml**
    （实测 OmegaConf.save 会丢注释与部分键，构造出的 model 变成 None）。
    """
    import importlib
    import importlib.util
    import os
    import sys

    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)

    # 🔴 注册器要跟着模型类走（2026-12-16）：cascade 用 12b，KC 用 12 号。
    #    12b.register 内部已调 12 号（KC 共存注册），所以 cascade 分支也能取到 KC。
    _reg_file = ("12b_register_cascade_model.py" if reg_kind == "cascade"
                 else "12_register_known_camera_model.py")
    reg_path = os.path.join(MC_DIR, "finesplat", _reg_file)
    spec = importlib.util.spec_from_file_location("_reg", reg_path)
    reg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reg)
    dotted = reg.register(repo, verbose=False)

    from omegaconf import OmegaConf
    from easydict import EasyDict
    cfg = OmegaConf.load(cfg_path)
    if patch is not None:
        cfg.model.patch_size = patch
    if gpp is not None:
        cfg.model.gaussians_per_patch = gpp
    if sbias is not None:
        cfg.model.gaussians.scale_bias = sbias
    cfg = OmegaConf.to_container(cfg, resolve=True)
    cfg["inference"] = {
        "if_inference": True, "camera_mode": "gt_pose_gt_intr",
        "pose_optimization": False, "amp_dtype": "bf16", "use_amp": False,
    }
    cfg["model"]["class_name"] = dotted
    cfg["data"]["resize_h"] = in_res
    cfg["data"]["resize_w"] = in_res
    cfg = EasyDict(cfg)

    mod_path, cls_name = cfg.model.class_name.rsplit(".", 1)
    ModelClass = importlib.import_module(mod_path).__dict__[cls_name]
    model = ModelClass(cfg)
    # 🔴 **不要链式 `.to(dev).eval()`** —— 实测 `eval()` 在这条链上返回 **None**
    #    （obj.to(dev) 正常，但 .eval() 后变 None），于是后面 model.parameters()
    #    抛 AttributeError: 'NoneType' object has no attribute 'parameters'。
    #    分开写、eval 后重新取 model。
    model = model.to(dev)
    model.eval()
    model = model.to(dev)          # 万一 to() 也返回 None（保险）
    if model is None:
        raise RuntimeError("构造后 model 是 None，检查 ModelClass 的 to/eval 是否返回 self")
    return model, cfg, {"missing": None, "unexpected": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/mnt/c/code/2Xplat")
    ap.add_argument("--config", default=os.path.join(
        MC_DIR, "finesplat", "configs", "stage1", "exp448_p8_gpp64_2xplat.yaml"))
    ap.add_argument("--ckpt", default="", help="可选：灌真实权重（不灌也能测形状）")
    ap.add_argument("--num-views", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import torch
    import importlib.util

    # 🔴 不要自己 `ModelClass(cfg)` —— 薄壳类的构造依赖官方 load_model 的上下文，
    #    直接构造会拿到 None（实测 AttributeError: 'NoneType' has no attribute 'parameters'）。
    #    一律复用 70 号已验证的 build_model（它处理了 cwd/sys.path/薄壳注册/权重灌入）。
    spec = importlib.util.spec_from_file_location(
        "_sc70", os.path.join(MC_DIR, "finesplat", "70_eval_abc_dl3dv.py"))
    sc70 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc70)

    if args.repo not in sys.path:
        sys.path.insert(0, args.repo)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    for _row in CONFIGS:
        label, res, patch, gpp, sbias, note = _row[:6]
        yaml_name = _row[6] if len(_row) > 6 else None
        reg_kind = _row[7] if len(_row) > 7 else "kc"
        cfg_path = (os.path.join(os.path.dirname(args.config), yaml_name)
                    if yaml_name else args.config)
        log(f"\n══ {label}  {note}")
        if yaml_name:
            log(f"  ⚙️  yaml: {yaml_name}（层数与基线不同）")
        # 🔴 FLOPs 只取决于**形状**，与权重数值无关。所以统一走无权重路径，
        #    patch/gpp 在内存里 override（**不要写临时 yaml** —— 实测 OmegaConf.save
        #    会丢注释与部分键，构造出的 model 变成 None；build_model 也不适合这里，
        #    它必传 ckpt 且各配置形状不同、权重不能混用）。
        model, cfg, info = _build_no_weight(sc70, args.repo, cfg_path, res, dev,
                                            patch=patch, gpp=gpp, sbias=sbias,
                                            reg_kind=reg_kind)
        n_param = sum(p.numel() for p in model.parameters())

        # 🔴 归一化工具必须在 build_model 之后 import（它才 chdir 到 repo 并设好 sys.path）
        from src.utils.dataset_utils import _build_avg_camera_frame

        # 造 10 视角假输入（只看形状，不看数值）
        # 🔴 **归一化必须在 CPU 上算**：`_build_avg_camera_frame`（dataset_utils.py:110）
        #    里有硬编码的 `torch.tensor([[0,0,0,1]])`（无 device），传 GPU 张量会报
        #    "Expected all tensors to be on the same device"。70 号 render_scene 也是
        #    先在 CPU 算完再整体 .to(dev)。
        V = args.num_views
        c2w = torch.eye(4).repeat(V, 1, 1)
        for i in range(V):
            c2w[i, 0, 3] = (i - V / 2) * 0.05      # 轻微平移，避免退化
        w2a = torch.inverse(_build_avg_camera_frame(c2w))
        c2w_n = torch.matmul(w2a.unsqueeze(0), c2w).clone()
        sc = 1.0 / c2w_n[:, :3, 3].abs().max().clamp(min=1e-6)
        c2w_n[:, :3, 3] *= sc
        c2w_n = c2w_n.to(dev)

        img = torch.rand(1, V, 3, res, res, device=dev)
        intr = torch.tensor([[[res * 0.97, res * 0.97, res / 2, res / 2]] * V],
                            dtype=torch.float32, device=dev)

        inp = {"image": img, "fxfycxcy": intr, "c2w": c2w_n[None]}
        tgt = {"image": img, "fxfycxcy": intr, "c2w": c2w_n[None]}

        from torch.utils.flop_counter import FlopCounterMode
        flop_counter = FlopCounterMode(display=False)
        with torch.no_grad(), flop_counter:
            model(inp, tgt)
        flops = flop_counter.get_total_flops()

        # ── 计时 + 显存峰值（2026-12-17 峰哥要求，供 PPT 规格表用）
        # 🔴 口径必须固定，否则跨配置不可比：
        #    · 只算**纯前向**，不含建模型/灌权重（那是一次性的 48 s，会把差异完全掩盖）
        #    · **预热 1 次**后再测（首次含 CUDA kernel JIT / autotune）
        #    · 跑 3 次取平均，且每次前后 `torch.cuda.synchronize()`（否则测的是排队时间）
        #    · 显存用 `max_memory_allocated`（不含缓存池），每配置测完 `reset_peak_memory_stats`
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _t0 = time.time()
        for _ in range(TIMING_REPEAT):
            with torch.no_grad():
                model(inp, tgt)
        torch.cuda.synchronize()
        t_fwd = (time.time() - _t0) / TIMING_REPEAT
        mem_gib = torch.cuda.max_memory_allocated() / 2 ** 30

        n_gauss = (res // patch) ** 2 * gpp * V
        _nl = (int(cfg.model.stage1_nlayer), int(cfg.model.stage2_nlayer),
               int(cfg.model.stage3_nlayer))
        # 🔴 cascade 的 yaml 里 nlayer 仍是 2/4/8（**每段**），但实际是三段串联，
        #    等效 3×14=42 层。直接读 yaml 会把 E5 写成「2/4/8」，与 E3 无法区分。
        if reg_kind == "cascade":
            _layers = "%d/%d/%d ×3段" % _nl
        else:
            _layers = "%d/%d/%d" % _nl

        r = {"label": label, "note": note, "in_res": res, "patch": patch,
             "gpp": gpp, "n_param": n_param, "flops": flops,
             "gflops": flops / 1e9, "n_gaussians_total": n_gauss,
             "tokens_per_view": (res // patch) ** 2,
             "arch": reg_kind,
             "n_layers": _layers,
             "yaml": os.path.basename(cfg_path),
             # 纯前向时延（秒）与显存峰值（GiB），口径见上方注释
             "fwd_sec": t_fwd,
             "mem_gib": mem_gib,
             "timing_repeat": TIMING_REPEAT}
        results.append(r)
        log(f"  参数量 {n_param/1e6:8.2f} M")
        log(f"  FLOPs  {flops/1e9:10.2f} G  （前向，batch=1，{V} 视角）")
        log(f"  时延   {t_fwd:10.3f} s  （纯前向，预热后 {TIMING_REPEAT} 次平均）")
        log(f"  显存   {mem_gib:10.2f} GiB（峰值 allocated）")
        log(f"  token/视角 {(res//patch)**2:7d}   高斯总数 {n_gauss:,}")

        del model
        torch.cuda.empty_cache()

    log("\n" + "=" * 86)
    log(f"{'配置':16s} {'patch':>6s} {'gpp':>5s} {'token/视角':>11s} "
        f"{'高斯总数':>12s} {'参数量(M)':>10s} {'GFLOPs':>10s} "
        f"{'时延(s)':>9s} {'显存GiB':>8s}")
    for r in results:
        log(f"{r['label']:16s} {r['patch']:6d} {r['gpp']:5d} "
            f"{r['tokens_per_view']:11,d} {r['n_gaussians_total']:12,d} "
            f"{r['n_param']/1e6:10.2f} {r['gflops']:10.2f} "
            f"{r['fwd_sec']:9.3f} {r['mem_gib']:8.2f}")

    base = next(r for r in results if r["label"] == "p4g4_448")
    b003 = next(r for r in results if r["label"] == "p8g64_448")
    same_g = next(r for r in results if r["label"] == "p8g16_448")
    log("\n── 相对 B001 配方（p4g4_448）")
    for r in results:
        log(f"  {r['label']:16s} FLOPs {r['gflops']/base['gflops']*100:6.1f}%  "
            f"时延 {r['fwd_sec']/base['fwd_sec']*100:6.1f}%  "
            f"显存 {r['mem_gib']/base['mem_gib']*100:6.1f}%  "
            f"参数量 {r['n_param']/base['n_param']*100:6.1f}%  "
            f"高斯数 {r['n_gaussians_total']/base['n_gaussians_total']*100:6.1f}%")
    log(f"\n  B003 配方 vs B001 配方：FLOPs {b003['gflops']/base['gflops']*100:.1f}%"
        f"（{'更省' if b003['gflops'] < base['gflops'] else '更贵'}）")
    log(f"  同高斯数对照 p8g16 vs p4g4：FLOPs "
        f"{same_g['gflops']/base['gflops']*100:.1f}% → 纯 token 减少的收益")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"num_views": args.num_views, "flops_convention":
                       "FlopCounterMode total (MACs x 2), forward only, batch=1",
                       "timing_convention":
                       f"pure forward, 1 warmup + {TIMING_REPEAT} runs averaged, "
                       f"cuda.synchronize() before/after; excludes model build & "
                       f"weight load (~48 s, one-off)",
                       "mem_convention": "torch.cuda.max_memory_allocated() peak, GiB",
                       "results": results}, f, ensure_ascii=False, indent=2)
        log(f"\n💾 {args.out}")


if __name__ == "__main__":
    main()

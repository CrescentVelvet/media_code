#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12b_register_cascade_model.py —— E5 级联模型 CascadeTwoExpert 的动态注册器。

方案 `finesplat/ABLATION_448_P8_GPP64_CASCADE.md` §4.2。E5（三个 MVP 特征级联，
P3 注入）的训练/评测模型类：

  m1 = KnownCameraTwoExpert(cfg)  冻结（E3 C80K 已评定权重）
  m2 = KnownCameraTwoExpert(cfg)  训练（decode 三件套冻结——不连通 DDP 会报 unused）
  m3 = KnownCameraTwoExpert(cfg)  训练（完整 forward 出高斯算 loss）
  proj12 / proj23 = nn.Linear(dim3→dim3, bias=False)  全新随机
    ⚠️ 输出维度是 dim3 不是 dim2（2026-12-15 冒烟实测 bug）：注入目标 x₂（stage3 输入）
    的 patch token 已被 resize_block2=Linear(dim2,dim3)（model.py:831）+ merge_block2
    升维到 dim3=1024；s2 的 dim2=512 是 resize 之前取的，不能当成 x₂ 的 dim。

═══════════════════════════════════════════════════════════════════
P3 注入的精确实现（源码核实，非推测）
═══════════════════════════════════════════════════════════════════
官方 `AppearanceExpert`（model.py:319，普通类非 nn.Module）的分段方法现成：
  · `_stage1_tokenize_and_encode(raymap)` → (x, s1)，model.py:411-435
  · `_stage2_cross_view_and_downsample(x, i_w2c, Ks, h, w)` → (x₂, s2)，model.py:437-466
    返回的 x₂ 形状 (b, v×(reg+196), dim2)，**交错布局** [v₀_r(4), v₀_p(196), v₁_r, v₁_p…]
    （证据：`_run_stage2_blocks` line 640 返回时 rearrange 成 (b g v) l d；line 464-466
    cat+rearrange "(b v) l d -> b (v l) d"；`_stage3` 偶数层 line 647 同款拆开）
  · `_stage3_global_cross_view(x₂, i_w2c, Ks)` → s3 = x[:, reg:]，model.py:468-483
    返回形状 (b×v, 196, dim3)，**per-view 不含 register**（证据：`_run_stage3_blocks`
    line 652 返回 rearrange "(b v) l d"，再 [:, reg:] 切 register）

注入（P3）：x₂ reshape "(b v) l d" 后 `x₂[:, reg:] += proj(m1_s3)`——
per-view 对齐，register 部分保持不注入。proj 输出 (b×v, 196, dim2) 与
x₂[:, reg:] 同形（同 config 同流程保证）。

═══════════════════════════════════════════════════════════════════
梯度连通性（DDP 不报 unused 的依据）
═══════════════════════════════════════════════════════════════════
  m1 全冻（no_grad forward，不算梯度，不在 buckets）。
  m2 冻结 decode 三件套（dpt_head / gaussian_decoder / loss_computer）——m2 不 decode、
    不算 loss，这三件不连通；scale_bias/opacity_bias 等是 float 构造参数（model.py:348-351）
    不进 state_dict；VGG 全 frozen（loss.py:142-143）。其余 m2.* 全连通：
    stage1/2 → x₂ 注入点 → stage3 → m2_s3 → proj23 → x₃ → m3 → loss。
  m3 全训练（完整 forward）；proj12/proj23 连通（proj12 经 x₂→m2 stage3→m2_s3→proj23→x₃→loss）。
  `create_optimizer` 只收集 trainable 参数（training_utils.py:71），m1 与 m2 decode
  自然排除——**optimizer/EMA 零改动**。

═══════════════════════════════════════════════════════════════════
与 12 号的关系
═══════════════════════════════════════════════════════════════════
同一 ENTRY_MODULE（`src.commands.exp448_entry`）共存注册：先调 12 号的
`register()` 装入 KnownCameraTwoExpert，再向同一模块对象挂 CascadeTwoExpert。
class_name 写 `src.commands.exp448_entry.CascadeTwoExpert`（E5）或
`...KnownCameraTwoExpert`（E3/E4）互不覆盖。
官方仓一行不改（runtime importlib 注册，遵守「不改官方仓」约束）。

## 用法

    # 自检（参数统计 + 冻结集合验证 + 注入形状冒烟，不训练）
    python 12b_register_cascade_model.py --repo /path/2Xplat --cfg <cascade.yaml>

    # 在训练入口里
    register(repo)  # 之后 class_name 即可指向 CascadeTwoExpert
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENTRY_MODULE = "src.commands.exp448_entry"
ENTRY_CLASS = "CascadeTwoExpert"

_KC_PATH = os.path.join(SCRIPT_DIR, "11_known_camera_two_expert.py")
_12_PATH = os.path.join(SCRIPT_DIR, "12_register_known_camera_model.py")


def _load_file(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_cascade_class(KC):
    """以 KnownCameraTwoExpert 为段构造 CascadeTwoExpert 类。

    KC 是 11 号 `_make_class(repo)` 动态生成的薄壳类；wrapper 持有它的三个实例。
    动态生成的原因与 11 号同款（零参 super 的 `__class__` 单元绑定问题）。
    """
    import torch
    import torch.nn as nn
    from einops import rearrange

    def _inject(x, inject, v, reg):
        """P3 注入：x₂ 的 patch 部分 += proj(feature)，register 不动。

        x: (b, v×(reg+196), d) 交错布局 [v₀_r(reg), v₀_p, v₁_r, v₁_p…]
        inject: (b×v, 196, d) per-view proj 输出
        """
        x = rearrange(x, "b (v l) d -> (b v) l d", v=v)
        x = torch.cat([x[:, :reg], x[:, reg:] + inject], dim=1)
        return rearrange(x, "(b v) l d -> b (v l) d", v=v)

    class CascadeTwoExpert(nn.Module):
        """三个 KnownCameraTwoExpert 的特征级联（P3 注入，方案 §4.2）。"""

        def __init__(self, config):
            super().__init__()
            self.m1 = KC(config)
            self.m1.requires_grad_(False)
            self.m2 = KC(config)
            # m2 不 decode 不算 loss → decode 三件套不连通，DDP 会报 unused → 冻结
            for mod_name in ("dpt_head", "gaussian_decoder", "loss_computer"):
                mod = getattr(self.m2, mod_name, None)
                if mod is not None:
                    mod.requires_grad_(False)
            self.m3 = KC(config)
            dim3 = config.model.dim3
            # 🔴 proj 输出维度 = dim3（不是 dim2）：注入目标 x₂（stage3 输入）的
            #    patch token 已被 resize_block2/merge_block2 升维到 dim3（见文件头注释）
            self.proj12 = nn.Linear(dim3, dim3, bias=False)
            self.proj23 = nn.Linear(dim3, dim3, bias=False)
            self.inference_mode = hasattr(config, "inference")
            self._want_gaussians = False

        def _run_to_s3(self, expert, raymap_images, i_w2c, Ks, inject=None):
            """跑 expert 的 stage1/2/3，可选 P3 注入，返回 (s1, s2, s3)。

            s3 形状 (b×v, 196, dim3) per-view 不含 register（见文件头注释）。
            """
            ae = expert.appearance_expert
            _, _, _, h, w = raymap_images.shape
            x, s1 = ae._stage1_tokenize_and_encode(raymap_images)
            x, s2 = ae._stage2_cross_view_and_downsample(x, i_w2c, Ks, h, w)
            if inject is not None:
                x = _inject(x, inject, v=i_w2c.shape[1],
                            reg=ae.num_register_tokens)
            s3 = ae._stage3_global_cross_view(x, i_w2c, Ks)
            return s1, s2, s3

        def forward(self, input_data_dict: dict, target_data_dict: dict):
            """三段级联 forward（复刻 11 号 KC.forward 流程，中间分段注入）。"""
            cameras = self.m3._gt_cameras(input_data_dict, target_data_dict)
            raymap_images, Ks, i_w2c = self.m3._build_raymap_input(
                input_data_dict, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w)
            _, _, _, h, w = raymap_images.shape

            # m1：冻结段，no_grad（不存激活、不算梯度）
            with torch.no_grad():
                _, _, m1_s3 = self._run_to_s3(
                    self.m1, raymap_images, i_w2c, Ks)
            inj12 = self.proj12(m1_s3)

            # m2：训练段，注入 proj12(m1_s3)；m2_s3 保留梯度（proj23 回传到 m2）
            _, _, m2_s3 = self._run_to_s3(
                self.m2, raymap_images, i_w2c, Ks, inject=inj12)
            inj23 = self.proj23(m2_s3)

            # m3：完整 decode 出高斯，注入 proj23(m2_s3)
            s1_3, s2_3, s3_3 = self._run_to_s3(
                self.m3, raymap_images, i_w2c, Ks, inject=inj23)
            gaussians = self.m3.appearance_expert._decode_gaussians(
                s1_3, s2_3, s3_3, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w,
                cameras.pred_t_c2w, h, w)

            if not self.m3.inference_mode:
                return self.m3._training_forward(
                    gaussians, cameras, target_data_dict, input_data_dict)
            out = self.m3._inference_forward(
                gaussians, cameras, target_data_dict, input_data_dict)
            if getattr(self, "_want_gaussians", False):
                out["gaussians"] = gaussians
            return out

        def load_ckpt(self, load_path):
            """🔴 必需方法（2026-12-15 审查补）：官方 train.py:39 调
            `model.load_ckpt(config.model.mvp_weights_path)` 灌初始权重——
            wrapper 是独立 nn.Module 不继承 TwoExpertModel，缺此方法则
            E5 训练启动即 AttributeError。

            镜像 TwoExpertModel.load_ckpt（model.py:1241-1271）：
            目录则取字典序最新的 .pt；读 checkpoint["ema"]；strict=False。
            ⚠️ strict=False 会静默掩盖意外 missing——81 号产物应
            missing==unexpected==0，非零即异常，打印出来供排查。
            resume 走的是 training_utils.load_checkpoint（model.load_state_dict，
            nn.Module 自带），不经过本方法，不受影响。
            """
            import os
            import torch

            if os.path.isdir(load_path):
                ckpt_names = sorted(f for f in os.listdir(load_path)
                                    if f.endswith(".pt"))
                ckpt_path = os.path.join(load_path, ckpt_names[-1])
            else:
                ckpt_path = load_path
            try:
                checkpoint = torch.load(ckpt_path, map_location="cpu",
                                        weights_only=True)
            except Exception:
                import traceback
                traceback.print_exc()
                print(f"Failed to load {ckpt_path}")
                return None
            result = self.load_state_dict(checkpoint["ema"], strict=False)
            n_miss = len(result.missing_keys)
            n_unexp = len(result.unexpected_keys)
            print(f"Loaded cascade checkpoint {ckpt_path}: "
                  f"missing={n_miss} unexpected={n_unexp}")
            if n_miss or n_unexp:
                # 与 81 号自检同款口径：81 产物应 0/0，非零打印键供排查（不拦——
                # 官方 load_ckpt 对 DA3 等额外键本就宽松，拦了会破坏兼容）
                print(f"  ⚠️ missing 样例: {result.missing_keys[:5]}")
                print(f"  ⚠️ unexpected 样例: {result.unexpected_keys[:5]}")
            return 0

    CascadeTwoExpert._inject = staticmethod(_inject)  # 自检冒烟用
    return CascadeTwoExpert


def register(repo: str, verbose: bool = True) -> str:
    """注册 CascadeTwoExpert 到 src.commands.exp448_entry（与 KC 共存）。"""
    repo = os.path.abspath(repo)
    if not os.path.isfile(os.path.join(repo, "src", "model", "model.py")):
        raise FileNotFoundError(f"{repo} 不像 2Xplat 仓（缺 src/model/model.py）")
    if repo not in sys.path:
        sys.path.insert(0, repo)

    mod12 = _load_file("_reg12", _12_PATH)
    mod12.register(repo, verbose=False)   # KC 先注册进同一 ENTRY_MODULE

    kc = _load_file("_kc11", _KC_PATH)
    KC = kc._make_class(repo)
    CascadeClass = _make_cascade_class(KC)

    import sys as _sys
    _sys.modules[ENTRY_MODULE].CascadeTwoExpert = CascadeClass

    dotted = f"{ENTRY_MODULE}.{ENTRY_CLASS}"
    if verbose:
        print(f"✅ 已注册 {dotted}（与 KnownCameraTwoExpert 共存于 {ENTRY_MODULE}）")
        print(f"   class_name 请写: {dotted}")
    return dotted


def _selfcheck(repo: str, cfg_path: str) -> int:
    """构造 wrapper + 参数统计 + 冻结集合验证 + 注入形状冒烟（不跑 forward）。"""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(cfg_path)
    # ⚠️ chdir 到 repo 根：LossComputer 的 VGG 用相对路径
    #   pretrained_weights/imagenet-vgg-verydeep-19.mat（loss.py），与 80 号同款处理
    os.chdir(repo)
    kc = _load_file("_kc11", _KC_PATH)
    KC = kc._make_class(repo)
    CascadeClass = _make_cascade_class(KC)

    print("🚀 12b 自检：构造 CascadeTwoExpert（3 段 + 2 proj）…")
    m = CascadeClass(cfg)

    # ── 参数统计 ──
    trainable, frozen = [], []
    for k, p in m.named_parameters():
        (trainable if p.requires_grad else frozen).append(k)
    n_tr = sum(p.numel() for k, p in m.named_parameters() if p.requires_grad)
    n_fr = sum(p.numel() for k, p in m.named_parameters() if not p.requires_grad)
    print(f"  参数键: {len(trainable) + len(frozen)}"
          f"（可训练 {len(trainable)} 键 / 冻结 {len(frozen)} 键）")
    print(f"  参数量: 可训练 {n_tr / 1e6:.1f}M / 冻结 {n_fr / 1e6:.1f}M"
          f" / 总计 {(n_tr + n_fr) / 1e6:.1f}M")

    # ── 冻结集合硬门 ──
    checks = [
        ("m1.* 全冻", not any(k.startswith("m1.") for k in trainable)),
        ("m2 decode 三件套冻结",
         not any(k.startswith(("m2.dpt_head.", "m2.gaussian_decoder.",
                               "m2.loss_computer.")) for k in trainable)),
        ("m2 stage/非 decode 可训练",
         any(k.startswith("m2.stage1.") for k in trainable)
         and any(k.startswith("m2.image_tokenizer.") for k in trainable)),
        # m3 除 loss_computer（VGG 官方 frozen，loss.py:142-143）外全部可训练；
        # 注意 m.m3.named_parameters() 的键不带 "m3." 前缀，比对时要补上
        ("m3 除 VGG 全训练",
         all(("m3." + k) in trainable
             for k, _ in m.m3.named_parameters()
             if not k.startswith("loss_computer."))
         and not any(k.startswith("m3.loss_computer.") for k in trainable)),
        ("proj 可训练",
         "proj12.weight" in trainable and "proj23.weight" in trainable),
        ("pose_regressor=0",
         not any("pose_regressor" in k for k, _ in m.named_parameters())),
    ]
    ok = True
    for name, passed in checks:
        print(f"  {'✅' if passed else '❌'} {name}")
        ok = ok and passed
    if not ok:
        print("❌ 冻结集合验证失败", file=sys.stderr)
        return 1

    # ── 注入形状冒烟（mock tensor，不跑 transformer）──
    import torch
    # 🔴 x₂ 的 dim = dim3=1024（resize_block2 升维后），不是 dim2=512（2026-12-15
    #    冒烟实测 bug：黄区报 tensor a(1024) vs b(512) mismatch）
    print("  注入形状冒烟：x₂(2,2000,1024) + proj(m1_s3)(20,196,1024)→(20,196,1024)")
    x = torch.zeros(2, 2000, 1024)
    m1_s3 = torch.randn(20, 196, 1024)
    inject = m.proj12(m1_s3)
    out = CascadeClass._inject(x, inject, v=10, reg=4)
    assert out.shape == (2, 2000, 1024), f"注入输出形状错: {out.shape}"
    # register 部分应保持零（未注入），patch 部分 = proj 输出
    xr = out.detach().reshape(2, 10, 200, 1024)
    assert float(xr[:, :, :4].abs().sum()) == 0.0, "register 部分被污染"
    pj = inject.detach().reshape(2, 10, 196, 1024)
    assert torch.equal(xr[:, :, 4:], pj), "patch 部分未逐位对齐 proj 输出"
    print("  ✅ 注入形状冒烟通过（register 不动、patch 逐位对齐 proj 输出）")

    # ── load_ckpt 冒烟（2026-12-15 审查补）──
    # 官方 train.py:39 调 model.load_ckpt(mvp_weights_path) 灌初始权重——
    # 自检必须覆盖这条路径，否则 E5 启动即 AttributeError 的回归无法发现。
    print("  load_ckpt 冒烟：保存 {\"ema\": state_dict} 临时 ckpt 后加载…")
    import tempfile
    tmp_dir = tempfile.mkdtemp(prefix="cascade_selfcheck_")
    ck_path = os.path.join(tmp_dir, "ckpt_0000000000000000.pt")
    torch.save({"ema": m.state_dict()}, ck_path)
    rc = m.load_ckpt(ck_path)
    assert rc == 0, f"load_ckpt 返回 {rc}（期望 0）"
    # 目录分支：目录取字典序最新 .pt
    rc_dir = m.load_ckpt(tmp_dir)
    assert rc_dir == 0, f"load_ckpt 目录分支返回 {rc_dir}（期望 0）"
    print("  ✅ load_ckpt 冒烟通过（文件分支 + 目录分支）")

    print("🎉 12b 自检全过。class_name: "
          f"{ENTRY_MODULE}.{ENTRY_CLASS}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CascadeTwoExpert 注册器自检")
    ap.add_argument("--repo", required=True, help="2Xplat 仓路径")
    ap.add_argument("--cfg", required=True, help="cascade yaml 路径")
    args = ap.parse_args()
    return _selfcheck(os.path.abspath(args.repo), os.path.abspath(args.cfg))


if __name__ == "__main__":
    sys.exit(main())

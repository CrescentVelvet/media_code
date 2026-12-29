#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-5-3：双前向颜色适配（C 侧独立 refinenet1 + 末卷积 + SH 行）。

实现方案见 finesplat/E6_5_3_REFINENET1.md。

结构：
  · 几何侧 G：完整加载 E6-2-A1 60K EMA，整模型 eval + requires_grad=False。
  · 共享冻结前段：tokenizer / Transformer 三阶段 / DPT 三路归一化与投影 /
    refinenet3 → 2，停在 dpt_head.scratch.refinenet1 的两个输入之前。
  · 颜色侧 C：独立复制 dpt_head.scratch.refinenet1（38,802,432 参数，lr 2e-6）、
    dpt_head.scratch.output_conv1（9,438,208 参数，lr 5e-6）、
    192 行 SH 颜色权重（196,608 参数，lr 1e-4），合计 48,437,248 参数、13 个张量。
  · 合并：只把 G 的 feature 替换为 C 的 SH，xyz/scale/rotation/opacity/
    opacity_precompute 全部保持 G。

原实现 ResidualConvUnit 用 ReLU(inplace=True) 会原地改写 refinenet1 的残差输入，
所以共享前段在 refinenet1.forward 前克隆 (X, Y) 两份未改写副本；G 走原前向，
C 每次从克隆副本重算独立 refinenet1。

训练使用可微 _render_and_compute_loss（不是 140 号的无梯度推理路径）。第 0 步
C 权重与 A1 完全一致；每步先跨卡平均三组梯度，再对全部参数统一裁剪到 1，分别
按 12K 调度的 warmup 300 → cosine 更新。200 步短测只把 stop_steps 设为 200，
schedule_steps 固定 12000（第 200 步 lr factor = 2/3）。

用法（由 dubai_h100/29_e6_5_3_short.sh 调用）：
  torchrun --nproc_per_node=8 153_train_e6_5_3.py preflight
  torchrun --nproc_per_node=8 153_train_e6_5_3.py train

环境变量（全部路径由调用方显式传入）：
  E653_REPO, E653_INIT, E653_CONFIG, E653_TRAIN, E653_VAL, E653_OUT,
  E653_SCHEDULE_STEPS=12000, E653_STOP_STEPS=200,
  E653_LR_FUSION=2e-6, E653_LR_CONV=5e-6, E653_LR_RGB=1e-4, E653_EMA=0.99,
  E653_INIT_SHA256（可选；未给时 rank0 计算并广播）。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F

try:
    from einops import rearrange
except Exception as exc:  # pragma: no cover - 运行环境缺依赖时直接报错
    raise SystemExit(f"❌ 缺 einops: {exc}")

HERE = Path(__file__).resolve().parent
GEOM_FIELDS = ("xyz", "scale", "rotation", "opacity")
ALL_FIELDS = ("xyz", "feature", "scale", "rotation", "opacity")
ACTIVE_FIELDS = ("xyz", "scale", "rotation", "opacity", "opacity_precompute", "feature")
SUPPORTED_CONV = (1024, 1024, 3, 3)
SUPPORTED_DECODER = (368, 1024)
FUSION_PARAMS = 38_802_432
CONV_PARAMS = 1024 * 1024 * 3 * 3 + 1024
ROW_PARAMS = 192 * 1024
TOTAL_PARAMS = FUSION_PARAMS + CONV_PARAMS + ROW_PARAMS
EXPECTED_TOTAL = 48_437_248
WARMUP_STEPS = 300
SCHEDULE_STEPS_DEFAULT = 12000
TRAIN_SEED = 777
LR_FUSION_DEFAULT = 2e-6
EMA_KEYS = (
    "refinenet1.resConfUnit1.conv1.weight",
    "refinenet1.resConfUnit1.conv1.bias",
    "refinenet1.resConfUnit1.conv2.weight",
    "refinenet1.resConfUnit1.conv2.bias",
    "refinenet1.resConfUnit2.conv1.weight",
    "refinenet1.resConfUnit2.conv1.bias",
    "refinenet1.resConfUnit2.conv2.weight",
    "refinenet1.resConfUnit2.conv2.bias",
    "refinenet1.out_conv.weight",
    "refinenet1.out_conv.bias",
    "output_conv1.weight",
    "output_conv1.bias",
    "gaussian_decoder_color_rows",
)

if TOTAL_PARAMS != EXPECTED_TOTAL:
    raise RuntimeError("❌ E6-5-3 可训练参数常量不一致")


def log(*args):
    print(*args, flush=True)


def _fail(msg: str):
    raise RuntimeError(f"❌ {msg}")


def _ensure_repo_imports(repo: Path):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    os.chdir(str(repo))


def _sha256_file(path: Path) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor | None) -> str | None:
    """稳定的张量内容散列；含 dtype/shape 前缀，供跨进程重载逐位核对。"""
    if t is None:
        return None
    if not torch.is_tensor(t):
        raise TypeError(f"期待张量，收到 {type(t).__name__}")
    x = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(f"{x.dtype}:{tuple(x.shape)}:".encode("ascii"))
    try:
        buf = x.numpy().tobytes()
    except TypeError:
        buf = x.float().contiguous().numpy().tobytes()
    h.update(buf)
    return h.hexdigest()


def state_sha256(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        x = state[key]
        if torch.is_tensor(x):
            h.update((tensor_sha256(x) or "").encode("ascii"))
        else:
            h.update(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def atomic_save(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def append_jsonl(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def read_list(path: Path) -> list[Path]:
    path = Path(path)
    return [
        (path.parent / line.strip()).resolve()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _max_abs(a, b) -> float | None:
    if a is None or b is None:
        if a is None and b is None:
            return None
        return float("inf")
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        return float("inf")
    if tuple(a.shape) != tuple(b.shape):
        return float("inf")
    if a.numel() == 0:
        return 0.0
    return float((a.detach().float() - b.detach().float()).abs().max())


def _mean_abs(a, b) -> float:
    if a is None or b is None or a.numel() == 0:
        return 0.0
    return float((a.detach().float() - b.detach().float()).abs().mean())


def _require_zero(a, b, label: str, bitwise: bool = True) -> float:
    d = _max_abs(a, b)
    if d is None:
        d = 0.0
    if d != 0.0:
        _fail(f"{label} 非零 max_abs={d:.6g}")
    if bitwise and a is not None and b is not None and not torch.equal(a, b):
        _fail(f"{label} 数值 max_abs=0 但非逐位相等")
    return float(d)


def _gather_object(obj):
    if not dist.is_initialized():
        return [obj]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def _broadcast_object(obj, src=0):
    if not dist.is_initialized():
        return obj
    box = [obj if dist.get_rank() == src else None]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def _optimizer_state_to_device(state: dict, device: torch.device):
    if isinstance(state, torch.Tensor):
        return state.to(device)
    if isinstance(state, dict):
        return {k: _optimizer_state_to_device(v, device) for k, v in state.items()}
    if isinstance(state, list):
        return [_optimizer_state_to_device(v, device) for v in state]
    return state


def lr_factor(step: int, schedule_steps: int, warmup: int = WARMUP_STEPS) -> float:
    """12K 正式调度：300 步 warmup，之后 cosine 到 schedule_steps。

    注意：short test 的 stop_steps=200 只控制循环停止，schedule_steps 仍为 12000。
    第 200 步 factor=200/300=2/3，因此 lr = 3.33e-6 (conv) / 6.67e-5 (SH rows)。
    """
    if step <= 0:
        return 0.0
    if schedule_steps <= warmup:
        raise ValueError("❌ schedule_steps 必须大于 warmup")
    if step >= schedule_steps:
        return 0.0
    warm = min(float(step) / float(warmup), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * max(0, step - warmup) / float(schedule_steps - warmup)))
    return float(warm * cos)


# ---------------------------------------------------------------------------
# 颜色分支（独立 output_conv1 + 192 行 SH）
# ---------------------------------------------------------------------------


class ColorBranch(nn.Module):
    """E6-5-3：三组可训练参数（独立 refinenet1 + output_conv1 + 192 行 SH）；G 不在本模块中。"""

    def __init__(self, model):
        super().__init__()
        g_refine = model.dpt_head.scratch.refinenet1
        g_conv = model.dpt_head.scratch.output_conv1
        dec = model.gaussian_decoder[1]
        if tuple(g_conv.weight.shape) != SUPPORTED_CONV or g_conv.bias is None:
            raise ValueError(f"❌ 期望 output_conv1=1024→1024 3x3+偏置，收到 {tuple(g_conv.weight.shape)}")
        if tuple(dec.weight.shape) != SUPPORTED_DECODER or dec.bias is not None:
            raise ValueError(f"❌ 期望无偏置 368x1024 decoder，收到 {tuple(dec.weight.shape)}")
        self.side = int(round(float(model.gaussians_per_patch) ** 0.5))
        if self.side * self.side != int(model.gaussians_per_patch):
            raise ValueError(f"❌ gaussians_per_patch={model.gaussians_per_patch} 非完全平方")
        self.color_dim = int(model.color_dim)
        self.opacity_dim = int(model.opacity_dim)
        if self.color_dim != 12 or self.opacity_dim != 1:
            raise ValueError(f"❌ 只支持 SH1 颜色(12) + SH0 opacity(1)，收到 {self.color_dim}/{self.opacity_dim}")
        per = dec.weight.shape[0] // (self.side * self.side)
        if per != 23 or dec.weight.shape[0] != self.side * self.side * 23:
            raise ValueError(f"❌ decoder 行数 {dec.weight.shape[0]} 与 side={self.side} 不符")

        self.refinenet1 = copy.deepcopy(g_refine)
        self.refinenet1.requires_grad_(True)
        n_fusion = sum(int(p.numel()) for p in self.refinenet1.parameters())
        if n_fusion != FUSION_PARAMS:
            raise ValueError(f"❌ refinenet1 参数量 {n_fusion} != {FUSION_PARAMS}")
        self.output_conv1 = copy.deepcopy(g_conv)
        self.output_conv1.requires_grad_(True)
        self.register_buffer("decoder_weight_base", dec.weight.detach().clone())
        ids = torch.arange(
            dec.weight.shape[0], device=dec.weight.device, dtype=torch.long,
        ).view(self.side * self.side, per)[:, 3:3 + self.color_dim].reshape(-1)
        if ids.numel() != ROW_PARAMS // dec.weight.shape[1]:
            raise ValueError(f"❌ 颜色行数 {ids.numel()} 不符")
        self.register_buffer("row_ids", ids)
        self.rgb = nn.Parameter(dec.weight.detach().index_select(0, ids).clone())

    def fusion_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.refinenet1.parameters()]

    def conv_parameters(self) -> list[torch.Tensor]:
        return [self.output_conv1.weight, self.output_conv1.bias]

    def effective_weight(self) -> torch.Tensor:
        """保留全部非颜色行，仅用可训练 rgb 覆盖每 23 行的 [3,15)。"""
        return self.decoder_weight_base.index_copy(0, self.row_ids, self.rgb)

    def _extract_feature(self, raw: torch.Tensor, b: int, v: int, h: int, w: int, patch: int) -> torch.Tensor:
        hh, ww = h // patch, w // patch
        g = rearrange(
            raw,
            "b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d",
            v=v, hh=hh, ww=ww, ph=self.side, pw=self.side,
        )
        _, _, feature, _, _, _ = torch.split(
            g, [1, 2, self.color_dim, 3, 4, self.opacity_dim], dim=-1,
        )
        return rearrange(feature.float(), "b n (c d) -> b n d c", c=3).contiguous()

    def refine_with_shared(self, refine_x: torch.Tensor, refine_y: torch.Tensor) -> torch.Tensor:
        """C 侧独立 refinenet1。

        原实现 ResidualConvUnit 用 ReLU(inplace=True) 会原地改写两个输入，所以每次调用
        都从未改写的克隆副本重算；不能擅自改成非原地激活（原残差也会读到激活后的值）。
        """
        return self.refinenet1(refine_x.clone(), refine_y.clone())

    def decode_feature_from_shared(
        self,
        refine_x: torch.Tensor,
        refine_y: torch.Tensor,
        dpt,
        decoder_ln: nn.Module,
        h: int,
        w: int,
        patch: int,
        v: int,
        fusion_frozen: bool = False,
    ) -> torch.Tensor:
        """C：独立 refinenet1 → 独立卷积 → 位置编码 → LayerNorm → 完整解码器（只取 SH）。"""
        if fusion_frozen:
            with torch.no_grad():
                z = self.refine_with_shared(refine_x, refine_y)
        else:
            z = self.refine_with_shared(refine_x, refine_y)
        x = self.output_conv1(z)
        x = dpt._apply_pos_embed(x, w, h)
        x = rearrange(x, "b c h w -> b (h w) c")
        x = rearrange(x, "(b v) l d -> b (v l) d", v=v)
        x = decoder_ln(x)
        raw = F.linear(x, self.effective_weight(), None)
        return self._extract_feature(raw, b=int(x.shape[0]), v=v, h=h, w=w, patch=patch)

    def decode_feature_from_decoder_input(
        self,
        decoder_in: torch.Tensor,
        decoder_ln: nn.Module,
        h: int,
        w: int,
        patch: int,
        v: int,
    ) -> torch.Tensor:
        """仅颜色行对照：复用冻结的 G decoder 输入，不经过 C 的 refinenet1 / 卷积。"""
        x = decoder_ln(decoder_in)
        raw = F.linear(x, self.effective_weight(), None)
        return self._extract_feature(raw, b=int(x.shape[0]), v=v, h=h, w=w, patch=patch)


# ---------------------------------------------------------------------------
# 模型 / 配置
# ---------------------------------------------------------------------------


def load_config(cfg_path: Path, train_list: Path, repo: Path):
    from omegaconf import OmegaConf
    _ensure_repo_imports(repo)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    cfg = OmegaConf.load(str(cfg_path))
    cfg.model.mvp_weights_path = ""
    cfg.data.data_path = str(train_list)
    cfg.data.depth_mode = "off"
    cfg.training.depth_loss_weight = 0
    if (float(cfg.model.gaussians.opacity_bias), float(cfg.model.gaussians.scale_bias),
            int(cfg.data.resize_w), int(cfg.data.resize_h)) != (-2.0, -6.9, 768, 768):
        raise ValueError("❌ 必须使用 E6-2 r0 配置（768², opacity_bias=-2, scale_bias=-6.9）")
    if (int(cfg.model.gaussians.sh_degree), int(cfg.model.gaussians.opacity_degree)) != (1, 0):
        raise ValueError("❌ 只支持 sh_degree=1 / opacity_degree=0")
    if int(cfg.model.gaussians_per_patch) != 16 or int(cfg.model.patch_size) != 8:
        raise ValueError("❌ 只支持 gpp16 / patch8")
    if [int(x) for x in cfg.training.num_views] != [10] or [int(x) for x in cfg.training.target_views] != [10]:
        raise ValueError("❌ 必须沿用 B4 的 10 输入 / 10 目标视角")
    if [int(x) for x in cfg.training.batch_size_per_gpu] != [1]:
        raise ValueError("❌ 必须沿用 B4 的每卡 batch=1")
    if (float(cfg.training.l2_loss_weight), float(cfg.training.perceptual_loss_weight),
            float(cfg.training.lpips_loss_weight)) != (1.0, 0.2, 0.0):
        raise ValueError("❌ 损失必须为 MSE + 0.2 VGG，且 lpips=0")
    return cfg


def _model_class(repo: Path):
    _ensure_repo_imports(repo)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    kc = importlib.import_module("11_known_camera_two_expert")
    return kc._make_class(str(repo))


def load_a1_state(init_path: Path) -> dict:
    ck = torch.load(str(init_path), map_location="cpu", weights_only=True, mmap=True)
    if "ema" not in ck:
        raise ValueError(f"❌ A1 权重缺少 ema 键: {init_path}")
    return ck["ema"]


def build_model(model_class, cfg, base_state: dict | None, device: torch.device, freeze: bool = True):
    model = model_class(cfg)
    if base_state is not None:
        model.load_state_dict(base_state, strict=True)
    model.to(device)
    model.eval()
    if freeze:
        model.requires_grad_(False)
    return model


def build_branch(model, device: torch.device) -> ColorBranch:
    branch = ColorBranch(model).to(device)
    branch.train(False)
    branch.refinenet1.requires_grad_(True)
    branch.output_conv1.requires_grad_(True)
    branch.rgb.requires_grad_(True)
    return branch


def make_optimizer(branch: ColorBranch, lr_fusion: float, lr_conv: float, lr_rgb: float):
    return torch.optim.AdamW(
        [
            {"params": branch.fusion_parameters(), "lr": lr_fusion},
            {"params": branch.conv_parameters(), "lr": lr_conv},
            {"params": [branch.rgb], "lr": lr_rgb},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )


def set_lrs(opt, factor: float, lr_fusion: float, lr_conv: float, lr_rgb: float):
    opt.param_groups[0]["lr"] = lr_fusion * factor
    opt.param_groups[1]["lr"] = lr_conv * factor
    opt.param_groups[2]["lr"] = lr_rgb * factor


def trainable_manifest(branch: ColorBranch, model) -> dict:
    model_trainable = [(n, tuple(p.shape), int(p.numel())) for n, p in model.named_parameters() if p.requires_grad]
    if model_trainable:
        _fail(f"G/共享前段出现可训练参数: {model_trainable[:3]}")
    params = []
    for n, p in branch.refinenet1.named_parameters():
        params.append((f"color_branch.refinenet1.{n}", p, LR_FUSION_DEFAULT, "refinenet1"))
    params.append(("color_branch.output_conv1.weight", branch.output_conv1.weight, 5e-6, "output_conv1"))
    params.append(("color_branch.output_conv1.bias", branch.output_conv1.bias, 5e-6, "output_conv1"))
    params.append(("color_branch.gaussian_decoder_color_rows", branch.rgb, 1e-4, "color_rows"))
    fusion_total = sum(int(p.numel()) for _, p, _, g in params if g == "refinenet1")
    conv_total = sum(int(p.numel()) for _, p, _, g in params if g == "output_conv1")
    rows_total = sum(int(p.numel()) for _, p, _, g in params if g == "color_rows")
    total = sum(int(p.numel()) for _, p, _, _ in params)
    if fusion_total != FUSION_PARAMS or conv_total != CONV_PARAMS or rows_total != ROW_PARAMS:
        _fail(f"分组参数量不符: fusion={fusion_total} conv={conv_total} rows={rows_total}")
    if total != EXPECTED_TOTAL:
        _fail(f"可训练参数 {total} != {EXPECTED_TOTAL}")
    if len(params) != 13:
        _fail(f"可训练张量数 {len(params)} != 13")
    g_refine = model.dpt_head.scratch.refinenet1
    g_conv = model.dpt_head.scratch.output_conv1
    overlap = []
    for (n, p) in branch.refinenet1.named_parameters():
        gp = dict(g_refine.named_parameters())[n]
        if p.untyped_storage().data_ptr() == gp.untyped_storage().data_ptr():
            overlap.append("refinenet1." + n)
    if branch.output_conv1.weight.untyped_storage().data_ptr() == g_conv.weight.untyped_storage().data_ptr():
        overlap.append("output_conv1.weight")
    if branch.output_conv1.bias.untyped_storage().data_ptr() == g_conv.bias.untyped_storage().data_ptr():
        overlap.append("output_conv1.bias")
    if branch.rgb.untyped_storage().data_ptr() == model.gaussian_decoder[1].weight.untyped_storage().data_ptr():
        overlap.append("color_rows")
    if overlap:
        _fail(f"C/G 共享可写存储: {overlap[:3]}")
    return {
        "params": [
            {"name": n, "shape": list(p.shape), "numel": int(p.numel()), "lr": lr,
             "group": grp, "requires_grad": bool(p.requires_grad)}
            for (n, p, lr, grp) in params
        ],
        "total": total,
        "fusion_params": FUSION_PARAMS,
        "conv_params": CONV_PARAMS,
        "color_row_params": ROW_PARAMS,
        "optimizer_param_tensors": 13,
        "optimizer_param_groups": 3,
        "model_trainable_count": 0,
        "storage_isolation": {"distinct": True},
    }


def _ema_tensor_map(branch: ColorBranch) -> dict:
    named = dict(branch.named_parameters())
    out = {}
    for k in EMA_KEYS:
        n = "rgb" if k == "gaussian_decoder_color_rows" else k
        if n not in named:
            raise RuntimeError(f"❌ ColorBranch 缺参数 {n}")
        out[k] = named[n]
    return out


def make_ema(branch: ColorBranch) -> dict:
    return {k: t.detach().clone() for k, t in _ema_tensor_map(branch).items()}


def ema_to_cpu(ema: dict) -> dict:
    return {k: ema[k].detach().cpu().clone() for k in EMA_KEYS}


def branch_state_cpu(branch: ColorBranch) -> dict:
    return {k: t.detach().cpu().clone() for k, t in _ema_tensor_map(branch).items()}


def load_state_into_branch(branch: ColorBranch, state: dict, device: torch.device):
    with torch.no_grad():
        for k, t in _ema_tensor_map(branch).items():
            t.copy_(state[k].to(device))


def load_ema_into_branch(branch: ColorBranch, state: dict, device: torch.device):
    load_state_into_branch(branch, state, device)


def update_ema(ema: dict, branch: ColorBranch, decay: float):
    with torch.no_grad():
        w = 1.0 - float(decay)
        for k, t in _ema_tensor_map(branch).items():
            ema[k].lerp_(t.detach(), w)


# ---------------------------------------------------------------------------
# 前向：共享到 refinenet1，双分支合并
# ---------------------------------------------------------------------------


def _rgb_cameras(model, inp, tgt):
    cameras = model._gt_cameras(inp, tgt)
    rays, ks, w2c = model._build_raymap_input(
        inp, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w,
    )
    return cameras, rays, ks, w2c


def full_model_field(model, inp, tgt, amp: bool = False):
    """原始单模型前向（独立 A1 基准；不经过双分支补丁）。"""
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()
    with torch.no_grad(), ctx:
        cameras, rays, ks, w2c = _rgb_cameras(model, inp, tgt)
        g = model.appearance_expert.predict_gaussians(
            rays, w2c, ks, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w,
            cameras.pred_t_c2w,
        )
    return cameras, g


def shared_prefix_and_g_field(model, inp, tgt):
    """共享冻结前段到 refinenet1 之前，并返回 G 侧高斯场与 C 需要的两路输入。

    E6-5-3 在 refinenet1 之前分叉：钩住 dpt_head.scratch.refinenet1.forward 捕获它的两个
    输入 (X = refinenet2 上采样到 96² 的输出, Y = layer1_rn 的 96² 输出)，先克隆未改写
    副本再交给原实现——原 ResidualConvUnit 的 ReLU(inplace=True) 会原地改写这两个输入。
    G 仍走原始完整 dpt 前向 + 独立解码。
    """
    with torch.no_grad():
        cameras, rays, ks, w2c = _rgb_cameras(model, inp, tgt)
        b, v, _, h, w = rays.shape
        ae = model.appearance_expert
        x, s1 = ae._stage1_tokenize_and_encode(rays)
        x, s2 = ae._stage2_cross_view_and_downsample(x, w2c, ks, h, w)
        s3 = ae._stage3_global_cross_view(x, w2c, ks)
        dpt = ae.dpt_head
        captured = []
        orig_refine_forward = dpt.scratch.refinenet1.forward

        def hooked_refine_forward(*args, **kwargs):
            if len(args) < 2:
                _fail(f"refinenet1 期望两个位置输入 (X, Y)，收到 {len(args)} 个")
            # 先克隆未改写副本：原实现会原地改写输入
            captured.append((args[0].detach().clone(), args[1].detach().clone()))
            return orig_refine_forward(*args, **kwargs)

        with patch.object(dpt.scratch.refinenet1, "forward", new=hooked_refine_forward):
            out_tokens = dpt([s1, s2, s3], [h, w], model.patch_size)
        if len(captured) != 1:
            _fail(f"refinenet1 hook 捕获 {len(captured)} 次，期望 1")
        refine_x, refine_y = captured[0]
        if tuple(refine_x.shape) != (b * v, 1024, h // 8, w // 8):
            _fail(f"refine_x 形状异常 {tuple(refine_x.shape)}")
        if tuple(refine_y.shape) != tuple(refine_x.shape):
            _fail(f"refine_y 形状 {tuple(refine_y.shape)} != refine_x {tuple(refine_x.shape)}")
        out_tokens = out_tokens.detach()

        def precomputed_dpt(*_args, **_kwargs):
            return out_tokens

        with patch.object(dpt, "forward", new=precomputed_dpt):
            g_field = ae._decode_gaussians(
                s1, s2, s3, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w,
                cameras.pred_t_c2w, h, w,
            )
        if not torch.isfinite(g_field.xyz).all():
            _fail("G 场 xyz 非有限")
        g_decoder_in = rearrange(out_tokens, "(b v) l d -> b (v l) d", v=v)
    return {
        "cameras": cameras,
        "refine_x": refine_x,
        "refine_y": refine_y,
        "out_tokens": out_tokens,
        "g_decoder_in": g_decoder_in,
        "g_field": g_field,
        "h": h, "w": w, "b": b, "v": v,
    }


def merge_with_color(g_field, feature: torch.Tensor):
    if tuple(feature.shape) != tuple(g_field.feature.shape):
        _fail(f"C feature 形状 {tuple(feature.shape)} != G {tuple(g_field.feature.shape)}")
    return replace(g_field, feature=feature)


def dual_forward_and_loss(
    model,
    branch: ColorBranch,
    inp,
    tgt,
    amp: bool = True,
    fusion_frozen: bool = False,
    precomputed: dict | None = None,
    capture_raster: bool = False,
    expect_geom: dict | None = None,
):
    """一次共享前向 + C 融合/卷积/颜色行 + 可微渲染损失。调用方负责 backward。"""
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()
    with ctx:
        meta = precomputed if precomputed is not None else shared_prefix_and_g_field(model, inp, tgt)
        feature = branch.decode_feature_from_shared(
            meta["refine_x"], meta["refine_y"], model.dpt_head, model.gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
            fusion_frozen=fusion_frozen,
        )
        merged = merge_with_color(meta["g_field"], feature)
        if capture_raster:
            render, losses, hook = render_and_capture(
                model, merged, meta["cameras"], tgt["image"], expect_geom=expect_geom,
            )
        else:
            render, losses = model._render_and_compute_loss(merged, meta["cameras"], tgt["image"])
            hook = None
    return merged, render, losses, meta, hook


# ---------------------------------------------------------------------------
# 渲染器逐参数 hook 与基线/验收
# ---------------------------------------------------------------------------


def _expected_opacity_list(model, geom: dict, c2w: torch.Tensor):
    from src.model.sh_eval import _spherical_harmonics
    xyz = geom["xyz"][0]
    opacity = geom["opacity"][0]
    out = []
    t = int(c2w.shape[1])
    for i in range(t):
        d = xyz - c2w[0, i:i + 1, :3, 3][None, ...]
        op = _spherical_harmonics(model.opacity_degree, d, opacity[None, ...])[0]
        out.append(op.sigmoid().squeeze(-1))
    return out


def render_and_capture(model, field, cameras, target_images, expect_geom: dict | None = None):
    """走训练用可微路径；hook 实际送入 rasterization 的参数。"""
    from src.model import gaussians as gmod

    T = int(cameras.pred_t_c2w.shape[1])
    rec = {
        "calls": 0,
        "max_abs": {"xyz": 0.0, "rotation": 0.0, "scale": 0.0, "opacity": 0.0, "feature_arg": 0.0},
        "bitwise": {"xyz": True, "rotation": True, "scale": True, "opacity": True, "feature_arg": True},
        "alphas": [],
    }
    exp_ops = _expected_opacity_list(model, expect_geom, cameras.pred_t_c2w) if expect_geom is not None else None
    orig = gmod.rasterization

    def hook(*args, **kwargs):
        if len(args) < 5:
            _fail("rasterization 位置参数不足 5 个")
        xyz, rotation, scale, opacity, feature = args[:5]
        res = orig(*args, **kwargs)
        out_r, out_a, _info = res
        i = rec["calls"]
        rec["calls"] += 1
        if i >= T:
            _fail(f"rasterization 调用超过目标视角 T={T}")
        if expect_geom is not None:
            e = {
                "xyz": expect_geom["xyz"][0],
                "rotation": expect_geom["rotation"][0],
                "scale": expect_geom["scale"][0].exp(),
                "opacity": exp_ops[i],
            }
            for name, got, want in (
                ("xyz", xyz, e["xyz"]),
                ("rotation", rotation, e["rotation"]),
                ("scale", scale, e["scale"]),
                ("opacity", opacity, e["opacity"]),
            ):
                if not torch.is_tensor(got) or tuple(got.shape) != tuple(want.shape):
                    _fail(f"rasterization {name} 形状异常: got={getattr(got, 'shape', None)} want={tuple(want.shape)}")
                if got.dtype != want.dtype:
                    _fail(f"rasterization {name} dtype {got.dtype} != {want.dtype}")
                if not torch.isfinite(got).all():
                    _fail(f"rasterization {name} 含非有限值")
                if not torch.equal(got, want):
                    rec["bitwise"][name] = False
                rec["max_abs"][name] = max(rec["max_abs"][name], _max_abs(got, want) or 0.0)
        if torch.is_tensor(feature):
            want_f = field.feature[0]
            if tuple(feature.shape) != tuple(want_f.shape):
                _fail(f"rasterization feature 形状异常 {tuple(feature.shape)} vs {tuple(want_f.shape)}")
            if not torch.equal(feature, want_f):
                rec["bitwise"]["feature_arg"] = False
            rec["max_abs"]["feature_arg"] = max(rec["max_abs"]["feature_arg"], _max_abs(feature, want_f) or 0.0)
        if torch.is_tensor(out_a):
            rec["alphas"].append(out_a.detach().float().cpu().clone())
        return res

    with patch.object(gmod, "rasterization", new=hook):
        renderings, losses = model._render_and_compute_loss(field, cameras, target_images)
    if rec["calls"] != T:
        _fail(f"rasterization 调用 {rec['calls']} 次，期望 T={T}")
    return renderings, losses, rec


def _render_depth(model, field, tgt):
    e90 = importlib.import_module("90_eval_depth_geometry")
    h, w = tgt["image"].shape[-2:]
    ed, al = e90.render_depth_views(
        field.xyz[0], field.rotation[0], field.scale[0], field.opacity[0],
        tgt["c2w"][0], tgt["fxfycxcy"][0], h, w,
        int(model.opacity_degree), float(model.near_plane), float(model.far_plane), mode="ray",
    )
    return ed.detach().float().clone(), al.detach().float().clone()


def _psnr_viewavg(render, target):
    mse = (render.clamp(0, 1) - target).square().mean(dim=(-3, -2, -1))
    return float((-10.0 * mse.clamp_min(1e-12).log10()).mean())


def _psnr_group(render, target):
    mse = (render.clamp(0, 1) - target).square().mean()
    return float(-10.0 * torch.log10(mse.clamp_min(torch.tensor(1e-12, device=mse.device))))


def _compare_alpha(base_alphas, got_alphas):
    if len(base_alphas) != len(got_alphas):
        _fail(f"alpha 数量不一致 {len(base_alphas)} vs {len(got_alphas)}")
    max_abs = 0.0
    bitwise = True
    for i, (a, b) in enumerate(zip(base_alphas, got_alphas)):
        if tuple(a.shape) != tuple(b.shape):
            _fail(f"alpha[{i}] 形状不一致 {tuple(a.shape)} vs {tuple(b.shape)}")
        if not torch.equal(a, b):
            bitwise = False
        max_abs = max(max_abs, _max_abs(a, b) or 0.0)
    return {"max_abs": max_abs, "bitwise": bitwise}


def _compare_hook(rec: dict) -> dict:
    out = {
        "max_abs": dict(rec["max_abs"]),
        "bitwise": dict(rec["bitwise"]),
        "max_geom_abs": max(rec["max_abs"][k] for k in ("xyz", "rotation", "scale", "opacity")),
    }
    out["geom_bitwise"] = all(rec["bitwise"][k] for k in ("xyz", "rotation", "scale", "opacity"))
    return out


def validation_pair(path: Path, cfg, device: torch.device, res: int = 768):
    """与 13c / 90 号相同口径：10 输入 + 10 独立留出（seed 777）。"""
    ev = importlib.import_module("90_eval_depth_geometry")
    frames = ev.mod70.load_frames(str(path))
    if len(frames) < 20:
        raise ValueError(f"❌ 验证场景不足 20 帧: {path} ({len(frames)})")
    inputs, targets = ev.pick_views(len(frames), 10, 10, np.random.default_rng(777))
    if set(inputs) & set(targets) or len(targets) != 10:
        raise ValueError(f"❌ 验证窗口非 10+10 独立: in={inputs} out={targets}")
    inp, tgt, _, _ = ev.build_scene(frames, str(path.parent), inputs, targets, res, cfg, device)
    return inp, tgt, {
        "scene": path.parent.name,
        "path": str(path),
        "inputs": [int(x) for x in inputs],
        "targets": [int(x) for x in targets],
    }


@torch.no_grad()
def build_baseline(model, pair):
    inp, tgt, meta = pair
    cameras, g_field = full_model_field(model, inp, tgt, amp=False)
    render_t, losses_t, hook_t = render_and_capture(model, g_field, cameras, tgt["image"])
    cameras_s = model._gt_cameras(inp, inp)
    render_s, losses_s, hook_s = render_and_capture(model, g_field, cameras_s, inp["image"])
    ed, al = _render_depth(model, g_field, tgt)
    geom = {k: getattr(g_field, k).detach().clone() for k in GEOM_FIELDS}
    op_pre = None if g_field.opacity_precompute is None else g_field.opacity_precompute.detach().clone()
    return {
        "meta": meta,
        "inp": inp,
        "tgt": tgt,
        "cameras": cameras,
        "geom": geom,
        "opacity_precompute": op_pre,
        "feature": g_field.feature.detach().clone(),
        "render_t": render_t.detach().clone(),
        "render_s": render_s.detach().clone(),
        "ed": ed,
        "alpha": al,
        "alpha_rgb_t": hook_t["alphas"],
        "alpha_rgb_s": hook_s["alphas"],
        "self": _psnr_viewavg(render_s, inp["image"]),
        "heldout": _psnr_viewavg(render_t, tgt["image"]),
        "self_mse_psnr": _psnr_group(render_s, inp["image"]),
        "heldout_mse_psnr": _psnr_group(render_t, tgt["image"]),
        "self_perceptual": float(losses_s["perceptual_loss"]),
        "heldout_perceptual": float(losses_t["perceptual_loss"]),
        "field": g_field,
    }


@torch.no_grad()
def probe_dual(model, branch: ColorBranch, baseline: dict, ema: dict, step: int,
               want_hashes: bool = False, figure_path: Path | None = None):
    """用 EMA 权重在固定验证场景上检查冻结、SH/RGB 变化与画质。"""
    device = next(branch.parameters()).device
    saved = {k: t.detach().clone() for k, t in _ema_tensor_map(branch).items()}
    load_ema_into_branch(branch, ema, device)
    try:
        inp, tgt = baseline["inp"], baseline["tgt"]
        meta = shared_prefix_and_g_field(model, inp, tgt)
        feature = branch.decode_feature_from_shared(
            meta["refine_x"], meta["refine_y"], model.dpt_head, model.gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
        )
        merged = merge_with_color(meta["g_field"], feature)
        render_t, losses_t, hook_t = render_and_capture(
            model, merged, meta["cameras"], tgt["image"], expect_geom=baseline["geom"],
        )
        cameras_s = model._gt_cameras(inp, inp)
        render_s, losses_s, hook_s = render_and_capture(
            model, merged, cameras_s, inp["image"], expect_geom=baseline["geom"],
        )
        ed, al = _render_depth(model, merged, tgt)

        geom_drift = {k: _max_abs(getattr(meta["g_field"], k), baseline["geom"][k]) for k in GEOM_FIELDS}
        if meta["g_field"].opacity_precompute is None and baseline["opacity_precompute"] is None:
            op_drift = None
        else:
            op_drift = _max_abs(meta["g_field"].opacity_precompute, baseline["opacity_precompute"])
        geom_max = max(list(geom_drift.values()) + ([op_drift] if op_drift is not None else [0.0]))
        if geom_max != 0.0:
            _fail(f"step={step} 几何变化 {geom_drift} precompute={op_drift}")
        for k in GEOM_FIELDS:
            _require_zero(getattr(meta["g_field"], k), baseline["geom"][k], f"step={step} field.{k}")
        if meta["g_field"].opacity_precompute is not None:
            _require_zero(meta["g_field"].opacity_precompute, baseline["opacity_precompute"],
                          f"step={step} opacity_precompute")

        hook_tc = _compare_hook(hook_t)
        hook_sc = _compare_hook(hook_s)
        if hook_tc["max_geom_abs"] != 0.0 or hook_sc["max_geom_abs"] != 0.0:
            _fail(f"step={step} 渲染器实际几何输入非零差 t={hook_tc['max_geom_abs']} s={hook_sc['max_geom_abs']}")
        if hook_tc["max_abs"]["feature_arg"] != 0.0 or hook_sc["max_abs"]["feature_arg"] != 0.0:
            _fail(f"step={step} 渲染器 feature 与合并场不一致")
        ac_t = _compare_alpha(baseline["alpha_rgb_t"], hook_t["alphas"])
        ac_s = _compare_alpha(baseline["alpha_rgb_s"], hook_s["alphas"])
        if ac_t["max_abs"] != 0.0 or ac_s["max_abs"] != 0.0:
            _fail(f"step={step} RGB raster alpha 非零差 t={ac_t['max_abs']} s={ac_s['max_abs']}")
        ed_max = _max_abs(ed, baseline["ed"])
        eda_max = _max_abs(al, baseline["alpha"])
        if ed_max != 0.0 or eda_max != 0.0:
            _fail(f"step={step} 期望深度/深度 alpha 非零差 ed={ed_max} alpha={eda_max}")

        feat_max = _max_abs(merged.feature, baseline["feature"])
        feat_mean = _mean_abs(merged.feature, baseline["feature"])
        rt_max = _max_abs(render_t, baseline["render_t"])
        rt_mean = _mean_abs(render_t, baseline["render_t"])
        rs_max = _max_abs(render_s, baseline["render_s"])
        rs_mean = _mean_abs(render_s, baseline["render_s"])

        if step == 0:
            if feat_max != 0.0 or rt_max != 0.0 or rs_max != 0.0:
                _fail(f"step=0 未复现 A1: feat={feat_max} rt={rt_max} rs={rs_max}")

        result = {
            "step": int(step),
            "scene": baseline["meta"]["scene"],
            "inputs": baseline["meta"]["inputs"],
            "targets": baseline["meta"]["targets"],
            "geometry_max_abs": float(geom_max),
            "geometry_detail": {k: float(v) for k, v in geom_drift.items()},
            "opacity_precompute_max_abs": None if op_drift is None else float(op_drift),
            "hook_target": hook_tc,
            "hook_self": hook_sc,
            "alpha_rgb_target": ac_t,
            "alpha_rgb_self": ac_s,
            "ed_max_abs": float(ed_max),
            "ed_alpha_max_abs": float(eda_max),
            "feature_max_abs_vs_a1": float(feat_max),
            "feature_mean_abs_vs_a1": float(feat_mean),
            "render_self_max_abs_vs_a1": float(rs_max),
            "render_self_mean_abs_vs_a1": float(rs_mean),
            "render_heldout_max_abs_vs_a1": float(rt_max),
            "render_heldout_mean_abs_vs_a1": float(rt_mean),
            "self": _psnr_viewavg(render_s, inp["image"]),
            "heldout": _psnr_viewavg(render_t, tgt["image"]),
            "self_mse_psnr": _psnr_group(render_s, inp["image"]),
            "heldout_mse_psnr": _psnr_group(render_t, tgt["image"]),
            "self_perceptual": float(losses_s["perceptual_loss"]),
            "heldout_perceptual": float(losses_t["perceptual_loss"]),
        }
        if want_hashes:
            result["hashes"] = {
                **{k: tensor_sha256(getattr(meta["g_field"], k)) for k in GEOM_FIELDS},
                "opacity_precompute": tensor_sha256(meta["g_field"].opacity_precompute),
                "feature": tensor_sha256(merged.feature),
                "render_self": tensor_sha256(render_s),
                "render_heldout": tensor_sha256(render_t),
            }
        if figure_path is not None:
            _save_probe_figure(figure_path, render_t, tgt["image"])
        return result
    finally:
        with torch.no_grad():
            for k, t in _ema_tensor_map(branch).items():
                t.copy_(saved[k])


def _save_probe_figure(path: Path, render, target):
    try:
        from PIL import Image
    except Exception:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    r = render[0, 0].detach().clamp(0, 1).float().cpu().permute(1, 2, 0).numpy()
    g = target[0, 0].detach().clamp(0, 1).float().cpu().permute(1, 2, 0).numpy()
    err = np.clip(np.abs(r - g) * 5.0, 0.0, 1.0)
    canvas = np.concatenate([g, r, err], axis=1)
    Image.fromarray(np.round(canvas * 255.0).astype(np.uint8)).save(path)


# ---------------------------------------------------------------------------
# 训练步 / 同步 / 保存 / 汇总
# ---------------------------------------------------------------------------


def _batch_views(batch, prefix: str, device: torch.device):
    return {
        k: batch[f"{prefix}_{k}"].to(device, non_blocking=True)
        for k in ("image", "fxfycxcy", "c2w")
    }


def _grad_norm(params) -> float:
    vals = []
    for p in params:
        if p.grad is None:
            _fail(f"参数 {tuple(p.shape)} 缺少梯度")
        if not torch.isfinite(p.grad).all():
            _fail("梯度含 NaN/Inf")
        vals.append(p.grad.detach().float().pow(2).sum())
    return float(torch.stack(vals).sum().sqrt()) if vals else 0.0


def _grad_hash(params) -> str:
    return state_sha256({str(i): p.grad for i, p in enumerate(params)})


def _param_hash(params) -> str:
    return state_sha256({str(i): p.detach() for i, p in enumerate(params)})


def _delta_stats(before: list[torch.Tensor], params) -> dict:
    norms, maxs = [], []
    for old, p in zip(before, params):
        d = p.detach().float() - old.float()
        norms.append(float(d.pow(2).sum()))
        maxs.append(float(d.abs().max()) if d.numel() else 0.0)
    norm = float(math.sqrt(sum(norms))) if norms else 0.0
    return {"l2": norm, "max_abs": max(maxs) if maxs else 0.0}


def one_step(
    model,
    branch: ColorBranch,
    opt,
    ema: dict,
    batch,
    step: int,
    schedule_steps: int,
    lr_fusion: float,
    lr_conv: float,
    lr_rgb: float,
    ema_decay: float,
    device: torch.device,
    world: int,
    check_geometry: bool = False,
    capture_update: bool = False,
    sync_check: bool = False,
):
    """一次可微双路径更新：跨卡平均 → 统一裁剪 → AdamW → 三组 EMA。"""
    inp = _batch_views(batch, "input", device)
    tgt = _batch_views(batch, "target", device)
    factor = lr_factor(step, schedule_steps)
    set_lrs(opt, factor, lr_fusion, lr_conv, lr_rgb)
    opt.zero_grad(set_to_none=True)

    fusion_params = branch.fusion_parameters()
    conv_params = branch.conv_parameters()
    row_params = [branch.rgb]
    all_params = fusion_params + conv_params + row_params

    before_fusion = [p.detach().clone() for p in fusion_params] if capture_update else None
    before_conv = [p.detach().clone() for p in conv_params] if capture_update else None
    before_rgb = branch.rgb.detach().clone() if capture_update else None

    with torch.autocast("cuda", dtype=torch.bfloat16):
        merged, render, losses, meta, _hook = dual_forward_and_loss(
            model, branch, inp, tgt, amp=False, capture_raster=False, expect_geom=None,
        )
        loss = losses["l2_loss"] + 0.2 * losses["perceptual_loss"]

    if not torch.isfinite(loss):
        _fail(f"step={step} loss 非有限: {loss}")
    loss.backward()

    for p in all_params:
        if p.grad is None:
            _fail(f"step={step} 出现缺失梯度")
        if not torch.isfinite(p.grad).all():
            _fail(f"step={step} 梯度含 NaN/Inf")
    local_fusion = _grad_norm(fusion_params)
    local_conv = _grad_norm(conv_params)
    local_rows = _grad_norm(row_params)
    local_total = float(math.sqrt(local_fusion ** 2 + local_conv ** 2 + local_rows ** 2))
    local_grad_hash = _grad_hash(all_params)

    if dist.is_initialized():
        for p in all_params:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world)
        dist.barrier()

    synced_fusion = _grad_norm(fusion_params)
    synced_conv = _grad_norm(conv_params)
    synced_rows = _grad_norm(row_params)
    synced_total = float(math.sqrt(synced_fusion ** 2 + synced_conv ** 2 + synced_rows ** 2))
    synced_grad_hash = _grad_hash(all_params)
    if synced_total == 0.0 or synced_fusion == 0.0 or synced_conv == 0.0 or synced_rows == 0.0:
        _fail(f"step={step} 梯度为零: fusion={synced_fusion} conv={synced_conv} rows={synced_rows}")
    if not math.isfinite(synced_total):
        _fail(f"step={step} 同步梯度非有限")

    clip_norm = float(nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True))
    clip_scale = min(1.0, 1.0 / clip_norm) if clip_norm > 0 else 1.0
    postclip_fusion = _grad_norm(fusion_params)
    postclip_conv = _grad_norm(conv_params)
    postclip_rows = _grad_norm(row_params)
    postclip_total = float(math.sqrt(postclip_fusion ** 2 + postclip_conv ** 2 + postclip_rows ** 2))

    opt.step()
    update_fusion = _delta_stats(before_fusion, fusion_params) if capture_update else None
    update_conv = _delta_stats(before_conv, conv_params) if capture_update else None
    update_rows = _delta_stats([before_rgb], row_params) if capture_update else None
    update_ema(ema, branch, ema_decay)

    geom_ref_max = None
    if check_geometry:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _cam, ref_field = full_model_field(model, inp, tgt, amp=False)
            geom_ref_max = 0.0
            for k in GEOM_FIELDS:
                d = _max_abs(getattr(merged, k), getattr(ref_field, k))
                geom_ref_max = max(geom_ref_max, d or 0.0)
                _require_zero(getattr(merged, k), getattr(ref_field, k), f"step={step} geom.{k}")
            if merged.opacity_precompute is not None:
                d = _max_abs(merged.opacity_precompute, ref_field.opacity_precompute)
                geom_ref_max = max(geom_ref_max, d or 0.0)
                _require_zero(merged.opacity_precompute, ref_field.opacity_precompute,
                              f"step={step} opacity_precompute")

    param_hash = _param_hash(all_params)
    sync_obj = None
    if sync_check:
        sync_obj = {
            "rank": int(dist.get_rank()) if dist.is_initialized() else 0,
            "step": int(step),
            "loss": float(loss.detach()),
            "lr_factor": float(factor),
            "lr_fusion": float(lr_fusion * factor),
            "lr_conv": float(lr_conv * factor),
            "lr_rgb": float(lr_rgb * factor),
            "local_grad_norm": float(local_total),
            "local_fusion_grad_norm": float(local_fusion),
            "local_conv_grad_norm": float(local_conv),
            "local_rows_grad_norm": float(local_rows),
            "local_grad_hash": local_grad_hash,
            "synced_grad_norm": float(synced_total),
            "synced_fusion_grad_norm": float(synced_fusion),
            "synced_conv_grad_norm": float(synced_conv),
            "synced_rows_grad_norm": float(synced_rows),
            "synced_grad_hash": synced_grad_hash,
            "clip_norm": float(clip_norm),
            "clip_scale": float(clip_scale),
            "postclip_fusion_norm": float(postclip_fusion),
            "postclip_conv_norm": float(postclip_conv),
            "postclip_rows_norm": float(postclip_rows),
            "postclip_total_norm": float(postclip_total),
            "param_hash": param_hash,
            "update_fusion": update_fusion,
            "update_conv": update_conv,
            "update_rows": update_rows,
            "geom_ref_max_abs": geom_ref_max,
        }

    event = {
        "step": int(step),
        "loss": float(loss.detach()),
        "l2_loss": float(losses["l2_loss"].detach()),
        "perceptual_loss": float(losses["perceptual_loss"].detach()),
        "lr_factor": float(factor),
        "lr_fusion": float(lr_fusion * factor),
        "lr_conv": float(lr_conv * factor),
        "lr_rgb": float(lr_rgb * factor),
        "local_grad_norm": float(local_total),
        "synced_grad_norm": float(synced_total),
        "synced_fusion_grad_norm": float(synced_fusion),
        "synced_conv_grad_norm": float(synced_conv),
        "synced_rows_grad_norm": float(synced_rows),
        "clip_norm": float(clip_norm),
        "clip_scale": float(clip_scale),
        "postclip_fusion_norm": float(postclip_fusion),
        "postclip_conv_norm": float(postclip_conv),
        "postclip_rows_norm": float(postclip_rows),
        "postclip_total_norm": float(postclip_total),
        "sync_grad_hash": synced_grad_hash,
        "param_hash": param_hash,
        "update_fusion": update_fusion,
        "update_conv": update_conv,
        "update_rows": update_rows,
        "geom_ref_max_abs": geom_ref_max,
    }
    gathered = _gather_object(sync_obj) if sync_check else None
    if gathered is not None:
        gh = {g["synced_grad_hash"] for g in gathered}
        ph = {g["param_hash"] for g in gathered}
        if len(gh) != 1 or len(ph) != 1:
            _fail(f"step={step} 多卡不一致: grad_hash={len(gh)} param_hash={len(ph)}")
    return event, gathered


def _mean_dict(rows: list[dict], keys: tuple[str, ...]) -> dict:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        out[k] = float(sum(vals) / len(vals)) if vals else None
    return out


def summarize_validation(step: int, samples: list[dict], out: Path, rank: int):
    if rank != 0:
        return None
    keys = (
        "geometry_max_abs", "feature_max_abs_vs_a1", "feature_mean_abs_vs_a1",
        "render_self_max_abs_vs_a1", "render_heldout_max_abs_vs_a1",
        "self", "heldout", "self_mse_psnr", "heldout_mse_psnr",
        "self_perceptual", "heldout_perceptual", "ed_max_abs", "ed_alpha_max_abs",
    )
    line = {"step": int(step), "means": _mean_dict(samples, keys), "scenes": samples}
    append_jsonl(out / "validation.jsonl", line)
    log(f"✅ step={step} validation geometry_max_abs=0 means={line['means']}")
    return line


def _spec_fingerprint(init_path: Path, cfg_path: Path, train_list: Path, val_path: Path,
                      schedule_steps: int, stop_steps: int, lr_fusion: float, lr_conv: float,
                      lr_rgb: float, ema_decay: float, world: int, init_sha: str | None = None):
    script_files = [
        "153_train_e6_5_3.py", "154_eval_e6_5_3_ckpt.py",
        "11_known_camera_two_expert.py", "12_register_known_camera_model.py",
        "12d_register_depth_supervision_model.py", "70_eval_abc_dl3dv.py",
        "90_eval_depth_geometry.py",
    ]
    hashes = {}
    for name in script_files:
        p = HERE / name
        if p.is_file():
            hashes[name] = _sha256_file(p)
    for label, p in (("config", cfg_path), ("train_list", train_list), ("val_list", val_path)):
        hashes[label] = _sha256_file(p)
    if init_sha is None:
        if dist.is_initialized():
            init_sha = _broadcast_object(_sha256_file(init_path) if dist.get_rank() == 0 else None, 0)
        else:
            init_sha = _sha256_file(init_path)
    return {
        "format": "E6-5-3-dual-forward-v1",
        "init": str(init_path),
        "init_sha256": init_sha,
        "config": str(cfg_path),
        "train_list": str(train_list),
        "val_list": str(val_path),
        "hashes": hashes,
        "world": int(world),
        "schedule_steps": int(schedule_steps),
        "stop_steps": int(stop_steps),
        "warmup_steps": WARMUP_STEPS,
        "lr_fusion": float(lr_fusion),
        "lr_conv": float(lr_conv),
        "lr_rgb": float(lr_rgb),
        "ema_decay": float(ema_decay),
        "seed": TRAIN_SEED,
    }


def save_c_checkpoint(branch: ColorBranch, ema: dict, step: int, out: Path, spec: dict, trainable: dict):
    target = out / f"ckpt_{step:016d}.pt"
    payload = {
        "format": "E6-5-3-C-EMA-v1",
        "step": int(step),
        "fwdbwd_pass_step": int(step),
        "param_update_step": int(step),
        "ema": ema_to_cpu(ema),
        "row_ids": [int(x) for x in branch.row_ids.detach().cpu().tolist()],
        "trainable": trainable,
        "spec": spec,
    }
    atomic_save(payload, target)
    log(f"✅ EMA checkpoint {target}")


def save_resume(branch: ColorBranch, ema: dict, opt, step: int, epoch: int, batch_in_epoch: int, out: Path, spec: dict):
    payload = {
        "format": "E6-5-3-resume-v1",
        "step": int(step),
        "epoch": int(epoch),
        "batch_in_epoch": int(batch_in_epoch),
        "spec": spec,
        "current": branch_state_cpu(branch),
        "ema": ema_to_cpu(ema),
        "opt": opt.state_dict(),
        "rng": {
            "torch": torch.get_rng_state().cpu(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    atomic_save(payload, out / "resume.pt")
    log(f"♻️ resume saved step={step} epoch={epoch} batch_in_epoch={batch_in_epoch}")


def load_resume(branch: ColorBranch, ema: dict, opt, resume_path: Path, spec: dict, device: torch.device):
    state = torch.load(str(resume_path), map_location="cpu", weights_only=False)
    if state.get("spec") != spec:
        _fail("resume spec 与当前配置/代码/输入散列不一致，拒绝续跑")
    load_state_into_branch(branch, state["current"], device)
    with torch.no_grad():
        for key in EMA_KEYS:
            ema[key].copy_(state["ema"][key].to(device))
    opt.load_state_dict(_optimizer_state_to_device(state["opt"], device))
    if "rng" in state:
        try:
            torch.set_rng_state(state["rng"]["torch"].cpu())
            np.random.set_state(state["rng"]["numpy"])
            random.setstate(state["rng"]["python"])
        except Exception as exc:
            log(f"⚠️ RNG 状态恢复跳过: {exc}")
    return int(state["step"]), int(state.get("epoch", 0)), int(state.get("batch_in_epoch", 0))

def _append_sync_records(gathered, out: Path, tag: str):
    if not gathered:
        return
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    for rec in gathered:
        append_jsonl(out / "sync_checks.jsonl", {"tag": tag, **rec})


# ---------------------------------------------------------------------------
# 单批次预检
# ---------------------------------------------------------------------------


def _safe_grad_norm(params) -> float | None:
    vals = []
    for p in params:
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            _fail("梯度含 NaN/Inf")
        vals.append(p.grad.detach().float().pow(2).sum())
    if not vals:
        return None
    return float(torch.stack(vals).sum().sqrt())


def _control_step(model, meta, tgt, open_fusion: bool, lr_fusion: float, lr_conv: float, lr_rgb: float,
                  schedule_steps: int, baseline_render: torch.Tensor):
    """同批次对照：open_fusion=False 冻结 refinenet1（等价 E6-5-2 双路径），True 为三组全开。"""
    device = next(model.parameters()).device
    branch = build_branch(model, device)
    if not open_fusion:
        branch.refinenet1.requires_grad_(False)
    fusion_params = branch.fusion_parameters() if open_fusion else []
    conv_params = branch.conv_parameters()
    row_params = [branch.rgb]
    active = fusion_params + conv_params + row_params
    if open_fusion:
        opt = torch.optim.AdamW(
            [
                {"params": fusion_params, "lr": lr_fusion},
                {"params": conv_params, "lr": lr_conv},
                {"params": row_params, "lr": lr_rgb},
            ],
            betas=(0.9, 0.95), weight_decay=0.0,
        )
    else:
        opt = torch.optim.AdamW(
            [{"params": conv_params, "lr": lr_conv}, {"params": row_params, "lr": lr_rgb}],
            betas=(0.9, 0.95), weight_decay=0.0,
        )
    f = lr_factor(1, schedule_steps)
    for grp, base_lr in zip(opt.param_groups, ([lr_fusion, lr_conv, lr_rgb] if open_fusion else [lr_conv, lr_rgb])):
        grp["lr"] = base_lr * f

    def _decode():
        return branch.decode_feature_from_shared(
            meta["refine_x"], meta["refine_y"], model.dpt_head, model.gaussian_decoder[0],
            h=meta["h"], w=meta["w"], patch=model.patch_size, v=meta["v"],
            fusion_frozen=(not open_fusion),
        )

    # 初始回放用 no_grad + autocast，与 baseline_render 同一数值路径
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        feature0 = _decode()
        merged0 = merge_with_color(meta["g_field"], feature0)
        render0, _ = model._render_and_compute_loss(merged0, meta["cameras"], tgt["image"])
    feature_max = _max_abs(feature0, meta["g_field"].feature)
    render_max = _max_abs(render0, baseline_render)
    if feature_max != 0.0 or render_max != 0.0:
        _fail(f"control open_fusion={open_fusion} 初值未复现 A1: feature={feature_max} render={render_max}")

    torch.manual_seed(TRAIN_SEED + 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        feature = _decode()
        merged = merge_with_color(meta["g_field"], feature)
        render, losses = model._render_and_compute_loss(merged, meta["cameras"], tgt["image"])
        loss = losses["l2_loss"] + 0.2 * losses["perceptual_loss"]
    loss.backward()
    fusion_norm = _safe_grad_norm(fusion_params) if open_fusion else None
    conv_norm = _safe_grad_norm(conv_params)
    row_norm = _safe_grad_norm(row_params)
    if row_norm is None or row_norm == 0.0:
        _fail("control 颜色行梯度为零")
    if conv_norm is None or conv_norm == 0.0:
        _fail("control 卷积梯度为零")
    if open_fusion and (fusion_norm is None or fusion_norm == 0.0):
        _fail("control refinenet1 梯度为零")
    clip_norm = float(nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True))
    before_fusion = [p.detach().clone() for p in fusion_params]
    before_conv = [p.detach().clone() for p in conv_params]
    before_rgb = branch.rgb.detach().clone()
    opt.step()
    return {
        "open_fusion": open_fusion,
        "loss": float(loss.detach()),
        "l2_loss": float(losses["l2_loss"].detach()),
        "perceptual_loss": float(losses["perceptual_loss"].detach()),
        "feature_max_abs_vs_a1": float(feature_max),
        "render_max_abs_vs_a1": float(render_max),
        "fusion_grad_norm_preclip": fusion_norm,
        "conv_grad_norm_preclip": conv_norm,
        "rows_grad_norm_preclip": row_norm,
        "clip_norm": clip_norm,
        "update_fusion": _delta_stats(before_fusion, fusion_params) if open_fusion else None,
        "update_conv": _delta_stats(before_conv, conv_params),
        "update_rows": _delta_stats([before_rgb], row_params),
        "grad_hash": _grad_hash(active),
    }


def _load_141():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_e653_141_ref", HERE / "141_train_dual_forward.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _degenerate_vs_141(model, inp, tgt, meta153, lr_conv: float, lr_rgb: float, schedule_steps: int):
    """退化对照：冻结 refinenet1 的 E6-5-3 分支应与原 141（E6-5-2 双路径）预测/损失/梯度/首步更新一致。"""
    m141 = _load_141()
    device = next(model.parameters()).device
    b141 = m141.ColorBranch(model).to(device)
    b141.train(False)
    b141.output_conv1.requires_grad_(True)
    b141.rgb.requires_grad_(True)
    b153 = build_branch(model, device)
    b153.refinenet1.requires_grad_(False)

    torch.manual_seed(TRAIN_SEED + 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        merged141, render141, losses141, _meta141, _h141 = m141.dual_forward_and_loss(
            model, b141, inp, tgt, amp=False,
        )
        loss141 = losses141["l2_loss"] + 0.2 * losses141["perceptual_loss"]
    loss141.backward()

    torch.manual_seed(TRAIN_SEED + 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        merged153, render153, losses153, _m153, _h153 = dual_forward_and_loss(
            model, b153, inp, tgt, amp=False, fusion_frozen=True, precomputed=meta153,
        )
        loss153 = losses153["l2_loss"] + 0.2 * losses153["perceptual_loss"]
    loss153.backward()

    def tdiff(a, b):
        d = a.detach().float() - b.detach().float()
        return {
            "max_abs": float(d.abs().max()) if d.numel() else 0.0,
            "rel_l2": float(d.norm() / b.detach().float().norm().clamp_min(1e-12)) if d.numel() else 0.0,
        }

    out = {
        "render": tdiff(render153, render141),
        "feature": tdiff(merged153.feature, merged141.feature),
        "loss_abs": abs(float(loss153.detach()) - float(loss141.detach())),
        "grad": {},
        "update": {},
    }
    g141 = [b141.output_conv1.weight.grad, b141.output_conv1.bias.grad, b141.rgb.grad]
    g153 = [b153.output_conv1.weight.grad, b153.output_conv1.bias.grad, b153.rgb.grad]
    for nm, a, b in (("conv_w", g153[0], g141[0]), ("conv_b", g153[1], g141[1]), ("rows", g153[2], g141[2])):
        out["grad"][nm] = tdiff(a, b) if (a is not None and b is not None) else {"max_abs": None}

    f = lr_factor(1, schedule_steps)
    opt141 = torch.optim.AdamW(
        [{"params": [b141.output_conv1.weight, b141.output_conv1.bias], "lr": lr_conv * f},
         {"params": [b141.rgb], "lr": lr_rgb * f}],
        betas=(0.9, 0.95), weight_decay=0.0)
    opt153 = torch.optim.AdamW(
        [{"params": [b153.output_conv1.weight, b153.output_conv1.bias], "lr": lr_conv * f},
         {"params": [b153.rgb], "lr": lr_rgb * f}],
        betas=(0.9, 0.95), weight_decay=0.0)
    w141 = [b141.output_conv1.weight.detach().clone(), b141.output_conv1.bias.detach().clone(), b141.rgb.detach().clone()]
    w153 = [b153.output_conv1.weight.detach().clone(), b153.output_conv1.bias.detach().clone(), b153.rgb.detach().clone()]
    opt141.step()
    opt153.step()
    for nm, a, b, a0, b0 in (
        ("conv_w", b153.output_conv1.weight, b141.output_conv1.weight, w153[0], w141[0]),
        ("conv_b", b153.output_conv1.bias, b141.output_conv1.bias, w153[1], w141[1]),
        ("rows", b153.rgb, b141.rgb, w153[2], w141[2]),
    ):
        out["update"][nm] = tdiff(a - a0, b - b0)
    out["tolerance"] = "冻结融合模块时二者应逐位一致；实测 max_abs 见本记录（允许 <= 1e-6 的数值微差）"
    return out


def _precomputed_train_meta(model, inp, tgt):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        meta = shared_prefix_and_g_field(model, inp, tgt)
        with torch.no_grad():
            render0, losses0 = model._render_and_compute_loss(meta["g_field"], meta["cameras"], tgt["image"])
    meta["_inp_image"] = inp["image"]
    return meta, render0, losses0


def _full_dual_check(model, model_c, pair, baseline, train_inp, train_tgt):
    """完整双模型路径验证（model_c 已由全部 rank 同步构造）。"""
    inp, tgt = pair[0], pair[1]
    with torch.no_grad():
        cam_g, g_field = full_model_field(model, inp, tgt, amp=False)
        cam_c, c_field = full_model_field(model_c, inp, tgt, amp=False)
        full_merged = merge_with_color(g_field, c_field.feature)
        full_render, full_losses, full_hook = render_and_capture(
            model, full_merged, cam_g, tgt["image"], expect_geom=baseline["geom"],
        )
    geom = {k: _max_abs(getattr(full_merged, k), baseline["geom"][k]) for k in GEOM_FIELDS}
    if full_merged.opacity_precompute is not None:
        geom["opacity_precompute"] = _max_abs(full_merged.opacity_precompute, baseline["opacity_precompute"])
    feat_max = _max_abs(full_merged.feature, baseline["feature"])
    render_max = _max_abs(full_render, baseline["render_t"])
    if max(list(geom.values()) + [feat_max, render_max]) != 0.0:
        _fail(f"完整双路径未复现 A1: geom={geom} feat={feat_max} render={render_max}")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        meta_g = shared_prefix_and_g_field(model, train_inp, train_tgt)
        meta_c = shared_prefix_and_g_field(model_c, train_inp, train_tgt)
        dx = _max_abs(meta_g["refine_x"], meta_c["refine_x"])
        dy = _max_abs(meta_g["refine_y"], meta_c["refine_y"])
        if dx != 0.0 or dy != 0.0:
            _fail(f"G/C refinenet1 输入非零差 X={dx} Y={dy}")
    return {
        "geometry_max_abs": {k: float(v) for k, v in geom.items()},
        "feature_max_abs_vs_a1": float(feat_max),
        "render_heldout_max_abs_vs_a1": float(render_max),
        "full_dual_loss": float(full_losses["l2_loss"].detach()),
        "refine_x_max_abs_g_vs_c": float(dx),
        "refine_y_max_abs_g_vs_c": float(dy),
        "hook_target": _compare_hook(full_hook),
        "full_feature_hash": tensor_sha256(full_merged.feature),
        "full_render_hash": tensor_sha256(full_render),
    }


def _compact_probe(probe: dict) -> dict:
    return {
        "step": probe["step"],
        "scene": probe["scene"],
        "inputs": probe["inputs"],
        "targets": probe["targets"],
        "geometry_max_abs": probe["geometry_max_abs"],
        "opacity_precompute_max_abs": probe["opacity_precompute_max_abs"],
        "hook_target_max_geom_abs": probe["hook_target"]["max_geom_abs"],
        "hook_self_max_geom_abs": probe["hook_self"]["max_geom_abs"],
        "alpha_rgb_target_max_abs": probe["alpha_rgb_target"]["max_abs"],
        "alpha_rgb_self_max_abs": probe["alpha_rgb_self"]["max_abs"],
        "ed_max_abs": probe["ed_max_abs"],
        "ed_alpha_max_abs": probe["ed_alpha_max_abs"],
        "feature_max_abs_vs_a1": probe["feature_max_abs_vs_a1"],
        "feature_mean_abs_vs_a1": probe["feature_mean_abs_vs_a1"],
        "render_self_max_abs_vs_a1": probe["render_self_max_abs_vs_a1"],
        "render_heldout_max_abs_vs_a1": probe["render_heldout_max_abs_vs_a1"],
        "self": probe["self"],
        "heldout": probe["heldout"],
        "self_mse_psnr": probe["self_mse_psnr"],
        "heldout_mse_psnr": probe["heldout_mse_psnr"],
        "self_perceptual": probe["self_perceptual"],
        "heldout_perceptual": probe["heldout_perceptual"],
        "hashes": probe.get("hashes"),
    }


def run_preflight(model, branch, cfg, model_class, base_state, device, rank, world,
                  val_pair, train_batch, out: Path, lr_fusion: float, lr_conv: float, lr_rgb: float,
                  ema_decay: float, schedule_steps: int, manifest: dict):
    baseline = build_baseline(model, val_pair)
    ema0 = make_ema(branch)
    probe0 = probe_dual(model, branch, baseline, ema0, step=0, want_hashes=True)
    compact = _compact_probe(probe0)
    result = {
        "status": "ok",
        "rank": rank,
        "validation_step0": compact,
    }

    # PerceptualLoss.__init__ 内含 barrier，第二份完整模型必须所有 rank 一起构造。
    model_c = build_model(model_class, cfg, base_state, device, freeze=True)
    try:
        if rank == 0:
            train_inp = _batch_views(train_batch, "input", device)
            train_tgt = _batch_views(train_batch, "target", device)
            result["full_dual"] = _full_dual_check(
                model, model_c, val_pair, baseline, train_inp, train_tgt,
            )
            meta, render0, losses0 = _precomputed_train_meta(model, train_inp, train_tgt)
            controls = {}
            for open_fusion in (False, True):
                label = "dual_open_fusion" if open_fusion else "dual_frozen_fusion"
                controls[label] = _control_step(
                    model, meta, train_tgt, open_fusion, lr_fusion, lr_conv, lr_rgb,
                    schedule_steps, render0,
                )
            controls["degenerate_vs_141"] = _degenerate_vs_141(
                model, train_inp, train_tgt, meta, lr_conv, lr_rgb, schedule_steps,
            )
            result["controls_rank0"] = controls
            result["train_meta"] = {
                "a1_render_l2": float(losses0["l2_loss"]),
                "a1_render_perceptual": float(losses0["perceptual_loss"]),
                "g_decoder_in_shape": list(meta["g_decoder_in"].shape),
                "refine_x_shape": list(meta["refine_x"].shape),
                "refine_y_shape": list(meta["refine_y"].shape),
            }
    finally:
        del model_c
        torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()

    # 8 卡真实首 batch：验证跨卡梯度平均、三组梯度和权重哈希一致。
    opt = make_optimizer(branch, lr_fusion, lr_conv, lr_rgb)
    ema = make_ema(branch)
    event, gathered = one_step(
        model, branch, opt, ema, train_batch, step=1,
        schedule_steps=schedule_steps, lr_fusion=lr_fusion, lr_conv=lr_conv, lr_rgb=lr_rgb,
        ema_decay=ema_decay, device=device, world=world,
        check_geometry=True, capture_update=True, sync_check=True,
    )
    result["distributed_step1"] = event
    result["distributed_ranks"] = gathered

    all_results = _gather_object(result)
    if rank == 0:
        write_json(out / "preflight.json", {
            "status": "ok",
            "trainable": manifest,
            "world": world,
            "rank_cases": [{
                "rank": r["rank"],
                "scene": r["validation_step0"]["scene"],
                "geometry_max_abs": r["validation_step0"]["geometry_max_abs"],
                "hook_target_max_geom_abs": r["validation_step0"]["hook_target_max_geom_abs"],
                "hook_self_max_geom_abs": r["validation_step0"]["hook_self_max_geom_abs"],
                "alpha_rgb_target_max_abs": r["validation_step0"]["alpha_rgb_target_max_abs"],
                "alpha_rgb_self_max_abs": r["validation_step0"]["alpha_rgb_self_max_abs"],
                "ed_max_abs": r["validation_step0"]["ed_max_abs"],
                "ed_alpha_max_abs": r["validation_step0"]["ed_alpha_max_abs"],
                "feature_max_abs_vs_a1": r["validation_step0"]["feature_max_abs_vs_a1"],
                "render_self_max_abs_vs_a1": r["validation_step0"]["render_self_max_abs_vs_a1"],
                "render_heldout_max_abs_vs_a1": r["validation_step0"]["render_heldout_max_abs_vs_a1"],
            } for r in all_results],
            "full_dual": all_results[0].get("full_dual"),
            "controls_rank0": all_results[0].get("controls_rank0"),
            "train_meta": all_results[0].get("train_meta"),
            "sync_step1": all_results[0]["distributed_step1"],
            "sync_step1_ranks": all_results[0]["distributed_ranks"],
        })
        log("✅ preflight.json 已写：step0 / 完整双路径 / 单批次对照（含冻结融合 vs 141 退化对照）/ 8 卡同步全部通过")
    if dist.is_initialized():
        dist.barrier()
    return result


# ---------------------------------------------------------------------------
# 正式 / 短测训练
# ---------------------------------------------------------------------------


def _parse_int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _write_run_config(out: Path, spec: dict, manifest: dict, cfg, device, world: int,
                      schedule_steps: int, stop_steps: int, lr_fusion: float, lr_conv: float,
                      lr_rgb: float, ema_decay: float):
    try:
        import gsplat
        gsplat_ver = getattr(gsplat, "__version__", "?")
    except Exception:
        gsplat_ver = "?"
    write_json(out / "run_config.json", {
        "format": "E6-5-3-dual-forward-v1",
        "spec": spec,
        "trainable": manifest,
        "shared_prefix": "DPT scratch refinenet1 inputs (X, Y) at 96x96 — frozen shared prefix",
        "geometry_source": "E6-2-A1 60K EMA, model frozen",
        "color_source": "independent refinenet1 + output_conv1 + 192 SH rows",
        "precision": {"train_forward": "bf16 autocast", "renderer": "fp32 (official autocast disabled)", "probe": "fp32"},
        "schedule": {
            "schedule_steps": int(schedule_steps),
            "stop_steps": int(stop_steps),
            "warmup_steps": WARMUP_STEPS,
            "lr_fusion_peak": float(lr_fusion),
            "lr_conv_peak": float(lr_conv),
            "lr_rows_peak": float(lr_rgb),
            "ema_decay": float(ema_decay),
        },
        "runtime": {
            "world": int(world),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "gsplat": gsplat_ver,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
            "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST", ""),
            "git_commit": os.environ.get("E653_GIT_COMMIT", ""),
            "argv": sys.argv,
        },
        "config_resolved": {
            "resize": [int(cfg.data.resize_h), int(cfg.data.resize_w)],
            "gaussians_per_patch": int(cfg.model.gaussians_per_patch),
            "patch_size": int(cfg.model.patch_size),
            "sh_degree": int(cfg.model.gaussians.sh_degree),
            "opacity_degree": int(cfg.model.gaussians.opacity_degree),
            "opacity_bias": float(cfg.model.gaussians.opacity_bias),
            "scale_bias": float(cfg.model.gaussians.scale_bias),
            "l2_loss_weight": float(cfg.training.l2_loss_weight),
            "perceptual_loss_weight": float(cfg.training.perceptual_loss_weight),
            "depth_loss_weight": float(cfg.training.depth_loss_weight),
            "num_views": [int(x) for x in cfg.training.num_views],
            "target_views": [int(x) for x in cfg.training.target_views],
        },
    })


def run_train(model, branch, cfg, class_loader, device, rank, world, val_pair, out: Path,
              lr_fusion: float, lr_conv: float, lr_rgb: float, ema_decay: float, schedule_steps: int,
              stop_steps: int, manifest: dict, spec: dict, export_steps: list[int], resume_every: int):
    baseline = build_baseline(model, val_pair)
    opt = make_optimizer(branch, lr_fusion, lr_conv, lr_rgb)
    ema = make_ema(branch)
    init_fusion = [p.detach().clone() for p in branch.fusion_parameters()]
    init_conv_w = branch.output_conv1.weight.detach().clone()
    init_conv_b = branch.output_conv1.bias.detach().clone()
    init_rgb = branch.rgb.detach().clone()
    init_ema = make_ema(branch)

    loader = class_loader(cfg, num_workers=cfg.training.num_workers)
    if len(loader) == 0:
        _fail("训练清单不足一个全局批次")
    resume_path = out / "resume.pt"
    step = 0
    epoch = 0
    batch_in_epoch = 0
    if resume_path.exists():
        step, epoch, batch_in_epoch = load_resume(branch, ema, opt, resume_path, spec, device)
        log(f"♻️ 从 resume.pt 恢复: step={step} epoch={epoch} batch_in_epoch={batch_in_epoch}")
    else:
        probe0 = probe_dual(
            model, branch, baseline, ema, step=0, want_hashes=True,
            figure_path=(out / "figures" / "step_0000_heldout0.png") if rank == 0 else None,
        )
        samples = _gather_object(_compact_probe(probe0))
        summarize_validation(0, samples, out, rank)

    if step == stop_steps:
        log(f"✅ stop_steps 已到达，跳过训练 loop: step={step}")
    else:
        if batch_in_epoch >= len(loader):
            epoch += 1
            batch_in_epoch = 0
        skip = batch_in_epoch
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        step_times = []
        while step < stop_steps:
            loader.batch_sampler.set_epoch(epoch)
            consumed = 0
            for batch in loader:
                if consumed < skip:
                    consumed += 1
                    continue
                consumed += 1
                step += 1
                check_val = step in (1, 200, 500) or step % 1000 == 0 or step == stop_steps
                sync_check = step in (1, 2, 200, 1000) or step % 1000 == 0 or step == stop_steps
                check_geometry = step in (1, 200, 1000) or step % 1000 == 0 or step == stop_steps
                capture_update = step in (1, 200, 500, 1000) or step % 1000 == 0 or step == stop_steps

                t0 = time.monotonic()
                event, gathered = one_step(
                    model, branch, opt, ema, batch, step=step,
                    schedule_steps=schedule_steps, lr_fusion=lr_fusion,
                    lr_conv=lr_conv, lr_rgb=lr_rgb,
                    ema_decay=ema_decay, device=device, world=world,
                    check_geometry=check_geometry, capture_update=capture_update,
                    sync_check=sync_check,
                )
                event["step_time_s"] = time.monotonic() - t0
                event["epoch"] = int(epoch)
                event["batch_in_epoch"] = int(consumed)
                step_times.append(event["step_time_s"])
                if rank == 0:
                    append_jsonl(out / "train_log.jsonl", event)
                if gathered is not None:
                    _append_sync_records(gathered, out, f"step_{step}")

                raw_fusion_changed = any(
                    not torch.equal(p.detach(), q) for p, q in zip(branch.fusion_parameters(), init_fusion)
                )
                raw_conv_changed = not torch.equal(branch.output_conv1.weight.detach(), init_conv_w)
                raw_conv_bias_changed = not torch.equal(branch.output_conv1.bias.detach(), init_conv_b)
                raw_rows_changed = not torch.equal(branch.rgb.detach(), init_rgb)
                if step in (1, 200, stop_steps):
                    if not (raw_fusion_changed and raw_conv_changed and raw_conv_bias_changed and raw_rows_changed):
                        _fail(f"step={step} 可训练参数没有实际更新: fusion={raw_fusion_changed} conv={raw_conv_changed} "
                              f"bias={raw_conv_bias_changed} rows={raw_rows_changed}")
                    if rank == 0:
                        log(f"  step={step} lr_fusion={event['lr_fusion']:.3g} lr_conv={event['lr_conv']:.3g} "
                            f"lr_rows={event['lr_rgb']:.3g} loss={event['loss']:.6f} "
                            f"fusion_grad={event['synced_fusion_grad_norm']:.6g} "
                            f"conv_grad={event['synced_conv_grad_norm']:.6g} "
                            f"rows_grad={event['synced_rows_grad_norm']:.6g} "
                            f"s/step={event['step_time_s']:.3f}")

                if check_val:
                    probe = probe_dual(
                        model, branch, baseline, ema, step=step,
                        want_hashes=(step >= 200 or step == stop_steps),
                        figure_path=(out / "figures" / f"step_{step:04d}_heldout0.png") if rank == 0 else None,
                    )
                    if step >= 200:
                        ema_fusion_changed = any(
                            not torch.equal(ema[k], init_ema[k])
                            for k in EMA_KEYS if k.startswith("refinenet1.")
                        )
                        ema_conv_changed = not torch.equal(ema["output_conv1.weight"], init_conv_w)
                        ema_bias_changed = not torch.equal(ema["output_conv1.bias"], init_conv_b)
                        ema_rows_changed = not torch.equal(ema["gaussian_decoder_color_rows"], init_rgb)
                        if not (ema_fusion_changed and ema_conv_changed and ema_bias_changed and ema_rows_changed):
                            _fail(f"step={step} EMA 未全部更新 fusion={ema_fusion_changed} conv={ema_conv_changed} "
                                  f"bias={ema_bias_changed} rows={ema_rows_changed}")
                        if probe["feature_max_abs_vs_a1"] == 0.0:
                            _fail(f"step={step} 更新后 SH 未变化")
                        if (probe["render_heldout_max_abs_vs_a1"] == 0.0
                                and probe["render_self_max_abs_vs_a1"] == 0.0):
                            _fail(f"step={step} 更新后 RGB 未变化")
                    samples = _gather_object(_compact_probe(probe))
                    summarize_validation(step, samples, out, rank)
                    if rank == 0 and (step >= 200 or step == stop_steps):
                        write_json(out / f"reload_expectations_step_{step:05d}.json", {
                            "format": "E6-5-3-reload-expectations-v1",
                            "step": int(step),
                            "world": int(world),
                            "spec": spec,
                            "scenes": samples,
                        })
                    if rank == 0 and (step == stop_steps or step in export_steps or (stop_steps == 200 and step == 1)):
                        save_c_checkpoint(branch, ema, step, out, spec, manifest)
                    if dist.is_initialized():
                        dist.barrier()

                save_now = (step == stop_steps or step in export_steps or step % resume_every == 0
                            or (stop_steps == 200 and step == 1))
                if save_now:
                    if rank == 0:
                        save_resume(branch, ema, opt, step, epoch, consumed, out, spec)
                    if dist.is_initialized():
                        dist.barrier()
                if step >= stop_steps:
                    break
            epoch += 1
            skip = 0
        wall_s = time.monotonic() - started
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        all_pack = _gather_object({
            "rank": rank,
            "step_times": step_times,
            "wall_s": wall_s,
            "peak_allocated_gib": peak_alloc,
            "peak_reserved_gib": peak_reserved,
        })
        if rank == 0:
            world_step_times = [x for r in all_pack for x in r["step_times"]]
            after_first = world_step_times[1:] if len(world_step_times) > 1 else world_step_times
            mean_after = float(sum(after_first) / len(after_first)) if after_first else None
            per_rank_means = []
            for r in all_pack:
                ts = r["step_times"][1:] if len(r["step_times"]) > 1 else r["step_times"]
                if ts:
                    per_rank_means.append(float(sum(ts) / len(ts)))
            max_rank_mean = max(per_rank_means) if per_rank_means else None
            timing = {
                "format": "E6-5-3-timing-v1",
                "world": int(world),
                "steps_in_this_run": int(len(step_times)),
                "stop_steps": int(stop_steps),
                "schedule_steps": int(schedule_steps),
                "mean_step_s_after_step1": mean_after,
                "max_rank_mean_step_s_after_step1": max_rank_mean,
                "estimated_12k_hours_mean": (mean_after * 12000.0 / 3600.0) if mean_after else None,
                "estimated_12k_hours_max_rank": (max_rank_mean * 12000.0 / 3600.0) if max_rank_mean else None,
                "peak_allocated_gib_max": max(r["peak_allocated_gib"] for r in all_pack),
                "peak_reserved_gib_max": max(r["peak_reserved_gib"] for r in all_pack),
                "ranks": all_pack,
            }
            write_json(out / "timing.json", timing)
            log(f"⏱️ timing {timing}")
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        log(f"🎉 E6_5_3_TRAIN_DONE step={step}")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-5-3 双前向颜色适配训练（refinenet1 + output_conv1 + SH 行）")
    ap.add_argument("mode", nargs="?", choices=("preflight", "train"),
                    default=os.getenv("E653_MODE", "train"))
    args = ap.parse_args()

    required = ("REPO", "INIT", "CONFIG", "TRAIN", "VAL", "OUT")
    vals = {}
    for key in required:
        v = os.getenv(f"E653_{key}")
        if not v:
            raise SystemExit(f"❌ 缺环境变量 E653_{key}")
        vals[key] = Path(v).expanduser().resolve()
    repo = vals["REPO"]
    init_path = vals["INIT"]
    cfg_path = vals["CONFIG"]
    train_list = vals["TRAIN"]
    val_list = vals["VAL"]
    out = vals["OUT"]
    out.mkdir(parents=True, exist_ok=True)

    schedule_steps = int(os.getenv("E653_SCHEDULE_STEPS", str(SCHEDULE_STEPS_DEFAULT)))
    stop_steps = int(os.getenv("E653_STOP_STEPS", str(schedule_steps)))
    lr_fusion = float(os.getenv("E653_LR_FUSION", "2e-6"))
    lr_conv = float(os.getenv("E653_LR_CONV", "5e-6"))
    lr_rgb = float(os.getenv("E653_LR_RGB", "1e-4"))
    ema_decay = float(os.getenv("E653_EMA", "0.99"))
    resume_every = int(os.getenv("E653_RESUME_EVERY", "500"))
    export_steps = _parse_int_list(os.getenv("E653_EXPORT_STEPS", "200,1000,2000,4000,6000,8000,10000,12000"))
    if stop_steps < 1 or stop_steps > schedule_steps:
        raise SystemExit(f"❌ stop_steps={stop_steps} 必须在 [1, {schedule_steps}]")
    if stop_steps == 200 and schedule_steps != SCHEDULE_STEPS_DEFAULT:
        raise SystemExit(f"❌ 200 步短测必须使用正式 12K 调度，收到 schedule_steps={schedule_steps}")
    if stop_steps != 200 and stop_steps != schedule_steps:
        raise SystemExit("❌ 只允许 stop=200（12K 调度短测）或 stop=schedule（正式训练）")

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(TRAIN_SEED + rank)
    random.seed(TRAIN_SEED + rank)
    np.random.seed(TRAIN_SEED + rank)

    cfg = load_config(cfg_path, train_list, repo)
    val_paths = read_list(val_list)[-world:]
    if len(set(val_paths)) != world:
        _fail(f"验证清单不足或重复: 需要 {world} 个场景，实际 {len(val_paths)}")
    train_paths = read_list(train_list)
    if {p.parent.name for p in val_paths} & {p.parent.name for p in train_paths}:
        _fail("验证场景与训练清单重叠")
    model_class = _model_class(repo)
    base_state = load_a1_state(init_path)
    model = build_model(model_class, cfg, base_state, device, freeze=True)
    branch = build_branch(model, device)
    manifest = trainable_manifest(branch, model)
    init_sha = os.getenv("E653_INIT_SHA256") or None
    spec = _spec_fingerprint(
        init_path, cfg_path, train_list, val_list, schedule_steps, stop_steps,
        lr_fusion, lr_conv, lr_rgb, ema_decay, world, init_sha,
    )
    if rank == 0:
        _write_run_config(out, spec, manifest, cfg, device, world, schedule_steps,
                          stop_steps, lr_fusion, lr_conv, lr_rgb, ema_decay)
        log(f"🚀 E6-5-3 mode={args.mode} world={world} schedule={schedule_steps} stop={stop_steps} "
            f"trainable={manifest['total']} fusion_lr={lr_fusion} conv_lr={lr_conv} "
            f"rows_lr={lr_rgb} ema={ema_decay}")
        log(f"  init={init_path} sha256={spec['init_sha256'][:16]}...")

    val_pair = validation_pair(val_paths[rank], cfg, device)
    if args.mode == "preflight":
        from src.datasets import get_train_data_loader
        loader = get_train_data_loader(cfg, num_workers=cfg.training.num_workers)
        loader.batch_sampler.set_epoch(0)
        batch = next(iter(loader))
        run_preflight(
            model, branch, cfg, model_class, base_state, device, rank, world,
            val_pair, batch, out, lr_fusion, lr_conv, lr_rgb, ema_decay, schedule_steps, manifest,
        )
    else:
        from src.datasets import get_train_data_loader
        run_train(
            model, branch, cfg, get_train_data_loader, device, rank, world, val_pair, out,
            lr_fusion, lr_conv, lr_rgb, ema_decay, schedule_steps, stop_steps, manifest, spec,
            export_steps, resume_every,
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

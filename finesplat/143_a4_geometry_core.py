#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A4 核心：冻结边界、A4 前向、四项几何损失与可微可见前方贡献 F。

硬约束见 finesplat/E6_2_A4_FACE_GEOMETRY.md §3.1–§3.3、§4.3：
* 冻结 E8 的 tokenizer、stage1、merge/resize1、stage2、attention2、SH 192 行；
* 只训练 merge/resize2、stage3、DPT、decoder LN 与 176 行几何权重；
* 四项损失：输入中心距离、目标渲染深度、目标覆盖、脸前可见贡献 F；
* F 用 gsplat 的真实投影/排序/逐点 alpha 合成权重计算，不复用均值深度差。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

HERE = Path(__file__).resolve().parent

SOURCES = ("ue", "hypersim", "gobjaverse", "blendedmvs", "wildrgbd")
SOURCE_WEIGHTS = {
    "ue": 0.25, "hypersim": 0.3125, "gobjaverse": 0.1875,
    "blendedmvs": 0.125, "wildrgbd": 0.125,
}
SOURCE_SLOTS_16 = (
    "ue", "ue", "ue", "ue",
    "hypersim", "hypersim", "hypersim", "hypersim", "hypersim",
    "gobjaverse", "gobjaverse", "gobjaverse",
    "blendedmvs", "blendedmvs",
    "wildrgbd", "wildrgbd",
)
FINAL_TEST_IDENTITIES = ("Wallace", "Fei", "Zhen", "Maria", "Rowan")
TRAIN_SEED = 777

DECODER_WIDTH = 1024
GAUSSIANS_PER_PATCH = 16
ROWS_PER_GAUSSIAN = 23
GEOM_LOCAL_ROWS = (0, 1, 2, 15, 16, 17, 18, 19, 20, 21, 22)
SH_LOCAL_ROWS = tuple(range(3, 15))
GEOM_ROW_COUNT = GAUSSIANS_PER_PATCH * len(GEOM_LOCAL_ROWS)   # 176
SH_ROW_COUNT = GAUSSIANS_PER_PATCH * len(SH_LOCAL_ROWS)       # 192
DECODER_ROWS = GAUSSIANS_PER_PATCH * ROWS_PER_GAUSSIAN        # 368

SCHEDULE_STEPS_DEFAULT = 60000
WARMUP_STEPS_DEFAULT = 2000
LR_PEAK_DEFAULT = 1e-5
WEIGHT_DECAY_DEFAULT = 0.05
BETAS_DEFAULT = (0.9, 0.95)
EMA_DECAY_DEFAULT = 0.999
GEOM_LOSS_WARMUP = 2000
GEOM_LOSS_START_FRAC = 0.1
INPUT_DIST_WEIGHT = 1000.0
DEPTH_TARGET_RATIO = 0.5
COVERAGE_TARGET_RATIO = 0.2
FACE_FRONT_TARGET_RATIO = 0.2
COVERAGE_GOAL = 0.90
DEPTH_ALPHA_MIN = 0.05
DEPTH_SMOOTH_BETA = 0.001

ALPHA_THRESHOLD = 1.0 / 255.0
ALPHA_MAX = 0.999
TRANSMITTANCE_STOP = 1e-4
TILE_SIZE = 16

GEOM_FIELDS = ("xyz", "scale", "rotation", "opacity")


def log(*args: Any) -> None:
    print(*args, flush=True)


def fail(msg: str) -> None:
    raise RuntimeError(f"❌ {msg}")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor | None) -> str | None:
    if t is None:
        return None
    if not torch.is_tensor(t):
        raise TypeError(f"tensor_sha256 需要 Tensor，收到 {type(t).__name__}")
    x = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(f"{x.dtype}:{tuple(x.shape)}:".encode("ascii"))
    try:
        buf = x.numpy().tobytes()
    except TypeError:
        buf = x.to(torch.float32).contiguous().numpy().tobytes()
    h.update(buf)
    return h.hexdigest()


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update((tensor_sha256(state[key]) or "").encode("ascii"))
        h.update(b"\0")
    return h.hexdigest()


def atomic_save(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def append_jsonl(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def _max_abs(a: torch.Tensor | None, b: torch.Tensor | None) -> float | None:
    if a is None or b is None:
        return None if a is None and b is None else float("inf")
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    # p 在 CUDA、base_state 在 CPU；比较前统一到 CPU，避免负例/不一致分支触发 device mismatch。
    return float((a.detach().float().cpu() - b.detach().float().cpu()).abs().max())


def require_exact(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    if tuple(a.shape) != tuple(b.shape):
        fail(f"{label} 形状不一致 {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.dtype != b.dtype:
        fail(f"{label} dtype 不一致 {a.dtype} vs {b.dtype}")
    if not torch.equal(a.detach().cpu(), b.detach().cpu()):
        fail(f"{label} 非逐位一致 max_abs={_max_abs(a, b)}")


def read_list(path: str | Path) -> list[Path]:
    path = Path(path)
    base = path.parent
    out: list[Path] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.lstrip().startswith("#"):
            continue
        p = Path(line)
        out.append((base / p).resolve() if not p.is_absolute() else p.resolve())
    return out


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def geom_row_ids(num_rows: int = DECODER_ROWS, device: torch.device | str = "cpu") -> torch.Tensor:
    if num_rows != DECODER_ROWS:
        fail(f"decoder 行数应为 {DECODER_ROWS}，收到 {num_rows}")
    local = torch.tensor(GEOM_LOCAL_ROWS, dtype=torch.long, device=device)
    return (torch.arange(GAUSSIANS_PER_PATCH, device=device)[:, None] * ROWS_PER_GAUSSIAN + local[None, :]).reshape(-1)


def sh_row_ids(num_rows: int = DECODER_ROWS, device: torch.device | str = "cpu") -> torch.Tensor:
    if num_rows != DECODER_ROWS:
        fail(f"decoder 行数应为 {DECODER_ROWS}，收到 {num_rows}")
    local = torch.tensor(SH_LOCAL_ROWS, dtype=torch.long, device=device)
    return (torch.arange(GAUSSIANS_PER_PATCH, device=device)[:, None] * ROWS_PER_GAUSSIAN + local[None, :]).reshape(-1)


def check_row_partition() -> None:
    g = set(geom_row_ids().tolist())
    s = set(sh_row_ids().tolist())
    if len(g) != GEOM_ROW_COUNT or len(s) != SH_ROW_COUNT or (g & s) or len(g | s) != DECODER_ROWS:
        fail("几何 176 行与 SH 192 行未恰好划分 368 行")


class GeometryRows(nn.Module):
    """固定完整底表，只暴露每 23 行中 11 行几何权重给优化器/EMA。"""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        if weight.ndim != 2 or int(weight.shape[0]) != DECODER_ROWS or int(weight.shape[1]) <= 0:
            fail(f"gaussian_decoder[1].weight 行数应为 {DECODER_ROWS}，实得 {tuple(weight.shape)}")
        ids = geom_row_ids(weight.shape[0], device=weight.device)
        self.geom = nn.Parameter(weight.detach().index_select(0, ids).clone())

    def forward(self, base: torch.Tensor) -> torch.Tensor:
        ids = geom_row_ids(base.shape[0], device=base.device)
        return base.index_copy(0, ids, self.geom)


def attach_geometry_rows(model: nn.Module) -> GeometryRows:
    head = model.gaussian_decoder[1]
    if not isinstance(head, nn.Linear) or head.bias is not None:
        fail("gaussian_decoder[1] 必须是无 bias 的 nn.Linear")
    if hasattr(head, "parametrizations"):
        rows = head.parametrizations.weight[0]
        if not isinstance(rows, GeometryRows):
            fail("gaussian_decoder[1].weight 已挂非 GeometryRows 参数化")
        return rows
    rows = GeometryRows(head.weight)
    parametrize.register_parametrization(head, "weight", rows)
    head.parametrizations.weight.original.requires_grad_(False)
    rows.geom.requires_grad_(True)
    return rows


def effective_decoder_weight(model: nn.Module) -> torch.Tensor:
    return model.gaussian_decoder[1].weight


def validate_a4_config(cfg: Any, strict: bool = True) -> Any:
    if not strict:
        return cfg
    g = cfg.model.gaussians
    checks = [
        (int(cfg.data.resize_h), 768, "resize_h"),
        (int(cfg.data.resize_w), 768, "resize_w"),
        (int(cfg.model.dim1), 256, "dim1"),
        (int(cfg.model.dim2), 512, "dim2"),
        (int(cfg.model.dim3), 1024, "dim3"),
        (int(cfg.model.patch_size), 8, "patch_size"),
        (int(cfg.model.gaussians_per_patch), 16, "gaussians_per_patch"),
        (int(g.sh_degree), 1, "sh_degree"),
        (int(g.opacity_degree), 0, "opacity_degree"),
        (abs(float(g.opacity_bias) + 2.0) < 1e-12, True, "opacity_bias=-2.0"),
        (abs(float(g.scale_bias) + 6.9) < 1e-12, True, "scale_bias=-6.9"),
        ([int(x) for x in cfg.training.num_views], [10], "num_views=[10]"),
        ([int(x) for x in cfg.training.batch_size_per_gpu], [1], "batch_size_per_gpu=[1]"),
    ]
    for got, want, name in checks:
        if got != want:
            fail(f"A4 配置不合规 {name}: got={got!r} want={want!r}")
    return cfg


STALE_STATE_PREFIXES = ("attention2.coeffs_", "attention3.coeffs_", "loss_computer.")


def load_state_compatible(model: nn.Module, state: dict[str, torch.Tensor], context: str = "") -> dict[str, Any]:
    """加载 E8/A1/A2/A4 完整 state：所有 model 键必须命中，仅允许丢训练模块遗留的 VGG/attention coeffs。"""
    res = model.load_state_dict(state, strict=False)
    if res.missing_keys:
        fail(f"{context} 缺模型权重 {len(res.missing_keys)}: {res.missing_keys[:8]}")
    bad = [k for k in res.unexpected_keys if not k.startswith(STALE_STATE_PREFIXES)]
    if bad:
        fail(f"{context} 出现未知 extra 权重 {len(bad)}: {bad[:8]}")
    return {"missing": [], "unexpected": list(res.unexpected_keys),
            "ignored_stale_keys": list(res.unexpected_keys)}


def build_model_from_state(model_class: Any, cfg: Any, base_state: dict[str, torch.Tensor],
                           device: torch.device) -> tuple[nn.Module, GeometryRows]:
    model = model_class(cfg)
    load_state_compatible(model, base_state, "E8 base state")
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    rows = attach_geometry_rows(model)
    model.merge_block2.requires_grad_(True)
    model.resize_block2.requires_grad_(True)
    model.stage3.requires_grad_(True)
    model.dpt_head.requires_grad_(True)
    model.gaussian_decoder[0].requires_grad_(True)
    rows.geom.requires_grad_(True)
    model.gaussian_decoder[1].parametrizations.weight.original.requires_grad_(False)
    return model, rows


def build_model_from_export(model_class: Any, cfg: Any, state: dict[str, torch.Tensor],
                            base_state: dict[str, torch.Tensor], device: torch.device):
    """Unpack the exported dense head into the E8 base and trained geometry rows."""
    key = "gaussian_decoder.1.weight"
    weight, base = state[key].detach().cpu(), base_state[key].detach().cpu()
    if weight.shape != base.shape or weight.dtype != base.dtype:
        fail("A4 导出解码器形状或 dtype 与 E8 不一致")
    sh = sh_row_ids(weight.shape[0])
    require_exact(weight[sh], base[sh], "A4 导出 SH 行")
    # Check before substituting the E8 base, including signed zeros.
    if tensor_sha256(weight[sh]) != tensor_sha256(base[sh]):
        fail("A4 导出 SH 行字节与 E8 不一致")
    geom = weight[geom_row_ids(weight.shape[0])]
    if not torch.isfinite(geom).all():
        fail("A4 导出几何行包含非有限值")
    model, rows = build_model_from_state(model_class, cfg, {**state, key: base}, device)
    with torch.no_grad():
        rows.geom.copy_(geom)
        require_exact(effective_decoder_weight(model), weight, "A4 重建解码器")
    return model, rows


def set_a4_train_modes(model: nn.Module, train: bool = True) -> None:
    model.eval()
    if not train:
        return
    model.merge_block2.train()
    model.resize_block2.train()
    model.stage3.train()
    model.dpt_head.train()
    model.gaussian_decoder[0].train()
    model.attention3.eval()
    model.attention2.eval()
    model.stage1.eval()
    model.stage2.eval()
    model.image_tokenizer.eval()


def _canonical_param_name(name: str) -> str:
    return name.replace(".parametrizations.weight.original", ".weight")


def _is_geom_param_name(name: str) -> bool:
    return name.endswith(".parametrizations.weight.0.geom")


def trainable_named_params(model: nn.Module) -> dict[str, nn.Parameter]:
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def collect_trainable_manifest(model: nn.Module) -> dict[str, Any]:
    trainable = trainable_named_params(model)
    groups: dict[str, list[tuple[str, nn.Parameter]]] = {
        "s3_adapters": [], "stage3": [], "dpt": [], "decoder_ln": [], "geom_rows": [],
    }
    for name, p in trainable.items():
        if _is_geom_param_name(name):
            groups["geom_rows"].append((name, p))
        elif name.startswith("merge_block2.") or name.startswith("resize_block2."):
            groups["s3_adapters"].append((name, p))
        elif name.startswith("stage3."):
            groups["stage3"].append((name, p))
        elif name.startswith("dpt_head."):
            groups["dpt"].append((name, p))
        elif name.startswith("gaussian_decoder.0."):
            groups["decoder_ln"].append((name, p))
        else:
            fail(f"出现 §3.2 白名单之外的可训练参数: {name}")
    if len(groups["geom_rows"]) != 1:
        fail(f"几何行参数数量应为 1，实得 {len(groups['geom_rows'])}")
    gp = groups["geom_rows"][0][1]
    if gp.ndim != 2 or int(gp.shape[0]) != GEOM_ROW_COUNT or int(gp.shape[1]) <= 0:
        fail(f"几何行参数形状异常 {tuple(gp.shape)}")
    width = int(gp.shape[1])
    for k, v in groups.items():
        if not v:
            fail(f"训练组为空: {k}")
    total = int(sum(p.numel() for p in trainable.values()))
    manifest_groups = {
        g: {"params": len(items), "numel": int(sum(p.numel() for _, p in items)),
            "names": sorted(n for n, _ in items)}
        for g, items in groups.items()
    }
    original = model.gaussian_decoder[1].parametrizations.weight.original
    if original.requires_grad:
        fail("parametrization.original 必须 requires_grad=False")
    all_names = sorted(n for n, _ in model.named_parameters())
    return {
        "total": total,
        "groups": manifest_groups,
        "trainable_names": sorted(trainable),
        "frozen_param_count": len(all_names) - len(trainable),
        "frozen_param_names": sorted(set(all_names) - set(trainable)),
        "geom_row_ids": [int(x) for x in geom_row_ids().tolist()],
        "sh_row_ids": [int(x) for x in sh_row_ids().tolist()],
        "geom_params": GEOM_ROW_COUNT * width,
        "sh_frozen_params": SH_ROW_COUNT * width,
    }


def make_optimizer(model: nn.Module, lr: float = LR_PEAK_DEFAULT,
                   weight_decay: float = WEIGHT_DECAY_DEFAULT,
                   betas: tuple[float, float] = BETAS_DEFAULT) -> torch.optim.AdamW:
    decay, nodecay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() == 1 or getattr(p, "_no_weight_decay", False):
            nodecay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if nodecay:
        groups.append({"params": nodecay, "weight_decay": 0.0})
    if not groups:
        fail("优化器没有可训练参数")
    return torch.optim.AdamW(groups, lr=float(lr), betas=betas)


def optimizer_state_to_device(state: dict, device: torch.device) -> dict:
    if isinstance(state, torch.Tensor):
        return state.to(device)
    if isinstance(state, dict):
        return {k: optimizer_state_to_device(v, device) for k, v in state.items()}
    if isinstance(state, list):
        return [optimizer_state_to_device(v, device) for v in state]
    return state


def lr_factor(step: int, schedule_steps: int = SCHEDULE_STEPS_DEFAULT,
              warmup: int = WARMUP_STEPS_DEFAULT) -> float:
    if step <= 0:
        return 0.0
    if schedule_steps <= warmup:
        raise ValueError("schedule_steps 必须大于 warmup")
    if step >= schedule_steps:
        return 0.0
    warm = min(float(step) / float(warmup), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * max(0, step - warmup) / float(schedule_steps - warmup)))
    return float(warm * cos)


def geometry_loss_ramp(step: int, warmup: int = GEOM_LOSS_WARMUP) -> float:
    return float(GEOM_LOSS_START_FRAC + (1.0 - GEOM_LOSS_START_FRAC) * min(max(float(step), 0.0) / float(warmup), 1.0))


def make_trainable_ema(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in trainable_named_params(model).items()}


def ema_to_cpu(ema: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in ema.items()}


def load_trainable_state(model: nn.Module, state: dict[str, torch.Tensor], device: torch.device) -> None:
    named = trainable_named_params(model)
    if set(state) != set(named):
        fail(f"可训练状态键不一致 missing={sorted(set(named)-set(state))[:3]} extra={sorted(set(state)-set(named))[:3]}")
    with torch.no_grad():
        for k, p in named.items():
            p.copy_(state[k].to(device))


def update_ema(ema: dict[str, torch.Tensor], model: nn.Module, decay: float = EMA_DECAY_DEFAULT) -> None:
    with torch.no_grad():
        w = 1.0 - float(decay)
        named = trainable_named_params(model)
        for k, e in ema.items():
            e.mul_(float(decay)).add_(named[k].detach(), alpha=w)


# ---------------------------------------------------------------------------
# A4 前向：S1/S2 冻结前缀，S3 适配 + stage3 + DPT 可微
# ---------------------------------------------------------------------------


def _stage2_info(ae: nn.Module, i_w2c: torch.Tensor, Ks: torch.Tensor) -> dict[str, Any]:
    from einops import rearrange
    v = int(i_w2c.shape[1])
    g = int(ae.group_size)
    if v % g != 0:
        fail(f"views={v} 不能被 group_size={g} 整除")
    return {
        "num_input_views": v,
        "w2c": rearrange(i_w2c, "b (g v) ... -> (b g) v ...", g=v // g, v=g),
        "Ks": rearrange(Ks, "b (g v) ... -> (b g) v ...", g=v // g, v=g),
        "attn2": ae.attention2,
    }


def _stage2_frozen_prefix(ae: nn.Module, x: torch.Tensor, i_w2c: torch.Tensor,
                          Ks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = ae._run_stage2_blocks(x, _stage2_info(ae, i_w2c, Ks))
    r = x[:, :ae.num_register_tokens]
    s2 = x[:, ae.num_register_tokens:]
    return x, r, s2


def _s3_adapt(x2: torch.Tensor, s2_patch: torch.Tensor, ae: nn.Module,
              h: int, w: int, v: int) -> torch.Tensor:
    from einops import rearrange
    r_tokens = ae.resize_block2(x2[:, :ae.num_register_tokens])
    h_patches = (h // ae.patch_size) // 2
    w_patches = (w // ae.patch_size) // 2
    i_tokens = rearrange(s2_patch, "b (hh ww) d -> b d hh ww", hh=h_patches, ww=w_patches)
    i_tokens = ae.merge_block2(i_tokens)
    i_tokens = rearrange(i_tokens, "b d hh ww -> b (hh ww) d",
                         hh=h_patches // 2, ww=w_patches // 2)
    x = torch.cat([r_tokens, i_tokens], dim=1)
    return rearrange(x, "(b v) l d -> b (v l) d", v=v)


def a4_forward(model: nn.Module, input_data: dict, target_data: dict | None = None,
               amp: bool = False, return_features: bool = False,
               train_modes: bool = True) -> tuple[Any, Any, dict[str, Any]]:
    """A4 前向，返回 (GaussianField, CameraBundle, features)。

    冻结前缀在 no_grad 下执行到 S2 最后一个 block；出 no_grad 后才调用
    merge_block2/resize_block2 与 stage3，保证 S3 输入适配器仍有梯度。
    """
    from contextlib import nullcontext
    set_a4_train_modes(model, bool(train_modes))
    ae = model.appearance_expert
    h, w = input_data["image"].shape[-2:]
    device = input_data["image"].device
    if target_data is None:
        target_data = {
            "fxfycxcy": input_data["fxfycxcy"][:, :2],
            "c2w": input_data["c2w"][:, :2],
        }
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (amp and device.type == "cuda") else nullcontext()
    with ctx:
        cameras = model._gt_cameras(input_data, target_data)
        raymap_images, Ks, i_w2c = model._build_raymap_input(
            input_data, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w,
        )
        v = int(raymap_images.shape[1])
        with torch.no_grad():
            x, s1_patch = ae._stage1_tokenize_and_encode(raymap_images)
            x2, s2_reg, s2_patch = _stage2_frozen_prefix(ae, x, i_w2c, Ks)
        # 关键边界：S3 输入适配在 no_grad 之外。
        x_s3 = _s3_adapt(x2, s2_patch, ae, h, w, v)
        s3_patch = ae._stage3_global_cross_view(x_s3, i_w2c, Ks)
        dpt_capture: list[torch.Tensor] = []
        hook = ae.dpt_head.register_forward_hook(lambda _m, _a, out: dpt_capture.append(out))
        try:
            g = ae._decode_gaussians(
                s1_patch, s2_patch, s3_patch,
                cameras.pred_i_fxfycxcy, cameras.pred_i_c2w, cameras.pred_t_c2w, h, w,
            )
        finally:
            hook.remove()
        if len(dpt_capture) != 1:
            fail(f"DPT hook 捕获 {len(dpt_capture)} 次，期望 1")
        dpt_out = dpt_capture[0]
    feats = {
        "s1_patch_tokens": s1_patch.detach(),
        "s2_patch_tokens": s2_patch.detach(),
        "s2_register_tokens": s2_reg.detach(),
        "s3_patch_tokens": s3_patch.detach() if not return_features else s3_patch,
        "dpt_out": dpt_out.detach() if not return_features else dpt_out,
        "h": int(h), "w": int(w), "v": int(v),
        "camera_bundle": cameras,
        "raymap_images": raymap_images.detach(),
        "Ks": Ks.detach(),
        "i_w2c": i_w2c.detach(),
    }
    return g, cameras, feats


def reference_forward_tokens(model: nn.Module, input_data: dict,
                             target_data: dict | None = None) -> dict[str, torch.Tensor]:
    """独立 E8 基准的冻结前段 token，返回 CPU 张量以便严格逐位对拍。"""
    _g, _cam, feats = a4_forward(model, input_data, target_data or input_data, amp=False,
                                 return_features=False, train_modes=False)
    return {
        "s1_patch_tokens": feats["s1_patch_tokens"].detach().cpu(),
        "s2_patch_tokens": feats["s2_patch_tokens"].detach().cpu(),
        "s2_register_tokens": feats["s2_register_tokens"].detach().cpu(),
    }


def original_full_forward(model: nn.Module, input_data: dict, target_data: dict) -> Any:
    with torch.no_grad():
        cameras = model._gt_cameras(input_data, target_data)
        rays, ks, w2c = model._build_raymap_input(input_data, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w)
        return model.appearance_expert.predict_gaussians(
            rays, w2c, ks, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w, cameras.pred_t_c2w,
        )


# ---------------------------------------------------------------------------
# 可微深度渲染与逐贡献 F
# ---------------------------------------------------------------------------


def recover_dist_map(xyz: torch.Tensor, i_c2w: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, n, _ = xyz.shape
    v = i_c2w.shape[1]
    if n != v * h * w:
        fail(f"xyz 点数 {n} != V·H·W={v*h*w} (V={v}, h={h}, w={w})")
    cam = i_c2w[:, :, :3, 3].to(xyz.dtype)
    rel = xyz.view(b, v, h, w, 3) - cam[:, :, None, None, :]
    return rel.norm(dim=-1)


def downsample_cells(x: torch.Tensor, stride: int) -> torch.Tensor:
    s = int(stride)
    if s <= 1:
        return x
    q = s // 2
    return x[..., q::s, q::s]


def _splat_opacity_for_view(g: Any, dirs: torch.Tensor, opacity_degree: int) -> torch.Tensor:
    from src.model.sh_eval import _spherical_harmonics
    coeffs = g.opacity[0][None]
    val = _spherical_harmonics(int(opacity_degree), dirs[None], coeffs)
    return val[0].sigmoid().squeeze(-1)


def rasterize_depth_or_z(g: Any, c2w: torch.Tensor, fxfycxcy: torch.Tensor,
                         h: int, w: int, near: float, far: float,
                         opacity_degree: int = 0, mode: str = "ray",
                         return_meta: bool = False) -> tuple[torch.Tensor, torch.Tensor, list[dict] | None]:
    from gsplat import rasterization
    from src.utils.camera_utils import fxfycxcy_to_K
    if mode not in ("ray", "z"):
        raise ValueError("mode 只能是 ray 或 z")
    # 接受 (T,4,4)/(1,T,4,4) 与 (T,4)/(1,T,4)；训练 cameras 为后者。
    c2w = c2w.float()
    fxfycxcy = fxfycxcy.float()
    if c2w.ndim == 4:
        if int(c2w.shape[0]) != 1:
            fail(f"rasterize 只支持 batch=1，收到 c2w={tuple(c2w.shape)}")
        c2w = c2w[0]
    if c2w.ndim != 3 or tuple(c2w.shape[-2:]) != (4, 4):
        fail(f"rasterize c2w 形状应为 (T,4,4) 或 (1,T,4,4)，收到 {tuple(c2w.shape)}")
    if fxfycxcy.ndim == 3:
        if int(fxfycxcy.shape[0]) != 1:
            fail(f"rasterize fxfycxcy batch 应为 1，收到 {tuple(fxfycxcy.shape)}")
        fxfycxcy = fxfycxcy[0]
    if fxfycxcy.ndim != 2 or int(fxfycxcy.shape[-1]) != 4 or int(fxfycxcy.shape[0]) != int(c2w.shape[0]):
        fail(f"rasterize fxfycxcy 形状应为 (T,4)，收到 {tuple(fxfycxcy.shape)} c2w.T={int(c2w.shape[0])}")
    T = int(c2w.shape[0])
    xyz = g.xyz[0].float()
    rot = g.rotation[0].float()
    scales = g.scale[0].float().exp()
    w2c = c2w.inverse()
    Ks = fxfycxcy_to_K(fxfycxcy)
    ed = torch.zeros(T, h, w, device=xyz.device, dtype=torch.float32)
    al = torch.zeros_like(ed)
    metas: list[dict] | None = [] if return_meta else None
    bg = torch.zeros(1, 1, device=xyz.device)
    with torch.autocast(device_type="cuda", enabled=False):
        for t in range(T):
            dirs = xyz - c2w[t, :3, 3][None, :]
            opac = _splat_opacity_for_view(g, dirs, opacity_degree).squeeze(-1).float()
            val = dirs.norm(dim=-1) if mode == "ray" else (dirs * c2w[t, :3, 2][None, :]).sum(-1)
            render, alpha, meta = rasterization(
                xyz, rot, scales, opac, val.to(torch.float32)[:, None],
                w2c[t:t + 1], Ks[t:t + 1], w, h,
                near_plane=float(near), far_plane=float(far),
                sh_degree=None, packed=False, absgrad=False, sparse_grad=False,
                render_mode="RGB", backgrounds=bg, rasterize_mode="classic",
            )
            a = alpha[0, ..., 0].to(torch.float32)
            ed[t] = render[0, ..., 0].to(torch.float32) / a.clamp_min(1e-6)
            al[t] = a
            if metas is not None:
                metas.append(meta)
    return ed, al, metas


def _as_meta_fields(meta: dict, n_gaussians: int, device: torch.device):
    means = meta["means2d"]
    conics = meta["conics"]
    opac = meta["opacities"]
    if means.ndim >= 3:
        means = means.reshape(-1, n_gaussians, 2)[0]
        conics = conics.reshape(-1, n_gaussians, 3)[0]
        opac = opac.reshape(-1, n_gaussians)[0]
    else:
        means = means.reshape(n_gaussians, 2)
        conics = conics.reshape(n_gaussians, 3)
        opac = opac.reshape(n_gaussians)
    ids = torch.remainder(meta["flatten_ids"].to(device=device, dtype=torch.long).reshape(-1), n_gaussians)
    offs = meta["isect_offsets"].to(device=device, dtype=torch.long)
    return means.to(torch.float32), conics.to(torch.float32), opac.to(torch.float32), ids, offs


_TILE_FILTER_LOGGED = [False]


def tile_visible_contributions(
    means2d: torch.Tensor,
    conics: torch.Tensor,
    opacities: torch.Tensor,
    flatten_ids: torch.Tensor,
    isect_offsets: torch.Tensor,
    gauss_dist: torch.Tensor,
    gt_depth: torch.Tensor,
    tau: torch.Tensor,
    image_size: tuple[int, int],
    soft: bool = False,
    tile_size: int = TILE_SIZE,
    return_by_gauss: bool = False,
    tile_chunk_cap: int = 2_000_000,
    pixel_mask: torch.Tensor | None = None,
):
    """按 gsplat tile 序列与真实 alpha 合成计算可见前方贡献 F 和 A。

    返回 (F_map, A_map, by_gauss)。F 小图精确定义见方案 §4.3：
    w_i = T_i * a_i，F(p)=sum_i w_i * 1[d_i < D(p)-tau(p)]；
    soft=True 时用中心 D-tau、尺度 tau/4 的 sigmoid。
    """
    H, W = image_size
    N = int(means2d.shape[0])
    dev = means2d.device
    if flatten_ids.numel() == 0:
        z = means2d.sum() * 0.0
        f = torch.zeros(H, W, device=dev, dtype=torch.float32) + z
        a = torch.zeros_like(f)
        by = torch.zeros(N, device=dev, dtype=torch.float32) if return_by_gauss else None
        return f, a, by
    tw = (W + tile_size - 1) // tile_size
    th = (H + tile_size - 1) // tile_size
    offs = isect_offsets.reshape(-1, th, tw)[0].reshape(-1).long() if isect_offsets.numel() != th * tw else isect_offsets.reshape(-1).long()
    starts = offs
    ends = torch.cat([starts[1:], torch.tensor([flatten_ids.numel()], device=dev, dtype=torch.long)])
    lens = ends - starts
    nonempty = torch.nonzero(lens > 0, as_tuple=False).reshape(-1)
    if pixel_mask is not None:
        # 只算被 mask 命中的 tile：调用方只读 Fm[mask]，tile 之间互不影响，
        # 未算的像素保持 0，与全图算完再取 mask 逐位一致（省掉 90%+ tile 循环）。
        mm = pixel_mask.to(dev).bool().contiguous()
        ph, pw = th * tile_size, tw * tile_size
        if tuple(mm.shape[-2:]) != (ph, pw):
            pad = torch.zeros(ph, pw, device=dev, dtype=torch.bool)
            pad[:H, :W] = mm
            mm = pad
        hit = mm.reshape(th, tile_size, tw, tile_size).any(dim=(1, 3)).reshape(-1)
        nonempty = nonempty[hit[nonempty]]
    f_flat = torch.zeros(H * W, device=dev, dtype=torch.float32)
    a_flat = torch.zeros_like(f_flat)
    by = torch.zeros(N, device=dev, dtype=torch.float32) if return_by_gauss else None
    if nonempty.numel() == 0:
        z = means2d.sum() * 0.0
        return f_flat.view(H, W) + z, a_flat.view(H, W), by
    ys, xs = torch.meshgrid(torch.arange(tile_size, device=dev),
                            torch.arange(tile_size, device=dev), indexing="ij")
    pix_off = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1).float() + 0.5
    P = tile_size * tile_size
    max_len_all = int(lens[nonempty].max().item())
    per_chunk = max(1, min(32, int(tile_chunk_cap) // max(1, P * max_len_all)))
    if pixel_mask is not None and not _TILE_FILTER_LOGGED[0]:
        _TILE_FILTER_LOGGED[0] = True
        print(f"🔍 face-tile 过滤: tiles={int(nonempty.numel())}/{int(lens.numel())} "
              f"Kmax={max_len_all} per_chunk={per_chunk}", flush=True)
    for bi in range(0, int(nonempty.numel()), per_chunk):
        tids = nonempty[bi:bi + per_chunk]
        st = starts[tids]
        ln = lens[tids]
        K = int(ln.max().item())
        ar = torch.arange(K, device=dev)[None, :]
        valid = ar < ln[:, None]
        pos = torch.clamp(st[:, None] + ar, max=flatten_ids.numel() - 1)
        gid = flatten_ids[pos]
        means = means2d[gid]
        con = conics[gid]
        opa = opacities[gid]
        gd = gauss_dist[gid]
        tx = torch.remainder(tids, tw).float()
        ty = torch.div(tids, tw, rounding_mode="floor").float()
        pix = torch.stack([tx * tile_size, ty * tile_size], dim=-1)[:, None, :] + pix_off[None, :, :]
        px, py = pix[..., 0], pix[..., 1]
        pix_in = (px < W) & (py < H)
        pxi = torch.clamp(px.long(), 0, W - 1)
        pyi = torch.clamp(py.long(), 0, H - 1)
        dx = px[:, :, None] - means[:, None, :, 0]
        dy = py[:, :, None] - means[:, None, :, 1]
        c0, c1, c2 = con[:, None, :, 0], con[:, None, :, 1], con[:, None, :, 2]
        sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
        raw = opa[:, None, :] * torch.exp(-sigma)
        enabled = valid[:, None, :] & (sigma >= 0.0) & (raw >= ALPHA_THRESHOLD)
        alpha = torch.clamp_max(raw, ALPHA_MAX) * enabled.float()
        keep = 1.0 - alpha
        pref = torch.cumprod(keep, dim=-1)
        t_pre = torch.cat([torch.ones_like(pref[..., :1]), pref[..., :-1]], dim=-1)
        # 与 gsplat CUDA 一致：next_T<=1e-4 时当前点及之后都不贡献。
        stop = enabled & (t_pre * keep <= TRANSMITTANCE_STOP)
        stopped = torch.cumsum(stop.to(torch.int32), dim=-1) > 0
        include = enabled & (~stopped)
        w = t_pre * alpha * include.float()
        Dp = gt_depth[pyi, pxi][:, :, None]
        tp = tau[pyi, pxi][:, :, None].clamp_min(1e-8)
        if soft:
            front = torch.sigmoid(((Dp - tp) - gd[:, None, :]) / (tp * 0.25))
        else:
            front = (gd[:, None, :] < (Dp - tp)).float()
        contrib = (w * front) * pix_in[:, :, None].float()
        f_tile = contrib.sum(dim=-1)
        a_tile = w.sum(dim=-1) * pix_in.float()
        pix_flat = (pyi * W + pxi).reshape(-1)
        f_flat = f_flat.index_add(0, pix_flat, f_tile.reshape(-1))
        a_flat = a_flat.index_add(0, pix_flat, a_tile.reshape(-1))
        if by is not None:
            by = by.index_add(0, gid.reshape(-1), contrib.sum(dim=1).reshape(-1))
    return f_flat.view(H, W), a_flat.view(H, W), by


def visible_front_from_meta(meta: dict, n_gaussians: int, gauss_dist: torch.Tensor,
                            gt_depth: torch.Tensor, tau: torch.Tensor,
                            image_size: tuple[int, int], soft: bool = False,
                            return_by_gauss: bool = False,
                            pixel_mask: torch.Tensor | None = None):
    means, conics, opac, ids, offs = _as_meta_fields(meta, n_gaussians, gt_depth.device)
    return tile_visible_contributions(
        means, conics, opac, ids, offs, gauss_dist, gt_depth, tau,
        image_size, soft=soft, tile_size=int(meta.get("tile_size", TILE_SIZE)),
        return_by_gauss=return_by_gauss, pixel_mask=pixel_mask,
    )


def explicit_image_contributions(means2d: torch.Tensor, conics: torch.Tensor,
                                 opacities: torch.Tensor, depths: torch.Tensor,
                                 gauss_dist: torch.Tensor, gt_depth: torch.Tensor,
                                 tau: torch.Tensor, soft: bool = False,
                                 return_by_gauss: bool = False):
    """显式逐像素按深度排序的参考合成（小图对拍用）。"""
    H, W = gt_depth.shape[-2:]
    dev = means2d.device
    N = int(means2d.shape[0])
    ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1).float() + 0.5
    order = torch.argsort(depths.detach(), stable=True)
    ms, cs, os_, ds = means2d[order], conics[order], opacities[order], gauss_dist[order]
    dx = pix[:, None, 0] - ms[None, :, 0]
    dy = pix[:, None, 1] - ms[None, :, 1]
    sigma = 0.5 * (cs[None, :, 0] * dx * dx + cs[None, :, 2] * dy * dy) + cs[None, :, 1] * dx * dy
    raw = os_[None, :] * torch.exp(-sigma)
    enabled = (sigma >= 0.0) & (raw >= ALPHA_THRESHOLD)
    alpha = torch.clamp_max(raw, ALPHA_MAX) * enabled.float()
    keep = 1.0 - alpha
    pref = torch.cumprod(keep, dim=-1)
    t_pre = torch.cat([torch.ones_like(pref[..., :1]), pref[..., :-1]], dim=-1)
    stop = enabled & (t_pre * keep <= TRANSMITTANCE_STOP)
    stopped = torch.cumsum(stop.to(torch.int32), dim=-1) > 0
    w = t_pre * alpha * (enabled & (~stopped)).float()
    Dp = gt_depth.reshape(-1)[:, None]
    tp = tau.reshape(-1)[:, None].clamp_min(1e-8)
    front = torch.sigmoid(((Dp - tp) - ds[None, :]) / (tp * 0.25)) if soft else (ds[None, :] < (Dp - tp)).float()
    contrib = w * front
    Fm = contrib.sum(-1).view(H, W)
    Am = w.sum(-1).view(H, W)
    ED = (w * ds[None, :]).sum(-1).view(H, W) / Am.clamp_min(1e-8)
    by = None
    if return_by_gauss:
        by = torch.zeros(N, device=dev, dtype=torch.float32).index_add(0, order, contrib.sum(0))
    return Fm, Am, by, ED


LARGE_RADIUS_PX = 16.0
BREAKDOWN_KEYS = ("all", "front", "in_tol", "off", "large")


def sigma_px_from_conics(conics: torch.Tensor) -> torch.Tensor:
    """1-sigma projected radius in pixels from gsplat conics (A, B, C)."""
    c0, c1, c2 = conics[..., 0], conics[..., 1], conics[..., 2]
    tr = c0 + c2
    disc = torch.sqrt(((c0 - c2) ** 2 + 4.0 * c1 * c1).clamp_min(0.0))
    lam_min = 0.5 * (tr - disc)
    return lam_min.clamp_min(1e-12).rsqrt()


def _breakdown_tensors(w, gd, Dp, tp, pix_in, large_flag):
    """Split compositing weights w (...,K) into the five contribution classes."""
    diff = gd - Dp
    front = (gd < (Dp - tp)).float()
    in_tol = (diff.abs() <= tp).float()
    off = (diff.abs() > tp).float()
    pin = pix_in.float()
    return {
        "all": w * pin,
        "front": w * front * pin,
        "in_tol": w * in_tol * pin,
        "off": w * off * pin,
        "large": w * large_flag.float() * pin,
    }


def explicit_contribution_breakdown(means2d: torch.Tensor, conics: torch.Tensor,
                                    opacities: torch.Tensor, depths: torch.Tensor,
                                    gauss_dist: torch.Tensor, gt_depth: torch.Tensor,
                                    tau: torch.Tensor, large_px: float = LARGE_RADIUS_PX,
                                    pixel_mask: torch.Tensor | None = None):
    """Explicit per-pixel depth-sorted compositing breakdown (reference).

    Returns (maps, by) where both are dicts over BREAKDOWN_KEYS:
      all     sum_p w_i                         (all visible compositing weight)
      front   sum_p w_i * 1[d_i < D - tau]      (old F semantics)
      in_tol  sum_p w_i * 1[|d_i - D| <= tau]   (near-surface, includes large spheres)
      off     sum_p w_i * 1[|d_i - D| > tau]    (off-plane both directions)
      large   sum_p w_i * 1[sigma_px_i > large_px]  (contribution of large-radius gaussians)
    maps are (H, W); by are (N,) per-gaussian sums (in original gaussian order).
    """
    H, W = gt_depth.shape[-2:]
    dev = means2d.device
    N = int(means2d.shape[0])
    ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1).float() + 0.5
    order = torch.argsort(depths.detach(), stable=True)
    ms, cs, os_, ds = means2d[order], conics[order], opacities[order], gauss_dist[order]
    dx = pix[:, None, 0] - ms[None, :, 0]
    dy = pix[:, None, 1] - ms[None, :, 1]
    sigma = 0.5 * (cs[None, :, 0] * dx * dx + cs[None, :, 2] * dy * dy) + cs[None, :, 1] * dx * dy
    raw = os_[None, :] * torch.exp(-sigma)
    enabled = (sigma >= 0.0) & (raw >= ALPHA_THRESHOLD)
    alpha = torch.clamp_max(raw, ALPHA_MAX) * enabled.float()
    keep = 1.0 - alpha
    pref = torch.cumprod(keep, dim=-1)
    t_pre = torch.cat([torch.ones_like(pref[..., :1]), pref[..., :-1]], dim=-1)
    stop = enabled & (t_pre * keep <= TRANSMITTANCE_STOP)
    stopped = torch.cumsum(stop.to(torch.int32), dim=-1) > 0
    w = t_pre * alpha * (enabled & (~stopped)).float()
    Dp = gt_depth.reshape(-1)[:, None]
    tp = tau.reshape(-1)[:, None].clamp_min(1e-8)
    sig = sigma_px_from_conics(cs)
    cats = _breakdown_tensors(w, ds[None, :], Dp, tp, torch.ones(w.shape[0], 1, device=dev),
                              (sig > float(large_px))[None, :])
    if pixel_mask is not None:
        m = pixel_mask.reshape(-1).to(dev).bool()
    else:
        m = None
    maps, by = {}, {}
    for k in BREAKDOWN_KEYS:
        v = cats[k]
        maps[k] = v.sum(-1).view(H, W)
        contrib = v.sum(0)
        if m is not None:
            contrib = contrib * m.float()
            maps[k] = maps[k] * m.view(H, W).float()
        by[k] = torch.zeros(N, device=dev, dtype=torch.float32).index_add(0, order, contrib)
    return maps, by


def tile_contribution_breakdown(means2d: torch.Tensor, conics: torch.Tensor,
                                opacities: torch.Tensor, flatten_ids: torch.Tensor,
                                isect_offsets: torch.Tensor, gauss_dist: torch.Tensor,
                                gt_depth: torch.Tensor, tau: torch.Tensor,
                                image_size: tuple[int, int],
                                large_px: float = LARGE_RADIUS_PX,
                                tile_size: int = TILE_SIZE, tile_chunk_cap: int = 2_000_000,
                                pixel_mask: torch.Tensor | None = None):
    """Tile-based token-by-token compositing breakdown (same semantics as explicit)."""
    H, W = image_size
    N = int(means2d.shape[0])
    dev = means2d.device
    keys = BREAKDOWN_KEYS
    maps_flat = {k: torch.zeros(H * W, device=dev, dtype=torch.float32) for k in keys}
    by = {k: torch.zeros(N, device=dev, dtype=torch.float32) for k in keys}
    if flatten_ids.numel() == 0:
        return {k: v.view(H, W) for k, v in maps_flat.items()}, by
    tw = (W + tile_size - 1) // tile_size
    th = (H + tile_size - 1) // tile_size
    offs = (isect_offsets.reshape(-1, th, tw)[0].reshape(-1).long()
            if isect_offsets.numel() != th * tw else isect_offsets.reshape(-1).long())
    starts = offs
    ends = torch.cat([starts[1:], torch.tensor([flatten_ids.numel()], device=dev, dtype=torch.long)])
    lens = ends - starts
    nonempty = torch.nonzero(lens > 0, as_tuple=False).reshape(-1)
    if pixel_mask is not None:
        mm = pixel_mask.to(dev).bool().contiguous()
        ph, pw = th * tile_size, tw * tile_size
        if tuple(mm.shape[-2:]) != (ph, pw):
            pad = torch.zeros(ph, pw, device=dev, dtype=torch.bool)
            pad[:H, :W] = mm
            mm = pad
        hit = mm.reshape(th, tile_size, tw, tile_size).any(dim=(1, 3)).reshape(-1)
        nonempty = nonempty[hit[nonempty]]
    if nonempty.numel() == 0:
        return {k: v.view(H, W) for k, v in maps_flat.items()}, by
    ys, xs = torch.meshgrid(torch.arange(tile_size, device=dev),
                            torch.arange(tile_size, device=dev), indexing="ij")
    pix_off = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1).float() + 0.5
    P = tile_size * tile_size
    max_len_all = int(lens[nonempty].max().item())
    per_chunk = max(1, min(32, int(tile_chunk_cap) // max(1, P * max_len_all)))
    for bi in range(0, int(nonempty.numel()), per_chunk):
        tids = nonempty[bi:bi + per_chunk]
        st = starts[tids]
        ln = lens[tids]
        K = int(ln.max().item())
        ar = torch.arange(K, device=dev)[None, :]
        valid = ar < ln[:, None]
        pos = torch.clamp(st[:, None] + ar, max=flatten_ids.numel() - 1)
        gid = flatten_ids[pos]
        means = means2d[gid]
        con = conics[gid]
        opa = opacities[gid]
        gd = gauss_dist[gid]
        tx = torch.remainder(tids, tw).float()
        ty = torch.div(tids, tw, rounding_mode="floor").float()
        pix = torch.stack([tx * tile_size, ty * tile_size], dim=-1)[:, None, :] + pix_off[None, :, :]
        px, py = pix[..., 0], pix[..., 1]
        pix_in = (px < W) & (py < H)
        pxi = torch.clamp(px.long(), 0, W - 1)
        pyi = torch.clamp(py.long(), 0, H - 1)
        dx = px[:, :, None] - means[:, None, :, 0]
        dy = py[:, :, None] - means[:, None, :, 1]
        c0, c1, c2 = con[:, None, :, 0], con[:, None, :, 1], con[:, None, :, 2]
        sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
        raw = opa[:, None, :] * torch.exp(-sigma)
        enabled = (sigma >= 0.0) & (raw >= ALPHA_THRESHOLD) & valid[:, None, :]
        alpha = torch.clamp_max(raw, ALPHA_MAX) * enabled.float()
        keep = 1.0 - alpha
        pref = torch.cumprod(keep, dim=-1)
        t_pre = torch.cat([torch.ones_like(pref[..., :1]), pref[..., :-1]], dim=-1)
        stop = enabled & (t_pre * keep <= TRANSMITTANCE_STOP)
        stopped = torch.cumsum(stop.to(torch.int32), dim=-1) > 0
        w = t_pre * alpha * (enabled & (~stopped)).float()
        Dp = gt_depth[pyi, pxi][:, :, None]
        tp = tau[pyi, pxi][:, :, None].clamp_min(1e-8)
        sig = sigma_px_from_conics(con)                       # (tiles, K)
        large_flag = (sig > float(large_px))[:, None, :].expand_as(w)
        cats = _breakdown_tensors(w, gd[:, None, :], Dp, tp, pix_in[:, :, None], large_flag)
        pix_flat = (pyi * W + pxi).reshape(-1)
        gid_flat = gid.reshape(-1)
        for k in keys:
            v = cats[k]
            maps_flat[k] = maps_flat[k].index_add(0, pix_flat, v.sum(-1).reshape(-1))
            by[k] = by[k].index_add(0, gid_flat, v.sum(1).reshape(-1))
    return {k: v.view(H, W) for k, v in maps_flat.items()}, by


def visible_contribution_breakdown_from_meta(meta: dict, n_gaussians: int,
                                             gauss_dist: torch.Tensor, gt_depth: torch.Tensor,
                                             tau: torch.Tensor, image_size: tuple[int, int],
                                             large_px: float = LARGE_RADIUS_PX,
                                             pixel_mask: torch.Tensor | None = None):
    means, conics, opac, ids, offs = _as_meta_fields(meta, n_gaussians, gt_depth.device)
    return tile_contribution_breakdown(
        means, conics, opac, ids, offs, gauss_dist, gt_depth, tau, image_size,
        large_px=large_px, tile_size=int(meta.get("tile_size", TILE_SIZE)), pixel_mask=pixel_mask)


def tau_from_depth(gt_depth_norm: torch.Tensor, scale_f: torch.Tensor | float) -> torch.Tensor:
    sf = torch.as_tensor(scale_f, device=gt_depth_norm.device, dtype=torch.float32)
    return torch.maximum(0.01 * sf, 0.005 * gt_depth_norm)


# ---------------------------------------------------------------------------
# 四项几何损失
# ---------------------------------------------------------------------------


def _weighted_view_mean(values: torch.Tensor, weight: torch.Tensor):
    """values/weight: (V,H,W) -> (逐视角平均标量, 每视角权重和, 有效视角 mask)。"""
    denom = weight.reshape(weight.shape[0], -1).sum(dim=1)
    valid_v = denom > 0
    if values.numel() == 0 or not bool(valid_v.any()):
        return values.sum() * 0.0, denom, valid_v
    per = (values.reshape(values.shape[0], -1) * weight.reshape(weight.shape[0], -1)).sum(dim=1) / denom.clamp_min(1e-12)
    return per[valid_v].mean(), denom, valid_v


def geometry_loss_terms(model: nn.Module, g: Any, cameras: Any, sample: dict[str, Any],
                        coefficients: dict[str, float] | None = None,
                        step: int | None = None, *, probe_trace=None) -> dict[str, Any]:
    """计算单样本四项原始几何损失及加权总损失（B=1，depth 为归一化场景单位）。"""
    src = sample.get("source", "ue")
    if isinstance(src, (list, tuple)):
        src = src[0]
    src = str(src)
    dev = g.xyz.device
    inp_depth = sample["input_depth"].to(dev).float()
    inp_valid = sample["input_depth_valid"].to(dev).bool()
    inp_face = sample.get("input_face_mask")
    inp_face = inp_face.to(dev).bool() if inp_face is not None else torch.zeros_like(inp_valid)
    ae = model.appearance_expert
    h, w = int(model.height), int(model.width)
    stride = int(getattr(ae, "gaussian_stride", 1) or 1)
    gh, gw = h // stride, w // stride
    dist_cell = recover_dist_map(g.xyz, cameras.pred_i_c2w, gh, gw)
    gt_cell = downsample_cells(inp_depth, stride)
    val_cell = downsample_cells(inp_valid, stride)
    face_cell = downsample_cells(inp_face, stride) if inp_face.numel() else torch.zeros_like(val_cell)
    if tuple(gt_cell.shape) != tuple(dist_cell.shape):
        fail(f"输入深度降采样形状 {tuple(gt_cell.shape)} != dist {tuple(dist_cell.shape)}")
    face_ok = (face_cell & val_cell) if src == "ue" else torch.zeros_like(val_cell)
    weights = val_cell.float() * (1.0 + 3.0 * face_ok.float())
    err_in = (dist_cell - gt_cell).abs() / float(model.max_dist)
    loss_in, _w_in_v, valid_in_v = _weighted_view_mean(err_in[0], weights[0])
    n_in_valid = int(val_cell[0].sum().item())
    n_in_face = int(face_ok[0].sum().item())

    zero = g.xyz.sum() * 0.0
    loss_depth = zero
    loss_cov = zero
    loss_front = zero
    n_tgt_valid = n_tgt_face = n_front_pix = 0

    has_targets = sample.get("has_targets", False)
    if isinstance(has_targets, (list, tuple)):
        has_targets = has_targets[0]
    has_targets = bool(has_targets.item() if torch.is_tensor(has_targets) else has_targets)
    if has_targets and src in ("ue", "hypersim") and "target_depth" in sample:
        target_depth = sample["target_depth"].to(dev).float()
        target_valid = sample["target_depth_valid"].to(dev).bool()
        target_face = sample.get("target_face_mask")
        target_face = target_face.to(dev).bool() if target_face is not None else torch.zeros_like(target_valid)
        if target_depth.ndim == 5:
            target_depth = target_depth[:, :, 0]
        if target_valid.ndim == 5:
            target_valid = target_valid[:, :, 0]
        if target_face.ndim == 5:
            target_face = target_face[:, :, 0]
        if target_depth.shape[-1] == 1 and target_depth.ndim == 4:
            target_depth = target_depth[..., 0]
        if target_valid.shape[-1] == 1 and target_valid.ndim == 4:
            target_valid = target_valid[..., 0]
        if target_face.shape[-1] == 1 and target_face.ndim == 4:
            target_face = target_face[..., 0]
        c2w_t = cameras.pred_t_c2w[0]
        fxfy_t = cameras.pred_t_fxfycxcy[0]
        ed, al, metas = rasterize_depth_or_z(
            g, cameras.pred_t_c2w, cameras.pred_t_fxfycxcy, h, w,
            float(model.near_plane), float(model.far_plane),
            int(model.opacity_degree), mode="ray", return_meta=True,
        )
        if probe_trace is not None:
            probe_trace["render"] = state_sha256({"depth": ed, "alpha": al})
        d_gt = target_depth[0]
        v_gt = target_valid[0]
        face_gt = (target_face[0] & v_gt) if src == "ue" else torch.zeros_like(v_gt)
        n_tgt_valid = int(v_gt.sum().item())
        n_tgt_face = int(face_gt.sum().item())
        # 目标渲染深度：可靠 GT 且 alpha>0.05；低覆盖不进入深度项，但进入覆盖项。
        w_depth = (v_gt & (al > DEPTH_ALPHA_MIN)).float() * (1.0 + 3.0 * face_gt.float())
        sd = F.smooth_l1_loss((ed - d_gt) / float(model.max_dist), torch.zeros_like(ed),
                              reduction="none", beta=DEPTH_SMOOTH_BETA)
        loss_depth, _, _ = _weighted_view_mean(sd, w_depth)
        w_cov = v_gt.float() * (1.0 + 3.0 * face_gt.float())
        loss_cov, _, _ = _weighted_view_mean(torch.relu(COVERAGE_GOAL - al), w_cov)
        if src == "ue" and bool(face_gt.any()):
            sf = sample.get("input_depth_scale_f", 1.0)
            if torch.is_tensor(sf):
                sf = float(sf.reshape(-1)[0].item())
            else:
                sf = float(sf)
            tau = tau_from_depth(d_gt, sf)
            vals = []
            for t in range(ed.shape[0]):
                if not bool(face_gt[t].any()):
                    continue
                dirs = g.xyz[0] - c2w_t[t, :3, 3][None, :]
                gd = dirs.norm(dim=-1)
                m = face_gt[t]
                Fm, Am, _ = visible_front_from_meta(
                    metas[t], int(g.xyz.shape[1]), gd, d_gt[t], tau[t], (h, w),
                    soft=True, return_by_gauss=False, pixel_mask=m,
                )
                vals.append(Fm[m].mean())
                n_front_pix += int(m.sum().item())
            if vals:
                loss_front = torch.stack(vals).mean()

    coeff = dict(coefficients or {})
    ramp = geometry_loss_ramp(int(step), GEOM_LOSS_WARMUP) if step is not None else 1.0
    c_in = float(coeff.get("input_distance", INPUT_DIST_WEIGHT))
    c_depth = float(coeff.get("target_depth", 0.0)) * ramp
    c_cov = float(coeff.get("target_coverage", 0.0)) * ramp
    c_front = float(coeff.get("face_front", 0.0)) * ramp
    total = c_in * loss_in
    if has_targets and src in ("ue", "hypersim"):
        total = total + c_depth * loss_depth + c_cov * loss_cov
    if src == "ue" and has_targets:
        total = total + c_front * loss_front
    stats = {
        "source": src,
        "n_input_valid": n_in_valid,
        "n_input_face": n_in_face,
        "n_input_valid_views": int(valid_in_v.sum().item()),
        "n_target_valid": n_tgt_valid,
        "n_target_face": n_tgt_face,
        "n_front_pix": n_front_pix,
        "has_targets": bool(has_targets),
        "loss_ramp": float(ramp),
    }
    return {
        "raw": {
            "input_distance": loss_in,
            "target_depth": loss_depth,
            "target_coverage": loss_cov,
            "face_front": loss_front,
        },
        "total": total,
        "stats": stats,
        "coefficients_effective": {
            "input_distance": c_in, "target_depth": c_depth,
            "target_coverage": c_cov, "face_front": c_front,
        },
    }


def safe_grad_norm(params: Sequence[nn.Parameter]) -> float:
    vals = []
    for p in params:
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            fail("梯度含 NaN/Inf")
        vals.append(p.grad.detach().float().pow(2).sum())
    if not vals:
        return 0.0
    return float(torch.stack(vals).sum().sqrt())


def grad_norm_autograd(loss: torch.Tensor, params: Sequence[nn.Parameter]) -> float:
    if not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    vals = [g.detach().float().pow(2).sum() for g in grads if g is not None]
    return float(torch.stack(vals).sum().sqrt()) if vals else 0.0


def calibrate_loss_coefficients(model: nn.Module, samples: Sequence[dict[str, Any]],
                                dpt_params: Sequence[nn.Parameter] | None = None) -> dict[str, Any]:
    """按 §3.1：三项新增损失相对“输入距离项×1000”的同组 DPT 梯度中位数标定。"""
    if dpt_params is None:
        dpt_params = [p for p in model.dpt_head.parameters() if p.requires_grad]
    rows = []
    for i, sample in enumerate(samples):
        t_start = time.time()
        set_a4_train_modes(model, True)
        model.zero_grad(set_to_none=True)
        inp = {"image": sample["input_image"], "fxfycxcy": sample["input_fxfycxcy"], "c2w": sample["input_c2w"]}
        tgt = {"fxfycxcy": sample.get("target_fxfycxcy", sample["input_fxfycxcy"][:, :2]),
               "c2w": sample.get("target_c2w", sample["input_c2w"][:, :2])}
        g, cams, _ = a4_forward(model, inp, tgt, amp=False, train_modes=True)
        t_fwd = time.time()
        terms = geometry_loss_terms(model, g, cams, sample, coefficients=None, step=None)
        t_terms = time.time()
        raw = terms["raw"]
        n_in = grad_norm_autograd(raw["input_distance"] * INPUT_DIST_WEIGHT, dpt_params)
        t_gin = time.time()
        n_depth = grad_norm_autograd(raw["target_depth"], dpt_params) if terms["stats"]["has_targets"] else 0.0
        t_gdepth = time.time()
        n_cov = grad_norm_autograd(raw["target_coverage"], dpt_params) if terms["stats"]["has_targets"] else 0.0
        t_gcov = time.time()
        n_front = grad_norm_autograd(raw["face_front"], dpt_params) if terms["stats"]["n_front_pix"] > 0 else 0.0
        t_gfront = time.time()
        print(f"⏱ calibrate[{terms['stats']['source']}] fwd={t_fwd - t_start:.1f}s "
              f"terms={t_terms - t_fwd:.1f}s g_in={t_gin - t_terms:.1f}s "
              f"g_depth={t_gdepth - t_gin:.1f}s g_cov={t_gcov - t_gdepth:.1f}s "
              f"g_front={t_gfront - t_gcov:.1f}s n_front_pix={terms['stats']['n_front_pix']}", flush=True)
        rows.append({"index": i, "source": terms["stats"]["source"], "input_norm": n_in,
                     "depth_norm": n_depth, "coverage_norm": n_cov, "front_norm": n_front,
                     "stats": terms["stats"]})
        del g, terms
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def med(key: str):
        vals = [float(r[key]) for r in rows if math.isfinite(float(r[key])) and float(r[key]) > 0]
        return float(np.median(vals)) if vals else None

    ref = med("input_norm")
    if ref is None:
        fail("输入距离梯度参考为 0，无法标定")
    out = {"rows": rows, "reference_input_grad_median": ref, "coefficients": {}}
    for key, rkey, ratio in (("target_depth", "depth_norm", DEPTH_TARGET_RATIO),
                             ("target_coverage", "coverage_norm", COVERAGE_TARGET_RATIO),
                             ("face_front", "front_norm", FACE_FRONT_TARGET_RATIO)):
        m = med(rkey)
        out[f"{key}_grad_median"] = m
        out["coefficients"][key] = None if m is None else float(ratio * ref / m)
    out["coefficients"]["input_distance"] = INPUT_DIST_WEIGHT
    out["ratios"] = {"target_depth": DEPTH_TARGET_RATIO,
                     "target_coverage": COVERAGE_TARGET_RATIO,
                     "face_front": FACE_FRONT_TARGET_RATIO}
    return out


# ---------------------------------------------------------------------------
# 导出 / 冻结核验
# ---------------------------------------------------------------------------


def export_full_state(base_state: dict[str, torch.Tensor], model: nn.Module,
                      ema: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """从 E8 固定底表 + 当前/EMA 可训练参数组装原模型 strict 可加载的完整 state_dict。"""
    src = ema if ema is not None else trainable_named_params(model)
    sd = {k: v.detach().cpu().clone() for k, v in base_state.items()}
    base_head = base_state["gaussian_decoder.1.weight"].to(torch.float32)
    geom_key = next((k for k in src if k.endswith("parametrizations.weight.0.geom")), None)
    if geom_key is not None:
        ids = geom_row_ids(base_head.shape[0], device="cpu")
        g = src[geom_key].detach().cpu().to(base_head.dtype)
        if tuple(g.shape) != (GEOM_ROW_COUNT, base_head.shape[1]):
            fail(f"几何行状态形状异常 {tuple(g.shape)}")
        sd["gaussian_decoder.1.weight"] = base_head.index_copy(0, ids, g)
    for k, v in src.items():
        if k == geom_key or k == "gaussian_decoder.1.weight" or "parametrizations" in k:
            continue
        if k not in sd:
            fail(f"导出时找不到原键 {k}")
        if tuple(sd[k].shape) != tuple(v.shape):
            fail(f"导出参数形状不一致 {k}: {tuple(sd[k].shape)} vs {tuple(v.shape)}")
        sd[k] = v.detach().cpu().clone()
    if set(sd) != set(base_state):
        fail(f"导出 state 键集合变化 missing={sorted(set(base_state)-set(sd))[:3]} extra={sorted(set(sd)-set(base_state))[:3]}")
    return sd


def snapshot_buffers(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: b.detach().cpu().clone() for n, b in model.named_buffers()}


def _nonpersistent_buffer_names(model: nn.Module) -> set[str]:
    names = set()
    for mod_name, mod in model.named_modules():
        if hasattr(mod, "_non_persistent_buffers_set"):
            for b in mod._non_persistent_buffers_set:
                names.add(f"{mod_name}.{b}" if mod_name else b)
    return names


def verify_frozen_state(model: nn.Module, base_state: dict[str, torch.Tensor],
                        initial_buffers: dict[str, torch.Tensor]) -> dict[str, Any]:
    """对比 E8 state、全部 buffer（含非持久）与 SH 192 行，要求逐元素/逐位 0 差。"""
    base = {k: v.detach().cpu() for k, v in base_state.items()}
    mismatches = []
    frozen_params = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            continue
        frozen_params += 1
        cname = _canonical_param_name(name)
        if cname not in base:
            mismatches.append({"kind": "param_key", "name": name, "canonical": cname})
            continue
        if tuple(p.shape) != tuple(base[cname].shape) or p.dtype != base[cname].dtype or not torch.equal(p.detach().cpu(), base[cname]):
            mismatches.append({"kind": "param", "name": name, "max_abs": _max_abs(p, base[cname])})
    bufs = dict(model.named_buffers())
    if set(bufs) != set(initial_buffers):
        mismatches.append({"kind": "buffer_keys",
                           "missing": sorted(set(initial_buffers) - set(bufs))[:4],
                           "extra": sorted(set(bufs) - set(initial_buffers))[:4]})
    for name, b in bufs.items():
        ref = initial_buffers.get(name)
        if ref is not None and (tuple(b.shape) != tuple(ref.shape) or b.dtype != ref.dtype or not torch.equal(b.detach().cpu(), ref)):
            mismatches.append({"kind": "buffer", "name": name, "max_abs": _max_abs(b, ref)})
    ref_w = base["gaussian_decoder.1.weight"]
    cur_w = effective_decoder_weight(model).detach().cpu()
    ids = sh_row_ids(ref_w.shape[0], device="cpu")
    sh_diff = _max_abs(cur_w.index_select(0, ids), ref_w.index_select(0, ids)) or 0.0
    if sh_diff != 0.0:
        mismatches.append({"kind": "sh_rows", "max_abs": sh_diff})
    return {
        "ok": len(mismatches) == 0,
        "frozen_param_count": frozen_params,
        "buffer_count": len(bufs),
        "nonpersistent_buffer_names": sorted(n for n in bufs if n in _nonpersistent_buffer_names(model)),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
        "sh_row_count": SH_ROW_COUNT,
        "sh_max_abs": sh_diff,
        "frozen_param_sha256": state_sha256({n: p.detach().cpu() for n, p in model.named_parameters() if not p.requires_grad}),
        "initial_buffer_sha256": state_sha256(initial_buffers),
    }


def detect_frozen_perturbation(model: nn.Module, base_state: dict[str, torch.Tensor],
                               initial_buffers: dict[str, torch.Tensor]) -> dict[str, Any]:
    """反例：临时扰动冻结参数、SH 行、attention2 非持久 buffer，验收必须失败。"""
    out: dict[str, Any] = {}
    target = next((p for n, p in model.named_parameters() if not p.requires_grad and "stage1" in n), None)
    if target is not None and target.numel() > 0:
        old = target.detach().clone()
        with torch.no_grad():
            target.reshape(-1)[0].add_(1e-5)
        out["frozen_param_detected"] = not verify_frozen_state(model, base_state, initial_buffers)["ok"]
        with torch.no_grad():
            target.copy_(old)
    head = model.gaussian_decoder[1]
    orig = head.parametrizations.weight.original if hasattr(head, "parametrizations") else head.weight
    ids = sh_row_ids(orig.shape[0], device=orig.device)
    old_sh = orig.index_select(0, ids[:1]).detach().clone()
    with torch.no_grad():
        orig[ids[0], 0].add_(1e-5)
    out["sh_row_detected"] = not verify_frozen_state(model, base_state, initial_buffers)["ok"]
    with torch.no_grad():
        orig.index_copy_(0, ids[:1], old_sh)
    buf = next((b for n, b in model.named_buffers() if n.startswith("attention2.")), None)
    if buf is not None and buf.numel() > 0:
        old = buf.detach().clone()
        with torch.no_grad():
            buf.reshape(-1)[0].add_(1e-5)
        out["attention2_buffer_detected"] = not verify_frozen_state(model, base_state, initial_buffers)["ok"]
        with torch.no_grad():
            buf.copy_(old)
    return out


def selfcheck() -> int:
    check_row_partition()
    H = W = 4
    means = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
    conics = torch.full((2, 3), 1e-6, dtype=torch.float32)
    opa = torch.tensor([0.4, 2.0 / 3.0], dtype=torch.float32)  # w1=.4, w2=.4, A=.8, ED=2m
    depths = torch.tensor([1.9, 2.1], dtype=torch.float32)
    gd = depths.clone()
    D = torch.full((H, W), 2.0, dtype=torch.float32)
    tau = tau_from_depth(D, 1.0)
    Fm, Am, by, ED = explicit_image_contributions(means, conics, opa, depths, gd, D, tau, return_by_gauss=True)
    assert abs(float(Fm[0, 0]) - 0.4) < 1e-6 and abs(float(Am[0, 0]) - 0.8) < 1e-6
    assert abs(float(ED[0, 0]) - 2.0) < 1e-6
    # 完全遮挡：两个 .999，第二个 next_T<=1e-4 被跳过，后点贡献精确 0。
    F2, A2, by2, _ = explicit_image_contributions(
        means, conics, torch.tensor([0.999, 0.999]), torch.tensor([1.0, 1.5]),
        torch.tensor([1.0, 1.5]), D, tau, return_by_gauss=True,
    )
    assert abs(float(F2[0, 0]) - 0.999) < 1e-6 and abs(float(by2[1])) < 1e-8
    # 全透明：F=0, A=0，含空洞坏点率=100%。
    F0, A0, _, ED0 = explicit_image_contributions(means, conics, torch.zeros(2), depths, gd, D, tau)
    assert float(F0.abs().max()) == 0.0 and float(A0.abs().max()) == 0.0
    bad = ((A0 <= 0.5) | ((ED0 - D).abs() > tau)).float().mean()
    assert abs(float(bad) - 1.0) < 1e-9
    # tile 路径对拍（一个 16x16 tile 覆盖 4x4 小图）。
    ids = torch.arange(2, dtype=torch.long)
    Ft, At, bt = tile_visible_contributions(
        means, conics, opa, ids, torch.tensor([0], dtype=torch.long), gd, D, tau,
        (H, W), soft=False, tile_size=16, return_by_gauss=True,
    )
    assert torch.allclose(Ft, Fm, atol=1e-6, rtol=0), (Ft, Fm)
    assert torch.allclose(At, Am, atol=1e-6, rtol=0)
    log(f"✅ 143 A4 核心自检通过：GEOM={GEOM_ROW_COUNT} 行 SH={SH_ROW_COUNT} 行；"
        "ED=2m/F=.4、全透明、完全遮挡、tile/显式对拍通过")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A4 核心自检")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    log("E6-2-A4 core helper；使用 --selfcheck 运行纯函数自检")
    return 0


if __name__ == "__main__":
    sys.exit(main())

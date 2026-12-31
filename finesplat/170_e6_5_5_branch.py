#!/usr/bin/env python3
"""E6-5-5 颜色分支、可微合并、冻结验收和独立权重格式。由 171/172 号调用。"""
from __future__ import annotations

import copy
import importlib
from pathlib import Path

import torch
from torch import nn
from einops import rearrange

base = importlib.import_module("153_train_e6_5_3")
SCHEDULE = 12000
STOP = 200
EMA = 0.99
# 同一学习率的参数按模块拆开记梯度，所有组共同裁剪。
GROUPS = {
    "s3_6": (12_585_088, 2e-6),
    "s3_7": (12_585_088, 2e-6),
    "dpt_early": (75_247_104, 2e-6),
    "refinenet1": (38_802_432, 2e-6),
    "output_conv1": (9_438_208, 5e-6),
    "sh": (196_608, 1e-4),
}
TOTAL = 148_854_528
A1_SHA = "258a7f87ceabb60ae89ddd8fbc15094524eb495a23b41030808b965646daf882"
CKPT = "E6-5-5-C-EMA-v1"
RESUME = "E6-5-5-resume-v1"


def require(ok, message):
    if not ok:
        raise RuntimeError(f"❌ {message}")


def group_name(key):
    if key == "rgb":
        return "sh"
    for i in (6, 7):
        if key.startswith(f"stage3.{i}."):
            return f"s3_{i}"
    for name in ("refinenet1", "output_conv1"):
        if key.startswith(f"dpt_head.scratch.{name}."):
            return name
    require(key.startswith("dpt_head."), f"越界参数 {key}")
    return "dpt_early"


class ColorBranch(nn.Module):
    # 使用 153 号相同的解码器行布局、固定 LN 和 token 展开顺序。
    effective_weight = base.ColorBranch.effective_weight
    _extract_feature = base.ColorBranch._extract_feature
    decode_feature_from_decoder_input = base.ColorBranch.decode_feature_from_decoder_input

    def __init__(self, model):
        super().__init__()
        require(len(model.stage3) == 8 and model.num_register_tokens == 4, "S3 层数或 register 不符")
        require((model.gaussians_per_patch, model.color_dim, model.opacity_dim, model.patch_size)
                == (16, 12, 1, 8), "只支持 p8/gpp16/SH1/opacity SH0")
        head = model.gaussian_decoder[1]
        require(tuple(head.weight.shape) == (368, 1024) and head.bias is None, "A1 decoder 形状不符")
        self.side, self.color_dim, self.opacity_dim = 4, 12, 1
        self.stage3 = nn.ModuleDict({str(i): copy.deepcopy(model.stage3[i]) for i in (6, 7)})
        self.dpt_head = copy.deepcopy(model.dpt_head)
        ids = torch.arange(368, device=head.weight.device).view(16, 23)[:, 3:15].reshape(-1)
        self.register_buffer("row_ids", ids, persistent=False)
        self.register_buffer("decoder_weight_base", head.weight.detach().clone(), persistent=False)
        self.rgb = nn.Parameter(head.weight.detach().index_select(0, ids))
        self.requires_grad_(True).eval()

    def groups(self):
        result = {k: [] for k in GROUPS}
        for key, p in self.named_parameters():
            result[group_name(key)].append(p)
        return result

    def manifest(self, model):
        require(not any(p.requires_grad for p in model.parameters()), "G 必须全部冻结")
        origin = dict(model.named_parameters())
        storage = {p.untyped_storage().data_ptr() for p in model.parameters()}
        records = []
        for key, p in self.named_parameters():
            group = group_name(key)
            ptr = p.untyped_storage().data_ptr()
            require(p.requires_grad and ptr not in storage, f"参数未开启或存储共享 {key}")
            storage.add(ptr)
            source = model.gaussian_decoder[1].weight[self.row_ids] if key == "rgb" else origin[key]
            base._require_zero(p, source, f"A1 init {key}")
            records.append(dict(name=key, group=group, shape=list(p.shape), numel=p.numel(),
                                lr=GROUPS[group][1]))
        counts = {g: sum(p.numel() for p in ps) for g, ps in self.groups().items()}
        require(counts == {k: v[0] for k, v in GROUPS.items()} and sum(counts.values()) == TOTAL,
                f"可训练参数量不符 {counts}")
        require(len(records) == 54 and len(self.state_dict()) == len(records), "参数清单不符")
        return dict(total=TOTAL, groups=counts, tensors=len(records), parameters=records)

    def forward(self, model, shared):
        info = shared["info"]
        v = info["num_input_views"]
        # 捕获点已经按视角展开。6 是单视角，7 必须恢复全局序列并传入原相机。
        x = self.stage3["6"](shared["x"], False, 3, info)
        x = rearrange(x, "(b v) l d -> b (v l) d", v=v)
        x = self.stage3["7"](x, True, 3, info)
        x = rearrange(x, "b (v l) d -> (b v) l d", v=v)[:, model.num_register_tokens:]
        h, w = shared["size"]
        tokens = self.dpt_head([shared["s1"], shared["s2"], x], [h, w], model.patch_size)
        tokens = rearrange(tokens, "(b v) l d -> b (v l) d", v=v)
        return self.decode_feature_from_decoder_input(tokens, model.gaussian_decoder[0],
                                                      h, w, model.patch_size, v)


@torch.no_grad()
def shared_prefix_and_g_field(model, inp, tgt):
    """G 完整跑一次。只截取 C 所需的只读输入，保留全部 register。"""
    captured = {}

    def before_s3(_layer, args):
        x, prope, stage, info = args
        require("x" not in captured and not prope and stage == 3, "stage3[6] 调用异常")
        captured["x"] = x.detach().clone()
        captured["info"] = {k: t.detach().clone() if torch.is_tensor(t) else t
                            for k, t in info.items()}

    def before_dpt(_layer, args):
        (s1, s2, _), size, patch = args
        require("s1" not in captured and patch == model.patch_size, "DPT 调用异常")
        captured.update(s1=s1.detach().clone(), s2=s2.detach().clone(), size=tuple(size))

    with model.stage3[6].register_forward_pre_hook(before_s3), \
            model.dpt_head.register_forward_pre_hook(before_dpt):
        cam, field = base.full_model_field(model, inp, tgt)
    b, v, _, h, w = inp["image"].shape
    require(captured["size"] == (h, w) and captured["info"]["num_input_views"] == v,
            "图像或视角维度不一致")
    for name, stride, width in (("s1", 8, 256), ("s2", 16, 512), ("x", 32, 1024)):
        length = (h // stride) * (w // stride) + (model.num_register_tokens if name == "x" else 0)
        require(tuple(captured[name].shape) == (b * v, length, width), f"{name} token 排布不符")
    return cam, field, captured


def merged_forward(model, branch, inp, tgt):
    cam, g, shared = shared_prefix_and_g_field(model, inp, tgt)
    feature = branch(model, shared)
    merged = base.merge_with_color(g, feature)
    for name in (*base.GEOM_FIELDS, "opacity_precompute"):
        require(getattr(merged, name) is getattr(g, name), f"几何来源改变 {name}")
    require(merged.feature is feature, "颜色来源改变")
    return cam, merged


def check_geometry(field, ref):
    return {k: base._require_zero(getattr(field, k), getattr(ref, k), k)
            for k in (*base.GEOM_FIELDS, "opacity_precompute")}


def checked_render(model, field, cam, target, baseline, label):
    render, losses, hook = base.render_and_capture(model, field, cam, target, baseline["geom"])
    alpha = base._compare_alpha(baseline["alpha_rgb_" + label], hook["alphas"])
    require(len(hook["alphas"]) == target.shape[1] and alpha["bitwise"] and alpha["max_abs"] == 0,
            f"{label} alpha 变化")
    require(all(hook["bitwise"].values()) and max(hook["max_abs"].values()) == 0,
            f"{label} 渲染器输入不一致")
    return render, losses, max(hook["max_abs"].values()), alpha["max_abs"]


@torch.no_grad()
def probe(model, branch, baseline, step, figure=None, full_c=None):
    """使用独立原始 A1 基准，按相同精度验证现场几何和渲染结果。"""
    inp, tgt = baseline["inp"], baseline["tgt"]
    cam, field = merged_forward(model, branch, inp, tgt)
    geom = check_geometry(field, baseline["field"])
    ed, alpha = base._render_depth(model, field, tgt)
    row = dict(step=step, **baseline["meta"], geometry_max_abs=max(geom.values()),
               opacity_precompute_max_abs=geom["opacity_precompute"], geometry=geom,
               ed_max_abs=base._require_zero(ed, baseline["ed"], "ED"),
               ed_alpha_max_abs=base._require_zero(alpha, baseline["alpha"], "ED alpha"),
               feature_max_abs_vs_a1=base._max_abs(field.feature, baseline["feature"]),
               feature_mean_abs_vs_a1=base._mean_abs(field.feature, baseline["feature"]),
               hashes={k: base.tensor_sha256(getattr(field, k)) for k in base.ACTIVE_FIELDS})
    for name, label, cameras, gt in (("heldout", "t", cam, tgt["image"]),
                                     ("self", "s", model._gt_cameras(inp, inp), inp["image"])):
        render, losses, hook, alpha = checked_render(model, field, cameras, gt, baseline, label)
        suffix = "target" if label == "t" else "self"
        row[f"hook_{suffix}_max_geom_abs"] = hook
        row[f"alpha_rgb_{suffix}_max_abs"] = alpha
        row[f"render_{name}_max_abs_vs_a1"] = base._max_abs(render, baseline["render_" + label])
        row[name] = base._psnr_viewavg(render, gt)
        row[name + "_mse_psnr"] = base._psnr_group(render, gt)
        row[name + "_perceptual"] = float(losses["perceptual_loss"])
        row["hashes"]["render_" + name] = base.tensor_sha256(render)
        if label == "t" and figure:
            base._save_probe_figure(figure, render, gt)
        if label == "t" and full_c is not None:
            # 独立完整模型只供提取颜色；几何一律取原始 A1。
            _, ref = base.full_model_field(full_c, inp, tgt)
            ref_field = base.merge_with_color(baseline["field"], ref.feature)
            rgb, *_ = checked_render(model, ref_field, cameras, gt, baseline, label)
            row["full_feature_max_abs"] = base._require_zero(field.feature, ref.feature, "完整 C SH")
            row["full_rgb_max_abs"] = base._require_zero(render, rgb, "完整双前向 RGB")
    changes = [row[k] for k in ("feature_max_abs_vs_a1", "render_self_max_abs_vs_a1",
                               "render_heldout_max_abs_vs_a1")]
    if step == 0:
        require(max(changes) == 0, f"初值未复现 A1 {changes}")
    if step >= STOP:
        require(min(changes) > 0, f"颜色未变化 {changes}")
    return row


@torch.no_grad()
def install_full_c(model_c, branch):
    for i in (6, 7):
        model_c.stage3[i].load_state_dict(branch.stage3[str(i)].state_dict(), strict=True)
    model_c.dpt_head.load_state_dict(branch.dpt_head.state_dict(), strict=True)
    model_c.gaussian_decoder[1].weight.index_copy_(0, branch.row_ids, branch.rgb)


def validate_state(branch, state):
    named = dict(branch.named_parameters())
    require(set(state) == set(named), "缺少或混入非白名单颜色权重")
    for name, p in named.items():
        q = state[name]
        require(q.shape == p.shape and q.dtype == p.dtype and bool(torch.isfinite(q).all()),
                f"非法颜色权重 {name}")


def load_ema(branch, path: Path, spec, step):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(payload["format"] == CKPT and payload["spec"] == spec and payload["step"] == step,
            "EMA 来源、步数或版本不符")
    require(payload["row_ids"] == branch.row_ids.tolist(), "SH 行序不一致")
    validate_state(branch, payload["ema"])
    branch.load_state_dict(payload["ema"], strict=True)

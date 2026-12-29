#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""140_eval_dual_forward.py — E6-5-1 双前向几何/颜色交叉组合评测。

方案见 `E6_5_DUAL_FORWARD.md` 第 2/3/5/6 节。本脚本只做 E6-5-1（无训练）：

  · 同一输入图像与相机，分别用三个来源模型（E8 / A1 / A2）各前向一次预测高斯场，
    缓存复用；每个场景只预测一次（另做一次重复性核对，见下）。
  · 每个来源模型另做一次独立基准前向，保存几何字段的**独立副本**（clone），
    并保留原始 `out["render"]` 作为同源回放的独立参照。
  · 六种组合（行=几何来源 G，列=颜色来源 C）：
        E8/E8、A1/A1、A2/A2（同源回放）
        A1/E8（主实验）、A2/E8（覆盖诊断）、E8/A1（反向对照）
    合并规则：以 G 的 GaussianField 为底，仅替换 `feature` 为 C 的完整 SH 系数
    （(B,N,4,3)，不转 RGB、不 sigmoid/clamp），几何字段（xyz/scale/rotation/opacity/
    opacity_precompute）直接来自 G。合并后**重新调用** G 的 `_render_target_views`
    渲染（90 号 `gaussians_of` 返回的旧 render 只属于原模型场，不能复用）。
  · 冻结验收（逐元素）：
      - 合并场 vs 独立基准副本：几何 5 字段 max_abs=0 且 bitwise 相等；
      - 实际送入渲染器（hook `src.model.gaussians.rasterization`）的参数逐视角核对：
        xyz/rotation/scale(exp)/opacity(SH+sigmoid)/feature 与基准独立计算值
        max_abs=0 且 bitwise 相等；
      - 同源回放：合并场重渲染 vs 原模型前向 `out["render"]` 逐位相等；
      - 交叉组合：feature 与 C 基准一致（max_abs=0）、几何与 G 基准一致（max_abs=0），
        且 RGB 相对 G 同源发生改变（反向验证颜色确实来自 C）；
      - 渲染 alpha 与基线 max_abs=0；期望深度 ED 与基线 max_abs=0；
      - 任务末尾复核 live 场未被原地修改；
      - 相同输入两次基准前向逐位可复现（可用 --skip-repeat-check 关闭）。
    任一检查非零/非有限/点数或形状不一致/索引错位都立即抛错（退出码 1）。

评测域（`--domains`）：
  · dl3dv / hypersim：从 B4 `paired.json` 取 24/12 场景的固定窗口（10 输入/10 留出），
    与 B3 paired.json 对齐校验；指标与 91b 同口径（self/heldout 为整组 MSE→PSNR，
    场景等权；另给逐视角均值）。几何指标复用 90/91 定义：DL3DV 跨视角一致性
    `cons_absrel/cons_p90/cons_n`；Hypersim `in/tgt_mae_m`、`tgt_cov`、`tgt_floater` 等。
  · hisilicon（海思 34 例）：两个任务
      self704 —— 10 输入、768 输入分辨率、704 输出全图自重建 PSNR（72 号口径，
                   `self` 为逐视角均值，另给 `self_mse` 整组 MSE→PSNR）；
      heldout82 —— 8 输入 / 2 留出（91 号 `pick_views(10,8,2)`），
                   `heldout` 为整组 MSE→PSNR，`self` 为 8 输入视角 768 渲染。

输出（`--out`）：
  run_config.json                参数/权重路径与 sha256/配置/版本
  per_scene/<domain>/<scene>/<task>__<G>_<C>.json   每场景每组合详细结果+验收
  per_scene/<domain>/<scene>/<task>__ref_<LABEL>.json  额外单模型参照（B4 8K/12K 等）
  acceptance/geometry_freeze.json / .md             逐元素冻结验收报告
  figures/<domain>/<scene>/..._7panel.png / _errmap.png   对比图与误差图
  summary.json / summary.md      分域汇总、配对差与 95% 区间（2000 次/bootstrap 种子 777）
  timing.json                    耗时与峰值显存
  ply/<domain>/<scene>/<task>_<G>_<C>.ply（可选，--ply-scenes N --ply-combos ... / ref:<LABEL>）

额外单模型参照（`--extra-refs LABEL=PATH`，如 `B4_12K=<ckpt>`）：只做单模型原始前向 +
原路径渲染 + 同口径指标，不参与六组组合；`--paired-b4` 含 `B4_val`/`B4_last` 时自动加入
`B4_8K`/`B4_12K`（`--no-auto-b4` 可关）。

用法：
  python finesplat/140_eval_dual_forward.py --repo <2Xplat> \
      --cfg finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml \
      --paired-b4 <B4/paired.json> --paired-b3 <B3/paired.json> \
      --domains dl3dv,hypersim --out <out_dir>

  # 本地海思小规模冒烟（权重显式给）：见 hisilicon_bench/79_batch_e6_5_1.sh
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m70 = _load_file("_e651_70", os.path.join(SCRIPT_DIR, "70_eval_abc_dl3dv.py"))
e90 = _load_file("_e651_90", os.path.join(SCRIPT_DIR, "90_eval_depth_geometry.py"))
e91 = _load_file("_e651_91", os.path.join(SCRIPT_DIR, "91_eval_depth_consistency.py"))
sc71 = _load_file("_e651_71", os.path.join(SCRIPT_DIR, "71_export_abc_ply.py"))

SH_C0 = 0.28209479177387814

SOURCE_LABELS = ("E8", "A1", "A2")
# 行=几何 G，列=颜色 C；顺序：先三个同源回放，再交叉
COMBOS = (
    ("E8", "E8"),
    ("A1", "A1"),
    ("A2", "A2"),
    ("A1", "E8"),
    ("A2", "E8"),
    ("E8", "A1"),
)
GEOM_FIELDS = ("xyz", "scale", "rotation", "opacity")
ALL_FIELDS = ("xyz", "feature", "scale", "rotation", "opacity")


def cid(g, c):
    return "{}/{}".format(g, c)


def cstem(g, c):
    return "{}_{}".format(g, c)


COMBO_IDS = tuple(cid(g, c) for g, c in COMBOS)

# 关键对照（缺项自动跳过）
KEY_CONTRASTS = (
    ("A1/E8", "A1/A1", "主实验：固定 A1 几何，E8 颜色 − A1 颜色"),
    ("A1/E8", "E8/E8", "A1 几何 + E8 颜色 − E8/E8"),
    ("E8/A1", "E8/E8", "反向对照：固定 E8 几何，A1 颜色 − E8 颜色"),
    ("E8/E8", "E8/A1", "反向对照：E8/E8 − E8/A1"),
    ("A2/E8", "A2/A2", "覆盖诊断：固定 A2 几何，E8 颜色 − A2 颜色"),
)

# 指标方向：True=越高越好，False=越低越好，None=中性（不算胜场）
LOWER_BETTER = {
    "self_mse",
    "cons_absrel", "cons_p90", "in_mae_m", "in_absrel", "in_floater",
    "tgt_mae_m", "tgt_absrel", "tgt_floater", "dist_cv",
    "dist_p5", "dist_p50", "dist_p95",
    "dist_p5_m", "dist_p50_m", "dist_p95_m",
}
NEUTRAL = {"cons_n", "opacity_mean"}

TASK_METRIC_ORDER = {
    ("hisilicon", "self704"): ["self", "self_mse"],
    ("hisilicon", "heldout82"): ["heldout", "heldout_viewavg", "self", "self_viewavg"],
    ("dl3dv", "main"): [
        "self", "heldout", "self_viewavg", "heldout_viewavg",
        "cons_absrel", "cons_p90", "cons_n", "dist_cv", "dist_p5", "dist_p50",
        "dist_p95", "opacity_mean",
    ],
    ("hypersim", "main"): [
        "self", "heldout", "self_viewavg", "heldout_viewavg",
        "in_mae_m", "in_absrel", "in_delta1", "in_floater",
        "tgt_mae_m", "tgt_absrel", "tgt_delta1", "tgt_floater", "tgt_cov",
        "dist_cv", "dist_p5_m", "dist_p50_m", "dist_p95_m", "opacity_mean",
        "in_near_mae_m", "in_mid_mae_m", "in_far_mae_m",
        "tgt_near_mae_m", "tgt_mid_mae_m", "tgt_far_mae_m",
    ],
}
PRIMARY_TABLE_METRICS = {
    ("hisilicon", "self704"): ["self", "self_mse"],
    ("hisilicon", "heldout82"): ["heldout", "heldout_viewavg", "self"],
    ("dl3dv", "main"): ["self", "heldout", "cons_absrel"],
    ("hypersim", "main"): ["self", "heldout", "tgt_mae_m", "tgt_cov", "tgt_floater"],
}

# 历史 91b paired.json 里的指标键（用于同源回放的历史对拍）
HIST_KEY = {"dl3dv": "DL3DV", "hypersim": "Hypersim"}
HIST_METRICS = {
    "dl3dv": ("cons_absrel", "cons_n", "self", "heldout"),
    "hypersim": ("in_mae_m", "tgt_mae_m", "tgt_cov", "tgt_floater", "self", "heldout"),
}


class AcceptanceError(RuntimeError):
    pass


def log(*a):
    print(*a, flush=True)


def _fail(msg):
    raise AcceptanceError(msg)


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tensor_sha256(t):
    if t is None:
        return None
    h = hashlib.sha256()
    a = t.detach().cpu().contiguous().numpy()
    h.update(a.tobytes())
    return h.hexdigest()


def _cfg_get(cfg, *keys, default=None):
    cur = cfg
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        elif hasattr(cur, k):
            cur = getattr(cur, k)
        else:
            return default
    return cur


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _require_equal(got, want, label):
    """逐元素完全相等（bitwise），任何形状/dtype/非有限/零差失败都报错。"""
    if want is None or got is None:
        if not (want is None and got is None):
            _fail("{}: None 不一致 (got={}, want={})".format(
                label, type(got).__name__, type(want).__name__))
        return True
    if not torch.is_tensor(got) or not torch.is_tensor(want):
        _fail("{}: 非张量".format(label))
    if tuple(got.shape) != tuple(want.shape):
        _fail("{}: 形状不一致 got={} want={}".format(label, tuple(got.shape), tuple(want.shape)))
    if got.dtype != want.dtype:
        _fail("{}: dtype 不一致 got={} want={}".format(label, got.dtype, want.dtype))
    if not bool(torch.isfinite(got).all()):
        n = int((~torch.isfinite(got)).sum())
        _fail("{}: got 含 {} 个非有限值".format(label, n))
    if not torch.equal(got, want):
        try:
            d = float((got.float() - want.float()).abs().max())
        except Exception:  # noqa: BLE001
            d = float("inf")
        _fail("{}: 逐元素不相等 max_abs={:.6g}".format(label, d))
    return True


def _max_abs(a, b):
    if a is None or b is None:
        return None
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


def _check_render_sig(cfg, label):
    return {
        "opacity_degree": int(cfg.model.gaussians.opacity_degree),
        "sh_degree": int(cfg.model.gaussians.sh_degree),
        "near_plane": float(cfg.model.gaussians.near_plane),
        "far_plane": float(cfg.model.gaussians.far_plane),
    }


def _load_models(args, weights, extra_refs, cfg_path, dev):
    models = {}
    for src in SOURCE_LABELS:
        t0 = time.perf_counter()
        model, cfg, info = m70.build_model(args.repo, cfg_path, weights[src], args.in_res, False, dev)
        model.eval()  # 官方 train() 重写未 return self，不能链式
        model._want_gaussians = True
        models[src] = {
            "model": model, "cfg": cfg, "loadinfo": info,
            "build_s": time.perf_counter() - t0,
        }
        log("  ✅ {} 模型就绪 build={:.1f}s missing={} unexpected={}".format(
            src, models[src]["build_s"], info.get("missing"), info.get("unexpected")))
    sig = _check_render_sig(models["E8"]["cfg"], "E8")
    for src in SOURCE_LABELS:
        s = _check_render_sig(models[src]["cfg"], src)
        if s != sig:
            _fail("来源 {} 渲染参数与其他来源不同: {} vs {}".format(src, s, sig))
    models["_sig"] = sig
    models["extra_refs"] = {}
    for label, ref in extra_refs.items():
        t0 = time.perf_counter()
        model, cfg, info = m70.build_model(args.repo, cfg_path, ref["path"], args.in_res, False, dev)
        model.eval()
        model._want_gaussians = True
        s = _check_render_sig(cfg, label)
        if s != sig:
            _fail("参照模型 {} 渲染参数与主来源不同: {} vs {}".format(label, s, sig))
        models["extra_refs"][label] = {
            "model": model, "cfg": cfg, "loadinfo": info,
            "build_s": time.perf_counter() - t0, "path": ref["path"],
        }
        log("  ✅ [ref] {} 模型就绪 build={:.1f}s missing={} unexpected={}".format(
            label, models["extra_refs"][label]["build_s"],
            info.get("missing"), info.get("unexpected")))
    return models


# --------------------------------------------------------------------------- #
# 场景构造（70/90 同款，但输入与输出分辨率可不同）
# --------------------------------------------------------------------------- #
def build_scene_res(frames, scene_dir, in_idx, out_idx, in_res, out_res, cfg, dev):
    from src.utils.dataset_utils import (
        _build_avg_camera_frame,
        _load_frame_image_and_intrinsics,
        _w2c_stack_to_c2w,
    )

    crop = bool(_cfg_get(cfg, "data", "square_crop", default=True))

    def load(idx, res):
        imgs, intr = [], []
        for i in idx:
            try:
                t, k = _load_frame_image_and_intrinsics(frames[i], scene_dir, res, res, crop)
            except TypeError:
                t, k = _load_frame_image_and_intrinsics(
                    frames[i], scene_dir, res, res, crop, "lanczos")
            imgs.append(t)
            intr.append(k)
        return (
            torch.stack(imgs),
            torch.from_numpy(np.array(intr, dtype=np.float32)),
            _w2c_stack_to_c2w([frames[i] for i in idx]),
        )

    im_in, kk_in, c2w_in = load(in_idx, in_res)
    im_out, kk_out, c2w_out = load(out_idx, out_res)
    w2a = torch.inverse(_build_avg_camera_frame(c2w_in))
    in_n = torch.matmul(w2a.unsqueeze(0), c2w_in)
    out_n = torch.matmul(w2a.unsqueeze(0), c2w_out).clone()
    scale = 1.0 / (float(_cfg_get(cfg, "data", "scene_scale", default=1.0))
                   * in_n[:, :3, 3].abs().max())
    in_n[:, :3, 3] *= scale
    out_n[:, :3, 3] *= scale
    inp = {"image": im_in[None].to(dev), "fxfycxcy": kk_in[None].to(dev),
           "c2w": in_n[None].to(dev)}
    tgt = {"image": im_out[None].to(dev), "fxfycxcy": kk_out[None].to(dev),
           "c2w": out_n[None].to(dev)}
    return inp, tgt, float(scale), im_out.to(dev).float()


# --------------------------------------------------------------------------- #
# 场快照 / 合并 / 渲染 hook
# --------------------------------------------------------------------------- #
def snapshot_field(field):
    s = SimpleNamespace()
    for name in ALL_FIELDS:
        t = getattr(field, name)
        if not torch.is_tensor(t):
            _fail("GaussianField.{} 不是张量".format(name))
        if not bool(torch.isfinite(t).all()):
            _fail("GaussianField.{} 含非有限值".format(name))
        setattr(s, name, t.detach().clone())
    op = field.opacity_precompute
    s.opacity_precompute = None if op is None else op.detach().clone()
    s.shapes = {k: tuple(getattr(field, k).shape) for k in ALL_FIELDS}
    s.dtypes = {k: str(getattr(field, k).dtype) for k in ALL_FIELDS}
    s.sha256 = {k: tensor_sha256(getattr(s, k)) for k in ALL_FIELDS}
    if s.opacity_precompute is not None:
        s.opacity_precompute_sha256 = tensor_sha256(s.opacity_precompute)
    else:
        s.opacity_precompute_sha256 = None
    return s


def merge_field(g_field, c_field, snap_g, snap_c, label=""):
    """G 的几何 + C 的完整 SH feature；不 clone、不激活、不 clamp、不排序。"""
    # 槽位/形状/点数对齐：G 与 C 来自同一输入、同一展开规则
    for name in ALL_FIELDS:
        a, b = getattr(g_field, name), getattr(c_field, name)
        if tuple(a.shape) != tuple(b.shape):
            _fail("{}: G/C 字段 {} 形状不一致 G={} C={}（槽位/点数不一致）".format(
                label, name, tuple(a.shape), tuple(b.shape)))
    ng = int(g_field.xyz.shape[1])
    if int(g_field.xyz.shape[0]) != 1:
        _fail("{}: 期望 batch=1，实得 xyz.shape={}".format(label, tuple(g_field.xyz.shape)))
    merged = type(g_field)(
        xyz=g_field.xyz,
        feature=c_field.feature,
        scale=g_field.scale,
        rotation=g_field.rotation,
        opacity=g_field.opacity,
        opacity_precompute=g_field.opacity_precompute,
    )
    rep = {
        "n_gaussians": ng,
        "shapes": {k: list(tuple(getattr(merged, k).shape)) for k in ALL_FIELDS},
        "dtypes": {k: str(getattr(merged, k).dtype) for k in ALL_FIELDS},
        "opacity_precompute": "None" if merged.opacity_precompute is None else "tensor",
        "feature_same_storage_as_C": bool(merged.feature.data_ptr() == c_field.feature.data_ptr()),
        "geom_max_abs_vs_G_baseline": {},
        "feature_max_abs_vs_C_baseline": None,
        "feature_max_abs_vs_G_baseline": None,
        "bitwise_geom_vs_G_baseline": True,
        "bitwise_feature_vs_C_baseline": True,
    }
    for name in GEOM_FIELDS:
        got, want = getattr(merged, name), getattr(snap_g, name)
        _require_equal(got, want, "{} merged.{} vs G 独立基准".format(label, name))
        rep["geom_max_abs_vs_G_baseline"][name] = 0.0
    # opacity_precompute：G 侧来源，None 也要求一致
    if merged.opacity_precompute is None and snap_g.opacity_precompute is None:
        rep["opacity_precompute_max_abs_vs_G_baseline"] = None
    else:
        _require_equal(merged.opacity_precompute, snap_g.opacity_precompute,
                       "{} merged.opacity_precompute vs G 独立基准".format(label))
        rep["opacity_precompute_max_abs_vs_G_baseline"] = 0.0
    # feature 必须逐元素等于 C 的基准副本
    _require_equal(merged.feature, snap_c.feature,
                   "{} merged.feature vs C 独立基准".format(label))
    rep["feature_max_abs_vs_C_baseline"] = 0.0
    rep["feature_max_abs_vs_G_baseline"] = float(
        (snap_c.feature.float() - snap_g.feature.float()).abs().max())
    return merged, rep


def _expected_opacity_list(model, snap, c2w):
    from src.model.sh_eval import _spherical_harmonics
    xyz = snap.xyz[0]
    opacity = snap.opacity[0]
    T = int(c2w.shape[1])
    out = []
    for i in range(T):
        d = xyz - c2w[0, i:i + 1, :3, 3][None, ...]
        op = _spherical_harmonics(model.opacity_degree, d, opacity[None, ...])[0]
        out.append(op.sigmoid().squeeze(-1))
    return out


def raw_forward(model, inp, tgt):
    """原模型推理前向；hook 只收集每视角 alpha（不改变返回）。"""
    from unittest.mock import patch
    from src.model import gaussians as gmod

    T = int(tgt["c2w"].shape[1])
    alphas = []
    orig = gmod.rasterization

    def hook(*a, **kw):
        res = orig(*a, **kw)
        out_r, out_a, info = res
        if torch.is_tensor(out_a):
            alphas.append(out_a.detach().float().cpu())
        return out_r, out_a, info

    with torch.no_grad(), patch.object(gmod, "rasterization", hook):
        out = model(inp, tgt)
    if len(alphas) != T:
        _fail("raw_forward: rasterization 调用 {} 次，期望 {} 次".format(len(alphas), T))
    return out, alphas


def render_field(model, field, c2w, fxfycxcy, w, h, expect_field=None,
                 capture_alpha=True, label=""):
    """用 model._render_target_views 重新渲染；hook 逐视角核对实际送入渲染器的 5 个张量。

    expect_field: 来自独立基准副本的 SimpleNamespace（xyz/scale/rotation/opacity/feature），
    期望值由它独立计算（scale.exp()、opacity 的 SH + sigmoid），不是从 live field 取。
    """
    from unittest.mock import patch
    from src.model import gaussians as gmod

    T = int(c2w.shape[1])
    exp = None
    if expect_field is not None:
        ops = _expected_opacity_list(model, expect_field, c2w)
        exp = {
            "xyz": expect_field.xyz[0],
            "rotation": expect_field.rotation[0],
            "scale": expect_field.scale[0].exp(),
            "feature": expect_field.feature[0],
            "_ops": ops,
        }
    rec = {
        "requests": T, "calls": 0,
        "max_abs": {k: 0.0 for k in ("xyz", "rotation", "scale", "opacity", "feature")},
        "bitwise": {k: True for k in ("xyz", "rotation", "scale", "opacity", "feature")},
        "shapes_ok": True,
    }
    alphas = []
    orig = gmod.rasterization

    def hook(*a, **kw):
        if len(a) < 5:
            _fail("{}: rasterization 位置参数不足 5 个".format(label))
        xyz, rotation, scale, opacity, feature = a[:5]
        res = orig(*a, **kw)
        out_r, out_a, info = res
        i = rec["calls"]
        rec["calls"] += 1
        if expect_field is not None:
            if i >= T:
                _fail("{}: rasterization 调用次数超过目标视角数 T={}".format(label, T))
            e = exp
            pairs = (
                ("xyz", xyz, e["xyz"]),
                ("rotation", rotation, e["rotation"]),
                ("scale", scale, e["scale"]),
                ("opacity", opacity, e["_ops"][i]),
                ("feature", feature, e["feature"]),
            )
            for name, got, want in pairs:
                if not torch.is_tensor(got) or tuple(got.shape) != tuple(want.shape):
                    rec["shapes_ok"] = False
                    rec["bitwise"][name] = False
                    rec["max_abs"][name] = float("inf")
                    continue
                if got.dtype != want.dtype:
                    rec["shapes_ok"] = False
                    rec["bitwise"][name] = False
                    rec["max_abs"][name] = float("inf")
                    continue
                if not bool(torch.isfinite(got).all()):
                    rec["shapes_ok"] = False
                    rec["max_abs"][name] = float("inf")
                    continue
                if not torch.equal(got, want):
                    rec["bitwise"][name] = False
                d = float((got.float() - want.float()).abs().max()) if got.numel() else 0.0
                rec["max_abs"][name] = max(rec["max_abs"][name], d)
        if capture_alpha and torch.is_tensor(out_a):
            alphas.append(out_a.detach().float().cpu())
        return out_r, out_a, info

    with torch.no_grad(), patch.object(gmod, "rasterization", hook):
        renders = model._render_target_views(field, c2w, fxfycxcy, w, h)
    if rec["calls"] != T:
        _fail("{}: rasterization 调用 {} 次，期望 T={} 次（点数/视角错位）".format(
            label, rec["calls"], T))
    if not rec["shapes_ok"]:
        _fail("{}: rasterization 参数形状/ dtype 不符: {}".format(label, rec["max_abs"]))
    if expect_field is not None:
        if not all(v == 0.0 for v in rec["max_abs"].values()):
            _fail("{}: 送入渲染器参数与基准非零差: {}".format(label, rec["max_abs"]))
        if not all(rec["bitwise"].values()):
            _fail("{}: 送入渲染器参数非逐位相等: {}".format(label, rec["bitwise"]))
    out = renders.detach().float()
    if not bool(torch.isfinite(out).all()):
        _fail("{}: 渲染结果含非有限值".format(label))
    if tuple(out.shape) != (1, T, 3, h, w):
        _fail("{}: 渲染形状异常 {}".format(label, tuple(out.shape)))
    return out, rec, alphas if capture_alpha else None


def _alpha_compare(alphas_a, alphas_b, label):
    if len(alphas_a) != len(alphas_b):
        _fail("{}: alpha 数量不一致 {} vs {}".format(label, len(alphas_a), len(alphas_b)))
    max_abs = 0.0
    bitwise = True
    for i, (a, b) in enumerate(zip(alphas_a, alphas_b)):
        if tuple(a.shape) != tuple(b.shape):
            _fail("{}: alpha[{}] 形状不一致 {} vs {}".format(label, i, tuple(a.shape), tuple(b.shape)))
        if not torch.equal(a, b):
            bitwise = False
        d = float((a - b).abs().max()) if a.numel() else 0.0
        max_abs = max(max_abs, d)
    if max_abs != 0.0:
        _fail("{}: alpha 与基线 max_abs={:.6g}".format(label, max_abs))
    return {"alpha_max_abs_vs_baseline": max_abs, "alpha_bitwise_equal": bitwise}


def _ed_of(model, field_like, c2w, fxfycxcy, w, h, degree, near, far):
    ed, al = e90.render_depth_views(
        field_like.xyz[0], field_like.rotation[0], field_like.scale[0],
        field_like.opacity[0], c2w[0], fxfycxcy[0], h, w, degree, near, far, mode="ray",
    )
    return ed.detach().float(), al.detach().float()


# --------------------------------------------------------------------------- #
# PSNR
# --------------------------------------------------------------------------- #
def psnr_mse(render_t, gt_t):
    return float(e90.psnr_of(render_t, gt_t))


def psnr_viewavg(render_t, gt_t):
    """逐视角 PSNR 均值（72 号口径：clip 后逐视角 MSE；mse<=1e-12 → 99）。"""
    vals = []
    for i in range(render_t.shape[0]):
        r = render_t[i].clamp(0, 1)
        g = gt_t[i].clamp(0, 1)
        mse = float(((r - g) ** 2).mean())
        vals.append(99.0 if mse <= 1e-12 else float(10.0 * math.log10(1.0 / mse)))
    return float(np.mean(vals)), vals


def _assemble_metrics(dom, tag, p_grp, p_va, s_grp, s_va, geom):
    """组合与单模型参照共用同一套指标键与口径。"""
    metrics = {}
    if dom == "hisilicon" and tag == "self704":
        metrics["self"] = p_va
        metrics["self_mse"] = p_grp
    elif dom == "hisilicon" and tag == "heldout82":
        metrics["heldout"] = p_grp
        metrics["heldout_viewavg"] = p_va
        metrics["self"] = s_grp
        metrics["self_viewavg"] = s_va
    else:
        metrics["self"] = s_grp
        metrics["self_viewavg"] = s_va
        metrics["heldout"] = p_grp
        metrics["heldout_viewavg"] = p_va
        metrics.update(geom or {})
    return metrics


# --------------------------------------------------------------------------- #
# 几何指标（复用 90/91 定义，输入为合并后的 field）
# --------------------------------------------------------------------------- #
def compute_geom_dl(task, model, inp, tgt, field, degree, near, far):
    h = w = int(task["tgt_res"])
    _s = int(getattr(model.appearance_expert, "gaussian_stride", 1) or 1)
    rec = {}
    dist_in = e90.mod12d.recover_dist_map(field.xyz, inp["c2w"], h // _s, w // _s)[0]
    ds = e90.dist_stats(dist_in, torch.ones_like(dist_in, dtype=torch.bool))
    if ds:
        rec.update(dist_p5=float(ds["p5"]), dist_p50=float(ds["p50"]),
                   dist_p95=float(ds["p95"]), dist_cv=float(ds["cv"]))
    rec["opacity_mean"] = float(field.opacity[..., 0].sigmoid().mean())
    z_in, a_in = e90.render_depth_views(
        field.xyz[0], field.rotation[0], field.scale[0], field.opacity[0],
        inp["c2w"][0], inp["fxfycxcy"][0], h, w, degree, near, far, mode="z")
    z_t, a_t = e90.render_depth_views(
        field.xyz[0], field.rotation[0], field.scale[0], field.opacity[0],
        tgt["c2w"][0], tgt["fxfycxcy"][0], h, w, degree, near, far, mode="z")
    rc = e91.reproj_consistency(
        z_in, a_in, inp["c2w"][0], inp["fxfycxcy"][0],
        z_t, a_t, tgt["c2w"][0], tgt["fxfycxcy"][0])
    if rc:
        rec.update(cons_absrel=float(rc[0]), cons_p90=float(rc[1]), cons_n=int(rc[2]))
    return rec


def compute_geom_hs(task, model, inp, tgt, scale, field, cfg, dev, degree, near, far):
    """复刻 90 号 evaluate_ckpt 的几何部分（输入/留出 MAE、覆盖率、漂浮点）。"""
    res = int(task["tgt_res"])
    frames = task["frames"]
    scene_dir = task["scene_dir"]
    in_idx = task["in_idx"]
    out_idx = task["out_idx"]
    crop = bool(_cfg_get(cfg, "data", "square_crop", default=True))
    rec = {}

    gt_in_m, v_in = e90.load_gt_depth(frames, scene_dir, in_idx, res, crop)
    s = int(getattr(model.appearance_expert, "gaussian_stride", 1) or 1)
    dist_in = e90.mod12d.recover_dist_map(field.xyz, inp["c2w"], res // s, res // s)[0]
    gt4, v4 = e90.mod12d.downsample_gt_to_cells(gt_in_m * scale, v_in, s)
    gt_in = gt4.squeeze(1).to(dev)
    v_in_d = v4.squeeze(1).to(dev)
    m = e90.depth_metrics(dist_in, gt_in, v_in_d, floater_min_scene=0.5 * scale)
    if m:
        rec.update(in_mae_m=float(m["mae"] / scale), in_absrel=float(m["absrel"]),
                   in_delta1=float(m["delta1"]), in_floater=float(m["floater_frac"]))
    for k, v in e90.depth_buckets(dist_in, gt_in, v_in_d, 1.0 / scale).items():
        if isinstance(v, int):
            rec["in_" + k] = int(v)
        elif math.isfinite(float(v)):
            rec["in_" + k] = float(v)
        # 非有限的桶指标（个别场景 pred 含异常值）不入库；汇总阶段若不全则整列剔除
    ds = e90.dist_stats(dist_in, v_in_d)
    if ds:
        rec.update(dist_p5_m=float(ds["p5"] / scale), dist_p50_m=float(ds["p50"] / scale),
                   dist_p95_m=float(ds["p95"] / scale), dist_cv=float(ds["cv"]))
    rec["opacity_mean"] = float(field.opacity[..., 0].sigmoid().mean())

    gt_t_m, v_t = e90.load_gt_depth(frames, scene_dir, out_idx, res, crop)
    gt_t = (gt_t_m * scale).squeeze(1).to(dev)
    ed, al = e90.render_depth_views(
        field.xyz[0], field.rotation[0], field.scale[0], field.opacity[0],
        tgt["c2w"][0], tgt["fxfycxcy"][0], res, res, degree, near, far, mode="ray")
    conf = al > 0.5
    valid_t = v_t.squeeze(1).to(dev).to(torch.bool) & conf
    m = e90.depth_metrics(ed, gt_t, valid_t, floater_min_scene=0.5 * scale)
    if m:
        rec.update(tgt_mae_m=float(m["mae"] / scale), tgt_absrel=float(m["absrel"]),
                   tgt_delta1=float(m["delta1"]), tgt_floater=float(m["floater_frac"]))
    for k, v in e90.depth_buckets(ed, gt_t, valid_t, 1.0 / scale).items():
        if isinstance(v, int):
            rec["tgt_" + k] = int(v)
        elif math.isfinite(float(v)):
            rec["tgt_" + k] = float(v)
    rec["tgt_cov"] = float(valid_t.float().mean())
    return rec


# --------------------------------------------------------------------------- #
# PLY
# --------------------------------------------------------------------------- #
def export_ply_from_field(field, snap_g, ply_path, label=""):
    """按 71 号标准 3DGS 布局导出合并场；geometry 列与 G 基准逐位核对。"""
    for name in GEOM_FIELDS:
        _require_equal(getattr(field, name), getattr(snap_g, name),
                       "{} PLY 几何字段 {} vs G 基准".format(label, name))
    xyz = field.xyz[0]
    feat = field.feature[0]
    opac = field.opacity[0]
    scale = field.scale[0]
    rot = field.rotation[0]
    if opac.shape[1] != 1:
        _fail("{}: opacity SH 维度 {} != 1，PLY 只支持 opacity_degree=0".format(label, opac.shape[1]))
    f_dc = feat[:, 0, :]
    D = feat.shape[1]
    if D > 1:
        rest = feat[:, 1:, :]
        f_rest = rest.permute(0, 2, 1).reshape(feat.shape[0], -1)
    else:
        f_rest = None
    opacity_logit = opac[:, 0, 0] * SH_C0
    rot_n = rot / rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sz = sc71.write_ply(
        ply_path,
        xyz.float().cpu().numpy(),
        f_dc.float().cpu().numpy(),
        opacity_logit.float().cpu().numpy(),
        scale.float().cpu().numpy(),
        rot_n.float().cpu().numpy(),
        f_rest.float().cpu().numpy() if f_rest is not None else None,
    )
    return {
        "path": ply_path,
        "bytes": int(sz),
        "n_points": int(xyz.shape[0]),
        "geom_fields_bitwise_equal_to_G_baseline": True,
    }


# --------------------------------------------------------------------------- #
# 图（7 联图 + 误差图）
# --------------------------------------------------------------------------- #
def _font(size=14):
    from PIL import ImageFont
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ):
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:  # noqa: BLE001
                pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _to_uint8(img_np):
    x = np.clip(np.asarray(img_np, dtype=np.float32), 0.0, 1.0)
    if x.ndim == 2:
        x = np.stack([x, x, x], -1)
    return (x * 255.0 + 0.5).astype(np.uint8)


def _resize_img(arr_u8, tile):
    from PIL import Image
    im = Image.fromarray(arr_u8)
    if im.size != (tile, tile):
        im = im.resize((tile, tile), Image.LANCZOS)
    return im


def make_figures(fig_dir, domain, scene, task_tag, viewtag, frame_idx,
                 gt_chw, renders_dict, metrics_by_combo, tile=320,
                 err_amp=8.0, run_label=""):
    """7 联图（GT + 6 组合）与 6 格误差图（|render-gt| × err_amp）。"""
    from PIL import Image, ImageDraw
    os.makedirs(fig_dir, exist_ok=True)
    font = _font(14)
    font_small = _font(12)
    gt_hwc = np.transpose(np.clip(np.asarray(gt_chw, dtype=np.float32), 0, 1), (1, 2, 0))
    gt_im = _resize_img(_to_uint8(gt_hwc), tile)

    # --- 7 联图 ---
    cols = 1 + len(COMBO_IDS)
    head_h, lab_h = 26, 22
    W, H = cols * tile, head_h + lab_h + tile
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    title = "{} | {} | {} | view={} frame={} | 7-panel RGB (GT + 6 combos)".format(
        run_label or "E6-5-1", domain, scene, viewtag, frame_idx)
    dr.text((6, 4), title, fill=(0, 0, 0), font=font)
    x = 0
    dr.rectangle([x, head_h, x + tile - 1, head_h + lab_h - 1], fill=(235, 235, 235))
    dr.text((x + 6, head_h + 3), "GT", fill=(0, 0, 0), font=font)
    canvas.paste(gt_im, (x, head_h + lab_h))
    x += tile
    for cname in COMBO_IDS:
        r = renders_dict[cname]
        r_hwc = np.transpose(np.clip(np.asarray(r, dtype=np.float32), 0, 1), (1, 2, 0))
        im = _resize_img(_to_uint8(r_hwc), tile)
        ps = metrics_by_combo.get(cname, {}).get("v_psnr", float("nan"))
        dr.rectangle([x, head_h, x + tile - 1, head_h + lab_h - 1], fill=(235, 235, 235))
        dr.text((x + 6, head_h + 3), "{}  {:.3f}".format(cname, ps), fill=(0, 0, 0), font=font)
        canvas.paste(im, (x, head_h + lab_h))
        x += tile
    p7 = os.path.join(fig_dir, "{}__{}__frame%03d_7panel.png".format(
        task_tag, viewtag) % int(frame_idx))
    canvas.save(p7)

    # --- 误差图（6 格）---
    cols_e = len(COMBO_IDS)
    W2, H2 = cols_e * tile, head_h + lab_h + tile
    c2 = Image.new("RGB", (W2, H2), (255, 255, 255))
    d2 = ImageDraw.Draw(c2)
    d2.text((6, 4), "{} | {} | {} | view={} frame={} | err=|render-GT| x{:.0f}".format(
        run_label or "E6-5-1", domain, scene, viewtag, frame_idx, err_amp),
        fill=(0, 0, 0), font=font)
    x = 0
    for cname in COMBO_IDS:
        r = np.clip(np.asarray(renders_dict[cname], dtype=np.float32), 0, 1)
        g = np.clip(np.asarray(gt_chw, dtype=np.float32), 0, 1)
        e = np.abs(r - g).mean(axis=0)
        v = np.clip(e * err_amp, 0, 1)
        rgb = np.stack([v, np.power(v, 1.4) * 0.75, np.power(v, 3.0) * 0.25], -1)
        im = _resize_img(_to_uint8(rgb), tile)
        ps = metrics_by_combo.get(cname, {}).get("v_psnr", float("nan"))
        d2.rectangle([x, head_h, x + tile - 1, head_h + lab_h - 1], fill=(235, 235, 235))
        d2.text((x + 6, head_h + 3), "{} err  {:.3f}".format(cname, ps), fill=(0, 0, 0), font=font)
        c2.paste(im, (x, head_h + lab_h))
        x += tile
    pe = os.path.join(fig_dir, "{}__{}__frame%03d_errmap.png".format(
        task_tag, viewtag) % int(frame_idx))
    c2.save(pe)
    return p7, pe


# --------------------------------------------------------------------------- #
# 任务构造
# --------------------------------------------------------------------------- #
def _natural_case_key(path):
    base = os.path.basename(os.path.dirname(path))  # caseN_nopose_recentered
    c = base.split("_")[0]
    if c.startswith("case"):
        try:
            return int(c[4:])
        except ValueError:
            pass
    return 10 ** 9


def iter_tasks(domain, args, paired):
    """yield task dict（每次只保留当前任务）。"""
    if domain in ("dl3dv", "hypersim"):
        dkey = HIST_KEY[domain]
        limit = args.limit_dl if domain == "dl3dv" else args.limit_hs
        rows = paired["windows"][domain]
        if limit:
            rows = rows[:limit]
        seen = set()
        for r in rows:
            if r["scene"] in seen:
                _fail("{} 场景键重复: {}".format(domain, r["scene"]))
            seen.add(r["scene"])
            src = r["source"]
            if not os.path.isfile(src):
                _fail("{} 场景相机不存在: {}".format(domain, src))
            frames = m70.load_frames(src)
            in_idx = [int(i) for i in r["inputs"]]
            out_idx = [int(i) for i in r["targets"]]
            if not in_idx or not out_idx:
                _fail("{} {} 输入/留出为空".format(domain, r["scene"]))
            if min(in_idx + out_idx) < 0 or max(in_idx + out_idx) >= len(frames):
                _fail("{} {} 帧索引越界（frames={}）".format(domain, r["scene"], len(frames)))
            if set(in_idx) & set(out_idx):
                _fail("{} {} 输入与留出不独立/有重叠".format(domain, r["scene"]))
            yield {
                "domain": domain, "task": "main", "scene": r["scene"],
                "source": src, "frames": frames, "scene_dir": os.path.dirname(src),
                "in_idx": in_idx, "out_idx": out_idx, "self_idx": list(in_idx),
                "in_res": int(args.in_res), "tgt_res": int(args.in_res),
                "geom": domain,
            }
        return

    if domain == "hisilicon":
        root = args.hisi_root
        import glob
        cams = sorted(glob.glob(os.path.join(root, "case*_nopose_recentered", "cameras_mvp.json")),
                      key=_natural_case_key)
        if not cams:
            _fail("海思数据根下没有 cameras_mvp.json: {}".format(root))
        filt = None
        if args.hisi_cases.strip():
            filt = set()
            for tok in args.hisi_cases.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if tok.startswith("case"):
                    tok = tok[4:]
                filt.add(int(tok))
        if filt is not None:
            cams = [c for c in cams if _natural_case_key(c) in filt]
        if args.hisi_limit:
            cams = cams[:args.hisi_limit]
        if not cams:
            _fail("海思 case 过滤后为空")
        for idx, cj in enumerate(cams):
            frames = m70.load_frames(cj)
            scene = os.path.basename(os.path.dirname(cj))
            scene_dir = os.path.dirname(os.path.abspath(cj))
            n = len(frames)
            if not args.hisi_skip_self704:
                in_s, out_s = m70.pick_indices(n, 10, 10, heldout=False, seed=777)
                yield {
                    "domain": "hisilicon", "task": "self704", "scene": scene,
                    "source": cj, "frames": frames, "scene_dir": scene_dir,
                    "in_idx": list(in_s), "out_idx": list(out_s), "self_idx": None,
                    "in_res": int(args.in_res), "tgt_res": int(args.hisi_tgt_res),
                    "geom": None,
                }
            if not args.hisi_skip_heldout82:
                pv = e90.pick_views(n, 8, 2, np.random.default_rng(777 + idx))
                if pv is None:
                    log("  ⚠️ {} 帧数 {} 不足 8/2 留出，跳过 heldout82".format(scene, n))
                else:
                    in8, out2 = pv
                    in8 = [int(i) for i in in8]
                    out2 = [int(i) for i in out2]
                    if len(in8) != 8 or len(out2) != 2 or (set(in8) & set(out2)):
                        _fail("{} 8/2 取帧异常 in={} out={}".format(scene, in8, out2))
                    yield {
                        "domain": "hisilicon", "task": "heldout82", "scene": scene,
                        "source": cj, "frames": frames, "scene_dir": scene_dir,
                        "in_idx": in8, "out_idx": out2, "self_idx": in8,
                        "in_res": int(args.in_res), "tgt_res": int(args.in_res),
                        "geom": None,
                    }
        return

    _fail("未知 domain: {}".format(domain))


# --------------------------------------------------------------------------- #
# paired.json 读取与校验
# --------------------------------------------------------------------------- #
def load_paired_context(args):
    b4 = b3 = None
    if args.paired_b4:
        if not os.path.isfile(args.paired_b4):
            _fail("paired-b4 不存在: {}".format(args.paired_b4))
        with open(args.paired_b4, encoding="utf-8") as f:
            b4 = json.load(f)
    if args.paired_b3:
        if not os.path.isfile(args.paired_b3):
            _fail("paired-b3 不存在: {}".format(args.paired_b3))
        with open(args.paired_b3, encoding="utf-8") as f:
            b3 = json.load(f)
    windows = {}
    hist = {}
    if b4 is not None:
        for dom in ("dl3dv", "hypersim"):
            dkey = HIST_KEY[dom]
            if "E8_50K" not in b4 or dkey not in b4["E8_50K"]:
                _fail("paired-b4 缺 {}[{}]".format(dkey, "E8_50K"))
            rows = b4["E8_50K"][dkey]["rows"]
            windows[dom] = [
                {"scene": r["scene"], "source": r["source"],
                 "inputs": list(r["inputs"]), "targets": list(r["targets"])}
                for r in rows
            ]
            if b3 is not None:
                if "E8_50K" not in b3 or dkey not in b3["E8_50K"]:
                    _fail("paired-b3 缺 {}[{}]（无法对齐窗口）".format(dkey, "E8_50K"))
                b3_rows = b3["E8_50K"][dkey]["rows"]
                k4 = [(r["scene"], r["source"], list(r["inputs"]), list(r["targets"])) for r in rows]
                k3 = [(r["scene"], r["source"], list(r["inputs"]), list(r["targets"])) for r in b3_rows]
                if k4 != k3:
                    _fail("paired-b4 与 paired-b3 的 {} 窗口未对齐（场景/输入/目标/相机不一致）".format(dkey))
    # 历史指标（同源回放对拍 + B4 8K 参照对拍用）
    if b4 is not None:
        triples = [("E8", b4, "E8_50K"), ("A1", b4, "A1"),
                   ("A2", b3, "A2") if b3 else ("A2", None, None)]
        if "B4_val" in b4:
            triples.append(("B4_8K", b4, "B4_val"))
        if "B4_last" in b4:
            triples.append(("B4_12K", b4, "B4_last"))
        for src, p, key in triples:
            if p is None:
                continue
            if key not in p:
                continue
            for dom in ("dl3dv", "hypersim"):
                dkey = HIST_KEY[dom]
                if dkey in p[key]:
                    hist[(dom, src)] = {r["scene"]: r["metrics"] for r in p[key][dkey]["rows"]}
    return {"b4": b4, "b3": b3, "windows": windows, "hist": hist}


def resolve_weights(args, paired_ctx):
    overrides = {}
    for s in args.weights:
        if "=" not in s:
            raise SystemExit("❌ --weights 需为 LABEL=PATH，实得 {!r}".format(s))
        k, v = s.split("=", 1)
        k = k.strip()
        if k not in SOURCE_LABELS:
            raise SystemExit("❌ --weights 标签只能是 {}，实得 {!r}".format(SOURCE_LABELS, k))
        overrides[k] = os.path.abspath(v)
    b4, b3 = paired_ctx["b4"], paired_ctx["b3"]
    mapping = {"E8": (b4, "E8_50K"), "A1": (b4, "A1"), "A2": (b3, "A2")}
    weights, origins = {}, {}
    for src in SOURCE_LABELS:
        if src in overrides:
            weights[src] = overrides[src]
            origins[src] = "--weights 覆盖"
        else:
            p, key = mapping[src]
            if p is None or key not in p:
                raise SystemExit(
                    "❌ 缺 {} 权重来源：请提供 --paired-b4/--paired-b3 或 --weights {}=PATH".format(src, src))
            weights[src] = p[key]["path"]
            origins[src] = "paired.json[{}].path ({})".format(
                key, os.path.basename(args.paired_b4 if src != "A2" else args.paired_b3))
    for src, path in weights.items():
        if not os.path.isfile(path):
            raise SystemExit("❌ {} 权重文件不存在: {}".format(src, path))

    # 额外参照模型（单模型行）：B4 8K 颜色微调参照等；不参与六组组合
    extra_refs = {}
    for s in args.extra_refs:
        if "=" not in s:
            raise SystemExit("❌ --extra-refs 需为 LABEL=PATH，实得 {!r}".format(s))
        k, v = s.split("=", 1)
        k = k.strip()
        v = os.path.abspath(v)
        if not k or k in SOURCE_LABELS:
            raise SystemExit("❌ --extra-refs 标签不能为空或与主来源重名: {!r}".format(k))
        if k in extra_refs:
            raise SystemExit("❌ --extra-refs 标签重复: {!r}".format(k))
        extra_refs[k] = {"path": v, "origin": "--extra-refs"}
    # 服务器 paired.json 里有 B4_val（8K）/ B4_last（12K）时自动加入；
    # 显式 --extra-refs 优先（如本机下载的 12K / 4K 权重）
    if (not args.no_auto_b4) and b4 is not None:
        for lab, key in (("B4_8K", "B4_val"), ("B4_12K", "B4_last")):
            if lab in extra_refs or key not in b4:
                continue
            p = b4[key].get("path")
            if p and os.path.isfile(p):
                extra_refs[lab] = {
                    "path": p,
                    "origin": "paired.json[{}].path ({})".format(
                        key, os.path.basename(args.paired_b4)),
                }
            elif p:
                log("  ⚠️ 自动参照 {} 权重不存在，跳过: {}".format(lab, p))
    for k, ref in extra_refs.items():
        if not os.path.isfile(ref["path"]):
            raise SystemExit("❌ 参照模型 {} 权重不存在: {}".format(k, ref["path"]))
    return weights, origins, extra_refs


# --------------------------------------------------------------------------- #
# 单任务处理
# --------------------------------------------------------------------------- #
def _add_timing(state, key, dt):
    state["timing_lists"].setdefault(key, []).append(float(dt))


def process_task(task, models, args, state, dev, out_dir, paired_ctx):
    dom = task["domain"]
    tag = task["task"]
    scene = task["scene"]
    label0 = "{}/{}/{}".format(dom, scene, tag)
    cfg = models["E8"]["cfg"]
    sig = models["_sig"]
    degree, near, far = sig["opacity_degree"], sig["near_plane"], sig["far_plane"]
    log("\n── [{}] {} task={} in={} tgt={} n_in={} n_out={} frames={} ──".format(
        dom, scene, tag, task["in_res"], task["tgt_res"],
        len(task["in_idx"]), len(task["out_idx"]), len(task["frames"])))

    inp, tgt, scale, gt_img = build_scene_res(
        task["frames"], task["scene_dir"], task["in_idx"], task["out_idx"],
        task["in_res"], task["tgt_res"], cfg, dev)

    self_tgt = None
    self_gt = None
    self_idx = task["self_idx"]
    if self_idx is not None:
        sinp, self_tgt, _, self_gt = build_scene_res(
            task["frames"], task["scene_dir"], task["in_idx"], self_idx,
            task["in_res"], int(args.in_res), cfg, dev)
        # 两次输入的归一化必须逐位一致（同一输入相机与图像）
        for k in ("image", "fxfycxcy", "c2w"):
            _require_equal(sinp[k], inp[k], "{} self_ctx.inp.{} 与主输入一致".format(label0, k))
        del sinp

    w_out = int(task["tgt_res"])
    h_out = int(task["tgt_res"])
    w_self = int(args.in_res)
    h_self = int(args.in_res)

    fields, snaps = {}, {}
    base_render, base_alpha = {}, {}
    base_self_render, base_self_alpha = {}, {}
    baseline_entries = []

    for src in SOURCE_LABELS:
        model = models[src]["model"]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out, alphas = raw_forward(model, inp, tgt)
        torch.cuda.synchronize()
        fwd_s = time.perf_counter() - t0
        peak_gib = torch.cuda.max_memory_allocated() / float(2 ** 30)
        _add_timing(state, "source_forward_s", fwd_s)
        state["peak_lists"].setdefault("source_forward_gib", []).append(peak_gib)

        field = out["gaussians"]
        render = out["render"].detach().float()
        if not bool(torch.isfinite(render).all()):
            _fail("{} {} 原始前向 render 含非有限值".format(label0, src))
        snap = snapshot_field(field)

        # 相同输入两次基准前向逐位可复现（独立基准前提）
        rep_info = {"performed": False}
        if not args.skip_repeat_check:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out2, _ = raw_forward(model, inp, tgt)
            torch.cuda.synchronize()
            fwd2_s = time.perf_counter() - t1
            _add_timing(state, "source_forward_repeat_s", fwd2_s)
            f2 = out2["gaussians"]
            r2 = out2["render"].detach().float()
            rep = {"performed": True, "bitwise_equal": True, "max_abs": {}}
            for name in ALL_FIELDS:
                a, b = getattr(field, name), getattr(f2, name)
                if tuple(a.shape) != tuple(b.shape):
                    _fail("{} {} 重复前向 {} 形状不一致".format(label0, src, name))
                if not torch.equal(a, b):
                    rep["bitwise_equal"] = False
                    rep["max_abs"][name] = _max_abs(a, b)
                else:
                    rep["max_abs"][name] = 0.0
            if (field.opacity_precompute is None) != (f2.opacity_precompute is None):
                rep["bitwise_equal"] = False
                rep["max_abs"]["opacity_precompute"] = None
            rep["render_bitwise_equal"] = bool(torch.equal(render, r2))
            rep["render_max_abs"] = _max_abs(render, r2)
            if (not rep["bitwise_equal"]) or (not rep["render_bitwise_equal"]) or \
                    any(v != 0.0 for v in rep["max_abs"].values()):
                _fail("{} {} 基准前向两次不可复现: {}".format(label0, src, rep))
            rep_info = rep
            del out2, f2, r2

        # 基线 self 渲染（输入视角 / 768）
        bself_render = None
        bself_alphas = None
        if self_tgt is not None:
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            bself_render, _h, bself_alphas = render_field(
                model, field, self_tgt["c2w"], self_tgt["fxfycxcy"], w_self, h_self,
                expect_field=None, capture_alpha=True, label="{} {} baseline self".format(label0, src))
            torch.cuda.synchronize()
            _add_timing(state, "baseline_self_render_s", time.perf_counter() - t2)

        fields[src] = field
        snaps[src] = snap
        base_render[src] = render.clone()
        base_alpha[src] = alphas
        base_self_render[src] = bself_render
        base_self_alpha[src] = bself_alphas
        baseline_entries.append({
            "domain": dom, "scene": scene, "task": tag, "source": src,
            "forward_s": fwd_s, "forward_peak_gib": peak_gib,
            "n_gaussians": int(field.xyz.shape[1]),
            "shapes": snap.shapes,
            "field_sha256": snap.sha256,
            "opacity_precompute_sha256": snap.opacity_precompute_sha256,
            "repeat_check": rep_info,
            "baseline_render_shape": list(tuple(render.shape)),
        })
        log("  baseline {} forward={:.2f}s peak={:.2f}GiB n={} repeat={} shapes={}".format(
            src, fwd_s, peak_gib, int(field.xyz.shape[1]),
            ("ok" if (not rep_info["performed"] or rep_info.get("bitwise_equal")) else "FAIL"),
            snap.shapes["xyz"]))
        del out

    # baseline_entries 记入验收报告（仅一次）
    state["acceptance"]["baselines"].extend(baseline_entries)

    # 图用数据（每任务释放）
    vis_primary, vis_self = {}, {}
    gt_primary_v0 = None
    gt_self_v0 = None
    if not args.no_images:
        gt_primary_v0 = gt_img[0].detach().float().cpu().numpy()
        if self_gt is not None:
            gt_self_v0 = self_gt[0].detach().float().cpu().numpy()

    geom_cache = {}
    ed_cache = {}
    combo_records = {}
    ply_set = None
    if args.ply_combos.strip().lower() != "all":
        ply_set = {s.strip() for s in args.ply_combos.split(",") if s.strip()}
    do_ply = bool(task.get("export_ply", False))

    # ---- 额外单模型参照（B4 8K/12K 等）：单模型前向 + 原路径渲染 + 同口径指标 ----
    ref_records = {}
    for rlabel, rinfo in models.get("extra_refs", {}).items():
        rmodel = rinfo["model"]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        rout, _ralphas = raw_forward(rmodel, inp, tgt)
        torch.cuda.synchronize()
        rfwd_s = time.perf_counter() - t0
        rpeak = torch.cuda.max_memory_allocated() / float(2 ** 30)
        _add_timing(state, "ref_forward_s", rfwd_s)
        state["peak_lists"].setdefault("ref_forward_gib", []).append(rpeak)
        rfield = rout["gaussians"]
        rrender = rout["render"].detach().float()
        if not bool(torch.isfinite(rrender).all()):
            _fail("{} ref {} 原始前向 render 含非有限值".format(label0, rlabel))
        rsnap = snapshot_field(rfield)

        # 重复性核对：相同输入两次参照前向逐位一致
        rrep_info = {"performed": False}
        if not args.skip_repeat_check:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            rout2, _ = raw_forward(rmodel, inp, tgt)
            torch.cuda.synchronize()
            _add_timing(state, "ref_forward_repeat_s", time.perf_counter() - t1)
            f2 = rout2["gaussians"]
            r2 = rout2["render"].detach().float()
            rep = {"performed": True, "bitwise_equal": True, "max_abs": {}}
            for name in ALL_FIELDS:
                a, b = getattr(rfield, name), getattr(f2, name)
                if tuple(a.shape) != tuple(b.shape):
                    _fail("{} ref {} 重复前向 {} 形状不一致".format(label0, rlabel, name))
                eq = bool(torch.equal(a, b))
                if not eq:
                    rep["bitwise_equal"] = False
                rep["max_abs"][name] = 0.0 if eq else _max_abs(a, b)
            if (rfield.opacity_precompute is None) != (f2.opacity_precompute is None):
                rep["bitwise_equal"] = False
                rep["max_abs"]["opacity_precompute"] = None
            rep["render_bitwise_equal"] = bool(torch.equal(rrender, r2))
            rep["render_max_abs"] = _max_abs(rrender, r2)
            if (not rep["bitwise_equal"]) or (not rep["render_bitwise_equal"]) or \
                    any(v != 0.0 for v in rep["max_abs"].values()):
                _fail("{} ref {} 前向两次不可复现: {}".format(label0, rlabel, rep))
            rrep_info = rep
            del rout2, f2, r2

        baseline_entries.append({
            "domain": dom, "scene": scene, "task": tag, "source": "ref:" + rlabel,
            "role": "extra_ref", "ref_label": rlabel,
            "weights_path": rinfo["path"],
            "forward_s": rfwd_s, "forward_peak_gib": rpeak,
            "n_gaussians": int(rfield.xyz.shape[1]),
            "shapes": rsnap.shapes,
            "field_sha256": rsnap.sha256,
            "opacity_precompute_sha256": rsnap.opacity_precompute_sha256,
            "repeat_check": rrep_info,
            "baseline_render_shape": list(tuple(rrender.shape)),
        })

        # 主目标（留出/704）PSNR
        rp_grp = psnr_mse(rrender[0], gt_img)
        rp_va, rp_va_list = psnr_viewavg(rrender[0], gt_img)
        # self 视角（768 输入视角）重渲染
        rs_grp = rs_va = None
        rs_va_list = None
        rself_s = rself_peak = None
        if self_tgt is not None:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t2 = time.perf_counter()
            rself, _h, _a = render_field(
                rmodel, rfield, self_tgt["c2w"], self_tgt["fxfycxcy"], w_self, h_self,
                expect_field=None, capture_alpha=False, label="{} ref {} self".format(label0, rlabel))
            torch.cuda.synchronize()
            rself_s = time.perf_counter() - t2
            rself_peak = torch.cuda.max_memory_allocated() / float(2 ** 30)
            _add_timing(state, "ref_render_self_s", rself_s)
            state["peak_lists"].setdefault("ref_render_self_gib", []).append(rself_peak)
            rs_grp = psnr_mse(rself[0], self_gt)
            rs_va, rs_va_list = psnr_viewavg(rself[0], self_gt)
            del rself

        # 几何指标（参照模型自身场）
        rgeom = {}
        if task["geom"] is not None:
            if task["geom"] == "dl3dv":
                rgeom = compute_geom_dl(task, rmodel, inp, tgt, rfield, degree, near, far)
            elif task["geom"] == "hypersim":
                rgeom = compute_geom_hs(task, rmodel, inp, tgt, scale, rfield, cfg, dev,
                                        degree, near, far)
            else:
                _fail("未知 geom: {}".format(task["geom"]))

        rmetrics = _assemble_metrics(dom, tag, rp_grp, rp_va, rs_grp, rs_va, rgeom)
        for k, v in rmetrics.items():
            if isinstance(v, float) and not math.isfinite(v):
                _fail("{} ref {}: 指标 {} 非有限: {}".format(label0, rlabel, k, v))
            if v is None:
                _fail("{} ref {}: 指标 {} 为 None".format(label0, rlabel, k))

        # PLY（参照模型自身场；--ply-combos 写 ref:<LABEL> 或 all）
        rply = None
        if do_ply and (ply_set is None or ("ref:" + rlabel) in ply_set):
            rstem = "ref_" + rlabel
            ply_rel = os.path.join("ply", dom, scene, "{}_{}.ply".format(tag, rstem))
            ply_abs = os.path.join(out_dir, ply_rel)
            os.makedirs(os.path.dirname(ply_abs), exist_ok=True)
            rply = export_ply_from_field(rfield, rsnap, ply_abs,
                                         label="{} ref {}".format(label0, rlabel))
            rply["rel_path"] = ply_rel
            state["ply"].append({"domain": dom, "scene": scene, "task": tag,
                                 "combo": "ref:" + rlabel, **rply})
            log("  📦 PLY ref:{} {} ({:.1f}MB)".format(
                rlabel, ply_rel, rply["bytes"] / 2**20))

        ref_rec = {
            "domain": dom, "scene": scene, "task": tag, "ref_label": rlabel,
            "weights_path": rinfo["path"], "source_json": task["source"],
            "inputs": list(task["in_idx"]), "targets": list(task["out_idx"]),
            "self_idx": list(self_idx) if self_idx is not None else None,
            "in_res": int(task["in_res"]), "tgt_res": int(task["tgt_res"]),
            "metrics": rmetrics,
            "psnr_primary_per_view": [float(x) for x in rp_va_list],
            "psnr_self_per_view": ([float(x) for x in rs_va_list]
                                   if rs_va_list is not None else None),
            "forward_timing": {"primary_s": rfwd_s, "self_render_s": rself_s},
            "peak_gib": {"forward": rpeak, "self_render": rself_peak},
            "n_gaussians": int(rfield.xyz.shape[1]),
            "field_sha256": rsnap.sha256,
            "opacity_precompute_sha256": rsnap.opacity_precompute_sha256,
            "repeat_check": rrep_info,
            "ply": rply,
        }
        ref_json_rel = os.path.join("per_scene", dom, scene,
                                    "{}__ref_{}.json".format(tag, rlabel))
        ref_rec["json"] = ref_json_rel
        write_json(os.path.join(out_dir, ref_json_rel), ref_rec)
        ref_records[rlabel] = ref_rec
        log("  ref:{} psnr={:6.3f}/{:6.3f} self={} fwd={:.2f}s peak={:.2f}GiB repeat={}".format(
            rlabel, rp_grp, rp_va, ("%.3f" % rs_grp) if rs_grp is not None else "-",
            rfwd_s, rpeak,
            "ok" if (not rrep_info["performed"] or rrep_info.get("bitwise_equal")) else "FAIL"))
        del rout, rrender, rfield, rsnap

    for g, c in COMBOS:
        cname = cid(g, c)
        stem = cstem(g, c)
        model_g = models[g]["model"]
        label = "{} {}".format(label0, cname)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        merged, mrep = merge_field(fields[g], fields[c], snaps[g], snaps[c], label=label)

        expect = SimpleNamespace(
            xyz=snaps[g].xyz, scale=snaps[g].scale, rotation=snaps[g].rotation,
            opacity=snaps[g].opacity, feature=snaps[c].feature,
        )

        # ---- 主渲染 ----
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        renders_p, hook_p, alpha_p = render_field(
            model_g, merged, tgt["c2w"], tgt["fxfycxcy"], w_out, h_out,
            expect_field=expect, capture_alpha=True, label=label + " primary")
        torch.cuda.synchronize()
        render_p_s = time.perf_counter() - t0
        render_p_peak = torch.cuda.max_memory_allocated() / float(2 ** 30)
        _add_timing(state, "merged_render_primary_s", render_p_s)
        state["peak_lists"].setdefault("merged_render_primary_gib", []).append(render_p_peak)

        acmp = _alpha_compare(alpha_p, base_alpha[g], label + " primary alpha")
        replay = None
        if g == c:
            bw = bool(torch.equal(renders_p, base_render[g]))
            md = _max_abs(renders_p, base_render[g])
            if (not bw) or md != 0.0:
                _fail("{}: 同源回放重渲染 != 原模型前向 (bitwise={}, max_abs={})".format(
                    label, bw, md))
            replay = {"primary_bitwise_equal": True, "primary_max_abs": 0.0}
            rev = {"rgb_diff_vs_G_same_source": {"max_abs": 0.0, "mean_abs": 0.0}}
        else:
            diff = (renders_p - base_render[g]).abs()
            dmax = float(diff.max())
            dmean = float(diff.mean())
            if dmax == 0.0:
                _fail("{}: 交叉组合渲染与 G 同源逐位相同（颜色未生效）".format(label))
            rev = {"rgb_diff_vs_G_same_source": {"max_abs": dmax, "mean_abs": dmean}}

        # ---- PSNR（主目标/留出）----
        p_grp = psnr_mse(renders_p[0], gt_img)
        p_va, p_va_list = psnr_viewavg(renders_p[0], gt_img)

        # ---- ED / alpha 检查（主目标）----
        ed_rep = {"performed": False}
        if not args.no_ed_check:
            if g not in ed_cache:
                ed_cache[g] = _ed_of(model_g, snaps[g], tgt["c2w"], tgt["fxfycxcy"],
                                     w_out, h_out, degree, near, far)
            base_ed, base_al = ed_cache[g]
            ed_m, al_m = _ed_of(model_g, merged, tgt["c2w"], tgt["fxfycxcy"],
                                w_out, h_out, degree, near, far)
            ed_max = _max_abs(ed_m, base_ed)
            al_max = _max_abs(al_m, base_al)
            if ed_max != 0.0 or al_max != 0.0:
                _fail("{}: 期望深度/深度alpha 与 G 基线非零差 ed={:.6g} alpha={:.6g}".format(
                    label, ed_max, al_max))
            ed_rep = {
                "performed": True,
                "ray_ed_max_abs_vs_G_baseline": ed_max,
                "ray_alpha_max_abs_vs_G_baseline": al_max,
                "ray_ed_bitwise_equal": bool(torch.equal(ed_m, base_ed)),
                "ray_alpha_bitwise_equal": bool(torch.equal(al_m, base_al)),
            }
            del ed_m, al_m

        # ---- 次渲染：输入视角 self ----
        s_grp = s_va = None
        s_va_list = None
        render_s_s = None
        render_s_peak = None
        hook_s = None
        replay_s = None
        acmp_s = None
        if self_tgt is not None:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t1 = time.perf_counter()
            renders_s, hook_s, alpha_s = render_field(
                model_g, merged, self_tgt["c2w"], self_tgt["fxfycxcy"], w_self, h_self,
                expect_field=expect, capture_alpha=True, label=label + " self")
            torch.cuda.synchronize()
            render_s_s = time.perf_counter() - t1
            render_s_peak = torch.cuda.max_memory_allocated() / float(2 ** 30)
            _add_timing(state, "merged_render_self_s", render_s_s)
            state["peak_lists"].setdefault("merged_render_self_gib", []).append(render_s_peak)
            acmp_s = _alpha_compare(alpha_s, base_self_alpha[g], label + " self alpha")
            s_grp = psnr_mse(renders_s[0], self_gt)
            s_va, s_va_list = psnr_viewavg(renders_s[0], self_gt)
            if g == c:
                bws = bool(torch.equal(renders_s, base_self_render[g]))
                mds = _max_abs(renders_s, base_self_render[g])
                if (not bws) or mds != 0.0:
                    _fail("{}: 同源回放 self 重渲染 != 基线 (bitwise={}, max_abs={})".format(
                        label, bws, mds))
                replay_s = {"self_bitwise_equal": True, "self_max_abs": 0.0}
            if not args.no_images:
                vis_self[cname] = renders_s[0, 0].detach().float().cpu().numpy()
            del renders_s

        if not args.no_images:
            vis_primary[cname] = renders_p[0, 0].detach().float().cpu().numpy()

        # ---- 几何指标（按 G 缓存一次，合并场计算）----
        geom = {}
        if task["geom"] is not None:
            if g not in geom_cache:
                if task["geom"] == "dl3dv":
                    geom_cache[g] = compute_geom_dl(task, model_g, inp, tgt, merged, degree, near, far)
                elif task["geom"] == "hypersim":
                    geom_cache[g] = compute_geom_hs(
                        task, model_g, inp, tgt, scale, merged, cfg, dev, degree, near, far)
                else:
                    _fail("未知 geom: {}".format(task["geom"]))
                geom_cache[g]["_first_combo"] = cname
            geom = {k: v for k, v in geom_cache[g].items() if not k.startswith("_")}

        # ---- 指标字典（与单模型参照共用同一套口径）----
        metrics = _assemble_metrics(dom, tag, p_grp, p_va, s_grp, s_va, geom)

        for k, v in metrics.items():
            if isinstance(v, float) and not math.isfinite(v):
                _fail("{}: 指标 {} 非有限: {}".format(label, k, v))
            if v is None:
                _fail("{}: 指标 {} 为 None".format(label, k))

        # ---- PLY ----
        ply_rec = None
        if do_ply and (ply_set is None or cname in ply_set):
            ply_rel = os.path.join("ply", dom, scene, "{}_{}.ply".format(tag, stem))
            ply_abs = os.path.join(out_dir, ply_rel)
            os.makedirs(os.path.dirname(ply_abs), exist_ok=True)
            ply_rec = export_ply_from_field(merged, snaps[g], ply_abs, label=label)
            ply_rec["rel_path"] = ply_rel
            state["ply"].append({"domain": dom, "scene": scene, "task": tag,
                                 "combo": cname, **ply_rec})
            log("  📦 PLY {} {} ({:.1f}MB)".format(cname, ply_rel, ply_rec["bytes"] / 2**20))

        # ---- 结束复核：live 场未被原地修改 ----
        integrity = {"geom_unchanged": True, "feature_unchanged": True}
        for src in SOURCE_LABELS:
            for name in ALL_FIELDS:
                _require_equal(getattr(fields[src], name), getattr(snaps[src], name),
                               "{} field_integrity_after {}.{}".format(label, src, name))
            if (fields[src].opacity_precompute is None) != (snaps[src].opacity_precompute is None):
                _fail("{} field_integrity_after {}.opacity_precompute None 不一致".format(label, src))

        acceptance = {
            "merge": mrep,
            "hook_primary": hook_p,
            "hook_self": hook_s,
            "alpha_primary": acmp,
            "alpha_self": acmp_s,
            "same_source_replay": replay,
            "same_source_replay_self": replay_s,
            "reverse_check": rev,
            "ed_check_primary": ed_rep,
            "field_integrity_after": integrity,
        }
        combo_rec = {
            "domain": dom, "scene": scene, "task": tag, "combo": cname,
            "g_source": g, "c_source": c, "source_json": task["source"],
            "inputs": list(task["in_idx"]), "targets": list(task["out_idx"]),
            "self_idx": list(self_idx) if self_idx is not None else None,
            "in_res": int(task["in_res"]), "tgt_res": int(task["tgt_res"]),
            "metrics": metrics,
            "psnr_primary_per_view": [float(x) for x in p_va_list],
            "psnr_self_per_view": ([float(x) for x in s_va_list]
                                   if s_va_list is not None else None),
            "acceptance": acceptance,
            "render_timing": {"primary_s": render_p_s, "self_s": render_s_s},
            "render_peak_gib": {"primary": render_p_peak, "self": render_s_peak},
            "ply": ply_rec,
            "geom_reused_from_combo": geom_cache.get(g, {}).get("_first_combo") if task["geom"] else None,
        }
        combo_records[cname] = combo_rec
        state["acceptance"]["checks"].append({
            "domain": dom, "scene": scene, "task": tag, "combo": cname,
            "g_source": g, "c_source": c,
            "merge": mrep, "hook_primary": _hook_digest(hook_p),
            "hook_self": _hook_digest(hook_s) if hook_s is not None else None,
            "alpha_primary": acmp,
            "alpha_self": acmp_s,
            "same_source_replay": replay,
            "same_source_replay_self": replay_s,
            "reverse_check": rev,
            "ed_check_primary": ed_rep,
            "field_integrity_after": integrity,
        })
        # 写入 per-scene JSON
        scene_dir_out = os.path.join(out_dir, "per_scene", dom, scene)
        os.makedirs(scene_dir_out, exist_ok=True)
        write_json(os.path.join(scene_dir_out, "{}__{}.json".format(tag, stem)), combo_rec)

        log("  {:<6s} psnr={:6.3f}/{:6.3f} self={} hook_ok={} replay={} render={:.2f}s".format(
            cname, p_grp, p_va, ("%.3f" % s_grp) if s_grp is not None else "-",
            all(v == 0.0 for v in hook_p["max_abs"].values()),
            replay is not None, render_p_s))

        if self_tgt is not None:
            del alpha_s
        del merged, renders_p, alpha_p

    # ---- 出图 ----
    figs = []
    if not args.no_images:
        fig_dir = os.path.join(out_dir, "figures", dom, scene)
        # 主视角：hisilicon self704 的 view0 = 输入帧；其余主目标 = heldout
        ptag = "heldout" if self_tgt is not None else "self"
        vpsnr_p = {c: {"v_psnr": combo_records[c]["psnr_primary_per_view"][0]}
                   for c in COMBO_IDS}
        p7, pe = make_figures(
            fig_dir, dom, scene, tag, ptag, task["out_idx"][0],
            gt_primary_v0, vis_primary, vpsnr_p, tile=args.fig_tile, run_label="E6-5-1")
        figs.extend([p7, pe])
        if self_tgt is not None:
            vpsnr_s = {c: {"v_psnr": combo_records[c]["psnr_self_per_view"][0]}
                       for c in COMBO_IDS}
            p7s, pes = make_figures(
                fig_dir, dom, scene, tag, "input", self_idx[0],
                gt_self_v0, vis_self, vpsnr_s, tile=args.fig_tile, run_label="E6-5-1")
            figs.extend([p7s, pes])
        del vis_primary, vis_self

    # ---- 释放本任务显存 ----
    del fields, snaps, base_render, base_alpha, base_self_render, base_self_alpha
    del geom_cache, ed_cache, gt_img
    if self_gt is not None:
        del self_gt
    torch.cuda.empty_cache()

    scene_rec = {
        "scene": scene, "source": task["source"],
        "task": tag, "domain": dom,
        "figures": [os.path.relpath(p, out_dir) for p in figs],
        "combos": combo_records,
        "refs": ref_records,
    }
    return scene_rec


def _hook_digest(h):
    if h is None:
        return None
    return {
        "requests": h["requests"], "calls": h["calls"], "shapes_ok": h["shapes_ok"],
        "max_abs": h["max_abs"], "bitwise": h["bitwise"],
    }


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def _metric_dir(key):
    if key in NEUTRAL:
        return None
    return False if key in LOWER_BETTER else True


def _boot_ci(d):
    ci = np.percentile(np.random.default_rng(777).choice(d, (2000, len(d))).mean(1), [2.5, 97.5])
    return [float(ci[0]), float(ci[1])]


def _contrast_stats(xa, xb, key):
    d = xa - xb
    direction = _metric_dir(key)
    if direction is None:
        wins = losses = ties = None
    elif direction:
        wins, losses, ties = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
    else:
        wins, losses, ties = int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())
    return {
        "mean_delta": float(d.mean()), "ci95": _boot_ci(d),
        "wins": wins, "losses": losses, "ties": ties, "n": int(len(d)),
    }


def build_task_summary(task_records, domain, tag):
    combo_ids = [c for c in COMBO_IDS]
    if not task_records:
        _fail("{} {} 没有记录".format(domain, tag))
    # 收集实际出现且所有场景/组合都有的指标键
    first = task_records[0]["combos"][combo_ids[0]]["metrics"]
    all_keys = list(first.keys())
    for rec in task_records:
        for c in combo_ids:
            for k in rec["combos"][c]["metrics"]:
                if k not in all_keys:
                    all_keys.append(k)
    keys = []
    for k in TASK_METRIC_ORDER.get((domain, tag), []):
        if k in all_keys:
            keys.append(k)
    for k in all_keys:
        if k not in keys:
            keys.append(k)
    # 单模型参照标签（提前收集，用于完整性过滤）
    ref_labels = []
    for rec in task_records:
        for lab in rec.get("refs", {}):
            if lab not in ref_labels:
                ref_labels.append(lab)
    # 只保留数值（排除 None）
    def val(rec, c, k):
        v = rec["combos"][c]["metrics"].get(k)
        return float(v) if v is not None else np.nan

    def _rval(rec, lab, k):
        v = rec.get("refs", {}).get(lab, {}).get("metrics", {}).get(k)
        return float(v) if v is not None else np.nan

    # 某个指标若在任一场景/组合/参照中缺失或非有限（如某场景空深度桶），整列剔除并记录
    kept, dropped = [], {}
    for k in keys:
        vals = []
        for rec in task_records:
            for c in combo_ids:
                vals.append(val(rec, c, k))
            for lab in ref_labels:
                if lab in rec.get("refs", {}):
                    vals.append(_rval(rec, lab, k))
        a = np.array(vals, dtype=np.float64)
        if np.isfinite(a).all():
            kept.append(k)
        else:
            dropped[k] = int((~np.isfinite(a)).sum())
    if dropped:
        log("  ⚠️ [{} {}] 指标含缺失/非有限，汇总时整列剔除: {}".format(domain, tag, dropped))
    keys = kept
    for lab in ref_labels:
        missing = [r["scene"] for r in task_records if lab not in r.get("refs", {})]
        if missing:
            _fail("{} {} 参照 {} 缺场景: {}".format(domain, tag, lab, missing[:3]))

    arr = {c: {k: np.array([val(r, c, k) for r in task_records]) for k in keys}
           for c in combo_ids}
    summary = {"n_scenes": len(task_records), "combos": {}, "contrasts": {},
               "metrics_dropped_nonfinite": dropped}
    for c in combo_ids:
        g, cc = c.split("/")
        refs = []
        for r in ("E8/E8", cid(g, g)):
            if r != c and r not in refs:
                refs.append(r)
        msum = {}
        for k in keys:
            x = arr[c][k]
            if not np.isfinite(x).all():
                _fail("{} {} {} 指标 {} 含非有限".format(domain, tag, c, k))
            msum[k] = {"mean": float(x.mean()), "min": float(x.min()),
                       "max": float(x.max()), "n": int(len(x))}
        vs = {}
        for r in refs:
            vr = {}
            for k in keys:
                vr[k] = _contrast_stats(arr[c][k], arr[r][k], k)
            vs[r] = vr
        summary["combos"][c] = {"g_source": g, "c_source": cc, "metrics": msum, "vs": vs}
    for a, b, desc in KEY_CONTRASTS:
        if a not in combo_ids or b not in combo_ids:
            continue
        cd = {"a": a, "b": b, "desc": desc, "metrics": {}}
        for k in keys:
            cd["metrics"][k] = _contrast_stats(arr[a][k], arr[b][k], k)
        summary["contrasts"]["{} - {}".format(a, b)] = cd
    # 额外：同源对 E8/E8
    for a in ("A1/A1", "A2/A2"):
        b = "E8/E8"
        if a in combo_ids and a != b:
            cd = {"a": a, "b": b, "desc": "同源基线 {} − {}".format(a, b), "metrics": {}}
            for k in keys:
                cd["metrics"][k] = _contrast_stats(arr[a][k], arr[b][k], k)
            summary["contrasts"]["{} - {}".format(a, b)] = cd
    # 额外单模型参照（B4_8K / B4_12K 等）：同一套指标定义与配对统计
    summary["refs"] = {}
    for lab in ref_labels:
        arrr = {k: np.array([_rval(r, lab, k) for r in task_records]) for k in keys}
        rs = {"metrics": {}, "vs": {}}
        for k in keys:
            x = arrr[k]
            rs["metrics"][k] = {"mean": float(x.mean()), "min": float(x.min()),
                                "max": float(x.max()), "n": int(len(x))}
        for b in ("E8/E8", "A1/A1", "A2/A2", "A1/E8", "A2/E8", "E8/A1"):
            if b not in combo_ids:
                continue
            rs["vs"][b] = {k: _contrast_stats(arrr[k], arr[b][k], k) for k in keys}
            cd = {"a": "ref:" + lab, "b": b,
                  "desc": "单模型参照 {} − {}".format(lab, b), "metrics": {}}
            for k in keys:
                cd["metrics"][k] = _contrast_stats(arrr[k], arr[b][k], k)
            summary["contrasts"]["ref:{} - {}".format(lab, b)] = cd
        summary["refs"][lab] = rs
    return summary


def build_historical_crosscheck(state, pairs_ctx, domain):
    hist = pairs_ctx["hist"]
    if not hist:
        return {"performed": False}
    dkey = HIST_KEY[domain]
    out = {"performed": True, "tolerance_psnr": 1e-3, "tolerance_geom": 1e-5, "items": []}
    src_of = {"E8/E8": "E8", "A1/A1": "A1", "A2/A2": "A2"}
    max_psnr_diff = 0.0
    max_geom_diff = 0.0
    for tag in state["records"].get(domain, {}):
        for rec in state["records"][domain][tag]:
            scene = rec["scene"]
            for combo, src in src_of.items():
                if combo not in rec["combos"]:
                    continue
                key = (domain, src)
                if key not in hist or scene not in hist[key]:
                    continue
                hm = hist[key][scene]
                om = rec["combos"][combo]["metrics"]
                for mk in HIST_METRICS[domain]:
                    if mk not in hm or mk not in om:
                        continue
                    d = abs(float(om[mk]) - float(hm[mk]))
                    if mk in ("self", "heldout"):
                        max_psnr_diff = max(max_psnr_diff, d)
                    else:
                        max_geom_diff = max(max_geom_diff, d)
                    out["items"].append({
                        "task": tag, "scene": scene, "combo": combo,
                        "historical_label": {"E8": "E8_50K", "A1": "A1", "A2": "A2"}[src],
                        "metric": mk, "ours": float(om[mk]), "historical": float(hm[mk]),
                        "abs_diff": d,
                    })
            # 单模型参照（B4_8K ← B4_val，B4_12K ← B4_last）与历史 paired.json 对拍
            for lab, src, hlab in (("B4_8K", "B4_8K", "B4_val"),
                                   ("B4_12K", "B4_12K", "B4_last")):
                if lab not in rec.get("refs", {}):
                    continue
                key = (domain, src)
                if key not in hist or scene not in hist[key]:
                    continue
                hm = hist[key][scene]
                om = rec["refs"][lab]["metrics"]
                for mk in HIST_METRICS[domain]:
                    if mk not in hm or mk not in om:
                        continue
                    d = abs(float(om[mk]) - float(hm[mk]))
                    if mk in ("self", "heldout"):
                        max_psnr_diff = max(max_psnr_diff, d)
                    else:
                        max_geom_diff = max(max_geom_diff, d)
                    out["items"].append({
                        "task": tag, "scene": scene, "combo": "ref:" + lab,
                        "historical_label": hlab,
                        "metric": mk, "ours": float(om[mk]), "historical": float(hm[mk]),
                        "abs_diff": d,
                    })
    out["max_abs_diff_psnr"] = max_psnr_diff
    out["max_abs_diff_geom"] = max_geom_diff
    out["violations"] = [
        it for it in out["items"]
        if it["abs_diff"] > (out["tolerance_psnr"] if it["metric"] in ("self", "heldout")
                             else out["tolerance_geom"])
    ]
    return out


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def _fmt_delta_stats(st):
    ci = st["ci95"]
    w = "" if st["wins"] is None else " {}/{}".format(st["wins"], st["n"])
    return "{:+.4f} [{:+.4f},{:+.4f}]{}".format(st["mean_delta"], ci[0], ci[1], w)


def write_markdown(path, state, summary, acceptance_digest, timing_summary, run_info):
    L = []
    L.append("# E6-5-1 双前向几何/颜色交叉组合评测结果")
    L.append("")
    L.append("> 生成时间：{} ｜ 代码版本：`{}` ｜ 设备：{} ｜ torch={} gsplat={} cuda={}".format(
        run_info["generated_at"], run_info.get("git_commit") or "?", run_info.get("gpu", "?"),
        run_info.get("torch"), run_info.get("gsplat"), run_info.get("cuda")))
    L.append("")
    L.append("## 验收摘要")
    L.append("")
    L.append("- 检查次数：{} 组（场景×任务×组合），失败数 **{}**".format(
        acceptance_digest["n_checks"], acceptance_digest["n_failed"]))
    L.append("- 合并场几何 5 字段 vs G 独立基准：max_abs 全局最大 = **{:.3g}**；"
             "feature vs C 基准：**{:.3g}**".format(
                 acceptance_digest["max_geom_max_abs"], acceptance_digest["max_feature_max_abs"]))
    L.append("- 渲染 hook 逐视角核对参数：max_abs 全局最大 = **{:.3g}**；"
             "bitwise 全部通过 = **{}**".format(
                 acceptance_digest["max_hook_max_abs"], acceptance_digest["hook_all_bitwise"]))
    L.append("- 同源回放（重渲染 vs 原模型 forward）逐位相等：{}/{}；"
             "self 视角逐位相等：{}".format(
                 acceptance_digest["replay_primary_equal"], acceptance_digest["replay_primary_total"],
                 acceptance_digest["replay_self_equal"]))
    L.append("- 期望深度 ED/alpha 检查：{} 组；max_abs 最大 = {:.3g} / {:.3g}".format(
        acceptance_digest["n_ed_checks"], acceptance_digest["max_ed_max_abs"],
        acceptance_digest["max_ed_alpha_max_abs"]))
    hist = acceptance_digest.get("historical")
    if isinstance(hist, dict) and "performed" in hist:
        hist_entries = [hist]
    elif isinstance(hist, dict):
        hist_entries = list(hist.values())
    else:
        hist_entries = []
    performed = [h for h in hist_entries if isinstance(h, dict) and h.get("performed")]
    if performed:
        max_psnr = max(h.get("max_abs_diff_psnr", 0.0) for h in performed)
        max_geom = max(h.get("max_abs_diff_geom", 0.0) for h in performed)
        n_viol = sum(len(h.get("violations", [])) for h in performed)
        n_items = sum(len(h.get("items", [])) for h in performed)
        L.append("- 同源回放 vs 历史 paired.json：{} 项，PSNR 最大差 **{:.3e} dB**，"
                 "几何指标最大差 **{:.3e}**；超阈值 {} 项".format(
                     n_items, max_psnr, max_geom, n_viol))
    elif hist_entries:
        L.append("- 同源回放 vs 历史 paired.json：未提供（仅本地海思冒烟）")
    L.append("")

    L.append("## 权重与配置")
    L.append("")
    L.append("| 来源 | 权重路径 | sha256 前 16 位 | 来源记录 |")
    L.append("|---|---|---|---|")
    for src in SOURCE_LABELS:
        w = run_info["weights"][src]
        L.append("| {} | `{}` | `{}` | {} |".format(
            src, w["path"], w["sha256"][:16], w.get("origin", "")))
    refs_info = run_info.get("extra_refs") or {}
    if refs_info:
        L.append("")
        L.append("**额外单模型参照（只做单模型前向+渲染+指标，不参与六组组合）**")
        L.append("")
        L.append("| 参照标签 | 权重路径 | sha256 前 16 位 | 来源记录 |")
        L.append("|---|---|---|---|")
        for lab, w in refs_info.items():
            L.append("| {} | `{}` | `{}` | {} |".format(
                lab, w["path"], w["sha256"][:16], w.get("origin", "")))
    L.append("")
    L.append("配置：`{}`（sha256 `{}`）；输入分辨率 {}；组合：{}。".format(
        run_info["cfg_path"], run_info["cfg_sha256"][:16], run_info["in_res"],
        ", ".join(COMBO_IDS + ())))
    L.append("")

    for domain in summary["domains"]:
        L.append("## {}".format(domain))
        L.append("")
        for tag, ts in summary["domains"][domain].items():
            L.append("### {} / {}（{} 场景）".format(domain, tag, ts["n_scenes"]))
            L.append("")
            prim = [k for k in PRIMARY_TABLE_METRICS.get((domain, tag), []) if k in ts["combos"]["E8/E8"]["metrics"]]
            if not prim:
                prim = list(ts["combos"]["E8/E8"]["metrics"].keys())[:4]
            head = "| 组合 (G/C) | " + " | ".join(prim) + " |"
            sep = "|---|" + "|".join(["---:"] * len(prim)) + "|"
            L.append(head)
            L.append(sep)
            for c in COMBO_IDS:
                if c not in ts["combos"]:
                    continue
                cells = []
                for k in prim:
                    m = ts["combos"][c]["metrics"][k]["mean"]
                    cells.append("{:.4f}".format(m))
                L.append("| {} | {} |".format(c, " | ".join(cells)))
            for lab, rs in ts.get("refs", {}).items():
                cells = []
                for k in prim:
                    m = rs["metrics"][k]["mean"]
                    cells.append("{:.4f}".format(m))
                L.append("| ref:{}（单模型） | {} |".format(lab, " | ".join(cells)))
            L.append("")
            L.append("**关键配对差（A−B，2000 次 bootstrap 95% 区间；胜场=按指标方向 A 优于 B）**")
            L.append("")
            kc = [k for k in prim]
            L.append("| 对比 | " + " | ".join(kc) + " |")
            L.append("|---|" + "|".join(["---:"] * len(kc)) + "|")
            for ck, cd in ts["contrasts"].items():
                cells = [_fmt_delta_stats(cd["metrics"][k]) for k in kc]
                L.append("| {} | {} |".format(ck, " | ".join(cells)))
            L.append("")
            # 先给简短结论
            L.append("**要点**：")
            main = ts["contrasts"].get("A1/E8 - A1/A1")
            if main is not None and tag in ("main", "heldout82", "self704"):
                mk = "heldout" if tag != "self704" else "self"
                if mk in main["metrics"]:
                    st = main["metrics"][mk]
                    L.append("- A1/E8 − A1/A1 在 `{}`：{:+.4f} dB，95% CI [{:+.4f}, {:+.4f}]，"
                             "胜场 {}/{}。".format(mk, st["mean_delta"], st["ci95"][0],
                                                st["ci95"][1], st["wins"], st["n"]))
            a2 = ts["contrasts"].get("A2/E8 - A2/A2")
            if a2 is not None:
                mk = "heldout" if tag != "self704" else "self"
                if mk in a2["metrics"]:
                    st = a2["metrics"][mk]
                    L.append("- A2/E8 − A2/A2 在 `{}`：{:+.4f} dB，95% CI [{:+.4f}, {:+.4f}]，"
                             "胜场 {}/{}。".format(mk, st["mean_delta"], st["ci95"][0],
                                                st["ci95"][1], st["wins"], st["n"]))
            for lab in ts.get("refs", {}):
                for other in ("E8/E8", "A1/A1", "A1/E8"):
                    ck = "ref:{} - {}".format(lab, other)
                    if ck not in ts["contrasts"]:
                        continue
                    mk = "heldout" if tag != "self704" else "self"
                    st = ts["contrasts"][ck]["metrics"].get(mk)
                    if st is not None:
                        L.append("- 参照 {} − {} 在 `{}`：{:+.4f} dB，95% CI [{:+.4f}, {:+.4f}]，"
                                 "胜场 {}/{}。".format(lab, other, mk, st["mean_delta"],
                                                    st["ci95"][0], st["ci95"][1],
                                                    st["wins"], st["n"]))
            L.append("")

    L.append("## 耗时与峰值显存")
    L.append("")
    L.append("| 阶段 | n | 中位 (s) | 最小 | 最大 |")
    L.append("|---|---:|---:|---:|---:|")
    for key, st in timing_summary["timing_s"].items():
        L.append("| {} | {} | {:.4f} | {:.4f} | {:.4f} |".format(
            key, st["n"], st["median"], st["min"], st["max"]))
    L.append("")
    L.append("峰值显存（torch.cuda.max_memory_allocated，含常驻模型）：分阶段最大值中的最大 **{:.2f} GiB**；"
             "按阶段中位：{}".format(
                 timing_summary["global_peak_gib"],
                 ", ".join("{}={:.2f}GiB".format(k, v["median"])
                           for k, v in timing_summary["peak_gib"].items())))
    L.append("")
    L.append("## 说明与遗留")
    L.append("")
    L.append("- 合并规则：几何 4 字段+`opacity_precompute` 来自 G；`feature` 来自 C 的完整 SH1 系数"
             "（4×3），直接送 gsplat，未转 RGB、未 sigmoid/clamp。")
    L.append("- 同源回放与历史 paired.json 的差值来自同套 91b 口径（整组 MSE→PSNR，场景等权）；"
             "海思 self704 的 `self` 为逐视角均值（72 号口径），`self_mse` 为整组 MSE→PSNR。")
    L.append("- 海思 34 例全量：本轮按约定先做本地小规模验证；全量用 `hisilicon_bench/80_batch_e6_5_1.sh` "
             "在本地 WSL 跑（34×2 任务），结果另存。")
    L.append("- 单模型参照 B4（B4_8K / B4_12K）：只做单模型前向 + 原路径渲染 + 同口径指标，"
             "不参与六组组合，也不做几何冻结验收（仅两次前向逐位重复性核对与历史 paired.json 对拍）。"
             "H100 正式运行由 paired-b4 的 `B4_val`(8K) / `B4_last`(12K) 自动加入，"
             "本机可用 `--extra-refs B4_12K=<ckpt_12000.pt>`（4K 同理）复现。")
    L.append("- E6-5-2 未开始。")
    for domain in summary["domains"]:
        for tag, ts in summary["domains"][domain].items():
            dr = ts.get("metrics_dropped_nonfinite") or {}
            if dr:
                L.append("- `{}/{}` 汇总时剔除含缺失/非有限值的次级指标（如空深度桶）：{}。".format(
                    domain, tag, ", ".join("{}×{}".format(k, v) for k, v in dr.items())))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_argparser():
    ap = argparse.ArgumentParser(description="E6-5-1 dual-forward geometry/color recombination evaluation")
    ap.add_argument("--repo", required=True, help="2Xplat 仓根")
    ap.add_argument("--cfg", required=True, help="768/p8/gpp16 yaml")
    ap.add_argument("--paired-b4", default="", help="B4 paired.json（E8/A1 权重 + DL3DV/Hypersim 窗口）")
    ap.add_argument("--paired-b3", default="", help="B3 paired.json（A2 权重 + 窗口对齐校验）")
    ap.add_argument("--weights", action="append", default=[], metavar="LABEL=PATH",
                    help="覆盖或提供来源权重（E8= / A1= / A2=），可多次")
    ap.add_argument("--extra-refs", action="append", default=[], metavar="LABEL=PATH",
                    help="额外单模型参照（只做单模型前向+渲染+指标，不参与六组组合），可多次，"
                         "如 B4_12K=<ckpt>；paired-b4 有 B4_val/B4_last 时自动加 B4_8K/B4_12K")
    ap.add_argument("--no-auto-b4", action="store_true",
                    help="不自动从 paired-b4[B4_val/B4_last] 添加 B4 参照模型")
    ap.add_argument("--domains", default="dl3dv,hypersim", help="逗号分隔：dl3dv,hypersim,hisilicon")
    ap.add_argument("--out", required=True)
    ap.add_argument("--in-res", type=int, default=768)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-dl", type=int, default=0)
    ap.add_argument("--limit-hs", type=int, default=0)
    ap.add_argument("--hisi-root", default="D:/dataset/测试数据/海思端侧重建拍摄数据v2")
    ap.add_argument("--hisi-cases", default="", help="逗号分隔 case 编号（如 1,6），默认全部")
    ap.add_argument("--hisi-limit", type=int, default=0)
    ap.add_argument("--hisi-tgt-res", type=int, default=704)
    ap.add_argument("--hisi-skip-self704", action="store_true")
    ap.add_argument("--hisi-skip-heldout82", action="store_true")
    ap.add_argument("--ply-scenes", type=int, default=0, help="每域前 N 个场景导出 PLY（0=不导出）")
    ap.add_argument("--ply-combos", default="all", help="all 或逗号分隔的组合名（如 E8/E8,A1/E8）")
    ap.add_argument("--fig-tile", type=int, default=320)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--skip-repeat-check", action="store_true")
    ap.add_argument("--no-ed-check", action="store_true")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--cmd", default="")
    return ap


def main():
    args = build_argparser().parse_args()
    # 绝对路径（build_model 会 os.chdir(repo)）
    args.repo = os.path.abspath(args.repo)
    args.cfg = os.path.abspath(args.cfg)
    args.out = os.path.abspath(args.out)
    if args.paired_b4:
        args.paired_b4 = os.path.abspath(args.paired_b4)
    if args.paired_b3:
        args.paired_b3 = os.path.abspath(args.paired_b3)
    if args.hisi_root:
        args.hisi_root = os.path.abspath(args.hisi_root)
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    for d in domains:
        if d not in ("dl3dv", "hypersim", "hisilicon"):
            raise SystemExit("❌ 未知 domain: {}".format(d))
    if not domains:
        raise SystemExit("❌ --domains 为空")
    if not os.path.isdir(args.repo):
        raise SystemExit("❌ repo 不存在: {}".format(args.repo))
    if not os.path.isfile(args.cfg):
        raise SystemExit("❌ cfg 不存在: {}".format(args.cfg))

    os.environ.pop("HISI_B200_ENTRY", None)
    os.environ.pop("ABC_ALLOW_UNEXPECTED", None)
    torch.backends.cudnn.deterministic = True
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    log_dir = os.path.join(args.out, "run.log")

    paired_ctx = load_paired_context(args)
    if any(d in ("dl3dv", "hypersim") for d in domains):
        if "windows" not in paired_ctx or not paired_ctx["windows"]:
            raise SystemExit("❌ 需要 --paired-b4 提供 DL3DV/Hypersim 窗口")
        for d in domains:
            if d in ("dl3dv", "hypersim") and d not in paired_ctx["windows"]:
                raise SystemExit("❌ paired-b4 缺少 {} 窗口".format(d))
    weights, origins, extra_refs = resolve_weights(args, paired_ctx)

    log("🚀 E6-5-1 双前向几何/颜色交叉组合评测")
    log("  repo  : {}".format(args.repo))
    log("  cfg   : {}".format(args.cfg))
    log("  out   : {}".format(args.out))
    log("  domains: {}".format(",".join(domains)))
    log("  weights:")
    w_info = {}
    for src in SOURCE_LABELS:
        p = weights[src]
        sz = os.path.getsize(p)
        sha = file_sha256(p)
        w_info[src] = {"path": p, "bytes": int(sz), "sha256": sha, "origin": origins[src]}
        log("    {} = {} ({} bytes, sha256={}…)".format(src, p, sz, sha[:16]))
    ref_info = {}
    if extra_refs:
        log("  extra refs (单模型参照，不参与组合):")
        for lab, ref in extra_refs.items():
            p = ref["path"]
            sz = os.path.getsize(p)
            sha = file_sha256(p)
            ref_info[lab] = {"path": p, "bytes": int(sz), "sha256": sha,
                             "origin": ref["origin"]}
            log("    {} = {} ({} bytes, sha256={}…, {})".format(
                lab, p, sz, sha[:16], ref["origin"]))
    cfg_sha = file_sha256(args.cfg)

    # 模型（三个来源共用同一配置；参照模型各自独立加载）
    log("🔧 构建来源模型{} …".format(
        " + {} 个参照".format(len(extra_refs)) if extra_refs else ""))
    models = _load_models(args, weights, extra_refs, args.cfg, dev)
    cfg = models["E8"]["cfg"]
    sig = models["_sig"]

    state = {
        "records": {d: {} for d in domains},
        "acceptance": {"baselines": [], "checks": []},
        "timing_lists": {},
        "peak_lists": {},
        "ply": [],
    }
    run_start = time.time()
    hist_checks = {}

    dom_ply_count = {d: 0 for d in domains}
    for domain in domains:
        state["records"][domain] = {}
        log("\n========== domain: {} ==========".format(domain))
        for task in iter_tasks(domain, args, paired_ctx):
            tag = task["task"]
            if tag not in state["records"][domain]:
                state["records"][domain][tag] = []
            # PLY 开关：只对每域前 N 个场景的 main/self704 任务导出
            if tag in ("main", "self704") and dom_ply_count[domain] < args.ply_scenes:
                task["export_ply"] = True
                dom_ply_count[domain] += 1
            else:
                task["export_ply"] = False
            try:
                rec = process_task(task, models, args, state, dev, args.out, paired_ctx)
            except AcceptanceError as e:
                log("❌ 验收失败 [{} {} {}]: {}".format(domain, task.get("scene"), tag, e))
                raise
            except Exception as e:  # noqa: BLE001
                log("❌ 运行失败 [{} {} {}]: {}: {}".format(
                    domain, task.get("scene"), tag, type(e).__name__, e))
                log(traceback.format_exc())
                raise
            state["records"][domain][tag].append(rec)

        if domain in ("dl3dv", "hypersim"):
            hist_checks[domain] = build_historical_crosscheck(state, paired_ctx, domain)

    # ---- 汇总 ----
    summary = {"experiment": "E6-5-1", "domains": {}}
    for domain in domains:
        summary["domains"][domain] = {}
        for tag, recs in state["records"][domain].items():
            if recs:
                summary["domains"][domain][tag] = build_task_summary(recs, domain, tag)

    # 验收汇总
    checks = state["acceptance"]["checks"]
    if not checks:
        _fail("没有任何验收检查记录")
    max_geom = max(max(c["merge"]["geom_max_abs_vs_G_baseline"].values()) for c in checks)
    max_feat = max(c["merge"]["feature_max_abs_vs_C_baseline"] for c in checks)
    hook_max = max(max(c["hook_primary"]["max_abs"].values()) for c in checks)
    hook_bit = all(all(c["hook_primary"]["bitwise"].values()) for c in checks)
    if any(c.get("hook_self") for c in checks):
        hook_max_s = max(max(c["hook_self"]["max_abs"].values()) for c in checks if c.get("hook_self"))
        hook_max = max(hook_max, hook_max_s)
        hook_bit = hook_bit and all(all(c["hook_self"]["bitwise"].values()) for c in checks if c.get("hook_self"))
    replay_p = [c for c in checks if c["same_source_replay"] is not None]
    replay_s = [c for c in checks if c["same_source_replay_self"] is not None]
    ed_chk = [c for c in checks if c["ed_check_primary"].get("performed")]
    ed_max = max((c["ed_check_primary"]["ray_ed_max_abs_vs_G_baseline"] for c in ed_chk), default=0.0)
    eda_max = max((c["ed_check_primary"]["ray_alpha_max_abs_vs_G_baseline"] for c in ed_chk), default=0.0)
    alpha_max = max(c["alpha_primary"]["alpha_max_abs_vs_baseline"] for c in checks)
    alpha_s_max = max((c["alpha_self"]["alpha_max_abs_vs_baseline"] for c in checks
                       if c["alpha_self"] is not None), default=0.0)
    assert max_geom == 0.0 and max_feat == 0.0 and hook_max == 0.0 and alpha_max == 0.0 \
        and alpha_s_max == 0.0 and ed_max == 0.0 and eda_max == 0.0 and hook_bit
    assert all(c["same_source_replay"]["primary_bitwise_equal"] for c in replay_p)
    assert all(c["same_source_replay_self"]["self_bitwise_equal"] for c in replay_s)
    assert all(c["field_integrity_after"]["geom_unchanged"] and c["field_integrity_after"]["feature_unchanged"]
               for c in checks)

    # 验收报告：聚合所有文档 + 历史对拍
    acc_json = {
        "experiment": "E6-5-1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": {
            "merge": "G 的 xyz/scale/rotation/opacity/opacity_precompute + C 的完整 SH feature (B,N,4,3)，不转 RGB/不 clamp",
            "render": "合并后重新调用 G 的 _render_target_views（不复用 90.gaussians_of 的旧 render）",
            "checks": "几何 5 字段 vs G 独立基准 max_abs=0 且 bitwise；feature vs C 基准 max_abs=0 且 bitwise；"
                      "rasterization hook 逐视角核对 xyz/rotation/scale(exp)/opacity(SH+sigmoid)/feature；"
                      "同源回放重渲染 vs 原模型 forward 逐位相等；alpha 与 ED 与 G 基线 max_abs=0",
            "historical_tolerance_psnr": 1e-3,
            "historical_tolerance_geom": 1e-5,
        },
        "summary": {
            "n_checks": len(checks),
            "n_failed": 0,
            "max_geom_max_abs": float(max_geom),
            "max_feature_max_abs": float(max_feat),
            "max_hook_max_abs": float(hook_max),
            "hook_all_bitwise": bool(hook_bit),
            "replay_primary_equal": sum(1 for c in replay_p if c["same_source_replay"]["primary_bitwise_equal"]),
            "replay_primary_total": len(replay_p),
            "replay_self_equal": sum(1 for c in replay_s if c["same_source_replay_self"]["self_bitwise_equal"]),
            "max_alpha_self_max_abs": float(alpha_s_max),
            "n_ed_checks": len(ed_chk),
            "max_ed_max_abs": float(ed_max),
            "max_ed_alpha_max_abs": float(eda_max),
            "historical": hist_checks if hist_checks else {"performed": False},
        },
        "baselines": state["acceptance"]["baselines"],
        "checks": checks,
        "historical_crosscheck": hist_checks,
    }
    write_json(os.path.join(args.out, "acceptance", "geometry_freeze.json"), acc_json)
    acc_md = os.path.join(args.out, "acceptance", "geometry_freeze.md")
    with open(acc_md, "w", encoding="utf-8", newline="\n") as f:
        f.write("# E6-5-1 几何冻结验收报告\n\n")
        f.write("生成：{}（{} 组检查，失败 0 组）\n\n".format(acc_json["generated_at"], len(checks)))
        f.write("## 全局结论\n\n")
        f.write("| 检查 | 结果 | 阈值 |\n|---|---|---|\n")
        f.write("| 合并场几何 vs G 独立基准（xyz/scale/rotation/opacity/op_pre） | max_abs=%.3g | 必须 0 |\n" % max_geom)
        f.write("| 合并场 feature vs C 独立基准 | max_abs=%.3g | 必须 0 |\n" % max_feat)
        f.write("| 渲染器实参 hook（xyz/rotation/scale/opacity/feature） | max_abs=%.3g；bitwise=%s | 必须 0 且逐位 |\n"
                % (hook_max, bool(hook_bit)))
        f.write("| 同源回放主目标渲染 vs 原 forward | %d/%d 逐位相等 | 必须逐位 |\n"
                % (acc_json["summary"]["replay_primary_equal"], acc_json["summary"]["replay_primary_total"]))
        f.write("| 同源回放 self 渲染 vs 基线 | %d/%d 逐位相等 | 必须逐位 |\n"
                % (acc_json["summary"]["replay_self_equal"], len(replay_s)))
        f.write("| 渲染 alpha vs 基线 | 主 %.3g / self %.3g | 必须 0 |\n" % (alpha_max, alpha_s_max))
        f.write("| 期望深度 ED / 深度 alpha vs G 基线（%d 组） | %.3g / %.3g | 必须 0 |\n"
                % (len(ed_chk), ed_max, eda_max))
        f.write("| 任务末尾 live 场完整性 | %d/%d 未变 | 必须全部不变 |\n"
                % (sum(1 for c in checks if c["field_integrity_after"]["geom_unchanged"]
                       and c["field_integrity_after"]["feature_unchanged"]), len(checks)))
        if hist_checks:
            for dom, hc in hist_checks.items():
                if hc.get("performed"):
                    f.write("| 历史 paired.json 对拍（%s） | PSNR max_diff=%.3e dB；几何 max_diff=%.3e；越界 %d | "
                            "记录（不阻断） |\n" % (
                                dom, hc["max_abs_diff_psnr"], hc["max_abs_diff_geom"],
                                len(hc.get("violations", []))))
        f.write("\n## 逐场景逐组合明细\n\n")
        f.write("| 域 | 场景 | 任务 | 组合 | geom(G) max | feature(C) max | hook max | alpha | "
                "ED/alpha | replay 主 | replay self |\n|---|---|---|---|---:|---:|---:|---:|---|---|---|\n")
        for c in checks:
            gm = max(c["merge"]["geom_max_abs_vs_G_baseline"].values())
            hm = max(c["hook_primary"]["max_abs"].values())
            if c.get("hook_self"):
                hm = max(hm, max(c["hook_self"]["max_abs"].values()))
            rp = "—" if c["same_source_replay"] is None else (
                "逐位✓" if c["same_source_replay"]["primary_bitwise_equal"] else "FAIL")
            rs = "—" if c["same_source_replay_self"] is None else (
                "逐位✓" if c["same_source_replay_self"]["self_bitwise_equal"] else "FAIL")
            ed = c["ed_check_primary"]
            ed_s = "—" if not ed.get("performed") else "{:.2g}/{:.2g}".format(
                ed["ray_ed_max_abs_vs_G_baseline"], ed["ray_alpha_max_abs_vs_G_baseline"])
            f.write("| {} | {} | {} | {} | {:.3g} | {:.3g} | {:.3g} | {:.3g} | {} | {} | {} |\n".format(
                c["domain"], c["scene"], c["task"], c["combo"],
                gm, c["merge"]["feature_max_abs_vs_C_baseline"], hm,
                c["alpha_primary"]["alpha_max_abs_vs_baseline"], ed_s, rp, rs))
        f.write("\n完整逐视角统计见 `geometry_freeze.json`。\n")

    # ---- 耗时与峰值显存 ----
    timing_summary = {"timing_s": {}, "peak_gib": {}, "global_peak_gib": 0.0}
    for k, vals in state["timing_lists"].items():
        a = np.array(vals, dtype=np.float64)
        timing_summary["timing_s"][k] = {
            "n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max()),
        }
    for k, vals in state["peak_lists"].items():
        a = np.array(vals, dtype=np.float64)
        timing_summary["peak_gib"][k] = {
            "n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max()),
        }
    timing_summary["peak_gib_max_by_stage"] = {
        k: float(max(v)) for k, v in state["peak_lists"].items() if len(v)}
    if timing_summary["peak_gib_max_by_stage"]:
        timing_summary["global_peak_gib"] = float(
            max(timing_summary["peak_gib_max_by_stage"].values()))
    timing_summary["models_build_s"] = {s: models[s]["build_s"] for s in SOURCE_LABELS}
    timing_summary["ref_models_build_s"] = {
        lab: models["extra_refs"][lab]["build_s"] for lab in models.get("extra_refs", {})}
    timing_summary["total_run_s"] = float(time.time() - run_start)
    timing_summary["notes"] = ("source_forward 含一次模型前向+目标渲染；repeat 为重复性核对；"
                               "merged_render_primary/self 为合并场重新渲染；"
                               "peak 为 torch.cuda.max_memory_allocated（含常驻模型，GiB）")
    write_json(os.path.join(args.out, "timing.json"), timing_summary)

    # ---- 版本 ----
    try:
        import gsplat
        gsplat_ver = getattr(gsplat, "__version__", "?")
    except Exception:  # noqa: BLE001
        gsplat_ver = "?"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    generated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_info = {
        "experiment": "E6-5-1",
        "generated_at": generated_at,
        "git_commit": args.git_commit or os.environ.get("E65_GIT_COMMIT", ""),
        "script_path": os.path.abspath(__file__),
        "script_sha256": file_sha256(os.path.abspath(__file__)),
        "hostname": os.uname().nodename if hasattr(os, "uname") else "",
        "gpu": gpu_name,
        "torch": torch.__version__,
        "gsplat": gsplat_ver,
        "cuda": torch.version.cuda,
        "cfg_path": args.cfg, "cfg_sha256": cfg_sha,
        "in_res": int(args.in_res),
        "weights": w_info,
        "extra_refs": ref_info,
        "args": {k: (v if not isinstance(v, str) or len(v) < 4000 else v[:4000]) for k, v in vars(args).items()},
        "cmd": args.cmd,
        "domains": domains,
        "n_scenes": {d: {t: len(v) for t, v in state["records"][d].items()} for d in domains},
        "loading": {s: models[s]["loadinfo"] for s in SOURCE_LABELS},
        "loading_refs": {lab: models["extra_refs"][lab]["loadinfo"]
                         for lab in models.get("extra_refs", {})},
        "render_sig": sig,
    }
    write_json(os.path.join(args.out, "run_config.json"), run_info)

    write_json(os.path.join(args.out, "summary.json"), {
        "experiment": "E6-5-1",
        "generated_at": generated_at,
        "git_commit": run_info["git_commit"],
        "script_sha256": run_info["script_sha256"],
        "weights": w_info,
        "extra_refs": ref_info,
        "cfg_sha256": cfg_sha,
        "domains": summary["domains"],
        "acceptance_summary": acc_json["summary"],
        "timing": timing_summary,
    })

    write_markdown(os.path.join(args.out, "summary.md"), state, summary,
                   acc_json["summary"], timing_summary, run_info)

    log("\n===== 汇总（关键对照）=====")
    for domain in domains:
        for tag, ts in summary["domains"].get(domain, {}).items():
            log("  [{} / {}] n={}".format(domain, tag, ts["n_scenes"]))
            for ck, cd in ts["contrasts"].items():
                mk = "heldout" if ("heldout" in cd["metrics"] and tag != "self704") else (
                    "self" if "self" in cd["metrics"] else None)
                if mk:
                    st = cd["metrics"][mk]
                    log("    {} {}: {:+.4f} dB CI[{:+.4f},{:+.4f}] wins={}/{}".format(
                        ck, mk, st["mean_delta"], st["ci95"][0], st["ci95"][1], st["wins"], st["n"]))
            for lab, rs in ts.get("refs", {}).items():
                mk = "heldout" if ("heldout" in rs["metrics"] and tag != "self704") else "self"
                if mk in rs["metrics"]:
                    log("    ref:{} {} mean={:.4f} dB".format(lab, mk, rs["metrics"][mk]["mean"]))
    log("\n✅ E6-5-1 验收全部通过：{} 组检查，几何/feature/hook/ED/alpha max_abs 全为 0，"
        "同源回放逐位相等 {} 组".format(len(checks), len(replay_p)))
    log("✅ 输出：{}".format(args.out))
    log("E6_5_1_DUAL_FORWARD_DONE")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AcceptanceError as e:
        log("❌ AcceptanceError: {}".format(e))
        sys.exit(1)
    except SystemExit:
        raise

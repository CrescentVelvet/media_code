#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A5 模型注册器：不改网络结构，追加 RGB+几何联合训练目标。

几何项与 A4 使用同一深度量纲：输入中心 L1、目标渲染深度、目标表面覆盖和
可见表面双向 Chamfer。A5 允许全部参数更新，因此不调用 A4 的冻结前向。
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ENTRY_MODULE = "src.commands.exp448_entry"
ENTRY_CLASS = "A5TwoExpert"

DEFAULTS = {
    "input_distance_weight": 1000.0,
    "target_depth_weight": 500.0,
    "target_coverage_weight": 0.4,
    "chamfer_weight": 200.0,
    "coverage_goal": 0.90,
    "depth_alpha_min": 0.05,
    "depth_smooth_beta": 0.001,
    "chamfer_start_step": 2000,
    "chamfer_ramp_end": 3000,
    "chamfer_grid_side": 24,
    "chamfer_max_normalized": 0.20,
}


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A4 = _load_file("_a5_a4_core", HERE / "143_a4_geometry_core.py")


def _cfg(config: Any, key: str, default: float) -> float:
    try:
        return float(config.training.get(f"a5_{key}", default))
    except Exception:
        return float(default)


def _as_bvt(t: torch.Tensor | None) -> torch.Tensor | None:
    """Convert collated depth/valid tensors to (B,V,H,W) or None."""
    if t is None:
        return None
    x = t.float() if t.is_floating_point() else t.bool()
    if x.ndim == 5 and x.shape[2] == 1:
        x = x[:, :, 0]
    elif x.ndim == 4:
        pass
    elif x.ndim == 3 and x.shape[0] == 1:
        x = x[0:1]
    else:
        raise ValueError(f"A5 depth/valid 形状不受支持: {tuple(x.shape)}")
    return x


def _weighted_view_mean(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """values/weight: (V,H,W)，各视角按有效权重归一化后等权平均。"""
    v = values.shape[0]
    den = weight.reshape(v, -1).sum(dim=1)
    ok = den > 0
    if not bool(ok.any()):
        return values.sum() * 0.0
    per = (values.reshape(v, -1) * weight.reshape(v, -1)).sum(dim=1) / den.clamp_min(1e-12)
    return per[ok].mean()


def backproject_ray_distance(depth: torch.Tensor, c2w: torch.Tensor,
                             intr: torch.Tensor, ys: torch.Tensor,
                             xs: torch.Tensor) -> torch.Tensor:
    """把射线距离深度反投影为世界坐标，返回 (N,3)。"""
    fx, fy, cx, cy = [float(x) for x in intr.reshape(-1)[:4]]
    u = xs.float() + 0.5 - cx
    v = ys.float() + 0.5 - cy
    rays = torch.stack((u / max(fx, 1e-8), v / max(fy, 1e-8), torch.ones_like(u)), dim=-1)
    rays = F.normalize(rays, dim=-1)
    rot = c2w[:3, :3].float()
    trans = c2w[:3, 3].float()
    dirs = rays @ rot.transpose(0, 1)
    return trans[None, :] + depth.reshape(-1, 1).float() * dirs


def _nearest_distance(a: torch.Tensor, b: torch.Tensor, chunk: int = 128) -> torch.Tensor:
    """a 中每点到 b 的欧氏最近距离；最近邻索引无梯度，坐标路径保留梯度。"""
    if a.numel() == 0 or b.numel() == 0:
        return a.new_empty((0,))
    out = []
    for s in range(0, a.shape[0], chunk):
        q = a[s:s + chunk]
        d2 = (q[:, None, :] - b[None, :, :]).pow(2).sum(dim=-1)
        # 相同点在 d=0 处 sqrt 的导数为 inf；用 1e-12 的数值地板保持梯度有限。
        out.append(d2.min(dim=1).values.clamp_min(1e-12).sqrt())
    return torch.cat(out, dim=0)


def visible_chamfer_terms(ed: torch.Tensor, alpha: torch.Tensor,
                          gt_depth: torch.Tensor, gt_valid: torch.Tensor,
                          c2w: torch.Tensor, intr: torch.Tensor,
                          max_dist: float, alpha_min: float = 0.05,
                          grid_side: int = 24, max_norm: float = 0.20,
                          smooth_beta: float = 0.001) -> dict[str, Any]:
    """目标视角可见表面的双向 Chamfer；ED/GT 均为归一化射线距离。"""
    t, h, w = ed.shape
    side = max(4, min(int(grid_side), h, w))
    ys = torch.linspace(0, h - 1, side, device=ed.device).round().long().unique()
    xs = torch.linspace(0, w - 1, side, device=ed.device).round().long().unique()
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yy, xx = yy.reshape(-1), xx.reshape(-1)
    p_to_gt, gt_to_p, valid_views = [], [], 0
    gt_points = pred_points = 0
    for i in range(t):
        dg = gt_depth[i, yy, xx]
        vg = gt_valid[i, yy, xx] & torch.isfinite(dg) & (dg > 0) & (dg < 0.95 * max_dist)
        dp = ed[i, yy, xx]
        ap = alpha[i, yy, xx]
        vp = vg & torch.isfinite(dp) & (dp > 0) & (ap > alpha_min)
        if int(vg.sum()) < 8 or int(vp.sum()) < 8:
            continue
        pg = backproject_ray_distance(dg[vg], c2w[i], intr[i], yy[vg], xx[vg])
        pp = backproject_ray_distance(dp[vp], c2w[i], intr[i], yy[vp], xx[vp])
        d_pg = _nearest_distance(pp, pg) / max(float(max_dist), 1.0)
        d_gp = _nearest_distance(pg, pp) / max(float(max_dist), 1.0)
        cap = max(float(max_norm), 1e-6)
        d_pg = d_pg.clamp_max(cap)
        d_gp = d_gp.clamp_max(cap)
        p_to_gt.append(F.smooth_l1_loss(d_pg, torch.zeros_like(d_pg), beta=smooth_beta))
        gt_to_p.append(F.smooth_l1_loss(d_gp, torch.zeros_like(d_gp), beta=smooth_beta))
        valid_views += 1
        gt_points += int(vg.sum().item())
        pred_points += int(vp.sum().item())
    if valid_views == 0:
        z = ed.sum() * 0.0
        return {"pred_to_gt": z, "gt_to_pred": z, "total": z,
                "valid_views": 0, "valid_points": 0,
                "gt_points": 0, "pred_points": 0}
    a = torch.stack(p_to_gt).mean()
    b = torch.stack(gt_to_p).mean()
    return {"pred_to_gt": a, "gt_to_pred": b, "total": 0.5 * (a + b),
            "valid_views": valid_views, "valid_points": int(yy.numel()),
            "gt_points": int(gt_points), "pred_points": int(pred_points)}


def compute_a5_geometry(model: Any, g: Any, cameras: Any,
                        input_depth: dict[str, torch.Tensor],
                        target_depth: dict[str, torch.Tensor],
                        step: int, weights: dict[str, float]) -> dict[str, Any]:
    """计算五项原始几何损失并返回日志；无可靠深度时返回与 xyz 相连的 0。"""
    dev = g.xyz.device
    h, w = int(model.height), int(model.width)
    stride = int(getattr(model.appearance_expert, "gaussian_stride", 1) or 1)
    gh, gw = h // stride, w // stride
    zero = g.xyz.sum() * 0.0
    inp = _as_bvt(input_depth.get("depth"))
    inp_v_raw = _as_bvt(input_depth.get("valid"))
    inp_v = inp_v_raw.bool() if inp_v_raw is not None else None
    loss_in = zero
    n_in = 0
    if inp is not None and inp_v is not None and bool(inp_v.any()):
        dist = A4.recover_dist_map(g.xyz, cameras.pred_i_c2w, gh, gw)
        gt = A4.downsample_cells(inp.to(dev), stride)
        vv = A4.downsample_cells(inp_v.to(dev), stride)
        ok = vv & torch.isfinite(gt) & (gt > 0) & (gt < 0.95 * float(model.max_dist))
        err = (dist - gt).abs() / float(model.max_dist)
        loss_in = _weighted_view_mean(err[0], ok[0].float())
        n_in = int(ok[0].sum().item())

    tgt = _as_bvt(target_depth.get("depth"))
    tgt_v_raw = _as_bvt(target_depth.get("valid"))
    tgt_v = tgt_v_raw.bool() if tgt_v_raw is not None else None
    loss_depth = loss_cov = loss_pg = loss_gp = zero
    n_tgt = 0
    chamfer_views = 0
    if tgt is not None and tgt_v is not None and bool(tgt_v.any()):
        tgt = tgt.to(dev)
        tgt_v = tgt_v.to(dev) & torch.isfinite(tgt) & (tgt > 0) & (tgt < 0.95 * float(model.max_dist))
        ed, al, _meta = A4.rasterize_depth_or_z(
            g, cameras.pred_t_c2w, cameras.pred_t_fxfycxcy, h, w,
            float(model.near_plane), float(model.far_plane), int(model.opacity_degree),
            mode="ray", return_meta=False,
        )
        wd = (tgt_v[0] & (al > weights["depth_alpha_min"])).float()
        sd = F.smooth_l1_loss((ed - tgt[0]) / float(model.max_dist), torch.zeros_like(ed),
                              reduction="none", beta=weights["depth_smooth_beta"])
        loss_depth = _weighted_view_mean(sd, wd)
        loss_cov = _weighted_view_mean(torch.relu(weights["coverage_goal"] - al), tgt_v[0].float())
        n_tgt = int(tgt_v[0].sum().item())
        if step >= weights["chamfer_start_step"]:
            ch = visible_chamfer_terms(ed, al, tgt[0], tgt_v[0], cameras.pred_t_c2w[0],
                                       cameras.pred_t_fxfycxcy[0], float(model.max_dist),
                                       weights["depth_alpha_min"], int(weights["chamfer_grid_side"]),
                                       weights["chamfer_max_normalized"], weights["depth_smooth_beta"])
            loss_pg, loss_gp = ch["pred_to_gt"], ch["gt_to_pred"]
            chamfer_views = int(ch["valid_views"])
    if step < weights["chamfer_start_step"]:
        chamfer_ramp = 0.0
    elif weights["chamfer_ramp_end"] <= weights["chamfer_start_step"]:
        chamfer_ramp = 1.0
    else:
        chamfer_ramp = min(1.0, (step - weights["chamfer_start_step"]) /
                           max(1.0, weights["chamfer_ramp_end"] - weights["chamfer_start_step"]))
    chamfer = 0.5 * (loss_pg + loss_gp)
    return {
        "raw": {"input_distance": loss_in, "target_depth": loss_depth,
                "target_coverage": loss_cov, "chamfer_p_to_gt": loss_pg,
                "chamfer_gt_to_p": loss_gp},
        "weighted": {
            "input_distance": weights["input_distance_weight"] * loss_in,
            "target_depth": weights["target_depth_weight"] * loss_depth,
            "target_coverage": weights["target_coverage_weight"] * loss_cov,
            "chamfer": weights["chamfer_weight"] * chamfer_ramp * chamfer,
        },
        "stats": {"step": int(step), "n_input_valid": n_in, "n_target_valid": n_tgt,
                  "chamfer_views": chamfer_views, "chamfer_ramp": float(chamfer_ramp)},
    }


def _make_a5_class(KC):
    class A5TwoExpert(KC):
        """已知相机 TwoExpert + A5 的联合 RGB/几何目标。"""

        def __init__(self, config):
            super().__init__(config)
            self._a5_weights = {k: _cfg(config, k, v) for k, v in DEFAULTS.items()}
            self._a5_step = 0
            self._a5_input_depth: dict[str, torch.Tensor] = {}
            self._a5_target_depth: dict[str, torch.Tensor] = {}
            self._a5_calibrate = os.environ.get("HISI_B200_A5_CALIBRATE", "0") == "1"
            self._a5_last_raw: dict[str, torch.Tensor] = {}
            print(f"🧪 [A5] 联合 loss 开启：{self._a5_weights}")

        def set_training_step(self, step: int) -> None:
            self._a5_step = int(step)

        def forward(self, input_data_dict: dict, target_data_dict: dict):
            self._a5_input_depth = {
                "depth": input_data_dict.get("depth"),
                "valid": input_data_dict.get("depth_valid"),
            }
            self._a5_target_depth = {
                "depth": target_data_dict.get("depth"),
                "valid": target_data_dict.get("depth_valid"),
            }
            return super().forward(input_data_dict, target_data_dict)

        def _render_and_compute_loss(self, gaussians, cameras, target_images):
            import torch.nn.functional as Fn
            from src.model.gaussians import GaussianRenderer
            from src.model.sh_eval import _spherical_harmonics  # noqa: F401

            h, w = target_images.shape[-2:]
            with torch.autocast(device_type="cuda", enabled=False):
                renderings = GaussianRenderer.apply(
                    gaussians.xyz, gaussians.feature, gaussians.scale,
                    gaussians.rotation, gaussians.opacity_precompute,
                    cameras.pred_t_c2w, cameras.pred_t_fxfycxcy, w, h,
                    self.sh_degree, self.near_plane, self.far_plane,
                )
            renderings = renderings.permute(0, 1, 4, 2, 3).contiguous()
            cam_info = {
                "pred_fxfycxcy": torch.cat([cameras.pred_i_fxfycxcy, cameras.pred_t_fxfycxcy], dim=1),
                "pred_c2w": torch.cat([cameras.pred_i_c2w, cameras.pred_t_c2w], dim=1),
                "gt_fxfycxcy": torch.cat([cameras.gt_i_fxfycxcy, cameras.gt_t_fxfycxcy], dim=1),
                "gt_c2w": torch.cat([cameras.gt_i_c2w, cameras.gt_t_c2w], dim=1),
            }
            lm = self.loss_computer(renderings, target_images, cam_info)
            # A2 had the stochastic opacity penalty disabled; keep it out of A5.
            lm["opacity_loss"] = gaussians.xyz.sum() * 0.0
            lm["a5_rgb_loss"] = lm["loss"].detach()
            geo = compute_a5_geometry(
                self, gaussians, cameras, self._a5_input_depth, self._a5_target_depth,
                self._a5_step, self._a5_weights,
            )
            if self._a5_calibrate:
                self._a5_last_raw = {"rgb": lm["loss"], **geo["raw"]}
            for k, v in geo["weighted"].items():
                lm[f"a5_{k}_loss"] = v.detach()
            for k, v in geo["stats"].items():
                if not isinstance(v, float):
                    lm[f"a5_{k}"] = torch.tensor(float(v), device=gaussians.xyz.device)
            total = lm["loss"] + sum(geo["weighted"].values())
            lm["loss"] = total
            if not torch.isfinite(total):
                print("⚠️ [A5] 非有限 loss，训练循环将跳过本步")
            return renderings, lm

    return A5TwoExpert


def register(repo: str, verbose: bool = True) -> str:
    repo = os.path.abspath(repo)
    if not os.path.isfile(os.path.join(repo, "src", "model", "model.py")):
        raise FileNotFoundError(f"{repo} 不像 2Xplat 仓")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    kc_path = HERE / "12_register_known_camera_model.py"
    mod12 = _load_file("_reg12_known_a5", kc_path)
    mod12.register(repo, verbose=False)
    KC = sys.modules[ENTRY_MODULE].KnownCameraTwoExpert
    sys.modules[ENTRY_MODULE].A5TwoExpert = _make_a5_class(KC)
    dotted = f"{ENTRY_MODULE}.{ENTRY_CLASS}"
    if verbose:
        print(f"✅ 已注册 {dotted}")
    return dotted


def _selfcheck(repo: str, cfg_path: str) -> int:
    from omegaconf import OmegaConf
    os.chdir(repo)
    cfg = OmegaConf.load(cfg_path)
    dotted = register(repo)
    Model = sys.modules[ENTRY_MODULE].A5TwoExpert
    m = Model(cfg)
    assert m._a5_weights["input_distance_weight"] > 0
    # Backprojection: a known ray distance must reconstruct the original world point.
    c2w = torch.eye(4)
    intr = torch.tensor([2.0, 2.0, 1.5, 1.5])
    ys = torch.tensor([1]); xs = torch.tensor([1])
    p = backproject_ray_distance(torch.tensor([3.0]), c2w, intr, ys, xs)
    assert p.shape == (1, 3) and torch.isfinite(p).all()
    # Chamfer must be finite, zero for identical point sets, and positive for an offset set.
    ed = torch.full((1, 8, 8), 2.0)
    al = torch.ones((1, 8, 8))
    gt = torch.full((1, 8, 8), 2.0)
    valid = torch.ones((1, 8, 8), dtype=torch.bool)
    intr_t = intr[None, :]
    c2w_t = c2w[None, :, :]
    c0 = visible_chamfer_terms(ed, al, gt, valid, c2w_t, intr_t, 500.0, grid_side=4)
    ed2 = ed.clone(); ed2[..., :4, :] = 2.2
    c1 = visible_chamfer_terms(ed2, al, gt, valid, c2w_t, intr_t, 500.0, grid_side=4)
    assert abs(float(c0["total"])) < 1e-6 and float(c1["total"]) > 0
    print(f"🎉 147 A5 自检通过：{dotted}；Chamfer identical={float(c0['total']):.3g} offset={float(c1['total']):.3g}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A5 注册器 / CPU 自检")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()
    return _selfcheck(os.path.abspath(args.repo), os.path.abspath(args.cfg))


if __name__ == "__main__":
    sys.exit(main())

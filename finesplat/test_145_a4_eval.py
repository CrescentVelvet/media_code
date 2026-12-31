#!/usr/bin/env python3
"""CPU 单元测试：E6-2-A4 评测口径（F 指标、bootstrap、一致性与特征漂移）。"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
REPO = (HERE.parent.parent / "2Xplat").resolve()

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

m145 = load("_a4_145", HERE / "145_eval_a4.py")
a4 = m145.a4
m144 = m145.m144
kc = load("_a4_kc2", HERE / "11_known_camera_two_expert.py")


def check_windows():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        paths = []
        for i in range(24):
            folder = root / str(i)
            folder.mkdir()
            path = folder / f"s{i}__cam_00.json"
            path.write_text(json.dumps({"frames": [{"file_path": str(j)} for j in range(90)]}))
            paths.append(path)
        listing = root / "scenes.txt"
        listing.write_text("".join(f"{p}\n" for p in paths))
        man = {"sources": {"hypersim": {"val_list": str(listing)}, "dl3dv": {"dev_list": str(listing)}}}
        hs = m145._fixed_windows(man, "hypersim", "dev")
        dl = m145._fixed_windows(man, "dl3dv", "dev")
        assert len(hs) == 12 and len(dl) == 24
        assert all(dl[p] == hs[p] for p in hs)
        assert all(len(set(i+t)) == 20 for i, t in dl.values())
        try:
            m145._fixed_windows(man, "dl3dv", "test")
        except KeyError:
            pass
        else:
            raise AssertionError("test reused dev list")


def main():
    check_windows()
    targets = [{"coverage_A_gt_0.5": 1., "coverage_A_gt_0.9": 0.75,
                "F": {"frac_gt_0.05": 0.25, "mean": 0.1}},
               {"coverage_A_gt_0.5": 0.5, "coverage_A_gt_0.9": 0.,
                "F": {"frac_gt_0.05": 0.75, "mean": None}}]
    assert m145._ue_target_mean(targets, "coverage_A_gt_0.5") == 0.75
    assert m145._ue_target_mean(targets, "coverage_A_gt_0.9") == 0.375
    assert m145._ue_target_mean(targets, "F.frac_gt_0.05") == 0.5
    assert m145._ue_target_mean(targets, "F.mean") == 0.1
    assert m145._ue_target_mean(targets, "missing") is None
    # Different coverage and an unreliable pixel must not enter either side.
    reliable = torch.tensor([True, True, True, False])
    ref = (torch.tensor([True, True, False, True]), torch.tensor([3., 90., 50., 70.]))
    err = torch.tensor([2., 4., 7., 8.])
    alpha = torch.tensor([1., 0.5, 1., 1.])
    common, metrics = m145._paired_errors(err, reliable, alpha, ref)
    assert err[common].tolist() == [2.] and metrics == {"mae_mm": 3., "p95_mm": 3.}
    _, empty = m145._paired_errors(err, reliable, alpha * 0, ref)
    assert empty == {"mae_mm": None, "p95_mm": None}
    rows = [{"scene": "same", "scene_path": name, "metric": val}
            for name, val in (("x", 3.), ("y", 7.))]
    result = m145._paired_summary({"a": rows, "b": rows[::-1]}, "a", ("metric",))
    assert result["paired_vs"]["b-a"]["metric"]["n"] == 2
    cases = [{"identity": role, "scene_path": path,
              "metrics": {"common_mae_mm": err, "reference_common_mae_mm": 4.}}
             for role, path, err in (("x", "a", 1.), ("x", "b", 3.), ("y", "c", 5.))]
    refs = {p: {"common_mae_mm": 99.} for p in "abc"}
    paired = m145._ue_paired_metric(cases, refs, "common_mae_mm")
    assert paired["by_identity"] == {"x": -2., "y": 1.}
    assert paired["mean"] == -0.5 and paired["n"] == 2
    assert m145._metric_deltas("tgt_mae_m", [-1.])["wins"] == 1
    # 点级 metric：A<=0.5、前后分向、坏点率均按可靠脸区分母。
    err = torch.tensor([5.0, -15.0, 1.0])
    tau = torch.tensor([10.0, 10.0, 10.0])
    al = torch.tensor([0.9, 0.4, 0.95])
    mm = m145._mask_metrics(err, torch.ones(3, dtype=torch.bool), tau, al)
    assert abs(mm["front_frac"] - 1 / 3) < 1e-7
    assert abs(mm["bad_rate"] - 1 / 3) < 1e-7  # 第二个 alpha<=0.5
    bp = m145.bootstrap_paired([1.0, 2.0, 3.0], n_boot=100, seed=777)
    assert bp["n"] == 3 and abs(bp["mean"] - 2.0) < 1e-9 and bp["ci95"][0] <= 2 <= bp["ci95"][1]
    # 同相机/同深度投影一致性为 0。
    z = torch.full((1, 8, 8), 2.0)
    al = torch.ones_like(z)
    c2w = torch.eye(4)[None]
    intr = torch.tensor([[4.0, 4.0, 4.0, 4.0]])
    rc = m145.reproj_consistency(z, al, c2w, intr, z, al, c2w, intr, stride=2)
    assert rc["cons_n"] > 0 and (rc["cons_absrel"] or 0) < 1e-6
    # 同模型特征漂移：cos=1, norm ratio=1（CPU 小模型）。
    m144._ensure_imports(REPO)
    cfg = OmegaConf.create({
        "model": {"class_name": "x", "dim1": 32, "dim2": 64, "dim3": 128,
                  "num_register_tokens": 1, "head_dim": 16, "inter_multi": 2, "qk_norm": True,
                  "stage1_nlayer": 1, "stage2_nlayer": 2, "stage3_nlayer": 2, "group_size": 2,
                  "patch_size": 8, "gaussians_per_patch": 16, "in_channels": 12,
                  "gaussians": {"sh_degree": 1, "opacity_degree": 0, "near_plane": .01,
                                "far_plane": 1e6, "scale_bias": -6.9, "scale_max": -1.2,
                                "opacity_bias": -2.0, "align_to_pixel": True, "max_dist": 500.0},
                  "da_model_name": "da3", "da_model_weights_path": "", "mvp_weights_path": ""},
        "data": {"resize_h": 32, "resize_w": 32, "scene_scale": 1.0, "square_crop": True},
        "training": {"num_views": [2], "target_views": [2], "batch_size_per_gpu": [1],
                     "l2_loss_weight": 0, "lpips_loss_weight": 0, "perceptual_loss_weight": 0,
                     "trans_loss_weight": 0, "rot_loss_weight": 0, "intrinsics_loss_weight": 0,
                     "depth_loss_weight": 1000, "grad_clip_norm": 1.0}})
    Model = kc._make_class(str(REPO))
    torch.manual_seed(1)
    m0 = Model(cfg)
    base = {k: v.detach().clone() for k, v in m0.state_dict().items()}
    model, _ = a4.build_model_from_state(Model, cfg, base, torch.device("cpu"))
    ref, _ = a4.build_model_from_state(Model, cfg, base, torch.device("cpu"))
    b, v, h, w = 1, 2, 32, 32
    c2w = torch.eye(4).repeat(b, v, 1, 1); c2w[0, :, 0, 3] = torch.tensor([.1, .2])
    intr = torch.tensor([[[24., 24., 16., 16.]] * v])
    batch = {"input_image": torch.rand(b, v, 3, h, w), "input_fxfycxcy": intr, "input_c2w": c2w,
             "target_image": torch.rand(b, v, 3, h, w), "target_fxfycxcy": intr.clone(), "target_c2w": c2w.clone()}
    fd = m145.feature_drift(model, ref, batch, torch.device("cpu"))
    for name in ("s3_patch_tokens", "dpt_out"):
        assert abs(fd[name]["cos_mean"] - 1.0) < 1e-6
        assert abs(fd[name]["cos_p10"] - 1.0) < 1e-6
        assert abs(fd[name]["norm_ratio_median"] - 1.0) < 1e-6
    # F 小图例子中的 ED/F/透明/遮挡由 143 自检覆盖；此处确认 merge 只换 feature。
    from src.model.gaussians import GaussianField
    g1 = GaussianField(xyz=torch.zeros(1, 2, 3), feature=torch.zeros(1, 2, 4, 3), scale=torch.ones(1, 2, 3),
                       rotation=torch.zeros(1, 2, 4), opacity=torch.ones(1, 2, 1, 1), opacity_precompute=None)
    g2 = GaussianField(xyz=torch.ones(1, 2, 3), feature=torch.ones(1, 2, 4, 3), scale=torch.zeros(1, 2, 3),
                       rotation=torch.ones(1, 2, 4), opacity=torch.zeros(1, 2, 1, 1), opacity_precompute=None)
    gm = m145._merge_field(g1, g2)
    assert torch.equal(gm.xyz, g1.xyz) and torch.equal(gm.feature, g2.feature)
    print("✅ CPU A4 评测口径测试通过：F 指标、bootstrap、投影一致性、特征漂移、几何/颜色合并")
    return 0


if __name__ == "__main__":
    sys.exit(main())

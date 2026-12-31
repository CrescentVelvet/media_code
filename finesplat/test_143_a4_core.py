#!/usr/bin/env python3
"""CPU 单元测试：E6-2-A4 冻结边界、176/192 行、A4 前向与可重载导出。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
REPO = (HERE.parent.parent / "2Xplat").resolve()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a4 = _load("_a4_core", HERE / "143_a4_geometry_core.py")
kc = _load("_a4_kc", HERE / "11_known_camera_two_expert.py")


def tiny_cfg():
    return OmegaConf.create({
        "model": {
            "class_name": "x", "dim1": 32, "dim2": 64, "dim3": 128,
            "num_register_tokens": 1, "head_dim": 16, "inter_multi": 2, "qk_norm": True,
            "stage1_nlayer": 1, "stage2_nlayer": 2, "stage3_nlayer": 2,
            "group_size": 2, "patch_size": 8, "gaussians_per_patch": 16,
            "in_channels": 12,
            "gaussians": {
                "sh_degree": 1, "opacity_degree": 0, "near_plane": 0.01,
                "far_plane": 1000000.0, "scale_bias": -6.9, "scale_max": -1.2,
                "opacity_bias": -2.0, "align_to_pixel": True, "max_dist": 500.0,
            },
            "da_model_name": "da3-giant", "da_model_weights_path": "", "mvp_weights_path": "",
        },
        "data": {"resize_h": 32, "resize_w": 32, "scene_scale": 1.0, "square_crop": True},
        "training": {
            "num_views": [2], "target_views": [2], "batch_size_per_gpu": [1],
            "l2_loss_weight": 0.0, "lpips_loss_weight": 0.0, "perceptual_loss_weight": 0.0,
            "trans_loss_weight": 0.0, "rot_loss_weight": 0.0, "intrinsics_loss_weight": 0.0,
            "depth_loss_weight": 1000.0, "grad_clip_norm": 1.0,
        },
    })


def make_inputs(dev):
    b, v, h, w = 1, 2, 32, 32
    c2w = torch.eye(4).repeat(b, v, 1, 1)
    c2w[0, :, 0, 3] = torch.tensor([0.1, 0.2])
    intr = torch.tensor([[[24.0, 24.0, 16.0, 16.0]] * v])
    inp = {"image": torch.rand(b, v, 3, h, w, generator=torch.Generator().manual_seed(1)),
           "fxfycxcy": intr, "c2w": c2w}
    tgt_c2w = c2w.clone()
    tgt_c2w[0, :, 1, 3] = torch.tensor([0.05, 0.15])
    tgt = {"image": torch.rand(b, v, 3, h, w),
           "fxfycxcy": intr.clone(), "c2w": tgt_c2w}
    return inp, tgt


def main():
    dev = torch.device("cpu")
    torch.manual_seed(777)
    Model = kc._make_class(str(REPO))
    cfg = tiny_cfg()
    ref = Model(cfg)
    ref.eval()
    ref.requires_grad_(False)
    base = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
    assert "gaussian_decoder.1.weight" in base
    assert tuple(base["gaussian_decoder.1.weight"].shape) == (a4.DECODER_ROWS, 128)

    model, rows = a4.build_model_from_state(Model, cfg, base, dev)
    # E8/A1/A2 完整 state 含训练态 VGG 与旧 attention coeffs 尾键；可忽略这些，但不得缺权重或漏未知键。
    stale = dict(base)
    stale["attention2.coeffs_x_0"] = torch.zeros(1)
    stale["loss_computer.perceptual_loss_module.vgg.features.0.weight"] = torch.zeros(1)
    m_stale, _ = a4.build_model_from_state(Model, cfg, stale, dev)
    assert a4.state_sha256(a4.export_full_state(stale, m_stale, ema=a4.make_trainable_ema(m_stale))) == a4.state_sha256(stale)
    bad = dict(base); bad["unexpected.module.weight"] = torch.zeros(1)
    try:
        a4.build_model_from_state(Model, cfg, bad, dev)
        raise AssertionError("未知 extra key 应被拒绝")
    except RuntimeError:
        pass
    init_bufs = a4.snapshot_buffers(model)
    manifest = a4.collect_trainable_manifest(model)
    assert manifest["geom_params"] == a4.GEOM_ROW_COUNT * 128
    assert manifest["sh_frozen_params"] == a4.SH_ROW_COUNT * 128
    assert not any(n.startswith(("stage1.", "stage2.", "image_tokenizer.", "merge_block1.", "resize_block1."))
                   for n in manifest["trainable_names"])
    assert not any(n.startswith("gaussian_decoder.1.") and not n.endswith(".0.geom")
                   for n in manifest["trainable_names"])
    # 1) 同一模型：A4 拆分前向必须与官方原始 predict_gaussians 路径逐位一致。
    inp, tgt = make_inputs(dev)
    with torch.no_grad():
        g_orig_same, _cams, _feats = a4.a4_forward(model, inp, tgt, amp=False, train_modes=False)
        g_official_same = a4.original_full_forward(model, inp, tgt)
    for k in ("xyz", "feature", "scale", "rotation", "opacity"):
        a4.require_exact(getattr(g_orig_same, k), getattr(g_official_same, k), f"same-model {k}")
    # 2) 独立 A4 架构参考模型（同权重/同参数布局）逐位一致；并证明初始训练参数导出 == E8 原 state。
    ref_a4, _ = a4.build_model_from_state(Model, cfg, base, dev)
    t_ref = a4.reference_forward_tokens(ref_a4, inp, tgt)
    t_live = a4.reference_forward_tokens(model, inp, tgt)
    for k in t_ref:
        a4.require_exact(t_live[k], t_ref[k], f"tokens {k}")
    with torch.no_grad():
        g_ref_a4, _c, _f = a4.a4_forward(ref_a4, inp, tgt, amp=False, train_modes=False)
    for k in ("xyz", "feature", "scale", "rotation", "opacity"):
        a4.require_exact(getattr(g_orig_same, k), getattr(g_ref_a4, k), f"independent-ref {k}")
    initial_trainable = a4.make_trainable_ema(model)
    assert a4.state_sha256(a4.export_full_state(base, model, ema=initial_trainable)) == a4.state_sha256(base)
    # 冻结验收与反例。
    rep0 = a4.verify_frozen_state(model, base, init_bufs)
    assert rep0["ok"] and rep0["mismatch_count"] == 0 and rep0["sh_max_abs"] == 0.0
    det = a4.detect_frozen_perturbation(model, base, init_bufs)
    assert det.get("frozen_param_detected") and det.get("sh_row_detected") and det.get("attention2_buffer_detected"), det
    # 后段一次假优化：所有训练组应收到非零梯度并更新，冻结参数/SH/buffer 逐位不变。
    a4.set_a4_train_modes(model, True)
    opt = a4.make_optimizer(model, lr=1e-5, weight_decay=0.05)
    before = {n: p.detach().clone() for n, p in a4.trainable_named_params(model).items()}
    g, _cams, _ = a4.a4_forward(model, inp, tgt, amp=False, train_modes=True)
    loss = g.xyz.square().mean() + 0.1 * g.feature.square().mean()
    loss.backward()
    for gname, grp in manifest["groups"].items():
        gn = a4.safe_grad_norm([dict(model.named_parameters())[n] for n in grp["names"]])
        assert gn > 0, (gname, gn)
    opt.step()
    changed = [n for n, p in a4.trainable_named_params(model).items()
               if not torch.equal(p.detach(), before[n])]
    assert set(changed) == set(manifest["trainable_names"])
    rep1 = a4.verify_frozen_state(model, base, init_bufs)
    assert rep1["ok"], rep1
    # 导出完整 state 后能被原模型 strict 加载，且与当前 A4 输出逐位一致。
    exported = a4.export_full_state(base, model)
    fresh = Model(cfg)
    fresh.load_state_dict(exported, strict=True)  # 关键：原模型键名/strict 可加载
    fresh_a4, _ = a4.build_model_from_export(Model, cfg, exported, base, dev)
    with torch.no_grad():
        g_fresh, _c, _ = a4.a4_forward(fresh_a4, inp, tgt, amp=False, train_modes=False)
        g_live, _c, _ = a4.a4_forward(model, inp, tgt, amp=False, train_modes=False)
    for k in ("xyz", "feature", "scale", "rotation", "opacity"):
        a4.require_exact(getattr(g_live, k), getattr(g_fresh, k), f"export {k}")
    # SH 行与 E8 仍完全一致，几何行确实改变。
    w0 = base["gaussian_decoder.1.weight"]
    w1 = exported["gaussian_decoder.1.weight"]
    sh = a4.sh_row_ids(w0.shape[0])
    gm = a4.geom_row_ids(w0.shape[0])
    assert torch.equal(w1[sh], w0[sh])
    assert not torch.equal(w1[gm], w0[gm])
    # The merged export is an inference weight, not the frozen training base.
    a4.update_ema(initial_trainable, model, decay=0.5)
    averaged = a4.export_full_state(base, model, ema=initial_trainable)
    assert not torch.equal(averaged["gaussian_decoder.1.weight"][gm], w1[gm])
    for state in (exported, averaged):
        merged, _ = a4.build_model_from_state(Model, cfg, state, dev)
        err = a4.verify_frozen_state(merged, base, init_bufs)
        assert err["mismatch_count"] == 1 and err["mismatches"][0]["name"].endswith("weight.original")
        restored, _ = a4.build_model_from_export(Model, cfg, state, base, dev)
        assert a4.verify_frozen_state(restored, base, init_bufs)["ok"]
        assert a4.state_sha256(a4.export_full_state(base, restored)) == a4.state_sha256(state)
        corrupt = dict(state)
        corrupt["gaussian_decoder.1.weight"] = state["gaussian_decoder.1.weight"].clone()
        corrupt["gaussian_decoder.1.weight"][sh[0], 0] += 1e-5
        try:
            a4.build_model_from_export(Model, cfg, corrupt, base, dev)
        except RuntimeError as exc:
            assert "SH" in str(exc)
        else:
            raise AssertionError("corrupted SH silently replaced with E8")
    print(f"✅ CPU A4 核心测试通过：可训练 {manifest['total']:,} 参数；五组梯度/更新有效；"
          "S1/S2/SH/buffer 逐位冻结；完整 state 可 strict 重载")
    return 0


if __name__ == "__main__":
    sys.exit(main())

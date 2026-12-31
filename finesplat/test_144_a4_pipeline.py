#!/usr/bin/env python3
"""CPU 逻辑测试：A4 五源清单/sampler、窗口加载、collate、输入距离反传。"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = (HERE.parent.parent / "2Xplat").resolve()

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

a4 = load("_a4_core", HERE / "143_a4_geometry_core.py")
m144 = load("_a4_144", HERE / "144_train_a4.py")
restart = load("_a4_restart", HERE / "a4_restart.py")
probe201 = load("_a4_144b", HERE / "144b_probe_a4_201.py")
kernels = load("_a4_144c", HERE / "144c_probe_a4_kernels.py")
m146 = load("_a4_146", HERE / "146_prepare_a4_data.py")
kc = load("_a4_kc", HERE / "11_known_camera_two_expert.py")


def make_assets(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    img = root / "rgb.png"; dep = root / "depth.npy"; mask = root / "face.png"
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(img)
    np.save(dep, np.full((64, 64), 2.0, dtype=np.float32))
    m = np.zeros((64, 64), dtype=np.uint8); m[16:48, 16:48] = 255
    Image.fromarray(m).save(mask)
    np.savez(mask.with_suffix(".npz"), face=m, nose=m, eyes=m, mouth=m, contour=m)
    return img, dep, mask


def make_scene(path: Path, name: str, img: Path, dep: Path | None, mask: Path | None,
               n_frames: int = 16, identity: str | None = None, random_mode: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(n_frames):
        ang = 2 * np.pi * i / n_frames
        c2w = np.eye(4, dtype=np.float32)
        c2w[0, 3] = 0.1 * np.cos(ang); c2w[1, 3] = 0.1 * np.sin(ang)
        w2c = np.linalg.inv(c2w)
        fr = {"file_path": str(img), "depth_path": str(dep) if dep else "",
              "w": 64, "h": 64, "fx": 48.0, "fy": 48.0, "cx": 32.0, "cy": 32.0,
              "w2c": w2c.tolist()}
        if mask is not None:
            fr["face_mask_path"] = str(mask)
            fr["face_regions_path"] = str(mask.with_suffix(".npz"))
        frames.append(fr)
    obj = {"scene_name": name, "frames": frames}
    if identity:
        obj["identity"] = identity
        (path.parent / "face_annotation.json").write_text(
            json.dumps({"n_accepted": n_frames}), encoding="utf-8")
    if random_mode:
        obj["frame_window_mode"] = "random"
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def write_list(path: Path, paths: list[Path]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(p.resolve()) for p in paths) + "\n", encoding="utf-8")


def tiny_cfg():
    return OmegaConf.create({"data": {"resize_h": 64, "resize_w": 64, "square_crop": True,
                                      "depth_mode": "on", "depth_erode_px": 1, "scene_scale": 1.0},
                             "training": {"num_views": [10], "target_views": [2], "batch_size_per_gpu": [1]}})


def check_snapshot_qc(root):
    # 145 opens the manifest directly, without constructing a training Dataset.
    snap = root / "snapshot"
    snap.mkdir()
    for split, frame in (("first", 7), ("second", 13)):
        data = root / split
        qc = data / "ue_face_qc"
        qc.mkdir(parents=True)
        (qc / "frames_shard00of20.csv").write_text(
            f"scene,frame_idx,accepted\nue,{frame},1\nue,2,0\n", encoding="utf-8")
        path = snap / "a4_manifest.json"
        path.write_text(json.dumps({"sources": {"ue": {
            "train_list": str(data / "lists" / "train.txt")}}}), encoding="utf-8")
        m144.load_manifest(path)
        assert m144._ue_accepted_frames() == {"ue": {frame}}


def check_average_camera():
    pose = torch.eye(4)
    pose[:3, 3] = torch.tensor([1., -2., 3.])
    assert torch.equal(m144.checked_camera_inverse(pose, [0]), torch.inverse(pose))
    for value in (0., 0.01, float("nan"), float("inf")):
        bad = pose.clone()
        bad[2, 2] = value
        try:
            m144.checked_camera_inverse(bad, [3, 9])
        except m144.InvalidCameraWindow as exc:
            assert "[3, 9]" in str(exc)
        else:
            raise AssertionError("invalid average camera accepted")


def check_probe_localization():
    class VaryingBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.count = 0
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            ctx.count += 1
            return grad * ctx.count

    for in_loss in (True, False):
        p = torch.tensor([2.0], requires_grad=True)
        s3 = p * 3
        dpt = s3 * 2 if in_loss else VaryingBackward.apply(s3)
        xyz = dpt + 1
        loss = (VaryingBackward.apply(xyz) if in_loss else xyz).sum()
        terms = {"total": loss, "raw": {"input_distance": loss}, "stats": {}}
        result = probe201.probe_graph(m144._grad_difference, terms, {"xyz": xyz},
                                      {"dpt_out": dpt, "s3_patch_tokens": s3}, {"p": p})
        assert result["loss_to_fields"]["input_distance"]["xyz"]["changed"] == int(in_loss)
        assert result["full_backward"]["trainable"]["changed"] == 1
        assert result["repeat_fixed_fields"]["trainable"]["changed"] == int(not in_loss)
        assert p.grad is None


def check_kernel_probe():
    f = torch.nn.functional
    original = f.interpolate, f.scaled_dot_product_attention
    mode = torch.get_deterministic_debug_mode()
    with kernels.capture() as ops:
        weight = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
        t = torch.randn(1, 1, 144, 4, dtype=torch.float64) @ weight
        for _ in range(8):
            t = f.scaled_dot_product_attention(t, t * 0.7, t * 0.9)
        s3 = t.reshape(1, 1, 24, 24)
        x = f.interpolate(s3, scale_factor=2, mode="bilinear", align_corners=True)
        y = f.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
    assert original == (f.interpolate, f.scaled_dot_product_attention)
    loss = (y * torch.randn_like(y)).sum()
    before = torch.autograd.grad(loss, weight, retain_graph=True)[0]
    for v, w in ops[0]:
        dy = torch.randn_like(w)
        ref = torch.autograd.grad(w, v, dy, retain_graph=True)[0]
        torch.testing.assert_close(kernels._transpose_bilinear(dy, v.shape), ref, atol=1e-12, rtol=1e-12)
    result = kernels.check_live(ops, loss, dict(dpt_out=y, s3_patch_tokens=s3),
                                {"stage3.1.attn.to_qkv.weight": weight})
    assert len(result["sdpa"]) == 8
    assert all(r["changed"] == 0 for r in result["dpt"]["fix_both"])
    assert torch.equal(before, torch.autograd.grad(loss, weight)[0])
    assert torch.get_deterministic_debug_mode() == mode and weight.grad is None


def check_continuation(root, model, cfg, batch):
    core = m144.a4
    device = torch.device("cpu")
    cfg.training.use_amp = False
    base = model.state_dict()
    def fresh():
        net, _ = core.build_model_from_state(type(model), cfg, base, device)
        return net, core.make_optimizer(net), core.make_trainable_ema(net)

    def step(state, index, **kw):
        m144._seed_probe(index, 0)
        return m144.train_one_step(*state, batch, index, 60000,
                                   {"coefficients": {"input_distance": 1000}}, cfg, 1, **kw)

    live = fresh()
    step(live, 1)
    net, opt, ema = live
    spec = {"schedule_steps": 60000}
    m144.save_checkpoint(root, 1, base, net, ema, opt, spec, {}, {}, {}, {})
    start = m144._continuation_start(*live, batch)
    assert start["steps"] == [1] and start["step_count"] == len(ema)
    online, replica, control = {}, {}, {}
    trace = {}
    step(live, 2, probe_grads=online, probe_trace=trace)
    restored = fresh()
    loaded, _ = m144.load_resume(root, restored[0], restored[2], restored[1], spec, device)
    assert loaded == 1 and start == m144._continuation_start(*restored, batch)
    trace2 = {}
    step(restored, 2, probe_grads=control, backward_only=True, probe_trace=trace2)
    assert trace == trace2 and "gaussians" in trace
    assert start == m144._continuation_start(*restored, batch)
    step(restored, 2, probe_grads=replica)
    assert m144._continuation_start(*live, batch) == m144._continuation_start(*restored, batch)
    assert m144._grad_difference(online, replica)["changed"] == 0
    assert m144._grad_difference(control, replica)["max_abs"] == 0
    restart.check_noise(restart.gradient_stats(online, replica, control), False)
    def oracle(grad):
        return restart.expected_update(m144, root, spec, net, grad, 2, opt.param_groups[0]["lr"])

    original = oracle(online)
    assert original == dict(parameters=m144._all_param_hash(net), ema=core.state_sha256(ema),
                            adam=m144._opt_state_hash(opt))
    assert oracle(replica) == original
    m144.load_resume(root, restored[0], restored[2], restored[1], spec, device)
    replay = m144._replay_adam(*restored, online, opt.param_groups[0]["lr"])
    assert replay == {"param": m144._all_param_hash(net), "ema": core.state_sha256(ema),
                      "adam": m144._opt_state_hash(opt)}
    name = next(iter(replica))
    replica[name].view(-1)[0] += 1
    assert oracle(replica)["adam"] != original["adam"] and oracle(online) == original
    diff = m144._grad_difference(online, replica)
    assert diff["changed"] == 1 and diff["worst"] == name
    before = m144._continuation_start(*live, batch)
    g, cams, feats = m144._forward_sample(net, batch, amp=False, return_features=True)
    terms = core.geometry_loss_terms(net, g, cams, batch, step=201)
    fields = {k: getattr(g, k) for k in ("xyz", "scale", "rotation", "opacity")}
    r = probe201.probe_graph(m144._grad_difference, terms, fields, feats, core.trainable_named_params(net))
    for key in ("full_backward", "first_vs_fixed_fields", "repeat_fixed_fields"):
        assert r[key]["trainable"]["changed"] == 0
    assert before == m144._continuation_start(*live, batch)


def main():
    with tempfile.TemporaryDirectory(prefix="a4_unit_") as td:
        root = Path(td)
        check_snapshot_qc(root)
        check_average_camera()
        check_probe_localization()
        check_kernel_probe()
        img, dep, mask = make_assets(root / "assets")
        # 五源最小场景
        ue_final = [make_scene(root / "ue" / f"ue_final_{i}" / "opencv_cameras.json", f"ue_final_{i}", img, dep, mask,
                               identity=name) for i, name in enumerate(["Wallace", "Fei", "Zhen", "Maria", "Rowan"])]
        ue_dev = [make_scene(root / "ue" / f"ue_dev_{i}" / "opencv_cameras.json", f"ue_dev_{i}", img, dep, mask,
                             identity=f"DevRole{i}") for i in range(3)]
        ue_train = [make_scene(root / "ue" / "ue_train_0" / "opencv_cameras.json", "ue_train_0", img, dep, mask,
                               identity="TrainRole0")]
        ue_all = ue_final + ue_dev + ue_train
        hs_train = [make_scene(root / "hs" / f"hs_train_{i}" / "opencv_cameras.json", f"hs_train_{i}", img, dep, None)
                    for i in range(2)]
        hs_val = [make_scene(root / "hs" / f"hs_val_{i}" / "opencv_cameras.json", f"hs_val_{i}", img, dep, None)
                  for i in range(12)]
        go = [make_scene(root / "go" / f"go_{i}" / "opencv_cameras.json", f"go_{i}", img, dep, None) for i in range(2)]
        bm = [make_scene(root / "bm" / "bm_0" / "opencv_cameras.json", "bm_0", img, dep, None, random_mode=True)]
        wr_train = [make_scene(root / "wr" / c / f"scene_{i}" / "opencv_cameras.json", f"wr_{c}_{i}", img, dep, None)
                    for i, c in enumerate(["apple", "bowl", "cup"])]
        wr_val = [make_scene(root / "wr" / c / f"val_scene_{i}" / "opencv_cameras.json", f"wr_val_{c}_{i}", img, dep, None)
                  for i, c in enumerate(["apple", "bowl", "cup"])]
        dl_dev = [make_scene(root / "dl3dv" / f"dl_dev_{i}" / "opencv_cameras.json", f"dl_dev_{i}", img, None, None)
                  for i in range(24)]
        dl_test = [make_scene(root / "dl3dv" / f"dl_test_{i}" / "opencv_cameras.json", f"dl_test_{i}", img, None, None)
                   for i in range(24)]
        lists = root / "lists"
        write_list(lists / "ue.txt", ue_all)
        write_list(lists / "hs_train.txt", hs_train); write_list(lists / "hs_val.txt", hs_val)
        write_list(lists / "go.txt", go); write_list(lists / "bm.txt", bm)
        write_list(lists / "wr_train.txt", wr_train); write_list(lists / "wr_val.txt", wr_val)
        write_list(lists / "dl_dev.txt", dl_dev); write_list(lists / "dl_test.txt", dl_test)
        # 与 146 正式门禁使用相同的区域和分割要求。
        ns = type("A", (), {})()
        ns.out = str(root / "manifest")
        ns.ue_list = str(lists / "ue.txt"); ns.ue_identity_map = ""
        ns.hypersim_train = str(lists / "hs_train.txt"); ns.hypersim_val = str(lists / "hs_val.txt")
        ns.gobjaverse_train = str(lists / "go.txt"); ns.blendedmvs_train = str(lists / "bm.txt")
        ns.wildrgbd_train = str(lists / "wr_train.txt"); ns.wildrgbd_val = str(lists / "wr_val.txt")
        ns.wildrgbd_root = str(root / "wr"); ns.wildrgbd_prep_done = ""
        ns.dl3dv_dev = str(lists / "dl_dev.txt"); ns.dl3dv_test = str(lists / "dl_test.txt")
        ns.dl3dv_e651_test = ns.dl3dv_test
        ns.audit_limit = 0; ns.skip_file_audit = False; ns.require_regions = True; ns.strict = True
        ns.audit_workers = 1
        assert m146.prepare(ns) == 0
        vns = type("VA", (), {})(); vns.verify_manifest = str(root / "manifest" / "a4_manifest.json"); vns.strict = True
        assert m146.verify_manifest(vns) == 0
        m = m144.load_manifest(Path(ns.out) / "a4_manifest.json")
        assert m["status"] == "ok" and m["dl3dv_train_count"] == 0
        assert m["sources"]["wildrgbd"]["categories"] and len(m["sources"]["wildrgbd"]["categories"]) >= 3
        assert m["audit"]["ue_face_mask_complete_scenes"] == len(ue_all)
        # 声明五个源各一个固定窗
        m144._ensure_imports(REPO)
        cfg = tiny_cfg()
        dataset = m144.A4WindowDataset(m, cfg, REPO, max_attempts=4)
        for src in a4.SOURCES:
            desc = dataset.fixed_descriptor(src, seed=a4.TRAIN_SEED + 100 + a4.SOURCES.index(src))
            s = dataset.load_descriptor(desc, load_target_images=False, eval_mode=True)
            assert s["source"] == src
            assert tuple(s["input_image"].shape) == (10, 3, 64, 64)
            assert tuple(s["input_depth"].shape) == (10, 64, 64)
            assert bool(s["input_depth_valid"].any())
            b = m144.collate_a4(s)
            assert tuple(b["input_image"].shape) == (1, 10, 3, 64, 64)
            assert isinstance(b["source"], list)
            if src == "ue":
                assert bool(b["input_face_mask"].any()) and int(b["target_face_mask"].sum()) > 0
        # sampler：8 卡 × 16 步 = 128 个样本，恰 8 个 16-slot 块，源计数精确。
        counts = {}
        for r in range(8):
            ss = m144.A4StepSampler(dataset, world=8, rank=r, start_step=0, stop_steps=16)
            for d in ss:
                counts[d["source"]] = counts.get(d["source"], 0) + 1
        assert counts == {"ue": 32, "hypersim": 40, "gobjaverse": 24, "blendedmvs": 16, "wildrgbd": 16}, counts
        # DataLoader 单样本 collate 检查
        loader = m144._make_loader(dataset, cfg, world=1, rank=0, start_step=0, stop_steps=1, workers=0)
        one = next(iter(loader))
        assert torch.is_tensor(one["input_image"]) and tuple(one["input_image"].shape) == (1, 10, 3, 64, 64)
        assert isinstance(one["source"], list) and one["source"][0] in a4.SOURCES
        # 非目标源的输入距离项必须对 g.xyz 有梯度
        s = dataset.load_descriptor(dataset.fixed_descriptor("gobjaverse", seed=888), eval_mode=True)
        b = m144.collate_a4(s)
        model_cfg = OmegaConf.create({
            "model": {"class_name": "x", "dim1": 32, "dim2": 64, "dim3": 128,
                      "num_register_tokens": 1, "head_dim": 16, "inter_multi": 2, "qk_norm": True,
                      "stage1_nlayer": 1, "stage2_nlayer": 2, "stage3_nlayer": 2, "group_size": 2,
                      "patch_size": 8, "gaussians_per_patch": 16, "in_channels": 12,
                      "gaussians": {"sh_degree": 1, "opacity_degree": 0, "near_plane": .01,
                                    "far_plane": 1e6, "scale_bias": -6.9, "scale_max": -1.2,
                                    "opacity_bias": -2.0, "align_to_pixel": True, "max_dist": 500.0},
                      "da_model_name": "da3", "da_model_weights_path": "", "mvp_weights_path": ""},
            "data": {"resize_h": 64, "resize_w": 64, "scene_scale": 1.0, "square_crop": True},
            "training": {"num_views": [10], "target_views": [2], "batch_size_per_gpu": [1],
                         "l2_loss_weight": 0, "lpips_loss_weight": 0, "perceptual_loss_weight": 0,
                         "trans_loss_weight": 0, "rot_loss_weight": 0, "intrinsics_loss_weight": 0,
                         "depth_loss_weight": 1000, "grad_clip_norm": 1.0}})
        model = kc._make_class(str(REPO))(model_cfg)
        model.eval()
        inp = {"image": b["input_image"], "fxfycxcy": b["input_fxfycxcy"], "c2w": b["input_c2w"]}
        tgt = {"fxfycxcy": b["target_fxfycxcy"], "c2w": b["target_c2w"]}
        g, cams, _ = a4.a4_forward(model, inp, tgt, amp=False, train_modes=False)
        terms = a4.geometry_loss_terms(model, g, cams, b, coefficients={"input_distance": 1000}, step=None)
        assert float(terms["raw"]["input_distance"].detach()) > 0
        g.xyz.retain_grad()
        terms["raw"]["input_distance"].backward()
        assert g.xyz.grad is not None and torch.isfinite(g.xyz.grad).all() and g.xyz.grad.abs().sum() > 0

        # 目标深度/覆盖项的可微数值路径（CPU 用假 rasterizer，仅验形状/权重/反传；真实 gsplat 由 preflight）。
        hs_desc = dataset.fixed_descriptor("hypersim", seed=999)
        hs_sample = dataset.load_descriptor(hs_desc, eval_mode=True)
        hb = m144.collate_a4(hs_sample)
        model.zero_grad(set_to_none=True)
        orig_raster = a4.rasterize_depth_or_z
        def fake_raster(g, c2w, fxfy, h, w, near, far, opacity_degree=0, mode="ray", return_meta=False):
            T = int(c2w.shape[1])
            base = g.xyz[0, :, 2].mean()
            ed = (base + torch.zeros(T, h, w)).expand(T, h, w)
            al = (g.opacity[0, :, 0, 0].mean().sigmoid() + torch.zeros(T, h, w)).expand(T, h, w)
            return ed, al, ([{} for _ in range(T)] if return_meta else None)
        a4.rasterize_depth_or_z = fake_raster
        try:
            g2, cams2, _ = a4.a4_forward(model,
                {"image": hb["input_image"], "fxfycxcy": hb["input_fxfycxcy"], "c2w": hb["input_c2w"]},
                {"fxfycxcy": hb["target_fxfycxcy"], "c2w": hb["target_c2w"]}, amp=False, train_modes=False)
            t2 = a4.geometry_loss_terms(model, g2, cams2, hb, coefficients={"target_depth": 1.0, "target_coverage": 1.0}, step=2000)
            assert torch.isfinite(t2["raw"]["target_depth"]) and torch.isfinite(t2["raw"]["target_coverage"])
            g2.xyz.retain_grad(); g2.opacity.retain_grad()
            t2["raw"]["target_depth"].backward(retain_graph=True)
            assert g2.xyz.grad is not None and g2.xyz.grad.abs().sum() > 0
            t2["raw"]["target_coverage"].backward()
            assert g2.opacity.grad is not None and g2.opacity.grad.abs().sum() > 0
        finally:
            a4.rasterize_depth_or_z = orig_raster

        check_continuation(root, model, model_cfg, b)
        print("✅ CPU A4 五源数据/采样/输入距离反传、独立续跑及重复反向检查通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())

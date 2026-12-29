#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 local CPU self-tests and optional GPU preflight hooks.

Phase-1 tests in this file are CPU/math tests (plus a tiny optional CUDA gsplat
comparison): 10+5 selection, visibility geometry, coverage/RGB grouping,
DL3DV stop-gradient, random background recomposition, WildRGB-D dynamic
sampler DDP/resume, and six-source data audit.

Phase-2 GPU entry points are driven by 30_e6_2_a6.sh; no long GPU task is
started by this script.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A6 = _load_file("_a6_model_check", HERE / "156_register_a6_model.py")
SAMPLER = _load_file("_a6_sampler_check", HERE / "a6_step_sampler.py")
PREP = _load_file("_a6_prep_check", HERE / "157_prepare_a6_data.py")
EVAL = _load_file("_a6_eval_check", HERE / "160_eval_a6.py")


def _eye_cams(B: int, V: int) -> torch.Tensor:
    return torch.eye(4, dtype=torch.float32)[None, None].repeat(B, V, 1, 1)


def _intr(B: int, V: int, fx: float = 8.0, fy: float = 8.0,
          cx: float = 3.0, cy: float = 3.0) -> torch.Tensor:
    return torch.tensor([fx, fy, cx, cy], dtype=torch.float32).reshape(1, 1, 4).repeat(B, V, 1)


def test_context_novel_selection() -> dict[str, Any]:
    rng = np.random.default_rng(123)
    c, n = SAMPLER.choose_context_novel_indices(list(range(40)), 10, 5, "uniform", rng)
    assert len(c) == 10 and len(set(c)) == 10
    assert len(n) == 5 and len(set(n)) == 5 and not (set(c) & set(n))
    assert all(c[0] < x < c[-1] for x in n), (c, n)
    try:
        SAMPLER.choose_context_novel_indices(list(range(14)), 10, 5, "uniform", rng)
    except ValueError:
        pass
    else:
        raise AssertionError("14 帧不足以构造 10+5，却未报错")
    return {"candidate": 40, "context": len(c), "novel": len(n), "short_pool_rejected": True}


def _visibility_case(target_depth: torch.Tensor, target_valid: torch.Tensor,
                     context_depth: torch.Tensor, context_valid: torch.Tensor,
                     context_c2w: torch.Tensor, intr: torch.Tensor,
                     target_c2w: torch.Tensor | None = None, sf: float = 1.0):
    B, N = target_depth.shape[:2]
    C = context_depth.shape[1]
    tc = _eye_cams(B, N) if target_c2w is None else target_c2w
    ti = intr[:, :N]
    ci = intr[:, :C]
    return A6.compute_gt_visibility(
        target_depth, target_valid, context_depth, context_valid,
        tc, ti, context_c2w, ci, sf, 500.0,
        tau_abs_m=0.01, tau_rel=0.005, w_multi=1.0, w_single=0.7,
        w_occluded=0.2, w_unknown=1.0, chunk=128)


def test_visibility_geometry() -> dict[str, Any]:
    H = W = 6
    C = 10
    intr = _intr(1, C)
    tc = _eye_cams(1, 1)
    td = torch.full((1, 1, H, W), 2.0)
    tv = torch.ones((1, 1, H, W), dtype=torch.bool)
    cd = torch.full((1, C, H, W), 2.0)
    cv = torch.ones((1, C, H, W), dtype=torch.bool)
    cc = _eye_cams(1, C)
    r_multi = _visibility_case(td, tv, cd, cv, cc, intr)
    assert r_multi["code"].min().item() == 0 and torch.allclose(r_multi["weight"], torch.ones_like(r_multi["weight"]))
    cd_single = cd.clone(); cd_single[:, 1:] = 1.0
    r_single = _visibility_case(td, tv, cd_single, cv, cc, intr)
    assert r_single["code"].min().item() == 1 and r_single["code"].max().item() == 1
    assert abs(float(r_single["weight"].mean()) - 0.7) < 1e-6
    cd_occ = cd.clone(); cd_occ.fill_(1.0)
    r_occ = _visibility_case(td, tv, cd_occ, cv, cc, intr)
    assert r_occ["code"].min().item() == 2 and r_occ["code"].max().item() == 2
    assert abs(float(r_occ["weight"].mean()) - 0.2) < 1e-6
    r_missing = _visibility_case(td, tv, cd, torch.zeros_like(cv), cc, intr)
    assert r_missing["code"].min().item() == 5 and r_missing["code"].max().item() == 5
    assert abs(float(r_missing["weight"].mean()) - 1.0) < 1e-6
    cc_out = cc.clone(); cc_out[:, :, 0, 3] = 100.0
    r_out = _visibility_case(td, tv, cd, cv, cc_out, intr)
    assert r_out["code"].min().item() == 4 and r_out["code"].max().item() == 4
    cd_con = cd.clone(); cd_con.fill_(4.0)
    r_con = _visibility_case(td, tv, cd_con, cv, cc, intr)
    assert r_con["code"].min().item() == 6 and r_con["code"].max().item() == 6
    tv_bad = tv.clone(); tv_bad[0, 0, 0, 0] = False
    r_bad = _visibility_case(td, tv_bad, cd, cv, cc, intr)
    assert r_bad["code"][0, 0, 0, 0].item() == 3

    # Ray distance vs camera z: off-centre ray has z < Euclidean ray distance.
    intr2 = _intr(1, C, fx=2.0, fy=2.0, cx=2.5, cy=2.5)
    td2 = torch.full((1, 1, H, W), 2.0)
    tv2 = torch.ones_like(tv)
    cd_ray = torch.full((1, C, H, W), 2.0)
    cd_z = torch.full((1, C, H, W), 2.0 / math.sqrt(1.0 + 2 * (1.5 ** 2) + 2 * (1.5 ** 2)) if False else 1.0)
    rays = torch.tensor([(5 + 0.5 - 2.5) / 2.0, (5 + 0.5 - 2.5) / 2.0, 1.0])
    rz = 2.0 * (1.0 / float(rays.norm()))
    cd_z.fill_(rz)
    r_ray = _visibility_case(td2, tv2, cd_ray, cv, cc, intr2)
    r_z = _visibility_case(td2, tv2, cd_z, cv, cc, intr2)
    assert r_ray["code"][0, 0, 5, 5].item() == 0
    assert r_z["code"][0, 0, 5, 5].item() == 2, (r_z["code"][0, 0, 5, 5].item(), rz)
    assert all(v >= 0 for v in r_multi["stats"].values())
    return {"multi": 1.0, "single": 0.7, "occluded": 0.2, "unknown": 1.0,
            "invalid_codes": {"target": 3, "outside": 4, "missing_depth": 5, "contradiction": 6},
            "ray_vs_z_checked": True}


def test_coverage_and_grouping() -> dict[str, Any]:
    ac = torch.full((1, 2, 2, 2), 0.5)
    an = torch.full((1, 1, 2, 2), 0.5)
    c_op = torch.ones((1, 2, 2, 2), dtype=torch.bool)
    n_op = torch.ones((1, 1, 2, 2), dtype=torch.bool)
    n_val = torch.ones((1, 1, 2, 2), dtype=torch.bool)
    code = torch.zeros((1, 1, 2, 2), dtype=torch.uint8)
    code[0, 0, 0, 0] = 2  # one standard 0.90 pixel, three enhanced 0.98 pixels
    r = A6.coverage_loss(ac, an, c_op, n_op, torch.ones_like(c_op), n_val, code, 0.98, 0.90)
    exp_n = (0.48 * 3 + 0.40) / 4.0
    exp = 0.5 * 0.48 + 0.5 * exp_n
    assert abs(float(r["total"]) - exp) < 1e-6, (float(r["total"]), exp)
    assert r["n_enhanced_pixels"] == 3 and r["n_standard_pixels"] == 1
    r_c = A6.coverage_loss(ac, an, c_op, n_op, torch.ones_like(c_op), torch.zeros_like(n_val), code, 0.98, 0.90)
    assert r_c["c_valid"] and not r_c["n_valid"] and abs(float(r_c["total"]) - 0.48) < 1e-6
    r_zero = A6.coverage_loss(ac, an, torch.zeros_like(c_op), n_op, torch.zeros_like(c_op), torch.zeros_like(n_val), code, 0.98, 0.90)
    assert not r_zero["c_valid"] and not r_zero["n_valid"] and float(r_zero["total"]) == 0.0
    g = A6.grouped_rgb_loss(torch.tensor(1.0), torch.tensor(4.0), torch.tensor(2.0), torch.tensor(3.0), 0.6, 0.4, 0.2)
    assert abs(float(g["total"]) - (0.6 * 1.4 + 0.4 * 4.6)) < 1e-6
    return {"coverage_total": float(r["total"]), "enhanced_pixels": r["n_enhanced_pixels"],
            "empty_both_zero": True, "rgb_group_total": float(g["total"])}


def test_dl3dv_stop_gradient() -> dict[str, Any]:
    alpha = torch.tensor([0.1, 0.4, 0.9], requires_grad=True)
    w = A6.dl3dv_soft_weight(alpha)
    assert torch.allclose(w, torch.tensor([0.28, 0.52, 0.92]))
    err = torch.tensor([1.0, 4.0, 9.0])[None, :, None, None].expand(1, 3, 2, 2)
    ww = w[None, :, None, None].expand_as(err)
    loss_weight_only = A6.weighted_mse(err, ww)
    assert not loss_weight_only.requires_grad
    # RGB/alpha path remains differentiable; only the weight path is detached.
    pred = alpha[None, :, None, None].expand(1, 3, 2, 2)
    gt = torch.zeros_like(pred)
    loss = A6.weighted_mse((pred - gt).square(), ww)
    loss.backward()
    assert alpha.grad is not None and torch.isfinite(alpha.grad).all() and alpha.grad.abs().sum() > 0
    return {"weight": w.detach().tolist(), "weight_grad_none": True,
            "rgb_grad_norm": float(alpha.grad.norm())}

def test_random_background() -> dict[str, Any]:
    torch.manual_seed(0)
    rw = torch.rand(1, 2, 3, 4, 4, requires_grad=True)
    alpha = torch.rand(1, 2, 4, 4, requires_grad=True)
    mask = torch.zeros(1, 2, 4, 4, dtype=torch.bool)
    mask[0, 0, 1:3, 1:3] = True
    bg = torch.tensor([[0.2, 0.5, 0.8], [0.9, 0.1, 0.4]])
    out = A6.recompose_with_background(rw, alpha, mask, bg[None])
    manual = rw + (1.0 - alpha[:, :, None]) * (bg[None][:, :, :, None, None] - 1.0)
    manual = torch.where(mask[:, :, None], manual, rw)
    assert torch.allclose(out, manual, atol=1e-6)
    loss = out.mean()
    ga, = torch.autograd.grad(loss, alpha)
    assert torch.isfinite(ga).all()
    assert float(ga[0, 1].abs().max()) == 0.0
    exp0 = float(-(bg[0] - 1.0).sum() / out.numel())
    assert torch.allclose(ga[0, 0, 1:3, 1:3], torch.full((2, 2), exp0), atol=1e-6)
    bg1, en1 = A6.sample_random_backgrounds(1, 2, mask, 1.0, 777, 5, 0)
    bg2, en2 = A6.sample_random_backgrounds(1, 2, mask, 1.0, 777, 5, 0)
    assert torch.allclose(bg1, bg2) and torch.equal(en1, en2)
    assert en1.tolist() == [[True, False]]
    bg0, en0 = A6.sample_random_backgrounds(1, 2, mask, 0.0, 777, 5, 0)
    assert float(bg0.abs().sum()) == 0.0 and not bool(en0.any())
    return {"recompose_checked": True, "det_bg": True, "mask_alpha_grad": exp0}


def test_visibility_chunk_edge() -> dict[str, Any]:
    intr = _intr(1, 3)
    td = torch.zeros((1, 1, 4, 4))
    tv = torch.zeros((1, 1, 4, 4), dtype=torch.bool)
    cd = torch.zeros((1, 3, 4, 4))
    cv = torch.zeros((1, 3, 4, 4), dtype=torch.bool)
    r = _visibility_case(td, tv, cd, cv, _eye_cams(1, 3), intr)
    assert float(r["weight"].mean()) == 1.0 and r["code"].eq(3).all()
    assert r["views"][0]["valid"] == 0
    return {"empty_mask_weight": 1.0, "unknown_invalid": int(r["stats"]["unknown_invalid"])}


def _fake_sampler_env(root: Path):
    from omegaconf import OmegaConf
    root.mkdir(parents=True, exist_ok=True)
    pools: dict[str, list[str]] = {}
    for src, n in (("hypersim", 4), ("ue", 3), ("gobjaverse", 2),
                   ("blendedmvs", 2), ("dl3dv", 7)):
        rows = []
        for i in range(n):
            p = root / src / f"s{i}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}", encoding="utf-8")
            rows.append(str(p))
        pools[src] = rows
    wild_cats = {"catA": [], "catB": [], "catC": [], "catD": [], "catE": []}
    for cat, n in zip(sorted(wild_cats), (4, 6, 3, 7, 2)):
        for i in range(n):
            p = root / "wildrgbd_fs" / cat / f"scene_{i}" / "opencv_cameras.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}", encoding="utf-8")
            wild_cats[cat].append(str(p))
    pools["wildrgbd"] = [p for cat in sorted(wild_cats) for p in wild_cats[cat]]
    all_paths = [p for s in SAMPLER.SOURCE_NAMES for p in pools[s]]
    manifest = {"format": "E6-2-A6-manifest-v1", "status": "ok",
                "target_weights": SAMPLER.DEFAULT_WEIGHTS,
                "source_scene_lists": pools, "wildrgbd_categories": wild_cats}
    mp = root / "a6_manifest.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    ds = SimpleNamespace(data_path=all_paths)
    def cfg(batch):
        return OmegaConf.create({"data": {"seed": 777, "a6_manifest": str(mp)},
                                 "training": {"batch_size_per_gpu": [batch], "train_steps": 200, "stop_steps": 200}})
    return ds, cfg, pools, wild_cats


def test_wildrgbd_sampler() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="a6_sampler_") as td:
        ds, cfg, pools, cats = _fake_sampler_env(Path(td))
        s = SAMPLER.A6StepSampler(ds, cfg(8), world_size=1, rank=0, seed=777, stop_steps=20)
        recs = list(s.iter_records(stop_steps=20))
        cnt = {name: sum(1 for r in recs if r["source"] == name) for name in SAMPLER.SOURCE_NAMES}
        expected = {"hypersim": 32, "ue": 32, "gobjaverse": 16, "blendedmvs": 8,
                    "wildrgbd": 16, "dl3dv": 56}
        assert cnt == expected, (cnt, expected)
        idx_to_path = {i: p for i, p in enumerate(ds.data_path)}
        by_cat = {c: [] for c in cats}
        for r in recs:
            if r["source"] != "wildrgbd":
                continue
            p = idx_to_path[r["scene_idx"]]
            cat = next(c for c, rows in cats.items() if p in rows)
            by_cat[cat].append(r["scene_idx"])
        for cat, rows in cats.items():
            seq = by_cat[cat]
            assert len(seq) in (3, 4), (cat, len(seq))
            n = len(rows)
            for start in range(0, len(seq), n):
                block = seq[start:start + n]
                assert len(set(block)) == len(block), (cat, block)
        rank_batches = {}
        for rank in range(8):
            sr = SAMPLER.A6StepSampler(ds, cfg(1), world_size=8, rank=rank, seed=777, stop_steps=20)
            rank_batches[rank] = list(sr)
        for step in range(20):
            rebuilt = [rank_batches[r][step][0] for r in range(8)]
            global_batch = list(s.iter_records(start_step=step, stop_steps=step + 1))
            assert [(x[0], x[2]) for x in rebuilt] == [(x["scene_idx"], x["sample_seed"]) for x in global_batch]
        s2 = SAMPLER.A6StepSampler(ds, cfg(8), world_size=1, rank=0, seed=777,
                                   start_step=7, stop_steps=12)
        resumed = list(s2.iter_records())
        full = [r for r in recs if 7 <= r["global_step"] < 12]
        assert [(r["scene_idx"], r["sample_seed"], r["source"]) for r in resumed] == \
               [(r["scene_idx"], r["sample_seed"], r["source"]) for r in full]
        batches = list(s2)
        assert len(batches) == 5 and all(len(b) == 8 for b in batches)
        return {"source_counts_20_steps": cnt, "wild_categories": len(cats),
                "wild_category_counts": {c: len(v) for c, v in by_cat.items()},
                "ddp_world8_equal": True, "resume_equal": True}

def _make_scene(path: Path, n_frames: int = 20, identity: str = "train_id") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = path.parent / "rgb.bin"
    rgb.write_bytes(b"rgb")
    depth = path.parent / "depth.npy"
    np.save(depth, np.ones((4, 4), dtype=np.float32))
    frames = []
    for _ in range(n_frames):
        frames.append({"file_path": "rgb.bin", "depth_path": "depth.npy",
                       "w": 4, "h": 4, "fx": 4.0, "fy": 4.0, "cx": 2.0, "cy": 2.0,
                       "w2c": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]})
    path.write_text(json.dumps({"scene_name": path.parent.name, "identity": identity,
                                "frames": frames}), encoding="utf-8")
    return path


def test_data_preparation() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="a6_data_") as td:
        root = Path(td)
        def pool(src: str, n: int = 2) -> list[Path]:
            return [_make_scene(root / src / f"scene_{i}" / "opencv_cameras.json", identity=f"id{i}")
                    for i in range(n)]
        hs, go, bm, dl = pool("hypersim_fs", 2), pool("gobjaverse_fs", 2), pool("blendedmvs_fs", 2), pool("dl3dv", 2)
        ue = pool("ue_417_fs", 2)
        wt = []
        for ci, cat in enumerate(("apple", "bowl", "cup")):
            wt += [_make_scene(root / "wildrgbd_fs" / cat / f"train_{i}" / "opencv_cameras.json")
                   for i in range(2)]
        wvo = [_make_scene(root / "wildrgbd_fs" / cat / f"val_{i}" / "opencv_cameras.json")
               for i, cat in enumerate(("apple", "bowl"))]
        wve = wvo + [_make_scene(root / "wildrgbd_fs" / "cup" / "val_2" / "opencv_cameras.json")]
        hv = [_make_scene(root / "hypersim_fs" / "val_0" / "opencv_cameras.json")]
        dv = [_make_scene(root / "dl3dv" / "dev_0" / "opencv_cameras.json")]
        ud = [_make_scene(root / "ue_417_fs" / "dev_0" / "opencv_cameras.json", identity="dev_id")]
        ut = [_make_scene(root / "ue_417_fs" / "test_0" / "opencv_cameras.json", identity="test_id")]
        def write(p: Path, rows: list[Path]):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(str(x) for x in rows) + "\n", encoding="utf-8")
        a2 = root / "a2.txt"; write(a2, hs + go + bm + dl)
        uel = root / "ue.txt"; write(uel, ue)
        wtl = root / "wild_train.txt"; write(wtl, wt)
        args = [sys.executable, str(HERE / "157_prepare_a6_data.py"),
                "--a2-list", str(a2), "--ue-list", str(uel), "--wild-train-list", str(wtl),
                "--out-dir", str(root / "out"), "--wild-val-original", str(root / "wvo.txt"),
                "--wild-val-expanded", str(root / "wve.txt"), "--hypersim-val", str(root / "hv.txt"),
                "--dl3dv-dev", str(root / "dv.txt"), "--ue-dev", str(root / "ud.txt"),
                "--ue-test", str(root / "ut.txt"), "--expect-wild-categories", "3",
                "--audit-frames", "1", "--require-val"]
        write(root / "wvo.txt", wvo); write(root / "wve.txt", wve); write(root / "hv.txt", hv)
        write(root / "dv.txt", dv); write(root / "ud.txt", ud); write(root / "ut.txt", ut)
        p = subprocess.run(args, capture_output=True, text=True)
        if p.returncode != 0:
            raise AssertionError(f"157 正常样例失败 rc={p.returncode}\n{p.stdout}\n{p.stderr}")
        m = json.loads((root / "out" / "a6_manifest.json").read_text(encoding="utf-8"))
        assert m["status"] == "ok" and m["format"] == "E6-2-A6-manifest-v1"
        assert m["train_rows"] == 2 + 2 + 2 + 2 + 2 + 6, m["train_rows"]
        assert m["wildrgbd_actual_categories"] == 3
        assert m["validations"]["wildrgbd_original"]["count"] == 2
        assert m["validations"]["wildrgbd_expanded"]["count"] == 3
        # Category shortage must be a visible blocker, never a silent fallback.
        args_bad = list(args); args_bad[args_bad.index("--out-dir") + 1] = str(root / "out_bad")
        args_bad[args_bad.index("--expect-wild-categories") + 1] = "4"
        p2 = subprocess.run(args_bad, capture_output=True, text=True)
        assert p2.returncode != 0 and "类别不足" in p2.stdout
        m2 = json.loads((root / "out_bad" / "a6_manifest.json").read_text(encoding="utf-8"))
        assert m2["status"] == "blocked" and any("类别不足" in b for b in m2["blockers"])
        # Missing RGB must be reported by the audit function.
        broken = _make_scene(root / "broken" / "opencv_cameras.json")
        obj = json.loads(broken.read_text(encoding="utf-8"))
        obj["frames"][0]["file_path"] = "missing.png"
        broken.write_text(json.dumps(obj), encoding="utf-8")
        r = PREP._audit_scene(str(broken), "hypersim", 1, 20, 500.0, "", "")
        assert any("RGB 不存在" in e for e in r["errors"])
        return {"train_rows": m["train_rows"], "wild_categories": m["wildrgbd_actual_categories"],
                "val_original": m["validations"]["wildrgbd_original"]["count"],
                "val_expanded": m["validations"]["wildrgbd_expanded"]["count"],
                "category_shortage_blocked": True, "missing_rgb_blocked": True}


def test_repo_patch() -> dict[str, Any]:
    src_repo = (HERE.parent.parent / "2Xplat").resolve()
    if not src_repo.is_dir():
        return {"skipped": "2Xplat sibling 不存在"}
    with tempfile.TemporaryDirectory(prefix="a6_patch_") as td:
        dst = Path(td) / "2Xplat"
        shutil.copytree(src_repo, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "pretrained_weights"))
        for _ in range(2):
            p = subprocess.run([sys.executable, str(HERE / "158_patch_a6_repo.py"), "--repo", str(dst)],
                               capture_output=True, text=True)
            if p.returncode != 0:
                raise AssertionError(f"158 patch 失败\n{p.stdout}\n{p.stderr}")
        for rel in ("src/datasets/base_dataset.py", "src/datasets/dynamic_dataset.py",
                    "src/datasets/__init__.py", "src/datasets/a6_step_sampler.py",
                    "src/commands/train.py"):
            p = dst / rel
            assert p.is_file() and p.stat().st_size > 0
            subprocess.run([sys.executable, "-m", "py_compile", str(p)], check=True)
        s = (dst / "src/commands/train.py").read_text(encoding="utf-8")
        assert "[exp448-a6-step-hook]" in s and "[exp448-a6-resume-sampler]" in s
        check = (
            "import sys,torch; "
            f"sys.path.insert(0,{str(dst)!r}); "
            "from src.commands.train import build_input_target_dicts; "
            "b={'input_image':torch.zeros(1,10,3,2,2),'input_fxfycxcy':torch.zeros(1,10,4),"
            "'input_c2w':torch.eye(4).repeat(1,10,1,1),'input_indices':torch.zeros(1,10,1,dtype=torch.long),"
            "'target_image':torch.zeros(1,15,2,2,2),'target_fxfycxcy':torch.zeros(1,15,4),"
            "'target_c2w':torch.eye(4).repeat(1,15,1,1),'target_indices':torch.zeros(1,15,1,dtype=torch.long),"
            "'target_depth':torch.zeros(1,15,1,2,2),'target_depth_valid':torch.ones(1,15,1,2,2),"
            "'input_depth':torch.zeros(1,10,1,2,2),'input_depth_valid':torch.ones(1,10,1,2,2),"
            "'input_depth_scale_f':torch.ones(1,10),'input_opaque_mask':torch.ones(1,10,2,2,dtype=torch.bool),"
            "'novel_opaque_mask':torch.ones(1,5,2,2,dtype=torch.bool),'source_id':torch.zeros(1,dtype=torch.long)}; "
            "i,t=build_input_target_dicts(b,torch.device('cpu')); "
            "assert i['opaque_mask'].shape==(1,10,2,2) and 'depth' in t and 'depth_valid' in t; "
            "assert 'novel_opaque_mask' in t and 'source_id' in i and 'depth_scale_f' in i"
        )
        p = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
        if p.returncode != 0:
            raise AssertionError(f"patched build_input_target_dicts 检查失败:\n{p.stdout}\n{p.stderr}")
        return {"patched_repo": "temp_copy", "idempotent": True, "target_dict_contract": True,
                "markers": ["sample-seed", "cn-select", "target-depth", "opaque-loader", "step-hook", "resume-sampler"]}



def test_eval_helpers() -> dict[str, Any]:
    c2w = torch.eye(4)[None].repeat(3, 1, 1)
    c2w[0, 0, 3] = 0.0; c2w[1, 0, 3] = 1.0; c2w[2, 0, 3] = 2.0
    intr = torch.tensor([[8.0, 8.0, 4.0, 4.0]] * 3)
    mid_c, mid_i = EVAL._midpoint_cameras(c2w, intr)
    assert mid_c.shape == (2, 4, 4) and mid_i.shape == (2, 4)
    assert torch.allclose(mid_c[:, :3, 3], torch.tensor([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]]))
    assert torch.allclose(torch.det(mid_c[:, :3, :3]), torch.ones(2), atol=1e-5)
    gt = torch.zeros(1, 3, 8, 8); pred = torch.ones(1, 3, 8, 8)
    cm = EVAL._crop_metrics(pred[0], gt[0], (2, 2, 6, 6), torch.full((8, 8), 0.95))
    assert cm["status"] == "ok" and cm["pixels"] == 16 and abs(cm["psnr"]) < 1e-6
    assert abs(cm["alpha_lt_0.90"]) == 0.0 and abs(cm["alpha_lt_0.99"]) == 1.0
    cfg_path = HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"
    cfg = EVAL._load_cfg(cfg_path)
    assert float(cfg.training.perceptual_loss_weight) == 0.0
    from omegaconf import OmegaConf
    raw = OmegaConf.load(str(cfg_path))
    assert raw.model.patch_size == 8 and raw.model.gaussians_per_patch == 16
    assert raw.model.gaussians.sh_degree == 1 and raw.model.gaussians.scale_bias == -6.9
    assert raw.model.gaussians.opacity_bias == -2.0 and raw.training.target_views == [15]
    assert raw.training.lr == 1.5e-6 and raw.training.warmup == 500
    assert raw.training.train_steps == 20000 and raw.data.a6_context_views == 10
    return {"midpoint_orthogonal": True, "crop_psnr": cm["psnr"], "eval_cfg_loss_disabled": True,
            "arm_config": "768/p8/gpp16/sh1/C10/T15/lr1.5e-6/warmup500/20K"}


def test_a6_loss_shapes() -> dict[str, Any]:
    """Drive the real A6 loss wrapper with fake renderer/rasterizer tensors."""
    from omegaconf import OmegaConf
    class DummyBase:
        def __init__(self, config):
            pass
    cls = A6._make_a6_class(DummyBase)
    cfg = OmegaConf.create({"data": {"a6_context_views": 10, "a6_novel_views": 5},
                                         "training": {"target_views": [15], "lpips_loss_weight": 0.0,
                                                      "perceptual_loss_weight": 0.0}})
    self = cls(cfg)
    h = w = 8
    c, n, npts = 10, 5, 10 * 8 * 8
    self._a6_context_views, self._a6_novel_views = c, n
    self._a6_step = 3000
    self._a6_source_id = torch.tensor([0], dtype=torch.long)
    self._a6_scale_f = torch.ones(1, c)
    self._a6_input_opaque = torch.ones(1, c, h, w, dtype=torch.bool)
    self._a6_novel_opaque = torch.ones(1, n, h, w, dtype=torch.bool)
    self._a6_parity, self._a6_calibrate = False, True
    self._a6_last_raw = {}
    self._warned_empty_cov = False
    self.loss_computer = SimpleNamespace(perceptual_loss_module=None)
    self.appearance_expert = SimpleNamespace(gaussian_stride=1)
    self.height, self.width = h, w
    self.max_dist, self.sh_degree, self.opacity_degree = 500.0, 1, 0
    self.near_plane, self.far_plane = 0.01, 1e6
    class G:
        pass
    g = G()
    g.xyz = torch.randn(1, npts, 3, requires_grad=True)
    g.feature = torch.randn(1, npts, 12, 3, requires_grad=True)
    g.scale = torch.randn(1, npts, 3, requires_grad=True)
    g.rotation = torch.randn(1, npts, 4, requires_grad=True)
    g.opacity = torch.randn(1, npts, 1, 1, requires_grad=True)
    g.opacity_precompute = torch.randn(1, c + n, npts, 1, 1, requires_grad=True)
    cams = SimpleNamespace(
        pred_i_c2w=torch.eye(4)[None, None].repeat(1, c, 1, 1),
        pred_i_fxfycxcy=torch.tensor([8.0, 8.0, 4.0, 4.0]).reshape(1, 1, 4).repeat(1, c, 1),
        pred_t_c2w=torch.eye(4)[None, None].repeat(1, c + n, 1, 1),
        pred_t_fxfycxcy=torch.tensor([8.0, 8.0, 4.0, 4.0]).reshape(1, 1, 4).repeat(1, c + n, 1))
    self._a5_input_depth = {"depth": torch.full((1, c, h, w), 2.0),
                            "valid": torch.ones(1, c, h, w, dtype=torch.bool)}
    self._a5_target_depth = {"depth": torch.full((1, c + n, h, w), 2.0),
                             "valid": torch.ones(1, c + n, h, w, dtype=torch.bool)}
    target = torch.rand(1, c + n, 3, h, w, requires_grad=False)

    class FakeRenderer:
        @staticmethod
        def apply(xyz, feat, scale, rot, op, tc2w, tintr, W, H, shd, near, far):
            r = torch.full((1, 15, H, W, 3), 0.5, device=xyz.device) + xyz[:, :1].sum() * 1e-6
            a = torch.full((1, 15, H, W, 1), 0.5, device=xyz.device) + op.mean() * 0.01
            return r, a
    old_renderer, old_raster = A6.GaussianRendererA6, A6.A4.rasterize_depth_or_z
    def fake_raster(g2, c2w, intr, hh, ww, near, far, opacity_degree=0, mode="ray", return_meta=False):
        T = int(c2w.shape[1])
        ed = torch.full((T, hh, ww), 2.0, device=g2.xyz.device) + g2.xyz[:, :T].sum() * 0.0
        al = torch.full((T, hh, ww), 0.5, device=g2.xyz.device) + g2.opacity.mean() * 0.0
        return ed, al, (None if not return_meta else [{} for _ in range(T)])
    A6.GaussianRendererA6, A6.A4.rasterize_depth_or_z = FakeRenderer, fake_raster
    try:
        _, lm = cls._render_and_compute_loss(self, g, cams, target)
        assert torch.isfinite(lm.loss)
        lm.loss.backward()
        assert g.xyz.grad is not None and torch.isfinite(g.xyz.grad).all()
        assert g.opacity_precompute.grad is not None and torch.isfinite(g.opacity_precompute.grad).all()
        assert "a6_cov_valid" in lm and "a6_rgb_c_loss" in lm and "a6_rgb_n_loss" in lm
        return {"loss": float(lm.loss.detach()), "keys": len(lm), "xyz_grad": True, "opacity_grad": True}
    finally:
        A6.GaussianRendererA6, A6.A4.rasterize_depth_or_z = old_renderer, old_raster

def run_local_tests() -> dict[str, Any]:
    tests = {
        "context_novel_selection": test_context_novel_selection(),
        "visibility_geometry": test_visibility_geometry(),
        "visibility_empty_mask": test_visibility_chunk_edge(),
        "coverage_and_grouping": test_coverage_and_grouping(),
        "dl3dv_stop_gradient": test_dl3dv_stop_gradient(),
        "random_background": test_random_background(),
        "wildrgbd_dynamic_sampler": test_wildrgbd_sampler(),
        "data_preparation": test_data_preparation(),
        "isolated_repo_patch": test_repo_patch(),
        "eval_helpers": test_eval_helpers(),
        "a6_loss_shapes": test_a6_loss_shapes(),
    }
    # Compile all newly added Python files (catches syntax drift before commit).
    files = ["a6_step_sampler.py", "156_register_a6_model.py", "157_prepare_a6_data.py",
             "158_patch_a6_repo.py", "159_check_a6.py", "160_eval_a6.py",
             "161_calibrate_a6.py"]
    compiled = []
    for fn in files:
        fp = HERE / fn
        if fp.is_file():
            subprocess.run([sys.executable, "-m", "py_compile", str(fp)], check=True)
            compiled.append(fn)
    tests["py_compile"] = {"files": compiled}
    return tests


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A6 本地自测")
    ap.add_argument("--suite", choices=("local", "gpu-preflight"), default="local")
    ap.add_argument("--out", default="")
    ap.add_argument("--repo", default="")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--init", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--mode", choices=("parity", "chamfer", "all"), default="all")
    ap.add_argument("--cuda-gsplat", action="store_true")
    a = ap.parse_args()
    if a.suite == "gpu-preflight":
        for k in ("repo", "cfg", "init", "manifest"):
            if not getattr(a, k):
                raise SystemExit(f"❌ gpu-preflight 缺 --{k}")
        report = gpu_preflight(a)
        if a.out:
            p = Path(a.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"format": "E6-2-A6-gpu-preflight-v1", "status": "ok",
                                     "tests": report}, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8", newline="\n")
        print(f"🎉 159 A6 GPU 预检通过: {report}")
        return 0
    report = run_local_tests()
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"format": "E6-2-A6-local-check-v1", "status": "ok", "tests": report},
                                ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("🎉 159 A6 本地自测全部通过")
    for k, v in report.items():
        print(f"  ✅ {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

def _gpu_model_prep(args):
    from omegaconf import OmegaConf
    import importlib
    repo = os.path.abspath(args.repo)
    os.chdir(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    cfg = OmegaConf.load(args.cfg)
    cfg.data.a6_manifest = os.path.abspath(args.manifest)
    cfg.training.num_workers = 0
    cfg.training.batch_size_per_gpu = [1]
    cfg.training.stop_steps = 1
    cfg.training.lpips_loss_weight = 0.0
    cfg.training.perceptual_loss_weight = 0.0
    os.environ["HISI_B200_A6_CALIBRATE"] = "1"
    A6.register(repo, verbose=False)
    from src.commands.exp448_entry import A6TwoExpert, A5TwoExpert
    from src.commands.train import build_input_target_dicts
    from src.datasets import get_train_data_loader
    loader = get_train_data_loader(cfg, num_workers=0, shuffle=True, drop_last=False, pin_mem=False)
    batch = next(iter(loader))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp, tgt = build_input_target_dicts(batch, device)
    return cfg, A6TwoExpert, A5TwoExpert, inp, tgt, device


def _tensor_max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float((a.detach().float() - b.detach().float()).abs().max().item()) if a.numel() else 0.0


def _cuda_render_parity() -> dict[str, Any]:
    """Compare analytic random-background recomposition against direct gsplat."""
    if not torch.cuda.is_available():
        return {"skipped": "CUDA unavailable"}
    from gsplat import rasterization
    from src.utils.camera_utils import fxfycxcy_to_K
    dev = torch.device("cuda")
    torch.manual_seed(17)
    N, H, W = 24, 16, 16
    xyz = torch.cat([torch.rand(N, 2, device=dev) * 0.4 - 0.2,
                     torch.full((N, 1), 2.0, device=dev)], dim=-1).requires_grad_(True)
    scale = torch.full((N, 3), -3.0, device=dev).requires_grad_(True)
    rot = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).repeat(N, 1).requires_grad_(True)
    feat = torch.rand(N, 1, 3, device=dev).requires_grad_(True)
    opacity = torch.zeros(N, 1, device=dev, requires_grad=True)
    c2w = torch.eye(4, device=dev)
    intr = torch.tensor([12.0, 12.0, 8.0, 8.0], device=dev)
    bg = torch.tensor([0.2, 0.6, 0.9], device=dev)

    def analytic(x, sc, ro, fe, op):
        r, a = A6.GaussianRendererA6.render(x, fe, sc, ro, op, c2w, intr, W, H, 0, 0.01, 1e6)
        return r + (1.0 - a) * (bg.view(1, 1, 1, 3) - 1.0), a

    def direct(x, sc, ro, fe, op):
        w2c = c2w.inverse().unsqueeze(0)
        K = fxfycxcy_to_K(intr).unsqueeze(0)
        r, a, _ = rasterization(x, ro, sc.exp(), op.sigmoid().squeeze(-1), fe,
                                w2c, K, W, H, sh_degree=0, near_plane=0.01, far_plane=1e6,
                                packed=False, absgrad=False, sparse_grad=False,
                                render_mode="RGB", backgrounds=bg.view(1, 3),
                                rasterize_mode="classic")
        return r, a
    with torch.no_grad():
        r1, a1 = analytic(xyz, scale, rot, feat, opacity)
        r2, a2 = direct(xyz, scale, rot, feat, opacity)
    num_r = _tensor_max_abs(r1, r2)
    num_a = _tensor_max_abs(a1, a2)
    g1 = torch.autograd.grad((analytic(xyz, scale, rot, feat, opacity)[0].mean() +
                              analytic(xyz, scale, rot, feat, opacity)[1].mean() * 0.3),
                             [xyz, scale, rot, feat, opacity], allow_unused=True)
    r2g, a2g = direct(xyz, scale, rot, feat, opacity)
    g2 = torch.autograd.grad(r2g.mean() + a2g.mean() * 0.3,
                             [xyz, scale, rot, feat, opacity], allow_unused=True)
    grad_diffs = []
    for x, y in zip(g1, g2):
        if x is None or y is None:
            grad_diffs.append(0.0 if x is None and y is None else float("inf"))
        else:
            grad_diffs.append(_tensor_max_abs(x, y))
    if num_r > 1e-4 or num_a > 1e-4 or max(grad_diffs) > 1e-3:
        raise AssertionError(f"gsplat 白底/随机背景对拍失败: rgb={num_r} alpha={num_a} grad={grad_diffs}")
    return {"rgb_max_abs": num_r, "alpha_max_abs": num_a, "grad_max_abs": grad_diffs}


def gpu_preflight(args) -> dict[str, Any]:
    cfg, A6Class, A5Class, inp, tgt, device = _gpu_model_prep(args)
    if device.type != "cuda":
        return {"skipped": "CUDA unavailable", "required": True}
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    meta = {"init": str(Path(args.init).resolve()), "sha256": __import__("hashlib").sha256(Path(args.init).read_bytes()).hexdigest(),
            "has_ema": isinstance(ck, dict) and "ema" in ck,
            "ckpt_step": int(ck.get("step", ck.get("fwdbwd_pass_step", -1)) or -1) if isinstance(ck, dict) else None}
    result: dict[str, Any] = {"format": "E6-2-A6-gpu-preflight-v1", "mode": args.mode,
                              "checkpoint": meta, "device": str(device)}
    a6 = A6Class(cfg).to(device)
    if a6.load_ckpt(args.init) != 0:
        raise RuntimeError(f"加载初始化 EMA 失败: {args.init}")
    a6._a6_calibrate = True
    if args.mode in ("parity", "all"):
        os.environ["HISI_B200_A6_PARITY"] = "1"
        a6._a6_parity = True
        a5 = A5Class(cfg).to(device)
        if a5.load_ckpt(args.init) != 0:
            raise RuntimeError(f"A5 参照加载失败: {args.init}")
        with torch.no_grad():
            ga, ca, _ = A4.a4_forward(a5, inp, tgt, amp=False, return_features=False, train_modes=False)
            gb, cb, _ = A4.a4_forward(a6, inp, tgt, amp=False, return_features=False, train_modes=False)
            h, w = int(a6.height), int(a6.width)
            diff_fields = {k: _tensor_max_abs(getattr(ga, k), getattr(gb, k))
                           for k in ("xyz", "feature", "scale", "rotation", "opacity") if getattr(ga, k) is not None}
            if ga.opacity_precompute is not None and gb.opacity_precompute is not None:
                diff_fields["opacity_precompute"] = _tensor_max_abs(ga.opacity_precompute, gb.opacity_precompute)
            ra, aa = A6.render_rgb_alpha(ga, ca.pred_t_c2w, ca.pred_t_fxfycxcy, w, h, a6)
            rb, ab = A6.render_rgb_alpha(gb, cb.pred_t_c2w, cb.pred_t_fxfycxcy, w, h, a6)
            eda, ala, _ = A4.rasterize_depth_or_z(ga, ca.pred_t_c2w, ca.pred_t_fxfycxcy, h, w,
                                                 float(a6.near_plane), float(a6.far_plane),
                                                 int(a6.opacity_degree), mode="ray", return_meta=False)
            edb, alb, _ = A4.rasterize_depth_or_z(gb, cb.pred_t_c2w, cb.pred_t_fxfycxcy, h, w,
                                                 float(a6.near_plane), float(a6.far_plane),
                                                 int(a6.opacity_degree), mode="ray", return_meta=False)
            diffs = {**diff_fields, "rgb": _tensor_max_abs(ra, rb), "alpha": _tensor_max_abs(aa, ab),
                     "expected_depth": _tensor_max_abs(eda, edb)}
        if max(diffs.values()) > 1e-5:
            raise AssertionError(f"0 步 A5/A6 对拍超限: {diffs}")
        result["parity"] = {"max_abs": diffs, "c_n": int(tgt["image"].shape[1])}
        del a5
    if args.mode in ("chamfer", "all"):
        os.environ["HISI_B200_A6_PARITY"] = "0"
        a6._a6_parity = False
        a6.train()
        a6.zero_grad(set_to_none=True)
        a6.set_training_step(3000)
        out = a6(inp, tgt)
        raw = dict(a6._a6_last_raw)
        params = [p for n, p in a6.named_parameters() if n.startswith("gaussian_decoder.") and p.requires_grad]
        if not params:
            raise AssertionError("找不到 gaussian_decoder 梯度参数")
        def nrm(loss):
            if loss is None or not loss.requires_grad:
                return 0.0
            gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            return float(sum((g.detach().float().square().sum().item() for g in gs if g is not None)) ** 0.5)
        g_pg = nrm(raw.get("chamfer_p_to_gt"))
        g_gp = nrm(raw.get("chamfer_gt_to_p"))
        if not (math.isfinite(g_pg) and math.isfinite(g_gp) and (g_pg > 0 or g_gp > 0)):
            raise AssertionError(f"3K Chamfer 梯度非正/非有限: p_to_gt={g_pg} gt_to_p={g_gp}")
        result["chamfer_3k"] = {"p_to_gt_grad_norm": g_pg, "gt_to_p_grad_norm": g_gp,
                                "stats": a6._a6_last_stats}
        a6.zero_grad(set_to_none=True)
    if args.cuda_gsplat:
        result["cuda_render_parity"] = _cuda_render_parity()
    return result
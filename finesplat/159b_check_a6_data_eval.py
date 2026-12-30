#!/usr/bin/env python3
"""CPU integration tests for the four A6 launch blockers. Requires h5py for HS export."""
import importlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf

suite = importlib.import_module("159_check_a6")
prep = importlib.import_module("157_prepare_a6_data")
ev = importlib.import_module("160_eval_a6")
build = importlib.import_module("13b_build_run_yaml")


class LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        ev.M144._ensure_imports(suite._src_repo())
        self.cfg = OmegaConf.load(suite.HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml")
        self.cfg.data.resize_h = self.cfg.data.resize_w = 32

    def scene(self, name, n=80):
        path = suite._write_scene(self.root / name / "scene.json", name, n, True)
        obj = json.loads(path.read_text())
        for i, f in enumerate(obj["frames"]):
            f["w2c"][0][3] = i * 0.02
        path.write_text(json.dumps(obj))
        return path, obj

    def test_train_exclusion(self):
        fx = suite._make_157_fixture(self.root)
        p = fx["paths"]["hs_train"]
        def run(name):
            args = SimpleNamespace(**{k: fx[k] for k in ("a4_manifest", "a2_list", "wild_raw_root", "scan_root")},
                                   out_dir=self.root / name, audit_frames=3)
            prep.prepare(args, counts=fx["counts"], wild_counts=fx["wild_counts"], wild_val_per_cat=1)
            return json.loads((args.out_dir / "a6_manifest.json").read_text())
        np.save(p.parent / "frame.00000.npy", np.full((32, 32), np.nan, np.float32))
        manifest = run("ok")
        self.assertEqual(manifest["excluded_frames"][str(p)], {"0": "empty_depth"})
        self.assertEqual(manifest["audit"]["hypersim_train"]["sampled"], 3)
        data = suite._a6_data()
        c, n = build._replay_calibration_indices(str(p), "hypersim", 777, self.cfg, data, manifest)
        self.assertEqual(sorted(c+n), list(range(1, 16)))
        np.save(p.parent / "frame.00001.npy", np.zeros((32, 32), np.float32))
        with self.assertRaisesRegex(ValueError, "10\\+5"):
            run("short")
        (p.parent / "frame.00002.npy").unlink()
        with self.assertRaisesRegex(ValueError, "missing depth"):
            run("missing")

    def test_semantic_export(self):
        import h5py
        mod = importlib.import_module("162_prepare_a6_hs_masks")
        raw = self.root / "scenes"
        src = raw / "ai_001_002/images/scene_cam_01_geometry_hdf5"
        src.mkdir(parents=True)
        p = self.root / "ai_001_002__cam_01.json"
        frames = []
        for i in (3, 42):
            stem = f"frame.{i:04d}"
            rgb = src.parent / "scene_cam_01_final_preview" / (stem+".tonemap.jpg")
            rgb.parent.mkdir(exist_ok=True)
            Image.new("RGB", (32, 32)).save(rgb)
            depth = np.full((32, 32), i, np.float16)
            dp = self.root / (stem+".npy")
            np.save(dp, depth)
            seg = np.full((32, 32), -1, np.int16)
            seg[:8] = 1
            seg[16:] = 2
            for kind, arr in (("semantic", seg), ("depth_meters", depth)):
                with h5py.File(src / f"{stem}.{kind}.hdf5", "w") as f:
                    f["dataset"] = arr
            frames.append(dict(file_path=str(rgb), depth_path=str(dp), w=32, h=32))
        p.write_text(json.dumps(dict(scene_name="ai_001_002_cam_01", frames=frames)))
        before = p.read_bytes()
        manifest = {"validations": {"hypersim_val": [str(p)]}}
        index = mod.export_masks([p], raw, self.root/"masks")
        masks = ev._load_region_masks_for_targets(p, [1, 0], self.cfg, 32, 32, index)
        self.assertTrue(ev.audit_region_masks(manifest, mask_index=index)["ok"])
        self.assertEqual(int(masks["wall"].sum()), 512)
        self.assertEqual(int(masks["floor"].sum()), 1024)
        self.assertFalse((masks["wall"] & masks["floor"]).any())
        self.assertEqual(before, p.read_bytes())
        with h5py.File(src / "frame.0003.semantic.hdf5", "r+") as f:
            f["dataset"][:] = -1
        with h5py.File(src / "frame.0042.semantic.hdf5", "r+") as f:
            f["dataset"][:] = -1
        empty = mod.export_masks([p], raw, self.root/"empty")
        self.assertFalse(ev.audit_region_masks(manifest, mask_index=empty)["ok"])
        row = index["scenes"][str(p)]["frames"][0]
        row["wall"], row["floor"] = row["floor"], row["wall"]
        with self.assertRaises(ValueError):
            ev._load_region_masks_for_targets(p, [0], self.cfg, 32, 32, index)
        np.save(frames[0]["depth_path"], np.zeros((32, 32)))
        with self.assertRaisesRegex(ValueError, "depth"):
            mod.export_masks([p], raw, self.root/"shifted")

    def test_ue_pair(self):
        path, obj = self.scene("ue")
        folder = path.parent / "face_masks"
        folder.mkdir()
        # No face at the unfiltered targets. A late subset still supports a strict window.
        _, old = ev.M144._pick_window_indices(obj["frames"], obj, "ue", 10, 2,
                                              np.random.default_rng(10777), True)
        for i, f in enumerate(obj["frames"]):
            Image.new("L", (32, 32), 255 if i >= 39 and i not in old else 0).save(folder / f["file_path"])
        model = SimpleNamespace(height=32, width=32)
        with patch.object(ev, "_forward_batch", return_value=(None, None)), \
             patch.object(ev, "_alpha_map_for_cams", return_value=(torch.ones(2,32,32), torch.ones(2,32,32), [])), \
             patch.object(ev, "_ue_side_metrics", return_value=[{}, {}]):
            args = model, model, "ref", "cur", path, self.cfg, torch.device("cpu"), 10777
            row = ev.evaluate_ue_pair_a6(*args)
            self.assertEqual(row["window"], ev.evaluate_ue_pair_a6(*args)["window"])
            with self.assertRaisesRegex(ValueError, "frozen"):
                ev.evaluate_ue_pair_a6(*args, locked_window={**row["window"], "targets": old})
            self.assertEqual(ev.evaluate_ue_pair_a6(*args, locked_window=row["window"])["window"],
                             row["window"])
            self.assertTrue(row["common_scene"]["all_targets_common"])
            self.assertFalse(set(old) & set(row["target_indices"]))
            self.assertEqual(len(set(row["input_indices"] + row["target_indices"])), 12)
            for file in folder.glob("*.png"):
                Image.new("L", (32, 32)).save(file)
            with self.assertRaises(ev.M144.SampleRejected):
                ev.evaluate_ue_pair_a6(*args)

    def test_full_mask_cli(self):
        import h5py
        mod = importlib.import_module("162_prepare_a6_hs_masks")
        raw = self.root / "scenes"
        scenes = []
        # Exercise the full 75-scene CLI, including its fixed GT window check.
        for j in range(75):
            sid = f"ai_001_{j:03d}"
            images = raw / sid / "images"
            src = images / "scene_cam_00_geometry_hdf5"
            src.mkdir(parents=True)
            frames = []
            for i in range(20):
                stem = f"frame.{i:04d}"
                rgb = images / "scene_cam_00_final_preview" / (stem+".tonemap.jpg")
                rgb.parent.mkdir(exist_ok=True)
                Image.new("RGB", (8, 8)).save(rgb)
                d = np.ones((8,8), np.float16)
                seg = np.ones((8,8), np.int16)
                seg[4:] = 2
                dp = images / (stem+".npy")
                np.save(dp, d)
                for kind, data in (("semantic",seg), ("depth_meters",d)):
                    with h5py.File(src / f"{stem}.{kind}.hdf5", "w") as f:
                        f["dataset"] = data
                frames.append(dict(file_path=str(rgb), depth_path=str(dp), w=8, h=8))
            p = self.root / f"{sid}__cam_00.json"
            p.write_text(json.dumps(dict(scene_name=sid+"_cam_00", frames=frames)))
            scenes.append(str(p))
        m = self.root / "manifest.json"
        m.write_text(json.dumps({"status":"ok", "validations":{"hypersim_val": scenes},
                                 "source_scene_lists":{"hypersim":["other.json"]}}))
        out = self.root / "masks"
        with patch.object(sys, "argv", ["162","--manifest",str(m),"--out",str(out),
                                        "--raw-scenes",str(raw)]):
            mod.main()
        args = ["160","--manifest",str(m),"--hs-mask-index",str(out/"hs_masks.json"),
                "--out",str(self.root),"--audit-region-masks"]
        with patch.object(sys, "argv", args):
            self.assertEqual(ev.main(), 0)
            audit = json.loads((self.root/"region_mask_audit.json").read_text())
            self.assertEqual(audit["summary"]["complete_wall"], 75)
            self.assertTrue(audit["eligible"])
            self.assertGreater(audit["scenes"][0]["floor"]["target_valid_pixels"], 0)
            # Keep floor labels only outside the fixed targets. Diagnostic frames
            # must never make the 75th scene pass.
            targets = audit["scenes"][0]["target_indices"]
            for i in targets:
                src = raw/"ai_001_000/images/scene_cam_00_geometry_hdf5"
                with h5py.File(src/f"frame.{i:04d}.semantic.hdf5", "r+") as f:
                    f["dataset"][:] = 1
            index = mod.export_masks([Path(scenes[0])], raw, self.root/"outside")
            report = ev.audit_region_masks({"validations":{"hypersim_val":scenes[:1]}}, mask_index=index)
            self.assertFalse(report["ok"])
            self.assertFalse(report["eligible"])
            floor = report["scenes"][0]["floor"]
            self.assertEqual(floor["reason"], "no_fixed_label")
            self.assertTrue(floor["diagnostic_only"])
            self.assertFalse(set(targets) & {x["frame"] for x in floor["diagnostic_only"]})
            (out / Path(scenes[0]).stem / "floor/frame.0000.png").write_bytes(b"corrupt")
            self.assertEqual(ev.main(), 2)

    def test_available_hs(self):
        rows = []
        for j in range(75):
            sid = (["ai_003_010__cam_00","ai_003_010__cam_01","ai_016_001__cam_01",
                    "ai_038_009__cam_01"]+[f"s{i}" for i in range(71)])[j]
            row = dict(scene=sid+".json",target_indices=list(range(10)))
            for region in ("wall","floor"):
                present = j >= (3 if region=="wall" else 4)
                row[region] = dict(complete=present, reason=None if present else
                                   ("empty_sequence" if j<3 else "no_fixed_label"))
            rows.append(row)
        self.assertTrue(ev.available_hs(rows))
        outcomes = []
        for row in rows:
            rec = dict(target_indices=list(range(10)))
            for region in ("wall","floor"):
                present = row[region]["complete"]
                rec[region+"_status"] = "ok" if present else "no_valid_pixels"
                rec[region+"_pixels"] = int(present)
            rec.update({k:1.0 for k in ev.HYPER_METRICS})
            ev.apply_hs_support(rec,row)
            outcomes.append(rec)
        planned = ev.hs_denominators(rows)
        self.assertEqual((planned["wall_mae_m"],planned["floor_mae_m"],planned["self_psnr"]),(72,71,75))
        self.assertIsNone(outcomes[0]["floor_contrib_frac"])
        self.assertTrue(all(v["complete"] for v in ev._metric_coverage(
            outcomes, ev.HYPER_METRICS,75,"test",planned).values()))
        outcomes[-1]["wall_mae_m"] = None
        self.assertFalse(ev._metric_coverage(outcomes,["wall_mae_m"],75,"test",planned)["wall_mae_m"]["complete"])
        rows[0]["wall"]["reason"] = "missing_or_invalid"
        self.assertFalse(ev.available_hs(rows))
        with self.assertRaises(ValueError):
            ev.apply_hs_support(outcomes[0],rows[-1])

    def test_ue_cli_lock(self):
        scenes = []
        for j in range(9):
            path, obj = self.scene(f"dev{j}", 45)
            scenes.append(str(path))
            masks = path.parent / "face_masks"
            masks.mkdir()
            for f in obj["frames"]:
                Image.new("L", (32, 32), 255).save(masks / f["file_path"])
        manifest = self.root / "dev.json"
        manifest.write_text(json.dumps({"validations":{"ue_dev": scenes},
            "ue_identity":{s: ["emory","natalia","tori"][i%3] for i,s in enumerate(scenes)}}))
        cfg = self.root / "cfg.yaml"
        OmegaConf.save(self.cfg, cfg)
        args = ["160", "--repo", str(suite._src_repo()), "--cfg", str(cfg),
                "--manifest", str(manifest), "--domains", "ue", "--strict"]
        out = self.root / "lock"
        with patch.object(sys, "argv", args+["--out",str(out),"--prepare-ue-windows"]):
            self.assertEqual(ev.main(), 0)
        lock = out/"ue_windows.json"
        self.assertEqual(len(json.loads(lock.read_text())), 9)
        model = SimpleNamespace(height=32, width=32)
        args += ["--ue-windows",str(lock),"--ckpt",f"ref={cfg}","--ckpt",f"cur={manifest}"]
        metrics = {k: 1. for k in ev.UE_METRICS}
        with patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(ev.M144, "_model_class", return_value=object), \
             patch.object(ev.M145, "load_ckpt_model", return_value=(model, {})), \
             patch.object(ev, "_forward_batch", return_value=(None, None)), \
             patch.object(ev, "_alpha_map_for_cams", return_value=(torch.ones(2,32,32),torch.ones(2,32,32),[])), \
             patch.object(ev, "_ue_side_metrics", return_value=[metrics, metrics]):
            for changed in (False, True):
                dest = self.root / str(changed)
                if changed:
                    obj = json.loads(lock.read_text())
                    obj[scenes[1]]["seed"] += 1
                    lock.write_text(json.dumps(obj))
                with patch.object(sys, "argv", args+["--out", str(dest)]):
                    rc = ev.main()
                rep = json.loads((dest/"summary.json").read_text())
                self.assertEqual(rc, 2 if changed else 0, rep["domains"]["ue"]["accounting"]["failures"][:1])
                self.assertEqual(rep["domains"]["ue"]["accounting"]["n_common_paired"], 8 if changed else 9)

    def check_scene_metrics(self, src):
        path, obj = self.scene(src)
        if src == "hypersim":
            for region in ("wall", "floor"):
                d = path.parent / f"scene_{region}_masks"
                d.mkdir()
                m = np.zeros((32,32), np.uint8)
                m[:16] = 255
                for f in obj["frames"]:
                    Image.fromarray(m if region == "wall" else 255-m).save(d/f["file_path"])
        model = SimpleNamespace(height=32, width=32, max_dist=500.,
                                appearance_expert=SimpleNamespace(gaussian_stride=2))
        def forward(model, b, device):
            self.assertEqual(tuple(b["target_depth"].shape), (1,10,32,32))
            xyz = b["input_c2w"][0,:,:3,3][:,None].repeat(1,256,1)
            xyz[:,:,2] += b["input_depth"][0,:,::2,::2].reshape(10,-1)
            g = SimpleNamespace(xyz=xyz.reshape(1,-1,3), scale=torch.zeros(1,2560,3),
                                opacity=torch.zeros(1,2560,1,1), b=b)
            cams = SimpleNamespace(pred_i_c2w=b["input_c2w"], pred_t_c2w=b["target_c2w"],
                                   pred_t_fxfycxcy=b["target_fxfycxcy"])
            return g, cams
        def raster(model, g, *args):
            d = g.b["target_depth"][0]
            return d, torch.ones_like(d), [{} for _ in d]
        def contribution(meta, n, gd, depth, tau, shape, **kw):
            keys = ("all","front","in_tol","off","large")
            return ({k: torch.ones(shape) for k in keys}, {k: torch.ones(n) for k in keys})
        with patch.object(ev, "_forward_batch", forward), patch.object(ev, "_alpha_map_for_cams", raster), \
             patch.object(ev.M145, "_render_quality", return_value={}), \
             patch.object(ev.A4, "visible_contribution_breakdown_from_meta", contribution):
            args = model, "A5", path, self.cfg, torch.device("cpu"), 25777
            if src == "hypersim":
                r = ev._flatten_hypersim(ev.evaluate_hypersim_a6(*args))
                for region in ("wall","floor"):
                    self.assertEqual(r[region+"_coverage_0.9"], 1.)
                    self.assertEqual(r[region+"_contrib_frac"], .5)
                    self.assertEqual(r[region+"_mae_m"], 0.)
            else:
                for kind in ("short","long"):
                    r = ev.evaluate_scannetpp_a6(*args, window_kind=kind)
                    self.assertEqual(r["coverage_0.9"], 1.)
                    self.assertEqual(r["chamfer_views"], 10)
                    self.assertEqual(r["in_dist_valid_cells"], 2560)
                    self.assertAlmostEqual(sum(r["vis_"+s+"_frac"] for s in
                                               ("multi","single","occluded","unknown")), 1., places=5)
            with self.assertRaises(ValueError):
                ev._view_planes(torch.ones(2,10,32,32), 10, 32, 32)
            with self.assertRaises(ValueError):
                ev._view_planes(torch.ones(10,31,32), 10, 32, 32)

    def test_hs_metrics(self):
        self.check_scene_metrics("hypersim")

    def test_scan_metrics(self):
        self.check_scene_metrics("scannetpp")


if __name__ == "__main__":
    unittest.main(verbosity=2)

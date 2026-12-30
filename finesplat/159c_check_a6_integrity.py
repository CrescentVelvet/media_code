#!/usr/bin/env python3
"""A6 real-audit regressions. Local CPU, no dataset edits."""
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import a6_data
suite = importlib.import_module("159_check_a6")
prep = importlib.import_module("157_prepare_a6_data")
ev = importlib.import_module("160_eval_a6")
dl = importlib.import_module("23_prepare_dl3dv")


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_sparse(self):
        for src in ("wildrgbd", "gobjaverse"):
            p = suite._write_scene(self.root/src/"scene.json", src, 90, True)
            obj = json.loads(p.read_text())
            good = list(range(3, 67, 4))
            for i, f in enumerate(obj["frames"]):
                if i not in good:
                    np.save(p.parent/f["depth_path"], np.zeros((16,16)))
            rejected = prep.audit(p, obj, src, 3, Counter(), full=True)
            self.assertEqual(len(rejected), 74)
            for seed in range(30):
                c, n, _ = a6_data.select(p, obj, src, range(40), seed, exclusions={str(p): rejected})
                self.assertEqual(len(set(c+n)), 15)
                self.assertTrue(set(c+n) <= set(good))
                self.assertLessEqual(max(c+n)-min(c+n), 75)
            for i in good[:2]:
                np.save(p.parent/obj["frames"][i]["depth_path"], np.zeros((16,16)))
            with self.assertRaisesRegex(ValueError, "10\\+5"):
                prep.audit(p, obj, src, 3, Counter(), full=True)

    def test_scan(self):
        p = suite._write_scene(self.root/"scan"/"scene.json", "s", 30, True,
                               rgb_wh=(1024,768), depth_shape=(192,256))
        obj = json.loads(p.read_text())
        prep.audit(p, obj, "scannetpp", 3, Counter(), full=True)
        for element, value in ((3, 19389.), (0, -1.), (0, 1.02)):
            obj["frames"][4]["w2c"][0][element] = value
            with self.assertRaisesRegex(ValueError, "pose"):
                prep.audit(p, obj, "scannetpp", 3, Counter(), full=True)
            obj["frames"][4]["w2c"] = np.eye(4).tolist()

    def test_scan_depth_pair(self):
        p = suite._write_scene(self.root/"pair"/"scene.json", "s", 2, True,
                               rgb_wh=(1024,768), depth_shape=(192,256))
        frames = json.loads(p.read_text())["frames"]
        y,x = np.indices((192,256))
        for f in frames:
            f.update(fx=512,fy=512,cx=512,cy=384)
            ray = 2*np.sqrt(1+((x-128)/128)**2+((y-96)/128)**2)
            np.save(p.parent/f["depth_path"],ray)
        frames[1]["w2c"][0][3] = .25
        pair = prep.scan_pair(p, frames)
        for stats in pair:
            self.assertEqual(stats["supported"], 240*192)
            self.assertLess(stats["median_abs_z_m"], 1e-5)
        frames[1]["w2c"][0][3] = 20.
        for stats in prep.scan_pair(p, frames):
            self.assertEqual(stats["supported"], 0)
            self.assertIsNone(stats["median_abs_z_m"])

    def test_joint_failures(self):
        fx = suite._make_157_fixture(self.root)
        a = SimpleNamespace(**{k: fx[k] for k in ("a4_manifest","a2_list","wild_raw_root","scan_root")},
                            out_dir=self.root/"audit", audit_frames=3, strict_a6=True)
        def run():
            prep.prepare(a, fx["counts"], fx["wild_counts"], 1)
        run()
        m = json.loads((a.out_dir/"a6_manifest.json").read_text())
        rows = (a.out_dir/"lists/train_a6.txt").read_text().splitlines()
        prep.verify(m, rows, fx["counts"], fx["wild_counts"])
        for changed in (dict(m, experiment="E6-2-A7"), dict(m, integrity_policy=None)):
            with self.assertRaises(ValueError):
                prep.verify(changed, rows, fx["counts"], fx["wild_counts"])
        with self.assertRaises(ValueError):
            prep.verify(m, rows[::-1], fx["counts"], fx["wild_counts"])
        a.out_dir = self.root/"bad"
        paths = fx["paths"]
        for key in ("ue_train", "scan_train"):
            p = paths[key]
            o = json.loads(p.read_text())
            o["frames"] = o["frames"][:12]
            p.write_text(json.dumps(o))
        with self.assertRaisesRegex(ValueError,"changed ScanNet"):
            prep.verify(m, rows, fx["counts"], fx["wild_counts"])
        p = Path(prep.wild.cat_split_file(str(a.wild_raw_root), "cake"))
        p.write_text(p.read_text().replace("scene_000", "unrelated"))
        with self.assertRaisesRegex(ValueError, "3 rejected"):
            run()
        self.assertFalse((a.out_dir/"a6_manifest.json").exists())
        report = json.loads((a.out_dir/"integrity.json").read_text())
        self.assertEqual({e["split"] for e in report["failures"]},
                         {"ue_train","scannetpp_train","wildrgbd_train"})

    def test_available_data(self):
        fx = suite._make_157_fixture(self.root)
        a = SimpleNamespace(**{k:fx[k] for k in ("a4_manifest","a2_list","wild_raw_root","scan_root")},
                            out_dir=self.root/"available", audit_frames=3, strict_a6=True, available_data=True)
        m = json.loads(a.a4_manifest.read_text())
        cats = dict(fx["wild_counts"], cake=2)
        counts = dict(fx["counts"], wildrgbd=(4,3), scannetpp=(2,1,1), gobjaverse=(2,))
        wildcard = fx["paths"]["wild_train"][0].parent.parent
        unlisted = suite._write_scene(wildcard/"unlisted"/"scene.json","unlisted",16,True)
        short = suite._write_scene(self.root/"short"/"scene.json","short",12,True)
        bad = suite._write_scene(self.root/"jump"/"scene.json","jump",30,True,
                                 rgb_wh=(1024,768),depth_shape=(192,256))
        for src, path in (("wildrgbd",unlisted),("gobjaverse",short),("scannetpp",bad)):
            lst = a.scan_root/"lists/train.txt" if src=="scannetpp" else Path(m["sources"][src]["train_list"])
            with lst.open("a") as f:
                print(path,file=f)
        val = Path((a.scan_root/"lists/val.txt").read_text().strip())
        for p in (bad,val):
            o = json.loads(p.read_text())
            o["frames"][12]["w2c"][0][3] = 100
            if p == val:
                o["scene_name"] = "d755b3d9d8"
            p.write_text(json.dumps(o))
        prep.prepare(a, counts, cats, 1)
        man = json.loads((a.out_dir/"a6_manifest.json").read_text())
        train = (a.out_dir/"lists/train_a6.txt").read_text().splitlines()
        self.assertEqual(len(man["quarantine"]),3)
        self.assertEqual(man["scan_diagnostic"],[str(val)])
        self.assertEqual(man["validations"]["scannetpp_val"],[str(val)])
        self.assertTrue(set(map(str,(unlisted,bad,short))).isdisjoint(train))
        self.assertEqual(man["target_weights"],prep.DEFAULT_WEIGHTS)
        prep.verify(man,train,counts,cats)
        man["quarantine"].pop()
        man["integrity_sha256"] = prep.digest(man)
        with self.assertRaises(ValueError):
            prep.verify(man,train,counts,cats)
        a.out_dir = self.root/"missing"
        (fx["paths"]["wild_train"][1].parent/"frame.00000.npy").unlink()
        with self.assertRaisesRegex(ValueError,"rejected"):
            prep.prepare(a,counts,cats,1)

    def test_zip(self):
        sid = "e"*64
        t = dict(w=64,h=48,fl_x=60,fl_y=60,cx=32,cy=24,
                 frames=[dict(file_path=f"images/{i}.png",transform_matrix=np.eye(4).tolist())
                         for i in range(15)])
        buf = io.BytesIO()
        Image.new("RGB",(32,24),"red").save(buf,format="PNG")
        zp = self.root/"1K"/(sid+".zip")
        zp.parent.mkdir()
        with zipfile.ZipFile(zp,"w") as z:
            z.writestr(sid+"/transforms.json",json.dumps(t))
            z.writestr(sid+"/images_2/0.png",buf.getvalue())
        repo = suite._src_repo()
        png, f = dl._preresize_one_frame(buf.getvalue(),dl.frames_from_transforms(t,2,"images_2")[0],768,str(repo),1)
        obj = dict(scene_name=sid,preresize=768,frames=[dict(f,file_path=f"images_768/{i}.png") for i in range(15)])
        p = self.root/"dl3dv"/"scene.json"
        (p.parent/"images_768").mkdir(parents=True)
        p.write_text(json.dumps(obj))
        for i in range(1,15):
            (p.parent/obj["frames"][i]["file_path"]).write_bytes(png)
        out, repaired, hashes = prep.restore_dl(p, obj, self.root, repo, self.root/"overlay")
        prep.audit(out, repaired, "dl3dv", 3, Counter())
        self.assertEqual(Path(repaired["frames"][0]["file_path"]).read_bytes(), png)
        self.assertTrue(hashes)
        self.assertFalse((p.parent/"images_768/0.png").exists())
        self.assertEqual(json.loads(p.read_text()), obj)
        obj["frames"][0]["cx"] += 1
        with self.assertRaisesRegex(ValueError,"camera"):
            prep.restore_dl(p, obj, self.root, repo, self.root/"wrong")
        obj["frames"][0]["cx"] -= 1
        obj["frames"][1]["file_path"] = "images_768/0.png"
        with self.assertRaisesRegex(ValueError,"order"):
            prep.restore_dl(p, obj, self.root, repo, self.root/"wrong")

    def test_dense_validation(self):
        fx = suite._make_157_fixture(self.root)
        a = SimpleNamespace(**{k:fx[k] for k in ("a4_manifest","a2_list","wild_raw_root","scan_root")},
                            out_dir=self.root/"bad", audit_frames=3, strict_a6=True)
        p = fx["paths"]["wild_train"][0].parent.parent/"scene_001"
        np.save(p/"frame.00001.npy",np.zeros((32,32)))
        with self.assertRaisesRegex(ValueError, "1 rejected"):
            prep.prepare(a, fx["counts"], fx["wild_counts"], 1)
        self.assertIn("invalid validation frames", (a.out_dir/"integrity.json").read_text())
        self.assertFalse((a.out_dir/"a6_manifest.json").exists())

    def test_submit_rejects_legacy(self):
        # Exercise the actual launcher snapshot, with no access to Slurm.
        stub = self.root/"sbatch"
        stub.write_text("#!/bin/sh\ntouch \"$A6_OUT/submitted\"\nexit 99\n")
        stub.chmod(0o755)
        p = self.root/"legacy.json"
        p.write_text(json.dumps(dict(status="ok",experiment="E6-2-A7")))
        out = self.root/"run"
        env = dict(os.environ, A6_MODE="parity", A6_MANIFEST=str(p), A6_INIT=str(p),
                   A6_DATA_LIST=str(p), A6_HS_MASK_INDEX=str(p), A6_OUT=str(out),
                   A6_SRC_REPO=str(suite._src_repo()), E6_2_PY=sys.executable,
                   PATH=f"{self.root}:/usr/bin:/bin")
        script = suite.HERE.parent/"dubai_h100/30_e6_2_a6.sh"
        run = subprocess.run(["bash",str(script)], env=env, text=True, capture_output=True)
        self.assertEqual(run.returncode,1,run.stdout+run.stderr)
        self.assertIn("missing/stale A6 integrity audit",run.stderr)
        self.assertFalse((out/"submitted").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""A8 third independent code review. No student training, no job submission."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from unittest.mock import patch
import torch
import importlib
import copy
import json
from types import SimpleNamespace as N

T = importlib.import_module("177_check_a8")
T2 = importlib.import_module("177b_check_a8_review")
W = T2.W
C, D, E, S, G, state = W.C, W.D, W.E, T2.S, T2.G, T2.state

import a8_resources as R
import torch.distributed as dist
from datetime import timedelta


class Platform(unittest.TestCase):
    def test_launcher(self):
        shell = Path(__file__).resolve().parents[1] / "dubai_h100/37_e6_2_a8.sh"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            exe = root / "pinned"
            exe.write_text(
                '#!/bin/bash\necho "$@" >> "$TRACE"\nif [[ "$2" == --prepare-copy ]]; then mkdir "$4"; fi\nexit 0\n'
            )
            exe.chmod(0o755)
            for binary in ("torchrun", "python"):
                stale = root / binary
                stale.write_text("#!/missing/old/env/bin/python\n")
                stale.chmod(0o755)
            for mode in ("resources", "data", "eval", "tile"):
                trace = root / (mode + ".log")
                env = dict(
                    os.environ,
                    PATH=d + ":" + os.environ["PATH"],
                    TRACE=str(trace),
                    E6_2_PY=str(exe),
                    A8_UPSTREAM=d,
                    A8_OUT=str(root / mode),
                    A8_MANIFEST="m",
                    A8_POLICY="p",
                    A8_INIT="i",
                )
                subprocess.run(["bash", str(shell), mode], env=env, check=True)
                steps = trace.read_text().splitlines()
                self.assertEqual(len(steps), 3)
                self.assertEqual(
                    steps[-1].startswith("-m torch.distributed.run --standalone --nproc-per-node=8 "),
                    mode == "resources",
                )

    def test_scalar_radius(self):
        xy = torch.tensor([[[8.0, 8.0], [20.0, 20.0]]])
        r = torch.tensor([[4, 12]], dtype=torch.int32)
        for x, rad in ((xy, r), (xy[0], r[0]), (xy, r[..., None].expand(-1, -1, 2))):
            self.assertEqual(R.precheck(x, rad, 16, 2, 2, 5), 5)
            with self.assertRaises(ValueError):
                R.precheck(x, rad, 16, 2, 2, 4)
        for bad in (r[:, 0], r[..., None], r.float()):
            with self.assertRaises(ValueError):
                R.precheck(xy, bad, 16, 2, 2, 5)
        xy[0, 0] = float("nan")
        self.assertEqual(R.precheck(xy, torch.tensor([[0, 12]]), 16, 2, 2, 5), 4)
        with self.assertRaises(ValueError):
            R.precheck(xy, r, 16, 2, 2, 5)

    def test_int32(self):
        import math

        grid = torch.arange(1, 768, 2).float()
        x = torch.cartesian_prod(grid, grid).repeat(10, 1)
        for z, expected in [(1, 3211264000), (1.5, 2208790440), (2, 1506019840), (3, 806404000)]:
            rad = torch.full((x.shape[0],), math.ceil(2100 * math.exp(-1.2) / z), dtype=torch.int32)
            if expected >= 2**31:
                with self.assertRaisesRegex(ValueError, str(expected)):
                    R.precheck(x, rad, 16, 48, 48, 2**32)
            else:
                self.assertEqual(R.precheck(x, rad, 16, 48, 48, 2**31 - 1), expected)

    def test_fit_retry(self):
        orig = torch.linalg.eigh
        calls = []

        def retry(x):
            calls.append(x.dtype)
            if x.dtype == torch.float32:
                raise torch.linalg.LinAlgError("repeated roots")
            return orig(x)

        k = torch.tensor([700.0, 700.0, 8.0, 8.0])
        v = G.xyzray(G.coordinates(16, 16, k), k, torch.eye(3))
        x = v * 2 / v[..., 2:]
        args = (x, torch.ones_like(x[..., 0], dtype=torch.bool), torch.full_like(x[..., 0], 0.01))
        n, _, good = G.fit(*args)
        with patch.object(torch.linalg, "eigh", retry):
            nn, _, accepted = G.fit(*args)
            torch.testing.assert_close((n * nn).sum(-1).abs(), torch.ones_like(x[..., 0]))
            self.assertTrue(torch.equal(good, accepted))
            self.assertEqual(calls, [torch.float32, torch.float64])
        with patch.object(torch.linalg, "eigh", side_effect=torch.linalg.LinAlgError("bad")):
            with self.assertRaises(torch.linalg.LinAlgError):
                G.fit(*args)
        with patch.object(torch.linalg, "eigh", side_effect=RuntimeError("OOM")) as fail:
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                G.fit(*args)
            self.assertEqual(fail.call_count, 1)

    def test_slope_hole(self):
        k = torch.tensor([700.0, 700.0, 32.0, 32.0])
        V = torch.ones(64, 64, dtype=torch.bool)
        v = G.xyzray(G.coordinates(64, 64, k), k, torch.eye(3))
        d = 2.0 / (v[..., 2] - 4 * v[..., 0])
        for hole in [False, True]:
            a1 = V.clone()
            if hole:
                a1[:, 31:33] = False
            pose = torch.eye(4)
            pose[1, 3] = 0.0001
            t = G.view(d, V, k, torch.eye(4), 0.01, 0.005, ~V, V)
            s = G.view(d, a1, k, pose, 0.01, 0.005, ~V, V)
            G.verify_views([t, s], 2)
            a = N(x=s.x[48, [23, 40]], uv=s.uv[48, [23, 40]], good=torch.ones(2, dtype=torch.bool))
            ass = S.layer(t, [s], [a], a.x[None])
            p = (48, 23)
            q = S.contributions(t, ass, N(pixel=torch.tensor([48 * 64 + 23]), id=torch.tensor([1])), a.x)
            meta = dict(
                means2d=ass[1],
                conics=torch.tensor([[0.25, 0, 0.25], [0.01, 0, 0.01]]),
                opacities=torch.tensor([0.95, 0.98]),
                radii=torch.tensor([[6, 6], [30, 30]]),
                tile_size=16,
                flatten_ids=torch.tensor([0, 1] * 16),
                isect_offsets=torch.arange(16) * 2,
            )
            opts = dict(tile_entries=10240, large_px=5, leak_tol=0.0001, floor=0.05)
            m = S.reduce_view(t, ass, a.x, meta, opts)[0]
            meta["opacities"][1] = 0.10
            m0 = S.reduce_view(t, ass, a.x, meta, opts)[0]
            mask = torch.zeros_like(V)
            mask[p] = True
            self.assertEqual(int(t.plane[48, 23:41].sum()), 18)
            self.assertEqual(int(t.mg[48, 23:41].sum()), 11 if hole else 18)
            self.assertAlmostEqual(float(m["A"][p]), 0.961428523, places=6)
            self.assertFalse(q.spill.item())
            self.assertEqual(float(m["leak"][p]), 0)
            self.assertEqual(S.diagnostics(t, m, m0, mask, opts)["alarm"], 0)

    def test_ed_roundoff(self):
        alpha = torch.tensor([0.0039895773])
        ed = torch.tensor([3.78864336])
        a = torch.tensor([0.0039896020])
        num = a * 3.78861952
        m = dict(raw=num / alpha, A=a, numerator=num, trans_alpha=alpha)
        S.check_replay(m, ed, alpha, T.options())
        # Exact denominator propagation, one adjacent FP32 T value only.
        a2 = alpha + 2**-24
        S.check_replay(dict(m, trans_alpha=a2, raw=num / a2), ed, alpha, T.options())
        for test_alpha, change in ((alpha, 2**-23), (torch.tensor([0.1]), 1.0e-6)):
            target = ed * test_alpha
            t = test_alpha + change
            with self.assertRaises(ValueError):
                S.check_replay(
                    dict(raw=target / t, numerator=target, A=test_alpha, trans_alpha=t),
                    ed,
                    test_alpha,
                    T.options(),
                )
        with self.assertRaises(ValueError):
            S.check_replay(m, ed + 1e-4, alpha, T.options())
        with self.assertRaises(ValueError):
            S.check_replay(dict(m, numerator=num + 1e-6), ed, alpha, T.options())


class Records(unittest.TestCase):
    def test_candidate(self):
        orig = W.consume

        def audit(path, doc, ident, m):
            good = orig(path, doc, ident, m)
            root = path.parent

            src = D.read(path)
            meta = D.read(root / "resources.json")
            for mode in ("assignment", "allocated", "reserved", "host", "snapshot", "commit"):
                broken = copy.deepcopy(meta["ranks"])
                node = broken[0]
                if mode == "assignment":
                    for other in broken[1:]:
                        node["scales"].extend(other["scales"])
                        other["scales"] = []
                elif mode == "snapshot":
                    node["snapshot"] = dict(bytes=1, parts=dict(moments=2))
                elif mode == "commit":
                    node.pop("commit", None)
                else:
                    node["scales"][0]["host" if mode == "host" else "gpu_" + mode] = 10**10
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    R.verify(broken, doc["resource_limits"], node["window"], ident["trainable"])
            log = root / "calibration.jsonl"
            ph = root / "physical.jsonl"
            physical = ph.read_text()
            raw = log.read_text()
            rows = [json.loads(line) for line in raw.splitlines()]
            directions = [r for r in rows if r["kind"] == "direction"]
            self.assertEqual(len(directions), 216)
            for mode in ("zero-B", "impossible", "missing-direct", "profile", "physical"):
                target = root / (mode + ".json")
                payload = copy.deepcopy(src)
                if mode == "profile":
                    bad = copy.deepcopy(meta)
                    allprobes = []
                    for r in bad["ranks"]:
                        allprobes.extend(r.pop("scales"))
                        r.update(
                            scales=[],
                            snapshot=dict(bytes=1, parts=dict(moments=2)),
                            gpu_allocated=1,
                            gpu_reserved=1,
                            host=1,
                        )
                    for b in allprobes:
                        b.update(gpu_allocated=10000000000, gpu_reserved=10000000000, host=10000000000)
                    bad["ranks"][0]["scales"] = allprobes
                    (root / "resources.json").write_text(json.dumps(bad))
                    payload["resources"] = D.sha(root / "resources.json")
                if mode == "physical":
                    rr = [json.loads(x) for x in physical.splitlines()]
                    base = {r["window"]: r for r in rr if r["name"] == "base"}
                    for r in rr:
                        r.update(dict(base[r["window"]], name=r["name"], requested=r["requested"]))
                    ph.write_text("".join(json.dumps(r) + "\n" for r in rr))
                    payload["physical"] = D.sha(ph)
                    self.assertEqual(len(rr), 523)
                if mode in ("zero-B", "impossible", "missing-direct"):
                    bad = copy.deepcopy(rows)
                    n = 0
                    for r in bad:
                        if mode == "zero-B" and r["kind"] == "B":
                            for key in r["groups"]:
                                for g in r["groups"][key]:
                                    r["groups"][key][g] = 0.0
                            for g in r["D"]:
                                r["D"][g] = dict(dot=0.0, cos=None)
                            r["risk"] = C.risk(r["log"], r["D"])
                        elif mode == "missing-direct" and r["kind"] == "direction":
                            r["direct"]["direction"]["offset"] = 0.0
                        elif mode == "impossible" and r["kind"] == "direction":
                            r["response"] = 1e12
                        else:
                            continue
                        r["binding"] = E.binding(r)
                        n += 1
                    log.write_text("".join(json.dumps(r) + "\n" for r in bad))
                    payload["log"] = D.sha(log)
                    self.assertEqual(n, 614 if mode == "zero-B" else 216)
                D.write(target, payload)
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    orig(target, doc, ident, m)
                log.write_text(raw)
                ph.write_text(physical)
                (root / "resources.json").write_text(
                    json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2)
                )
            return good

        with patch.object(W, "consume", audit):
            T2.Calibration("test_consumption").test_consumption()

    def test_snapshot_lifetime(self):
        run = T.tiny()
        R.synthetic_moments(run)
        proof = state.fingerprint(run.state())
        calls = []
        orig = torch.optim.AdamW.step

        def step(opt, *args, **kw):
            self.assertIsNot(opt, run.opt)
            self.assertTrue(set(run.params.values()).isdisjoint(opt.state))
            calls.append(True)
            return orig(opt, *args, **kw)

        with patch.object(torch.optim.AdamW, "step", step):
            R.snapshot_probe(run)
        self.assertEqual(calls, [True])
        self.assertEqual(proof, state.fingerprint(run.state()))

    def test_mixed_rng(self):
        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.spawn(recovery, args=(d,), nprocs=2)

    def test_startup(self):
        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.spawn(startup, args=(d,), nprocs=2)


def join(rank, d):
    dist.init_process_group(
        "gloo", init_method="file://" + d + "/init", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )


def recovery(rank, d):
    join(rank, d)
    try:
        test = unittest.TestCase()
        r = T.tiny()
        r.preflight = False
        ck = T2.fixture()
        ck["preflight"] = False
        ck["step"] = 2000
        ck["scheduler"].update(last_epoch=2000, _step_count=2001)
        for item in ck["optimizer"]["state"].values():
            item["step"] = torch.tensor(2000.0)
        # Identical on all ranks except the checkpoint's RNG vector.
        ck["rng"] = copy.deepcopy(state.gather(state.rng_state()))
        proof = state.fingerprint((r.state(), state.rng_state()))
        for mode in ("mixed", "late", "ok"):
            for j in range(2):
                ck["rng"][j]["cpu"] = (
                    torch.Generator()
                    .manual_seed(1234 + j + (100 * rank if mode == "mixed" else 0))
                    .get_state()
                )
            path = Path(d) / f"{mode}.{rank}.pt"
            torch.save(dict(ck, checksum=state.fingerprint(ck)), path)
            if mode == "mixed":
                with test.assertRaisesRegex(ValueError, "rank restore mismatch"):
                    r.restore(path)
            elif mode == "late":
                original = state.restore_rng

                def late(rng, original=original):
                    original(rng)
                    if rank and r.step == 2000:
                        torch.manual_seed(1335)

                with patch.object(state, "restore_rng", late), test.assertRaisesRegex(ValueError, "RNG"):
                    r.restore(path)
            else:
                r.restore(path)
                test.assertEqual(state.gather(torch.initial_seed()), [1234, 1235])
                test.assertEqual(r.step, 2000)
                break
            test.assertEqual(state.fingerprint((r.state(), state.rng_state())), proof)
    finally:
        dist.destroy_process_group()


def startup(rank, d):
    join(rank, d)
    try:
        test = unittest.TestCase()
        a = N(
            mode="resources",
            policy=None,
            init=None,
            repo=None,
            checkpoint=None,
            manifest=Path(d) / "manifest.json",
            out=Path(d),
        )

        def local(*args):
            if rank:
                raise MemoryError("one rank")
            return N(), {}, None, {}

        for fn, stage in [("setup_local", "audit"), ("get_ema", "model"), ("instantiate", "model")]:
            with (
                patch.object(W, "setup_local", return_value=local() if not rank else (N(), {}, None, {})),
                patch.object(W, "get_ema"),
                patch.object(W, "instantiate"),
                patch.object(W, fn, local),
                patch.object(D, "read"),
                patch.object(C, "policy"),
                patch.object(R, "limits"),
                test.assertRaisesRegex(ValueError, stage),
            ):
                W.initialize(a, "cpu")
            dist.barrier()
        run = T.tiny()
        for fail in ("sampler", "loader", "plan"):
            a.manifest = Path(d) / str(rank) / "manifest.json"
            a.manifest.parent.mkdir(exist_ok=True)
            plan = a.manifest.parent / "cpu1600.jsonl"
            lines = [json.dumps(dict(source=s)) for s in D.RECIPE]
            plan.write_text("invalid json" if rank and fail == "plan" else "\n".join((lines * 229)[:1600]))

            def sampler(*args, fail=fail):
                if rank and fail == "sampler":
                    raise MemoryError("single rank sampler")
                return N(iter_records=lambda: iter([dict(rank=rank)] * 200))

            def loader(*args, fail=fail, **kwargs):
                if rank and fail == "loader":
                    raise MemoryError("single rank loader")
                return []

            with (
                patch.object(W, "prepare_run", return_value=(run, {}, True)),
                patch.object(D, "Sampler", sampler),
                patch.object(torch.utils.data, "DataLoader", loader),
                test.assertRaisesRegex(ValueError, "loader plan.*None,"),
            ):
                W.train(a, N(training=N(num_workers=1)), {}, N(data_path=[]), run.model, {}, {})
            dist.barrier()
    finally:
        dist.destroy_process_group()


class Overlay(unittest.TestCase):
    def sample(self, root):
        rgb = root / "source.png"
        Image.new("RGB", (12, 8), (20, 50, 100)).save(rgb)
        obj = dict(
            frames=[dict(w=12, h=8, file_path=rgb.name, id=i) for i in range(15)], frame_window_mode="random"
        )
        scene = root / "train.json"
        D.write(scene, obj)
        bits = torch.zeros(15, 8, 8, dtype=torch.uint8)
        bits[2] = 1
        sample = dict(
            scene_path=str(scene),
            planned_path=str(scene),
            source_id=D.SOURCE_NAMES.index("ue"),
            region_bits=bits,
            region_present=torch.zeros(15, dtype=torch.long),
            input_depth_valid=torch.ones(10, 8, 8, dtype=torch.bool),
            target_indices=torch.arange(15),
            input_indices=torch.arange(10),
        )
        return sample

    def test_missing_480(self):
        empty = {name: dict(frames=0, pixels=0) for name in ("frame", "gap", "reflect", "hand")}
        rows = [dict(labels=dict(C=copy.deepcopy(empty), N=copy.deepcopy(empty))) for _ in range(32)]
        for g in ("C", "N"):
            with self.assertRaisesRegex(ValueError, "missing thin"):
                D.require_labels(rows)
            for name in empty:
                rows[0]["labels"][g][name].update(frames=1, pixels=1)
        D.require_labels(rows)
        rows[0]["labels"]["N"]["gap"]["pixels"] = 0
        with self.assertRaises(ValueError):
            D.require_labels(rows)

    def test_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sample = self.sample(root)
            scene = sample["scene_path"]
            inventory = D.frame_inventory(sample, "ue")
            doc = dict(schema="A8-overlay-v1", inventory=D.digest(inventory), origin="manual/v1", labels=[])
            for frame in [inventory[0], inventory[10]]:
                for i, name in enumerate(("frame", "gap", "reflect", "hand", "material", "rgb")):
                    mask = np.zeros((8, 12), np.uint8)
                    mask[3:5, 5:7] = 255
                    # Preserve the shared pixel and four-pixel support, but
                    # distinguish the six labels after the center crop.
                    mask[4, 6] = 0
                    mask[1, 2 + i] = 255
                    path = root / (frame["id"] + "." + name + ".png")
                    Image.fromarray(mask).save(path)
                    doc["labels"].append(dict(id=frame["id"], name=name, sha=D.sha(path)))
            source = root / "labels.json"
            D.write(source, doc)
            dest = root / "result"
            dest.mkdir()
            entries = D.import_labels(source, inventory, dest)
            result = D.annotate(copy.deepcopy(sample), None, dest / "hs_train", entries[scene])
            for group in D.label_support(result).values():
                for value in group.values():
                    self.assertEqual(value, dict(frames=1, pixels=4))
            self.assertEqual(int(result["a8_regions"][0, 3, 3]), 252)
            self.assertTrue(torch.equal(sample["region_bits"], result["region_bits"]))
            self.assertTrue(
                torch.equal(result["a8_bg"], D.legacy_bg(sample["region_bits"], sample["input_depth_valid"]))
            )
            for mode in ("foreign", "duplicate", "hash", "inventory", "source"):
                bad = copy.deepcopy(doc)
                if mode == "foreign":
                    bad["labels"][0]["id"] = D.digest("val")
                if mode == "duplicate":
                    bad["labels"].append(bad["labels"][0])
                if mode == "hash":
                    bad["labels"][0]["sha"] = "0" * 64
                if mode == "inventory":
                    bad["inventory"] = D.digest(inventory[::-1])
                if mode == "source":
                    bad["origin"] = ""
                path = root / (mode + ".json")
                D.write(path, bad)
                with self.assertRaises(ValueError):
                    D.import_labels(path, inventory, root / mode)
            rgb = root / "source.png"
            old = rgb.read_bytes()
            Image.new("RGB", (12, 8)).save(rgb)
            with self.assertRaises(ValueError):
                D.annotate(copy.deepcopy(sample), None, dest / "hs_train", entries[scene])
            rgb.write_bytes(old)
            for p in (dest / "annotations").glob("*.png"):
                Image.new("L", (1, 1)).save(p)
            with self.assertRaises(ValueError):
                D.annotate(copy.deepcopy(sample), None, dest / "hs_train", entries[scene])

    def test_packed_annotations(self):
        pack = importlib.import_module("175b_pack_a8_labels")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sample = self.sample(root)
            inv = D.frame_inventory(sample, "ue")
            root = root / "labels"
            root.mkdir()
            mask = root / (inv[0]["id"] + ".frame.png")
            Image.new("L", (12, 8), 255).save(mask)
            with self.assertRaises(ValueError):
                pack.pack(inv, root, "fixture")
            arr = np.zeros((8, 12), np.uint8)
            arr[0] = 255
            Image.fromarray(arr).save(mask)
            doc = pack.pack(inv, root, "fixture")
            self.assertEqual(doc["labels"], [dict(id=inv[0]["id"], name="frame", sha=D.sha(mask))])
            Image.fromarray(arr).save(root / "unknown.frame.png")
            with self.assertRaises(ValueError):
                pack.pack(inv, root, "fixture")

    def test_core_support(self):
        bits = torch.zeros(15, 32, 32, dtype=torch.uint8)
        extra = bits.clone()
        extra[[1, 11], :, 14:18] = 16 | 32 | 64 | 128
        image = torch.zeros(15, 3, 32, 32)
        image[:, :, :, 16:] = 1
        sample = dict(target_image=image, region_bits=bits, a8_regions=extra)
        coverage = D.edge_support(sample, 0.001)
        D.check_core(coverage)
        for key in coverage:
            self.assertGreater(coverage[key], 0)
        self.assertEqual(len(coverage), 24)
        extra[11] |= 8
        with self.assertRaisesRegex(ValueError, "N.4.frame"):
            D.check_core(D.edge_support(sample, 0.001))
        image.zero_()
        with self.assertRaisesRegex(ValueError, "C.1.hand"):
            D.check_core(D.edge_support(sample, 0.001))


if __name__ == "__main__":
    unittest.main()

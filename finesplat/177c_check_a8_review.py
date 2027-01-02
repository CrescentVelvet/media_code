#!/usr/bin/env python3
"""Second independent review. CPU-only faults and tiny transactional fixtures."""

import copy
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

import torch
import torch.distributed as dist
import a8_calibration as C
import a8_geometry as G
import a8_parity as P
import a8_state as state
import a8_stream as S
import a8_data as D

T = importlib.import_module("177_check_a8")
B = importlib.import_module("177b_check_a8_review")
W = B.W


class Raster(unittest.TestCase):
    def test_extent_device(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        original = torch.as_tensor

        def watch(value, *args, **kw):
            if isinstance(value, float) and value == 2.0 and "device" not in kw:
                raise AssertionError("implicit host extent")
            return original(value, *args, **kw)

        with patch.object(torch, "as_tensor", watch):
            P.oracle("cpu", T.options(), 1e-5, False)
        with FakeTensorMode():
            x = torch.empty(48, device="cuda")
            for e in [2.0, x]:
                self.assertEqual(S.in_extent(x, e).device, x.device)

    def test_connected(self):
        for ramp in [True, False]:
            with self.subTest(ramp=ramp):
                self.scene(ramp)

    def scene(self, ramp):
        k = torch.tensor([700.0, 700.0, 32.0, 32.0])
        V = torch.ones(64, 64, dtype=torch.bool)
        z = V.float() * 2.0
        z[:, 32:] += (torch.arange(64)[:, None] - 10).clamp(0, 32) * 0.004 if ramp else 0.128
        d = z / G.xyzray(G.coordinates(64, 64, z), k, torch.eye(3))[..., 2]

        def one(off):
            pose = torch.eye(4)
            pose[1, 3] = off
            return G.view(d, V, k, pose, 0.01, 0.005, ~V, V)

        t, s = one(0), one(0.0001)
        G.verify_views([t, s], 2)
        a = N(x=s.x[48, [23, 40]], uv=s.uv[48, [23, 40]], good=torch.ones(2, dtype=torch.bool))
        ass = S.layer(t, [s], [a], a.x[None])
        p = (48, 23)
        self.assertEqual(bool(t.labels[p] == t.labels[48, 40]), ramp)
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
        self.assertAlmostEqual(float(m["leak"][p]), 0.0115851, 6)
        self.assertAlmostEqual(float(m0["leak"][p]), 0.00118215, 6)
        self.assertEqual(S.diagnostics(t, m, m0, mask, opts)["alarm"], 1)
        tile = N(pixel=torch.tensor([48 * 64 + 23]), id=torch.tensor([1]))
        for key, val in [("valid", False), ("excluded", True)]:
            getattr(t, key)[48, 32] = val
            self.assertTrue(S.contributions(t, ass, tile, a.x).unknown.item())
            getattr(t, key)[48, 32] = not val
        # The same endpoint gap on a continuous, oblique surface is not a spill.
        t.d[48, 23:41] = torch.linspace(2.0, 2.128, 18)
        self.assertFalse(S.contributions(t, ass, tile, a.x).spill.item())

    def test_multiblock(self):
        old = S.tiles
        blocks = []

        def spy(*args, **kwargs):
            ts = list(old(*args, **kwargs))
            blocks.append(len(ts))
            yield from ts

        with patch.object(S, "tiles", spy):
            report = P.oracle("cpu", T.options(), 1e-5, False)
        self.assertGreater(max(blocks), 1)
        self.assertGreater(report["conflicts"], 0)
        self.assertGreater(report["blocks"], 1)

    def test_broken_veto(self):
        with patch.object(S.L, "veto", lambda a, b, n: torch.ones_like(a, dtype=torch.bool)):
            with self.assertRaises((ValueError, AssertionError)):
                P.oracle("cpu", T.options(), 1e-5, False)


class Evidence(unittest.TestCase):
    def test_label_status(self):
        bits = torch.zeros(15, 8, 8, dtype=torch.uint8)
        declared = torch.zeros(15, dtype=torch.long)
        sample = dict(
            region_bits=bits.clone(), a8_regions=bits, region_present=declared.clone(), a8_present=declared
        )
        declared[1] = 16
        bits[1, 2, 2] = 16
        declared[2] = 32
        labels = D.label_support(sample)
        self.assertEqual(labels["C"]["frame"], dict(frames=1, pixels=1))
        self.assertEqual(labels["C"]["gap"], dict(frames=1, pixels=0))
        self.assertEqual(labels["C"]["reflect"], dict(frames=0, pixels=0))
        declared[1] = 0
        with self.assertRaises(ValueError):
            D.label_support(sample)

    def test_consumer_faults(self):
        orig = W.consume

        def inspect(path, doc, ident, m):
            good = orig(path, doc, ident, m)
            log = path.parent / "calibration.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            profiles = D.read(path.parent / "resources.json")["ranks"]
            from a8_resources import verify

            for key in ("host", "gpu_allocated", "gpu_reserved", "scales", "chain", "unchanged"):
                broken = copy.deepcopy(profiles)
                if key == "scales":
                    broken[0][key].pop()
                elif key == "chain":
                    broken[0]["scales"][0][key] = 101
                elif key == "unchanged":
                    broken[0][key] = False
                else:
                    broken[0][key] = 10001
                with self.assertRaises(ValueError):
                    verify(broken, doc["resource_limits"], profiles[0]["window"], ident["trainable"])
            for mode in [
                "gradients",
                "opacity",
                "offset",
                "shadow",
                "risk",
                "anchor",
                "silent",
                "thin",
                "step",
                "scale",
            ]:
                with self.subTest(mode=mode):
                    bad = copy.deepcopy(rows)
                    n = 0
                    for r in bad:
                        kind = r["kind"]
                        spec = r.get("intervention", {})
                        if mode == "gradients" and kind == "B":
                            del r["groups"]
                            n += 1
                        if mode == "opacity" and spec.get("name") == "opacity":
                            spec.update(actual=0.0, endpoint_error=0.0, indices="0" * 64, delta="0" * 64)
                            n += 1
                        if mode == "offset" and kind == "direction":
                            spec.update(actual=-spec["requested"], endpoint_error=0.0)
                            n += 1
                        if mode == "risk" and kind == "B":
                            r["risk"].update(mixed_bias=None, negative_D=None)
                            n += 1
                        if mode == "scale" and spec.get("name") == "scale":
                            spec.pop("clamp", None)
                            n += 1
                        if kind == "A":
                            if mode == "shadow":
                                for v in r["shadow"].values():
                                    v["B"] = {}
                                    n += 1
                            if mode == "step":
                                for v in r["shadow"].values():
                                    v["step"] = 999999
                                    n += 1
                            if mode == "silent":
                                r["log"].pop("decoder_activity", None)
                                n += 1
                            if mode == "anchor":
                                r["log"].pop("anchors", None)
                                n += 1
                            if mode == "thin":
                                r["edge"] = {k: v for k, v in r["edge"].items() if ".thin_" not in k}
                                n += 1
                        if spec:
                            r["binding"] = W.E.binding(r)
                    self.assertEqual(
                        n,
                        dict(
                            gradients=614, opacity=81, offset=216, risk=614, shadow=96, step=96, scale=243
                        ).get(mode, 32),
                    )
                    log.write_text("".join(json.dumps(b) + "\n" for b in bad))
                    target = path.parent / (mode + ".json")
                    D.write(target, dict(D.read(path), log=D.sha(log)))
                    with self.assertRaises(ValueError):
                        orig(target, doc, ident, m)
            return good

        with patch.object(W, "consume", inspect):
            B.Calibration("test_consumption").test_consumption()

    def test_signed_units(self):
        net = N(
            head=torch.zeros(1, 40, 368),
            anchor_ok=torch.ones(10, 64, dtype=torch.bool),
            anchor_tol=torch.full((10, 64), 0.01),
            log=dict(source="ue"),
        )
        doc = dict(endpoint_atol=1.0e-4)
        for name, targets in C.PROBES.items():
            for value in targets:
                spec, _ = C.intervention(net, name, value)
                W.E.endpoint(spec, doc)
                bad = copy.deepcopy(spec)
                if name == "opacity":
                    bad.update(actual=0.0, target_mean=0.0, absolute=0.0)
                else:
                    bad["units"] = [-value, -value]
                with self.assertRaises(ValueError):
                    W.E.endpoint(bad, doc)

    def test_empty_physical(self):
        w = dict(source="hypersim")
        p = []
        for name in ["base", "sh0", "distance", "offset0", "offset1", "opacity"]:
            for v in (
                [0] if name in ("base", "sh0") else C.PROBES[name[:6] if name.startswith("offset") else name]
            ):
                p.append(
                    dict(
                        kind="physical",
                        window=D.digest(w),
                        name=name,
                        requested=v,
                        n=0,
                        unreachable=1474560,
                        index="0" * 64,
                        mse=[0.0] * 15,
                        alpha=[0.0] * 15,
                    )
                )
        self.assertEqual(len(p), 19)
        with self.assertRaises(ValueError):
            W.E.physical(p, [w], dict(sh_novel_gap=0.01))

    def test_scale_640(self):
        net = N(
            head=torch.zeros(1, 40, 368),
            anchor_ok=torch.ones(10, 64, dtype=torch.bool),
            log=dict(source="ue"),
        )
        for target, n in [(5.4, 640), (5.7, 640), (5.8, 0)]:
            spec, f = C.intervention(net, "scale", target, axis=1)
            hp = f(net.head).unflatten(-1, (16, 23))[..., 16].requires_grad_()
            y = (hp - 6.9).clamp_max(-1.2).exp()
            self.assertEqual(int((torch.autograd.grad(y.sum(), hp)[0] != 0).sum()), n)
            self.assertEqual(spec["clamp"]["after"], [n, 0, 640 - n])
            self.assertEqual(spec["clamp"]["before"], [640, 0, 0])
            self.assertEqual(spec["clamp"]["nonzero"], n)
        self.assertEqual(C.scale_boundary("cpu")["nonzero"], [True, True, False])


class Recovery(unittest.TestCase):
    def test_failed_install(self):
        for field in ("extension", "lr_lambdas", "late"):
            with self.subTest(field=field):
                ck = B.fixture()
                r = T.tiny()
                if field == "extension":
                    del ck[field]
                if field == "lr_lambdas":
                    del ck["scheduler"][field]
                ck["model"]["weight"].fill_(9.0)
                ck["checksum"] = state.fingerprint(ck)
                before = state.fingerprint(r.state())
                old = r.schedule.load_state_dict

                def fail(q, old=old, field=field):
                    old(q)
                    if field == "late" and q["last_epoch"] == 100:
                        raise ValueError("late")

                with (
                    patch.object(torch, "load", return_value=ck),
                    patch.object(r.schedule, "load_state_dict", fail),
                ):
                    with self.assertRaises((ValueError, KeyError)):
                        r.restore("x")
                self.assertEqual(state.fingerprint(r.state()), before)

    def test_resource_limits(self):
        import a8_resources as R

        self.assertEqual(R.estimate(1474560, 256), 4529848320)
        r = T.tiny()
        R.synthetic_moments(r)
        proof = state.fingerprint(r.state())
        report = R.snapshot_probe(r)
        self.assertGreater(report["bytes"], 0)
        self.assertEqual(state.fingerprint(r.state()), proof)

    def test_pressure_pipeline(self):
        import a8_resources as R
        from contextlib import contextmanager

        rows = []
        policy = dict(
            gpu_allocated=10000, gpu_reserved=10000, host_total=10000, intersections=10000, chain=100
        )
        limits = dict(gpu_allocated=200, gpu_reserved=300, host=100)

        @contextmanager
        def bins(_):
            counter = dict(calls=60, chain=5, intersections=1024)
            yield counter
            counter["calls"] += 30

        def forward(net, xy, k):
            net.head = torch.zeros(1, 40, 368)
            net.log = dict(source="hypersim")
            net.terms = dict(rgb=net.weight.sum())
            return N(loss_metrics=N(loss=net.terms["rgb"]))

        def intervention(net, name, v, axis):
            return dict(eligible=1474560, skipped=0), None

        def shadow(run, *args):
            self.assertEqual(len(run.opt.state), 2)
            return {"joint": {}, "surface": {}, "without": {}}

        verify = R.verify

        def check(snapshot, policy, window, layout):
            rows.extend(snapshot)
            if len(rows) == 8:
                verify(rows, policy, window, layout)

        with (
            patch.object(R, "stamp", return_value=limits),
            patch.object(R, "trace_bins", bins),
            patch.object(C, "intervention", intervention),
            patch.object(C, "gradients", return_value=({}, {})),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(R, "verify", check),
            patch.object(state.State, "update", side_effect=AssertionError("student updated")),
        ):
            for rank in range(8):
                r = T.tiny()
                R.probe(r.model, r, (), dict(source="hypersim"), policy, forward, shadow, rank)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(len(x["scales"]) for x in rows), 9)

    def test_native_bins(self):
        import a8_resources as R

        centers = torch.tensor([[[8.0, 8.0], [20.0, 20.0]]])
        radii = torch.tensor([[[4, 4], [12, 12]]])
        self.assertEqual(R.precheck(centers, radii, 16, 2, 2, 5), 5)
        with self.assertRaises(ValueError):
            R.precheck(centers, radii, 16, 2, 2, 4)

        def indices(*args, **kwargs):
            return None, torch.tensor([0, 0, 1, 2, 3]) << 32, torch.arange(5)

        module = N(isect_tiles=indices)
        for chain in (2, 1):
            with patch.object(R.importlib, "import_module", return_value=module):

                def trace(chain=chain):
                    with R.trace_bins(dict(intersections=5, chain=chain)) as bins:
                        module.isect_tiles(centers, radii, None, 16, 2, 2)
                    return bins

                if chain == 2:
                    self.assertEqual(trace(), dict(intersections=5, chain=2, calls=1))
                else:
                    with self.assertRaises(ValueError):
                        trace()

    def test_collective_faults(self):
        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.spawn(faults, args=(Path(d),), nprocs=2)


def faults(rank, d):
    from datetime import timedelta

    dist.init_process_group(
        "gloo", init_method=(d / "rdv").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        r = T.tiny()
        proof = state.fingerprint(r.state())

        def poison(*a, **kw):
            if rank:
                raise MemoryError("rank-local")
            return torch.ones_like(a[0])

        with patch.object(state, "prepare_gradient", poison):
            with unittest.TestCase().assertRaises(ValueError):
                r.update(r.model(torch.ones(1, 3)).sum())
        assert state.fingerprint(r.state()) == proof
        with patch.object(r.opt, "step", lambda: None), patch.object(r, "validate", lambda ck: None):
            import io

            with unittest.TestCase().assertRaisesRegex(ValueError, "step log"):
                r.update(
                    r.model(torch.ones(1, 3)).sum(),
                    lambda norm: W.emit(io.StringIO(), dict(bad=float("nan") if rank else norm)),
                )
        assert state.fingerprint(r.state()) == proof

        def fail_after_install(ck):
            original(ck)
            if ck["step"] == 100 and rank:
                raise RuntimeError("local install failure")

        original = r.install
        for fault in ("late", "mismatch", "milestone"):
            ck = B.fixture()
            rng = state.fingerprint(state.rng_state())
            ck["rng"] = state.gather(ck["rng"][0])
            ck["model"]["weight"].fill_(9.0 if fault != "mismatch" or rank else 8.0)
            ck["checksum"] = state.fingerprint(ck)

            def authorize(payload, fault=fault):
                if rank and fault == "milestone":
                    raise ValueError("wrong checkpoint")

            with (
                patch.object(torch, "load", return_value=ck),
                patch.object(r, "install", fail_after_install if fault == "late" else original),
            ):
                with unittest.TestCase().assertRaisesRegex(
                    ValueError,
                    dict(late="installation", mismatch="rank restore mismatch", milestone="milestone")[fault],
                ):
                    r.restore("x", authorize)
            assert state.fingerprint(r.state()) == proof and state.fingerprint(state.rng_state()) == rng
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Independent review regressions. CPU fixtures only, no training or launch permit."""

import copy
import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

import torch
import torch.distributed as dist
import a8_geometry as G
import a8_stream as S
import a8_state as state
import a8_calibration as C
import a8_data as D

T = importlib.import_module("177_check_a8")
W = importlib.import_module("176_train_a8")


class Geometry(unittest.TestCase):
    def test_missing_and_signed_proxy(self):
        v = T.scene()
        ref = T.centers(v)
        aa = G.anchors(v, ref, 2)
        x = ref.flatten(0, 1).clone().requires_grad_()
        z = torch.ones(len(x), requires_grad=True)
        for a in aa:
            a.good[(a.uv - 8).abs().amax(-1) < 4] = False

        def run(diag):
            terms, logs, _ = S.replay(v, aa, x, z, ref, T.synthetic(v, ref, x, z), T.options(), diag)
            if diag:
                self.assertGreater(logs[2]["all"]["miss"], 0)
            return terms["ed"], torch.autograd.grad(sum(terms.values()), (x, z))

        control = run(False)
        self.assertAlmostEqual(float(control[0].detach()), 0.23425779, 6)
        torch.testing.assert_close(control, run(True))
        p = v[2]
        for mass, d in [(0.0, 0.0), (0.049, 3.0), (0.5, -0.01), (0.5, 3.0)]:
            m = dict(m=torch.ones_like(p.d), A=torch.ones_like(p.d), ED=p.d.clone())
            m["ED"][8, 8] = d
            m["m"][8, 8] = mass
            self.assertEqual(len(S.grid_report(p, m, p.d, T.options(), S.view_scales(v, 2)[2])), 2)
            for bad in [0.0, float("nan")]:
                with self.assertRaises(ValueError):
                    S.grid_report(p, m, torch.full_like(p.d, bad), T.options(), S.view_scales(v, 2)[2])

    def test_leakage(self):
        k = torch.tensor([700.0, 700.0, 16.0, 16.0])
        A = torch.ones(32, 32, dtype=torch.bool)
        d = A.float() * 2
        d[:, 16:] = 4
        d /= G.xyzray(G.coordinates(32, 32, d), k, torch.eye(3))[..., 2]

        def one(off):
            pose = torch.eye(4)
            pose[1, 3] = off
            return G.view(d, A, k, pose, 0.01, 0.005, ~A, A)

        t, s = one(0), one(0.001)
        G.verify_views([t, s], 2)
        src = [10, 21]
        a = N(x=s.x[16, src], uv=s.uv[16, src], good=torch.ones(2, dtype=torch.bool))
        ass = S.layer(t, [s], [a], a.x[None])
        p = (16, 10)
        opts = dict(tile_entries=10240, large_px=5, leak_tol=0.0001, floor=0.05)

        def render(alpha):
            meta = dict(
                means2d=ass[1],
                conics=torch.tensor([[0.25, 0, 0.25], [0.01, 0, 0.01]]),
                opacities=torch.tensor([0.95, alpha]),
                radii=torch.tensor([[6, 6], [30, 30]]),
                tile_size=16,
                flatten_ids=torch.tensor([0, 1] * 4),
                isect_offsets=torch.tensor([0, 2, 4, 6]),
            )
            return S.reduce_view(t, ass, a.x, meta, opts)[0]

        m0, m = render(0.10), render(0.98)
        mask = torch.zeros_like(t.mg)
        mask[p] = True
        for data, expected in [(m0, 0.00352), (m, 0.03448)]:
            self.assertAlmostEqual(float(data["leak"][p]), expected, 5)
            self.assertEqual(float(data["leak"][16, 21]), 0)
        self.assertEqual(S.diagnostics(t, m, m0, mask, opts)["alarm"], 1)
        self.assertEqual(S.diagnostics(t, m0, m, mask, opts)["alarm"], 0)
        a.good[1] = False
        ass = S.layer(t, [s], [a], a.x[None])
        unknown = render(0.98)
        self.assertEqual(float(unknown["leak"][p]), 0)
        self.assertAlmostEqual(float(unknown["no_anchor"][p]), 0.03448, 5)

    def test_mixed_729(self):
        v = T.scene(size=32, n=3)[2]
        m = {k: torch.zeros_like(v.d) for k in S.MAPS}
        m.update(
            m=torch.ones_like(v.d),
            A=torch.ones_like(v.d),
            ED=v.d.clone(),
            oracle=v.d.clone(),
            plane=torch.ones_like(v.d),
        )
        m["plane"][16, 16] = 0.96
        m["oracle"][16, 16] += 0.1
        r = S.diagnostics(v, m, m, v.mg, T.options())
        self.assertEqual((r["mixed"], r["0.95"]["n"]), (1, 729))
        self.assertAlmostEqual(C.risk(dict(views=[dict(all=r)]))["mixed_bias"], 0.1, 6)

    def test_grid_without_regions(self):
        v = T.scene()
        for t in v:
            t.regions = {}
            t.ms.zero_()
        ref = T.centers(v)
        x = ref.flatten(0, 1)
        z = torch.ones(len(x))
        _, logs, _ = S.replay(
            v, G.anchors(v, ref, 2), x, z, ref, T.synthetic(v, ref, x, z), T.options(), True
        )
        self.assertIn("grid", logs[-1])
        self.assertIn("history", logs[-1])
        logs[-1]["grid"]["0"]["plane"].update(dense=0, sparse=1)
        with self.assertRaises(ValueError):
            C.risk(dict(views=logs))

    def test_order(self):
        def meta(ids):
            return dict(
                means2d=torch.tensor([[[0.5, 0.5], [0.5, 0.5]]]),
                conics=torch.tensor([[[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]]),
                opacities=torch.tensor([[0.8, 0.6]]),
                tile_size=16,
                flatten_ids=torch.tensor(ids, dtype=torch.int32),
                isect_offsets=torch.tensor([[[0]]], dtype=torch.int32),
            )

        def pixel(m):
            t = next(S.tiles(m, 1, 1, 1024))
            w = torch.zeros(2)
            w[t.id] = t.weight
            return dict(
                A=w.sum().view(1, 1),
                trans_alpha=t.trans_alpha.max().view(1, 1),
                numerator=(w * 2).sum().view(1, 1),
                raw=(w * 2).sum().div(w.sum()).view(1, 1),
            ), w

        a, x = pixel(meta([0, 1]))
        b, y = pixel(meta([1, 0]))
        S.check_replay(b, a["raw"], a["A"], dict(atol=1e-6))
        torch.testing.assert_close(x, torch.tensor([0.8, 0.12]))
        torch.testing.assert_close(y, torch.tensor([0.32, 0.60]))
        import a8_parity as P

        ids = torch.tensor([0, 1])
        pixels = torch.tensor([0, 0])
        P.compare_chain(meta([0, 1]), 1, 1, ids, pixels, 1e-6)
        with self.assertRaisesRegex(ValueError, "identity"):
            P.compare_chain(meta([1, 0]), 1, 1, ids, pixels, 1e-6)
        report = P.oracle("cpu", T.options(), 1e-5, False)
        self.assertEqual(report["contributions"], 48)
        self.assertGreater(report["used"], 0)
        with (
            patch.object(S, "sensitive", lambda t, b: torch.zeros_like(b)),
            self.assertRaises(AssertionError),
        ):
            P.oracle("cpu", T.options(), 1e-5, False)


def effect(name, amount):
    key = {"base": None, "sh0": "feature", "opacity": "opacity"}.get(name, "xyz")
    return dict(
        hashes={k: D.digest((k, name, amount) if k == key else k) for k in ("xyz", "feature", "opacity")},
        changed=0 if name == "base" else 1474560,
        units=[amount, amount],
        error=0.0,
        residuals=dict(radial=0.0, pixel=0.0, opacity=0.0),
        tau_min=1.0,
        sh1=0.0 if name == "sh0" else 1.0,
    )


def fixture():
    r = T.tiny()
    for p in r.params.values():
        r.opt.state[p] = dict(
            step=torch.tensor(100.0), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p)
        )
    r.step = r.schedule.last_epoch = 100
    r.schedule._step_count = 101
    return dict(r.state(), rng=[state.rng_state()])


class Recovery(unittest.TestCase):
    def test_commit_validity(self):
        for mode in ["normal", "partial", "mismatch", "nan", "negative", "lr", "shape"]:
            with self.subTest(mode=mode):
                x = fixture()
                opt = x["optimizer"]
                if mode == "partial":
                    del opt["state"][1]
                if mode == "mismatch":
                    opt["state"][0]["step"].zero_()
                if mode == "nan":
                    x["ema"]["weight"].fill_(float("nan"))
                if mode == "negative":
                    opt["state"][0]["exp_avg_sq"].fill_(-1)
                if mode == "lr":
                    opt["param_groups"][0]["lr"] = 42
                if mode == "shape":
                    x["ema"]["weight"] = torch.ones(1)
                x["checksum"] = state.fingerprint(x)
                u = T.tiny()
                before = state.fingerprint(u.state())
                with patch.object(torch, "load", return_value=x):
                    if mode == "normal":
                        u.restore("memory")
                        self.assertEqual(u.step, 100)
                    else:
                        with self.assertRaises(ValueError):
                            u.restore("memory")
                        self.assertEqual(state.fingerprint(u.state()), before)

    def test_restart_moments(self):
        a = fixture()
        b = copy.deepcopy(a)
        tol = dict.fromkeys(("model", "ema", "exp_avg", "exp_avg_sq"), 1e-6)
        for key in (*tol, "rng"):
            other = copy.deepcopy(b)
            if key == "rng":
                other["rng"][0]["cpu"][0] ^= 1
            else:
                x = other[key]["weight"] if key in ("model", "ema") else other["optimizer"]["state"][0][key]
                x.add_(1e-7)
                state.compare_states(a, other, tol)
                x.add_(0.01)
            with self.assertRaises(ValueError):
                state.compare_states(a, other, tol)

    def test_gloo_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(bad_rank, args=(Path(tmp),), nprocs=2)


def bad_rank(rank, root):
    dist.init_process_group("gloo", init_method="file://" + str(root / "rdzv"), rank=rank, world_size=2)
    try:
        r = T.tiny()
        token = state.fingerprint(r.state())

        def fail():
            if rank:
                raise RuntimeError("local failure")

        try:
            state.collective(fail, torch.device("cpu"), "forward")
        except ValueError:
            pass
        else:
            raise AssertionError("rank did not reject")

        # No training. Simulate an optimizer that poisoned its own state.
        def poison():
            with torch.no_grad():
                for p in r.params.values():
                    r.opt.state[p] = dict(
                        step=torch.tensor(1.0), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p)
                    )
                r.model.weight.fill_(float("nan") if rank else 4)

        with patch.object(r.opt, "step", poison):
            try:
                r.update(r.model.weight.sum())
            except ValueError:
                pass
            else:
                raise AssertionError("poison committed")
        D.require(state.fingerprint(r.state()) == token, "rank advanced")
    finally:
        dist.destroy_process_group()


class Calibration(unittest.TestCase):
    def test_incomplete_B(self):
        original = W.summarize

        def verify(rows, doc):
            good = original(rows, doc)
            for mode in (
                "missing",
                "one",
                "zero",
                "risk",
                "index",
                "direction",
                "wrong_source",
                "duplicate",
                "no_sh",
            ):
                bad = copy.deepcopy(rows)
                first = next(r for r in bad if r["kind"] == "guard")
                if mode == "missing":
                    bad = [r for r in bad if r["kind"] != "B"]
                if mode == "one":
                    bad = [r for r in bad if r["kind"] == "A" or r["window"] == first["window"]]
                if mode == "zero":
                    first["intervention"]["achieved"] = 0
                if mode == "risk":
                    first["risk"] = dict.fromkeys(C.RISKS, 0.99)
                if mode == "index":
                    first["intervention"]["indices"] = None
                if mode == "direction":
                    first["response"] = -1
                if mode == "wrong_source":
                    first["log"]["source"] = "dl3dv"
                if mode == "duplicate":
                    bad.append(first)
                if mode == "no_sh":
                    bad = [r for r in bad if r.get("intervention", {}).get("name") != "sh1"]
                if mode in ("zero", "index", "wrong_source"):
                    first["binding"] = W.E.binding(first)
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    original(bad, doc)
            return good

        with patch.object(W, "summarize", verify):
            T.Gates("test_external_calibration_evidence").test_external_calibration_evidence()

    def test_3k(self):
        probes = [
            dict(k=3000, source=s, weighted={k: dict.fromkeys(C.GROUPS, 1.0) for k in ("pg", "gp")})
            for s in D.SOURCE_NAMES[:-1]
        ]
        C.require_chamfer(probes, 0.01)
        for mode in ("1k", "zero", "missing"):
            with self.assertRaises(ValueError):
                bad = copy.deepcopy(probes)
                if mode == "1k":
                    bad[0]["k"] = 1000
                if mode == "zero":
                    bad[2]["weighted"]["gp"]["head"] = 0
                if mode == "missing":
                    bad.pop()
                C.require_chamfer(bad, 0.01)

    def test_shadow(self):
        class Small(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = torch.nn.Linear(1, 1)
                self.dpt_head = torch.nn.Linear(1, 1)
                self.gaussian_decoder = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(1, 368))

        net = Small()
        # Positive weights make AdamW decay and the chosen descent direction agree.
        for p in net.parameters():
            torch.nn.init.constant_(p, 0.25)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        run = state.State(
            net, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.0 if k == 0 else 1.0), {}, True
        )
        net.options = dict.fromkeys(C.TERMS, 1.0)
        net._a6_step = 3000
        for warm in (True, False):
            if not warm:
                for p in run.params.values():
                    opt.state[p] = dict(
                        step=torch.tensor(100.0),
                        exp_avg=torch.zeros_like(p),
                        exp_avg_sq=torch.full_like(p, 0.1),
                    )
                opt.param_groups[0]["lr"] = 1e-4
                run.step = 100
            before = state.fingerprint(run.state())
            signal = sum(p.sum() for p in net.parameters())
            net.terms = dict.fromkeys(("rgb", *C.TERMS), signal)
            full = C.groups(run.params, [torch.ones_like(p) for p in net.parameters()])
            results = state.shadow(
                run, net, lambda other: {"probe": float(other["shared.weight"].detach())}, full, probe=warm
            )
            for op in results.values():
                self.assertGreater(op["delta"], 0)
                self.assertGreater(op["lr"], 0)
                self.assertLess(op["B"]["shared"], 0)
                self.assertEqual(op["history"], not warm)
            self.assertEqual(state.fingerprint(run.state()), before)

    def test_shadow_gate(self):
        base = dict(
            source="ue",
            selection=[],
            bg_rgb=[],
            views=[
                dict(
                    surface=0.2,
                    protection=0.1,
                    all=dict(mg=6, S=0.9, A=0.99, m=0.95, raw_error=0.01, leak=0.01),
                )
            ],
        )
        doc = dict(shadow_limits=dict.fromkeys(("B", "gap", "A", "m", "S", "raw_error", "leak"), 0.02))
        row = dict(
            log=base,
            shadow_step=1,
            shadow_lr=0.001,
            shadow={
                k: dict(
                    lr=0.001,
                    delta=0.003,
                    history=True,
                    step=1,
                    probe=False,
                    B=dict.fromkeys((*C.GROUPS, *("row_" + k for k in C.ROWS)), 0.0),
                    log=copy.deepcopy(base),
                )
                for k in ("joint", "surface", "without")
            },
        )
        C.shadow_gate(row, doc, True)
        for key in ("B", "gap", "leak", "history", "lr"):
            bad = copy.deepcopy(row)
            op = bad["shadow"]["joint"]
            if key == "B":
                op["B"]["head"] = 1.0
            elif key == "gap":
                op["log"]["views"][0]["surface"] = 0.4
            elif key == "leak":
                op["log"]["views"][0]["all"]["leak"] = 1.0
            else:
                op[key] = 0
            with self.assertRaises(ValueError):
                C.shadow_gate(bad, doc, True)

    def test_anchor_audit(self):
        v = T.scene()
        ref = T.centers(v)
        aa = G.anchors(v, ref, 2)
        log = []
        args = (v, aa, torch.stack([a.d for a in aa]), torch.stack([a.v for a in aa]), 0.05, 0.2)
        normal = G.source_terms(*args)
        checked = G.source_terms(*args, audit=log)
        torch.testing.assert_close(normal, checked)
        self.assertEqual(len(log), 2)
        for r in log:
            self.assertGreater(r["paired"], 0)
            self.assertGreater(r["grid"], 0)
            self.assertGreater(r["dynamic"], 0)
            self.assertEqual(r["valid"], r["grid"] + r["fixed"] + r["dynamic"])

    def test_edge(self):
        item = dict(n=20, clear=10, suppressed=1, R=[0.7, 0.8], unit=[1.0, 1.0], weighted=[0.7, 0.8])
        doc = dict(edge_min=0.5, edge_suppressed_max=0.2)
        rows = [
            dict(
                log=dict(source=s), edge={f"{g}.{k}.core": dict(item) for k in (1, 2, 4) for g in ("C", "N")}
            )
            for s in D.RECIPE
        ]
        for r in rows:
            r["log"]["thin"] = {g: dict.fromkeys(("hand", "frame", "gap", "reflect"), 20) for g in ("C", "N")}
            for key in list(r["edge"]):
                for label in ("frame", "gap", "reflect", "hand"):
                    r["edge"][key.replace("core", "thin_" + label)] = dict(item)
        C.edge_gate(rows, doc)
        for change in (dict(R=[None, 0.7]), dict(R=[0.49, 0.9]), dict(suppressed=9), dict(unit=[0.0, 1.0])):
            bad = copy.deepcopy(rows)
            bad[0]["edge"]["N.4.core"].update(change)
            with self.assertRaises(ValueError):
                C.edge_gate(bad, doc)

    def test_physical(self):
        windows = [dict(source=s) for s in ("hypersim", "dl3dv")]
        rows = []
        for w in windows:
            for name in ("base", "sh0", "distance", "offset0", "offset1", "opacity"):
                if w["source"] == "dl3dv" and name not in ("base", "sh0"):
                    continue
                for v in (
                    [0]
                    if name in ("base", "sh0")
                    else C.PROBES["offset" if name.startswith("offset") else name]
                ):
                    rows.append(
                        dict(
                            kind="physical",
                            window=D.digest(w),
                            name=name,
                            requested=v,
                            effect=effect(name, v),
                            n=10 * 384**2,
                            unreachable=0,
                            index=D.digest("base" if name == "sh0" else name),
                            valid=0 if w["source"] == "dl3dv" else 10,
                            hit=0 if w["source"] == "dl3dv" else 8,
                            mae=None if w["source"] == "dl3dv" else 0.1,
                            alpha=[0.9] * 15,
                            mse=[0.01] * 15,
                        )
                    )
        self.assertEqual(len(rows), 21)
        doc = dict(sh_novel_gap=0.01)
        W.E.physical(rows, windows, doc)
        for mode in ("missing", "duplicate", "memory", "bad"):
            bad = copy.deepcopy(rows)
            if mode == "missing":
                bad.pop()
            if mode == "duplicate":
                bad[5] = bad[4]
            if mode == "memory":
                bad[1]["mse"][:10] = [0.1] * 10
            if mode == "bad":
                bad[0]["index"] = None
            with self.assertRaises(ValueError):
                W.E.physical(bad, windows, doc)

    def test_region_edge(self):
        from PIL import Image
        import a8_loss as L

        bits = torch.zeros((1, 32, 32), dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene.json"
            D.write(
                scene,
                dict(
                    frames=[dict(thin_frame_path="a.png", reflection_path="a.png", rgb_exclude_path="b.png")]
                ),
            )
            img = Image.new("L", (32, 32))
            img.paste(255, (14, 0, 18, 32))
            img.save(root / "a.png")
            Image.new("L", (32, 32)).save(root / "b.png")
            D.extra_masks(bits, scene, [0])
            self.assertEqual(int(bits[0, 16, 16]), 80)
            self.assertEqual(int(bits[0, 16, 5]), 0)
        gt = torch.zeros(3, 32, 32)
        gt[:, :, 16:] = 1
        args = (gt * 0.8, gt, torch.ones_like(gt[0]).bool(), torch.ones_like(gt[0]), False, 0.001, 0.1, 0.01)
        ref, _ = L.edge(*args)
        value, info = L.edge(*args, regions={"frame": bits[0].bool()})
        torch.testing.assert_close(ref, value)
        self.assertGreater(info[1, "thin_frame"]["n"], 0)
        self.assertGreater(float(info[1, "thin_frame"]["term"]), 0)
        _, info = L.edge(*args, regions={"frame": ~bits[0].bool()})
        self.assertEqual(info[1, "thin_frame"]["n"], 0)

    def test_activation_endpoints(self):
        net = N(
            head=torch.zeros(1, 40, 368),
            anchor_ok=torch.ones(10, 64, dtype=torch.bool),
            anchor_tol=torch.full((10, 64), 0.01),
            log=dict(source="ue"),
        )
        for name, amounts in C.PROBES.items():
            for value in amounts:
                spec, fn = C.intervention(net, name, value)
                self.assertEqual(spec["eligible"], 640)
                self.assertLess(spec["endpoint_error"], 0.0001)
                self.assertTrue(fn(net.head).isfinite().all())
                self.assertGreater(fn.delta.abs().sum(), 0)
                with self.assertRaises(ValueError):
                    fn(net.head + 1)

    def test_consumption(self):
        # Exercise candidate.json plus its log and sidecars, including a re-signed bad log.
        original = W.summarize
        seen = []

        def intercept(rows, doc):
            trial = original(rows, doc)
            seen.append((copy.deepcopy(rows), doc, trial))
            return trial

        with patch.object(W, "summarize", intercept):
            T.Gates("test_external_calibration_evidence").test_external_calibration_evidence()
        records, doc, trials = seen[0]
        natural = [r for r in records if r["kind"] == "A"]
        labels = {
            g: {k: dict(frames=1, pixels=20) for k in ("hand", "frame", "gap", "reflect")} for g in ("C", "N")
        }
        windows = [dict(source=r["log"]["source"], id=r["window"], labels=labels) for r in natural]
        extra = [dict(source="wildrgbd", probe=k, labels=labels) for k in range(46)]
        for row in records:
            row["window"] = D.digest(windows[row["window"]])
            row["order"] = D.digest("fixture")
            if "intervention" in row:
                row["binding"] = W.E.binding(row)
        ledger = {}
        for row in natural:
            src = row["log"]["source"]
            if src not in ("hypersim", "ue"):
                continue
            samples = ledger[row["window"]] = {}
            for j, view in enumerate(row["log"]["views"]):
                for key in ("wall", "floor") if src == "hypersim" else ("person",):
                    val = {"wall": 0.4, "floor": 0.2, "person": 0.3}[key]
                    samples[j, key] = torch.tensor([val])
                    view[key] = dict(view["all"], ms=1, S0_ms=val)
        q25, counts = W.E.quartiles(ledger, windows, doc, natural)
        layout = dict(model=958281728, tensors=162, order=D.digest("fixture"))
        ident = dict(trainable=layout)
        doc["resource_limits"].update(gpu_allocated=5000000000, gpu_reserved=5000000000)
        for tag in ("A6-2000", "A6-5000"):
            records.extend(dict(r, model=tag, kind="diagnostic") for r in natural)
        wild = next(r for r in natural if r["log"]["source"] == "wildrgbd")
        records.extend(dict(wild, window=D.digest(w), kind="wild") for w in extra)
        with tempfile.TemporaryDirectory() as tmp:
            import json

            root = Path(tmp)
            torch.save(ledger, root / "reference_s0.pt")
            D.write(root / "distributions.json", C.describe(natural))
            D.write(
                root / "vectors.json",
                dict(
                    norm_mean={t + "." + g: 0.1 for t in ("rgb", *C.TERMS) for g in C.GROUPS},
                    domain_norm={
                        t + "." + g: 0.2
                        for t in ("rgb", "ed", "ray", "surface", "source", "ch")
                        for g in C.GROUPS
                    },
                    dl_hs={
                        t + "." + g: dict(dot=0.02, cos=0.5)
                        for t in ("ed", "ray", "surface", "source", "ch")
                        for g in C.GROUPS
                    },
                ),
            )
            ranks = [
                dict(
                    rank=i,
                    window=D.digest(next(w for w in windows if w["source"] == "hypersim")),
                    gpu_allocated=4000000000,
                    gpu_reserved=4500000000,
                    layout=layout,
                    host=100,
                    unchanged=True,
                    scales=[],
                    snapshot=dict(
                        bytes=3833127560,
                        parts=dict(model=958281728, ema=958281728, moments=1916564104),
                        tensors=162,
                        commit=101,
                    ),
                    commit=101,
                    shadow=["joint", "surface", "without"],
                    clamp=dict(nonzero=[True, True, False]),
                )
                for i in range(8)
            ]
            for a in range(3):
                for i, x in enumerate(C.PROBES["scale"]):
                    ranks[(a * 3 + i) % 8]["scales"].append(
                        dict(
                            axis=a,
                            request=x,
                            eligible=1474560,
                            skipped=0,
                            calls=90,
                            forward_calls=60,
                            chain=10,
                            intersections=100,
                            gpu_allocated=3900000000,
                            gpu_reserved=4200000000,
                            host=95,
                            seconds=0.1,
                        )
                    )
            D.write(root / "resources.json", dict(status="resources", identity=ident, ranks=ranks))
            physical = root / "physical.jsonl"
            with physical.open("x") as out:
                for w in windows:
                    dl = w["source"] == "dl3dv"
                    for name in (
                        ("base", "sh0")
                        if dl
                        else ("base", "sh0", "distance", "offset0", "offset1", "opacity")
                    ):
                        for value in (
                            [0]
                            if name in ("base", "sh0")
                            else C.PROBES["offset" if name.startswith("offset") else name]
                        ):
                            print(
                                json.dumps(
                                    dict(
                                        kind="physical",
                                        window=D.digest(w),
                                        name=name,
                                        requested=value,
                                        effect=effect(name, value),
                                        n=1474560,
                                        unreachable=0,
                                        index=D.digest("base" if name == "sh0" else name),
                                        alpha=[0.9] * 15,
                                        mse=[0.01] * 15,
                                        valid=0 if dl else 10,
                                        hit=0 if dl else 8,
                                        mae=None if dl else 0.1,
                                    )
                                ),
                                file=out,
                            )

            def consume(rows, idx):
                log = root / "calibration.jsonl"
                log.write_text("".join(json.dumps(r) + "\n" for r in rows))
                candidate = root / f"{idx}.json"
                D.write(
                    candidate,
                    dict(
                        status="candidate",
                        resources=D.sha(root / "resources.json"),
                        physical=D.sha(physical),
                        approval=D.digest("review"),
                        parity=D.digest("parity"),
                        identity=ident,
                        survey=D.sha(root / "reference_s0.pt"),
                        log=D.sha(log),
                        vectors=D.sha(root / "vectors.json"),
                        distributions=D.sha(root / "distributions.json"),
                        baselines=doc["baselines"],
                        trials=trials,
                        options=dict(doc["options"], q25=q25),
                        q_counts=counts,
                    ),
                )
                return W.consume(candidate, doc, ident, dict(windows32=windows, extended46=extra))

            self.assertGreater(consume(records, 1)["input"], 0)
            with self.assertRaises(ValueError):
                consume([r for r in records if r["kind"] != "B"], 2)
            records[32]["risk"]["bg_leak"] = 0.99
            with self.assertRaises(ValueError):
                consume(records, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

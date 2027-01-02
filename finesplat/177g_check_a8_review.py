"""Fourth independent review. Disposable ledgers, overlays and real Gloo, no training."""

import copy
import importlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist

import a8_data as D
import a8_calibration as C
import a8_evidence as E
import a8_state as state

W = importlib.import_module("176_train_a8")
T = importlib.import_module("177_check_a8")
T2 = importlib.import_module("177b_check_a8_review")
T4 = importlib.import_module("177d_check_a8_review")
Pack = importlib.import_module("175b_pack_a8_labels")


class Review(unittest.TestCase):
    def test_survey(self):
        windows = [dict(source=s) for s in ("hypersim", "ue", "dl3dv")]
        doc = dict(options=T.options(), q_min=1)
        net = N()
        natural = []

        def capture(net, w, k):
            views = []
            for j in range(15):
                stats = {}
                for key in ("wall", "floor") if w["source"] == "hypersim" else ("person",):
                    x = torch.tensor([0.1, 0.2, 0.3, 0.4] if j in (0, 10) else [], dtype=torch.float32)
                    net.collect[j, key] = x
                    stats[key] = dict(ms=len(x), S0_ms=0.25 if len(x) else 0.0)
                views.append(stats)
            natural.append(dict(window=D.digest(w), log=dict(views=views)))

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(W, "forward", capture),
            patch.object(W, "fixed", lambda ds, w: w),
        ):
            path = Path(d) / "reference_s0.pt"
            counts = W.survey(net, None, windows, T.options(), doc, path)
            self.assertEqual(len(counts), 6)
            self.assertEqual(counts["N.person"], 4)
            self.assertAlmostEqual(net.options["q25"]["C"]["wall"], 0.175)
            self.assertIsNone(net.collect)

            def verify():
                W.verify_survey(path, D.sha(path), dict(windows32=windows), doc, natural, net.options, counts)

            verify()
            clean = torch.load(path, weights_only=True)
            for mode in ("nan", "drop", "swap", "mean", "quantile"):
                bad = copy.deepcopy(clean)
                views = bad[D.digest(windows[0])]
                if mode == "nan":
                    views[0, "wall"][1] = float("nan")
                elif mode == "drop":
                    del views[0, "floor"]
                elif mode == "swap":
                    bad = dict(reversed(list(bad.items())))
                elif mode == "mean":
                    views[0, "wall"][-1] = 0.9
                else:
                    views[0, "wall"] = torch.tensor([0.25] * 4)
                torch.save(bad, path)
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    verify()

    def test_raw_sample(self):
        net = N(
            head=torch.zeros(1, 40, 368),
            log=dict(source="ue"),
            anchor_ok=torch.ones(10, 64, dtype=torch.bool),
            anchor_tol=torch.full((10, 64), 0.01),
        )
        net.head[..., ::23] = -4.0
        for name in ("distance", "offset", "opacity", "scale"):
            spec, hook = C.intervention(net, name, C.PROBES[name][0])
            norm = float(hook.delta.double().norm())
            E.check_samples(spec, norm, 1e-5)
            for field in ("before", "delta", "index", "other_squared"):
                bad = copy.deepcopy(spec)
                if field == "other_squared":
                    bad["sample"][field] += 100.0
                elif field == "index":
                    bad["sample"][field][0] = -1
                elif field == "before" and name == "scale":
                    bad["sample"][field][0] += 1.0
                else:
                    bad["sample"][field][0] += 5.0
                with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                    E.check_samples(bad, norm, 1e-5)

    def test_candidate(self):
        original = W.consume

        def audit(path, doc, ident, m):
            good = original(path, doc, ident, m)
            root = path.parent
            src = D.read(path)

            def reject(mode, payload):
                target = root / ("injection-" + mode + ".json")
                D.write(target, payload)
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    original(target, doc, ident, m)

            for field in ("count", "target"):
                b = copy.deepcopy(src)
                if field == "count":
                    b["q_counts"]["C.wall"] = 10**20
                else:
                    b["options"]["q25"]["C"]["wall"] = 1e-14
                reject(field, b)
            for mode, key in [
                ("xyz", "physical"),
                ("delta", "log"),
                ("snapshot", "resources"),
                ("calls", "resources"),
                ("dot", "vectors"),
                ("cos", "vectors"),
            ]:
                file = (
                    root
                    / {
                        "physical": "physical.jsonl",
                        "log": "calibration.jsonl",
                        "resources": "resources.json",
                        "vectors": "vectors.json",
                    }[key]
                )
                raw = file.read_bytes()
                if key in ("physical", "log"):
                    rows = [json.loads(line) for line in raw.splitlines()]
                    n = 0
                    for r in rows:
                        if mode == "xyz" and r["name"] in ("distance", "offset0", "offset1"):
                            r["effect"]["hashes"]["xyz"] = D.digest("same xyz")
                            r["index"] = D.digest("same idx")
                            n += 1
                        if mode == "delta" and r["kind"] == "direction":
                            r["excitation"]["delta_norm"] = 0.1
                            r["response"] = 0.05 * r["excitation"]["grad_norm"]
                            r["binding"] = E.binding(r)
                            n += 1
                    self.assertEqual(n, 378 if mode == "xyz" else 216)
                    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
                else:
                    x = json.loads(raw)
                    if key == "resources":
                        for rank in x["ranks"]:
                            if mode == "snapshot":
                                rank["snapshot"] = dict(
                                    bytes=20, parts=dict(model=4, ema=4, moments=12), tensors=1, commit=101
                                )
                            else:
                                for b in rank["scales"]:
                                    b["calls"] = 1
                    elif mode == "dot":
                        x["norm_mean"] = dict.fromkeys(x["norm_mean"], 0)
                        for v in x["dl_hs"].values():
                            v.update(dot=1e20, cos=None)
                    else:
                        next(iter(x["dl_hs"].values()))["cos"] = -0.5
                    file.write_text(json.dumps(x))
                try:
                    reject(mode, dict(src, **{key: D.sha(file)}))
                finally:
                    file.write_bytes(raw)
            # Two independently consistent input bundles, rejected only when
            # workers combine them. Never write an actual approval.
            with tempfile.TemporaryDirectory() as d:
                for rank in (0, 1):
                    folder = Path(d) / str(rank)
                    folder.mkdir()
                    for sidecar in (
                        "reference_s0.pt",
                        "vectors.json",
                        "resources.json",
                        "physical.jsonl",
                        "calibration.jsonl",
                        "distributions.json",
                    ):
                        shutil.copyfile(root / sidecar, folder / sidecar)
                    payload = copy.deepcopy(src)
                    if rank:
                        s0 = folder / "reference_s0.pt"
                        values = torch.load(s0, weights_only=True)
                        log = folder / "calibration.jsonl"
                        records = [json.loads(line) for line in log.read_text().splitlines()]
                        natural = [r for r in records if r["kind"] == "A"]
                        for item in natural:
                            if item["log"]["source"] == "hypersim":
                                for j, view in enumerate(item["log"]["views"][:10]):
                                    values[item["window"]][j, "wall"].fill_(0.45)
                                    view["wall"]["S0_ms"] = 0.45
                        payload["options"]["q25"], _ = E.quartiles(values, m["windows32"], doc, natural)
                        torch.save(values, s0)
                        log.write_text("".join(json.dumps(r) + "\n" for r in records))
                        payload.update(survey=D.sha(s0), log=D.sha(log))
                    D.write(folder / "candidate.json", payload)
                torch.multiprocessing.spawn(mixed_candidates, args=(d, doc, ident, m), nprocs=2)
            return good

        with patch.object(W, "consume", audit):
            T2.Calibration("test_consumption").test_consumption()

    def test_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            inventory = []
            for i in range(32):
                base = root / str(i)
                base.mkdir()
                sample = T4.Overlay().sample(base)
                camera = base / "wide.json"
                Image.new("RGB", (48, 32), (i, 50, 100)).save(base / "wide.png")
                D.write(
                    camera,
                    dict(
                        frame_window_mode="random",
                        frames=[dict(w=48, h=32, file_path="wide.png", id=j) for j in range(15)],
                    ),
                )
                sample.update(
                    scene_path=str(camera),
                    planned_path=str(camera),
                    region_bits=torch.zeros(15, 32, 32, dtype=torch.uint8),
                    input_depth_valid=torch.ones(10, 32, 32, dtype=torch.bool),
                )
                inventory += D.frame_inventory(sample, "ue")
            self.assertEqual(len(inventory), 480)
            # With no crop gate the placeholder alone satisfies all 24 Sobel checks.
            images = torch.zeros(15, 3, 32, 32)
            images[:, :, :, 16:] = 1
            placeholder = torch.zeros_like(sample["region_bits"])
            placeholder[[0, 10]] = 240
            support = D.edge_support(dict(sample, target_image=images, a8_regions=placeholder), 0.001)
            D.check_core(support)
            self.assertEqual(len(support), 24)
            for mode in ("full", "duplicate", "ok"):
                folder = root / mode
                folder.mkdir()
                for frame in [inventory[-15], inventory[-5]]:
                    for i, name in enumerate(("frame", "gap", "reflect", "hand")):
                        mask = np.zeros((32, 48), np.uint8)
                        if mode == "full":
                            mask[:, 8:40] = 255
                        else:
                            mask[1 if mode == "duplicate" else i, 12:15] = 255
                        Image.fromarray(mask).save(folder / (frame["id"] + "." + name + ".png"))
                manifest = folder / "labels.json"
                D.write(manifest, Pack.pack(inventory, folder, "temporary/independent"))
                entries = D.import_labels(manifest, inventory, folder)

                def load(folder=folder, entries=entries):
                    return D.annotate(
                        copy.deepcopy(sample), None, folder / "hs_train", entries[sample["scene_path"]]
                    )

                if mode == "ok":
                    result = load()
                    self.assertEqual(D.label_support(result)["N"]["frame"]["pixels"], 3)
                    result["target_depth_valid"] = torch.ones_like(result["region_bits"])
                    report = D.overlay_summary(
                        [dict(source="ue", scene=sample["scene_path"], regions=D.overlay_stats(result))]
                    )
                    self.assertEqual(report["ue.N.frame"]["scenes"], 1)
                    self.assertEqual(report["ue.N.frame"]["usable"], 3)
                    self.assertEqual(report["ue.N.reflect"]["usable"], 0)
                else:
                    with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "aligned"):
                        load()

    def test_two_ranks(self):
        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.spawn(two_ranks, args=(d,), nprocs=2)


def mixed_candidates(rank, d, doc, ident, m):
    T4.join(rank, d)
    try:
        test = unittest.TestCase()
        r = T.tiny()
        a = N(
            mode="preflight",
            review="test only",
            candidate=Path(d) / str(rank) / "candidate.json",
            checkpoint=None,
        )
        with (
            patch.object(W, "review", return_value=D.digest("fixture")),
            patch.object(W, "state", return_value=r),
            patch.object(D, "Sampler", side_effect=AssertionError("unexpected loader")),
            test.assertRaisesRegex(ValueError, "rank authorization mismatch"),
        ):
            W.train(a, None, m, None, r.model, ident, doc)
        test.assertAlmostEqual(r.model.options["q25"]["C"]["wall"], 0.4 + rank * 0.05)
        test.assertEqual(r.step, 0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def two_ranks(rank, d):
    T4.join(rank, d)
    try:
        test = unittest.TestCase()
        r = T.tiny()
        a = N(mode="preflight", manifest=Path(d) / "manifest.json", out=Path(d), checkpoint=None)
        if rank == 0:
            lines = [json.dumps(dict(source=s)) for s in D.RECIPE]
            (Path(d) / "cpu1600.jsonl").write_text("\n".join((lines * 229)[:1600]))
        dist.barrier()

        class Stop:
            def __iter__(self):
                raise RuntimeError("reached iterator")

        def sampler(*args):
            return N(iter_records=lambda: iter([dict(rank=rank)] * 200))

        for mode in ("candidate", "checkpoint", "ok"):
            route = dict(
                calibration=D.digest(0.40 + 0.05 * rank if mode == "candidate" else 0.4), approval=D.digest(1)
            )
            a.checkpoint = Path(d) / "missing" if mode == "checkpoint" and rank else None
            expected = "reached iterator" if mode == "ok" else "rank authorization"
            with (
                patch.object(W, "prepare_run", return_value=(r, route, True)),
                patch.object(D, "Sampler", sampler),
                patch.object(torch.utils.data, "DataLoader", return_value=Stop()),
                test.assertRaisesRegex(ValueError, expected),
            ):
                W.train(a, N(training=N(num_workers=1)), {}, N(data_path=[]), r.model, {}, {})
            test.assertEqual(r.step, 0)
            dist.barrier()

        ck = T2.fixture()
        ck["rng"] = copy.deepcopy(state.gather(state.rng_state()))
        ck["preflight"] = r.preflight = False
        ck["step"] = 2000
        ck["scheduler"].update(last_epoch=2000, _step_count=2001)
        for item in ck["optimizer"]["state"].values():
            item["step"] = torch.tensor(2000.0)
        path = Path(d) / str(rank)
        torch.save(dict(ck, checksum=state.fingerprint(ck)), path)
        expected = state.fingerprint({k: v for k, v in ck.items() if k != "rng"})
        before = state.fingerprint((r.state(), state.rng_state()))

        def drift(opt):
            if opt.state:
                next(iter(opt.state.values()))["exp_avg"].add_(0.125)

        with (
            r.opt.register_load_state_dict_post_hook(drift),
            test.assertRaisesRegex(ValueError, "installed state"),
        ):
            r.restore(path)
        test.assertEqual(state.fingerprint((r.state(), state.rng_state())), before)
        r.restore(path)
        test.assertEqual(r.step, 2000)
        test.assertEqual(state.fingerprint(r.state()), expected)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main(verbosity=2)

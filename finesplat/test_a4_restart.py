"""Layered 201 admission: mutations of each independent line of evidence must fail."""
from copy import deepcopy
import math
import random
import unittest
from unittest.mock import patch

import torch

import a4_restart as restart


def fixture():
    trace = dict(before="1"*64, after="2"*64, gaussians="3"*64, render="4"*64)
    update = {k: {"l2": .01, "max_abs": .001} for k in restart.GROUPS}
    grad = {k: .1 for k in restart.GROUPS}
    starts = [dict(steps=[200], step_count=107, step_devices=["cpu"], batch=str(i)) for i in range(8)]
    exp = dict(lr=1e-5*(201/2000), starts=starts, losses=[{"loss": .4}]*8, traces=[trace]*8,
               param_hash="p", opt_state_hash="o", ema_hash_ranks=["e"]*8, param_hashes_ranks=["p"]*8,
               descriptors=[{"source": "ue"}]*8, group_grad_norms=grad, update=update)
    post = dict(parameters="new", adam="moments", ema="new ema")
    x = {"p": torch.tensor([1., .0002])}
    y = {"p": torch.tensor([1., .0001])}
    z = {"p": torch.tensor([1., .00025])}
    noise = restart.gradient_stats(x, y, z)
    noise["elements"] = 224880128
    report = dict(version=restart.VERSION, ok=True, from_step=200, to_step=201, world=8,
                  cuda=True, legacy=False, lr=exp["lr"], starts=deepcopy(starts), losses=deepcopy(exp["losses"]),
                  traces=deepcopy(exp["traces"]), control_traces=deepcopy(exp["traces"]), noise=noise,
                  online_expected=dict(parameters="p", adam="o", ema="e"), replay=post,
                  replay_expected=post.copy(), after_ranks=[post.copy() for _ in range(8)],
                  update=deepcopy(update), group_grad_norms=grad.copy(), frozen_ok=[True]*8, clocks_after=[[201]]*8)
    return report, exp


class Restart(unittest.TestCase):
    def test_lazy_renderer_import_before_seed(self):
        self.addCleanup(random.setstate, random.getstate())
        device = torch.device("cuda")
        loaded = False

        def backend(name):
            nonlocal loaded
            self.assertEqual(name, "gsplat.cuda._backend")
            if not loaded:
                random.getrandbits(24)
                loaded = True

        def seed(step, rank):
            random.seed(step * 1000 + rank)

        with patch.object(torch.cuda, "get_rng_state", return_value=torch.zeros(16, dtype=torch.uint8)), \
                patch.object(restart.importlib, "import_module", backend):
            seed(201, 1)
            expected = restart.rng_digest(device)
            for _ in range(2):
                trace = restart.begin_probe(seed, 1, device)
                backend("gsplat.cuda._backend")  # first render
                self.assertEqual(trace["before"], expected)
                self.assertEqual(restart.rng_digest(device), expected)
                random.getrandbits(24)
                self.assertNotEqual(restart.rng_digest(device), expected)

    def test_bad_evidence(self):
        r, exp = fixture()
        restart.validate_report(r, exp, False)
        changes = [
            (("lr",), 0.), (("cuda",), False), (("version",), "old"),
            (("online_expected", "parameters"), "tamper"), (("replay_expected", "adam"), "tamper"),
            (("after_ranks", 7, "ema"), "tamper"), (("starts", 3, "batch"), "other"),
            (("losses", 4, "loss"), .41), (("control_traces", 2, "render"), "x"*64),
            (("traces", 4, "before"), "x"*64), (("control_traces", 3, "after"), "x"*64),
            (("frozen_ok", 1), False), (("clocks_after", 2), [200]),
            (("group_grad_norms", "dpt"), 0), (("update", "geom_rows", "max_abs"), 0),
            (("noise", "outside_control"), restart.MAX_OUTSIDE * 1.01),
            (("noise", "pairs", "online_replay", "max_abs"), restart.MAX_ABS * 1.01),
            (("noise", "pairs", "online_control", "relative_l2"), restart.MAX_REL * 1.01),
            (("noise", "pairs", "control_replay", "relative_l2"), 1e-9),
            (("noise", "pairs", "control_replay"), dict(changed=0, max_abs=0., relative_l2=0.)),
        ]
        for path, value in changes:
            altered = deepcopy(r)
            dest = altered
            for key in path[:-1]:
                dest = dest[key]
            dest[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                restart.validate_report(altered, exp, False)

    def test_legacy_and_equal_gradient(self):
        r, exp = fixture()
        del exp["traces"]
        r["legacy"] = True
        restart.validate_report(r, exp, True)
        drift = deepcopy(r)
        drift["control_traces"][1]["after"] = "9" * 64
        with self.assertRaisesRegex(ValueError, "RNG/forward mismatch"):
            restart.validate_report(drift, exp, True)
        with self.assertRaises(ValueError):
            restart.validate_report(r, exp, False)
        for pair in r["noise"]["pairs"].values():
            pair.update(changed=0, max_abs=0., relative_l2=0.)
        with self.assertRaises(ValueError):
            restart.validate_report(r, exp, True)

    def test_invalid_gradient(self):
        a = {"p": torch.ones(8)}
        for v in (torch.zeros(8), torch.full((8,), math.nan), torch.ones(7), torch.ones(8).half()):
            with self.assertRaises(ValueError):
                restart.gradient_stats(a, {"p": v}, a)
        restart.check_noise(restart.gradient_stats(a, a, a), False)
        b = {"p": a["p"] + .00001}
        with self.assertRaises(ValueError):
            restart.check_noise(restart.gradient_stats(b, a, a), True)
        with self.assertRaises(ValueError):
            restart.check_noise(restart.gradient_stats(b, b, a), False)

    def test_clock(self):
        p = torch.nn.Parameter(torch.ones(10))
        opt = torch.optim.AdamW([p], lr=1e-5)
        p.grad = torch.ones_like(p)
        opt.step()
        restart.check_step(opt, 1, 1e-5)
        for step, lr in [(2, 1e-5), (1, 0.)]:
            with self.assertRaises(ValueError):
                restart.check_step(opt, step, lr)
        del opt.state[p]["exp_avg"]
        with self.assertRaises(ValueError):
            restart.check_step(opt, 1, 1e-5)


if __name__ == "__main__":
    unittest.main()

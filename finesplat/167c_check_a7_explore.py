#!/usr/bin/env python3
"""A7 探索入口，CPU 小头实跑两卡 Gloo、双演练、T2 和首两步的中断/恢复。"""
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

import a7_model as m
import a7_probe as probe
import a7_switch as sw
from a7_state import Run, fingerprint, rates, rng_state

x = importlib.import_module("163c_explore_a7")
Full = importlib.import_module("167_check_a7").FullFixture


def capture(model, pair, **kw):
    with torch.no_grad():
        y = model(*pair).loss_metrics.loss.reshape(1)
    return {name: y.isfinite() if name.endswith("_valid") else y for name in x.OUTPUT}


def grad(model, pair, *args):
    value = torch.autograd.grad(model(*pair).loss_metrics.loss, model.gaussian_decoder[1].direction)[0]
    m.require(torch.isfinite(value).all() and value.any(), "方向梯度")
    return float(value.norm())


def exercise(rank, root):
    torch.set_num_threads(1)
    torch.manual_seed(323)
    cfg = OmegaConf.load(m.CONFIG)
    model = Full(cfg)
    m.clear_color(model)
    m.activate(model)
    m.split_head(model)
    run = Run(model, cfg, {})
    pair = (torch.randn(2,8),)
    sw.advance(run, model, pair)
    run.step = 1000
    run.joint({"test":True})
    sw.advance(run, model, pair)
    run.step = x.K
    for p, state in run.opt.state.items():
        state["step"].fill_(x.K if p is run.head.dc else x.K-1000)
    for g in run.opt.param_groups:
        g["lr"] = rates(cfg.a7, x.K, None)[g["name"]]
    out = root/f"rank{rank}"
    out.mkdir()
    torch.manual_seed(rank+89)
    inputs = (torch.randn(2,8),)
    source = root/"K.pt"
    run.save(source)
    policy = dict(protocol=x.PROTOCOL, sha256=m.sha(source), eligible=False, parents={})
    with patch.object(probe, "capture", capture):
        decision = x.rehearse(run, Full, "cpu", source, pair, inputs, policy, out)
        assert len(set(decision["signatures"])) == dist.get_world_size()
        run.parents[str(x.K)] = policy["sha256"]
        net = sw.boundary(run, pair, Full, out/"switch.json", "cpu", decision, x.train.diagnostic_model, grad)
        path = root/"T2.pt"
        run.save(path)
        for step in (x.K+1, x.K+2):
            test = x.reload_run(Full, run, "cpu", path)
            x.verify_resume(test, policy)
            assert fingerprint(test.state()) == fingerprint(run.state())
            prior = fingerprint((run.state(), rng_state(), inputs))
            row = sw.advance(run, net, inputs)
            row["signature"] = x.first_signature(inputs, row)
            if step == x.K+1:
                assert row["signature"] == decision["signatures"][rank]
                sw.first_step(run, x.train.load(path), pair, Full, x.train.diagnostic_model,
                              "cpu", decision["limits"], row)
            report = out/f"restart_{step}.json"
            x.restart(run, Full, "cpu", path, inputs, row, prior, report)
            assert json.loads(report.read_text())["status"] == "ok"
            run.check_sync()
            path = root/f"{step}.pt"
            run.save(path)
        bad = dict(policy, sha256="wrong")
        with unittest.TestCase().assertRaises(ValueError):
            x.verify_resume(run, bad)
        for p in run.opt.state.values():
            p["exp_avg"].add_(.1)
        assert fingerprint(run.state()) != x.exact_update(run, Full, "cpu", root/"40001.pt")


def worker(rank, directory):
    root = Path(directory)
    dist.init_process_group("gloo", init_method="file://"+str(root/"sync"), rank=rank, world_size=2)
    try:
        exercise(rank, root)
    finally:
        dist.destroy_process_group()


class Trial(unittest.TestCase):
    def test_gloo(self):
        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.spawn(worker, args=(d,), nprocs=2)

    def test_selection(self):
        ck = dict(step=x.K, phase="SH0", switch=None, decision=None, preflight=False, rng=[0]*8,
                  config=dict(manifest=x.retry.MANIFEST, recipe={"a7.joint_dc_lr":1e-5}),
                  parents=x.PARENTS.copy(),
                  calibration=dict(sha256=x.CALIBRATION), health={})
        d = importlib.import_module("166_decide_a7")
        with patch.object(d, "health", return_value=([],{})):
            self.assertFalse(x.select(ck,"source")["eligible"])
            for changes in (dict(preflight=True), dict(step=35000), dict(phase="SH1"),
                            dict(parents={}), dict(decision={"status":"READY_FOR_SH1"}),
                            dict(calibration=dict(sha256="wrong"))):
                with self.assertRaises(ValueError):
                    x.select(dict(ck, **changes),"source")
        with patch.object(d,"health",return_value=(["bad"],{})), self.assertRaises(ValueError):
            x.select(ck,"source")

    def test_noise(self):
        rows = {k:dict(max=1e-6, rel_l2=5e-5) for k in ("control_replay","online_replay","online_control")}
        x.check_noise({"dc":rows}, True)
        with self.assertRaises(ValueError):
            x.check_noise({"dc":rows}, False)
        for value in (0., 1e-8, 2e-4, float("nan")):
            rows["control_replay"]["max"] = value
            with self.assertRaises(ValueError):
                x.check_noise({"dc":rows}, True)

    def test_limits(self):
        v = {key:dict(max=.001,mean=.0001) for key in x.OUTPUT}
        row = dict(changes={k:cap/2 for k,cap in x.PARAM.items()}, model=v, ema=v)
        self.assertLess(x.preset("hash", [row,row])["outputs"]["rgb"], .002)
        with self.assertRaises(ValueError):
            x.preset("hash", [row])
        v["ed_valid"]["mean"] = .02
        with self.assertRaises(ValueError):
            x.preset("hash", [row,row])


if __name__ == "__main__":
    unittest.main()
